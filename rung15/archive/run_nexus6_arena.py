"""Official Uncontested NEXUS-6 Homerun Arena (`rung15/run_nexus6_arena.py`) on Apple M1 MPS.

Races `Kimi-KDA-Hybrid (3:1)` (the #1 external 2026 open-weights baseline) against our 3
breakthrough NEXUS-6 candidates under identical `Muon+AdamW`:
  - `Kimi-KDA-Hybrid (3:1)`     : Locked Kimi-Linear blueprint (target to crush!)
  - `NEXUS-6A (Rot-NegKDA)`     : Negative-Eigenvalue beta in (0,2) + 2x2 Rotational Decay + v0/k0 Resid
  - `NEXUS-6B (Momentum-KDA)`   : Exact Chunkwise WY 2nd-Order Momentum-KDA + Neg-beta + v0 Resid
  - `NEXUS-6C (TTT-SwiGLU-KDA)` : Per-Channel Neg-KDA + Analytical Chunkwise Nonlinear Fast-Weight MLP + v0 Resid

Evaluates ALL THREE pillars:
  1. Real Python LM (4.10M unique tokens, 1,000 steps, BS=32, L=128) -> val_bpb at L=128, 384, 1024
  2. Equal-Step (220-step) exec()-verified Real Python Bug-Fixing
  3. Non-Commuting Python State-Tracking (S_3 variable swaps + distractor lines, trained K=4..7,
     evaluated on BOTH in-distribution K=4..7 AND OOD deeper swaps K=8..11!)
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import random
import time
from pathlib import Path
from typing import Callable

import torch

from bench.protocol import ArchConfig, BaseArchitecture
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test3_real_python import _bug_cases_to_tensors, _build_real_py_bug_cases, _eval_exec_bug_fixes
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.sota_2026_models import KimiKDAHybrid
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic
from rung15.archive.test_sota_architectures import _measure_state_kb_1024

OUT_PATH = Path("rung15/nexus6_arena_results.json")


def _build_state_track_dataset(
    tok: FastByteBPE,
    n_samples: int,
    k_min: int,
    k_max: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build real Python non-commuting S_3 variable-swap state-tracking sequences (single-token answer)."""
    rng = random.Random(seed)
    # Find 6 guaranteed single-token digit strings
    val_strs = [str(d) for d in range(1, 7) if len(tok.encode(str(d))) == 1]
    assert len(val_strs) >= 4
    val_strs = val_strs[:4]
    val_tok_ids = {s: tok.encode(s)[0] for s in val_strs}

    vars3 = ["a", "b", "c"]
    swaps = [(0, 1), (1, 2), (0, 2)]
    distractors = [
        "log = len(buf) + 1",
        "tmp = sum(xs) if xs else 0",
        "flag = not False",
        "idx = (idx + 1) % 8",
    ]

    seqs_x, seqs_y, seqs_m = [], [], []
    max_len = 0
    raw_items = []
    for _ in range(n_samples):
        init_vals = rng.sample(val_strs, 3)
        state = list(init_vals)
        lines = [f"a, b, c = {state[0]}, {state[1]}, {state[2]}"]
        n_ops = rng.randint(k_min, k_max)
        for _ in range(n_ops):
            i, j = rng.choice(swaps)
            state[i], state[j] = state[j], state[i]
            lines.append(f"{vars3[i]}, {vars3[j]} = {vars3[j]}, {vars3[i]}")
            if rng.random() < 0.55:
                lines.append(rng.choice(distractors))
        q_idx = rng.randrange(3)
        ans_str = state[q_idx]
        prompt = "\n".join(lines) + f"\nassert {vars3[q_idx]} == "
        p_ids = [tok.bos_id] + tok.encode(prompt)
        ans_id = val_tok_ids[ans_str]
        full = p_ids + [ans_id]
        raw_items.append((full, len(p_ids) - 1, ans_id))
        max_len = max(max_len, len(full) - 1)

    for full, ans_pos, _ in raw_items:
        x = full[:-1]
        y = full[1:]
        m = [0.0] * len(x)
        m[ans_pos] = 1.0
        pad = max_len - len(x)
        if pad > 0:
            x = x + [tok.pad_id] * pad
            y = y + [tok.pad_id] * pad
            m = m + [0.0] * pad
        seqs_x.append(x)
        seqs_y.append(y)
        seqs_m.append(m)

    return (
        torch.tensor(seqs_x, dtype=torch.long),
        torch.tensor(seqs_y, dtype=torch.long),
        torch.tensor(seqs_m, dtype=torch.float32),
    )


@torch.no_grad()
def _eval_masked_acc(model: BaseArchitecture, ds: tuple[torch.Tensor, torch.Tensor, torch.Tensor], device: torch.device) -> float:
    model.eval()
    c, tot = 0, 0
    for i in range(0, ds[0].size(0), 16):
        xb = ds[0][i : i + 16].to(device)
        yb = ds[1][i : i + 16].to(device)
        mb = ds[2][i : i + 16].to(device) > 0.5
        lg, _, _ = model.forward_sequence(xb)
        c += int(((lg.argmax(-1) == yb) & mb).sum().item())
        tot += int(mb.sum().item())
    return c / max(tot, 1)


def _load_factory(mod_path: str) -> Callable[[ArchConfig], BaseArchitecture]:
    mod = importlib.import_module(mod_path)
    return mod.create_model


def run_arena(lm_steps: int = 1000, eval_every: int = 250, bug_steps: int = 220, track_steps: int = 260, seed: int = 42):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = FastByteBPE.train_or_load(4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)

    bs, L = 32, 128
    n_slots = (tr_stream.size(0) - L - 2) // L
    rng_s = random.Random(seed + 909)
    slot_order = list(range(n_slots))
    rng_s.shuffle(slot_order)

    def _lm_batch(step_i: int):
        base = step_i * bs
        xs = [tr_stream[slot_order[(base + j) % n_slots] * L : slot_order[(base + j) % n_slots] * L + L] for j in range(bs)]
        ys = [tr_stream[slot_order[(base + j) % n_slots] * L + 1 : slot_order[(base + j) % n_slots] * L + L + 1] for j in range(bs)]
        return torch.stack(xs), torch.stack(ys)

    bug_tr = _bug_cases_to_tensors(_build_real_py_bug_cases(tok, 700, seed=seed + 10))
    bug_ev = _build_real_py_bug_cases(tok, 140, seed=seed + 11)

    st_tr = _build_state_track_dataset(tok, n_samples=1200, k_min=4, k_max=7, seed=seed + 30)
    st_ev_id = _build_state_track_dataset(tok, n_samples=160, k_min=4, k_max=7, seed=seed + 31)
    st_ev_ood = _build_state_track_dataset(tok, n_samples=160, k_min=8, k_max=11, seed=seed + 32)

    base_cfg = ArchConfig(
        vocab_size=4096,
        d_model=128,
        max_params=3_000_000,
        seed=seed,
        extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 16, "kda_chunk_size": 16},
    )

    entrants: list[tuple[str, Callable[[ArchConfig], BaseArchitecture]]] = [
        ("Kimi-KDA-Hybrid (Locked)", lambda c: KimiKDAHybrid(c)),
        ("NEXUS-6A (Rot-NegKDA)", _load_factory("rung15.archive.nexus6_lab.variant_6a_rot_neg_kda")),
        ("NEXUS-6B (Momentum-KDA)", _load_factory("rung15.archive.nexus6_lab.variant_6b_momentum_kda")),
        ("NEXUS-6C (TTT-SwiGLU-KDA)", _load_factory("rung15.archive.nexus6_lab.variant_6c_ttt_nonlinear_kda")),
    ]

    ones_mask = torch.ones((bs, L), device=device)
    warmup = max(25, lm_steps // 20)
    results = []

    for label, factory in entrants:
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        torch.manual_seed(seed)
        m = factory(base_cfg).to(device)
        params = m.count_parameters()
        state_kb_1024 = _measure_state_kb_1024(m, device)
        opt = MuonAdamW(m, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)

        curve = []
        max_gn = 0.0
        train_wall = 0.0
        print(
            f"\n=== [{label}] params={params:,} | state@1024={state_kb_1024:.1f} KB | "
            f"{lm_steps} steps ({lm_steps*bs*L/1e6:.2f}M tok, Muon+AdamW) ==="
        )

        for si in range(1, lm_steps + 1):
            m.train()
            scale = (si / warmup) if si <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (si - warmup) / (lm_steps - warmup))))
            opt.set_lr_scale(scale)
            xb, yb = _lm_batch(si - 1)
            t0 = time.perf_counter()
            lv, gn = _train_step_generic(m, xb.to(device), yb.to(device), ones_mask, opt)
            if device.type == "mps" and (si % eval_every == 0 or si == lm_steps):
                torch.mps.synchronize()
            train_wall += time.perf_counter() - t0
            max_gn = max(max_gn, gn)
            assert math.isfinite(lv), f"NaN/Inf at step {si} for {label}"

            if si % eval_every == 0 or si == lm_steps:
                b128, _ = _eval_val_bpb(m, va_stream, 128, bpt, device, n_seqs=32, bs=8)
                b384, _ = _eval_val_bpb(m, va_stream, 384, bpt, device, n_seqs=16, bs=4)
                curve.append({"step": si, "wall_s": round(train_wall, 1), "bpb_128": round(b128, 4), "bpb_384": round(b384, 4)})
                print(f"  step {si:4d} ({train_wall:5.1f}s) | bpb128={b128:.4f} | bpb384={b384:.4f} | max_gn={max_gn:.2f}")

        b1024, _ = _eval_val_bpb(m, va_stream, 1024, bpt, device, n_seqs=8, bs=2)
        del m, opt
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        # Pillar 2: Equal-step (220-step) exec() Python BugFix
        torch.manual_seed(seed + 200)
        rng_b = random.Random(seed + 201)
        m_b = factory(base_cfg).to(device)
        opt_b = MuonAdamW(m_b, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)
        m_b.train()
        for _ in range(bug_steps):
            idx = torch.tensor(rng_b.sample(range(bug_tr[0].size(0)), 16), dtype=torch.long)
            _train_step_generic(m_b, bug_tr[0][idx].to(device), bug_tr[1][idx].to(device), bug_tr[2][idx].to(device), opt_b)
        if device.type == "mps":
            torch.mps.synchronize()
        bug_pass = _eval_exec_bug_fixes(m_b, tok, bug_ev, device)
        del m_b, opt_b

        # Pillar 3: Non-Commuting S_3 Variable-Swap State Tracking (ID K=4..7 & OOD K=8..11)
        torch.manual_seed(seed + 300)
        rng_t = random.Random(seed + 301)
        m_t = factory(base_cfg).to(device)
        opt_t = MuonAdamW(m_t, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)
        m_t.train()
        for _ in range(track_steps):
            idx = torch.tensor(rng_t.sample(range(st_tr[0].size(0)), 24), dtype=torch.long)
            _train_step_generic(m_t, st_tr[0][idx].to(device), st_tr[1][idx].to(device), st_tr[2][idx].to(device), opt_t)
        if device.type == "mps":
            torch.mps.synchronize()
        st_id_acc = _eval_masked_acc(m_t, st_ev_id, device)
        st_ood_acc = _eval_masked_acc(m_t, st_ev_ood, device)
        del m_t, opt_t

        row = {
            "label": label,
            "params": params,
            "bpb_128": curve[-1]["bpb_128"],
            "bpb_384": curve[-1]["bpb_384"],
            "bpb_1024": round(b1024, 4),
            "bugfix_exec_220st": round(bug_pass, 4),
            "state_track_id": round(st_id_acc, 4),
            "state_track_ood": round(st_ood_acc, 4),
            "state_kb_1024": state_kb_1024,
            "train_wall_s": round(train_wall, 1),
            "tok_per_s": round((lm_steps * bs * L) / max(train_wall, 1e-3), 1),
            "max_grad_norm": round(max_gn, 2),
            "curve": curve,
        }
        results.append(row)
        print(
            f"  [DONE {label}] bpb(128/384/1024)={row['bpb_128']:.4f}/{row['bpb_384']:.4f}/{row['bpb_1024']:.4f} | "
            f"BugFix={bug_pass:.3f} | S3-Track(ID/OOD)={st_id_acc:.3f}/{st_ood_acc:.3f} | "
            f"state@1024={state_kb_1024:.1f} KB | {row['tok_per_s']:.0f} tok/s | max_gn={max_gn:.2f}"
        )
        OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")

    return results


if __name__ == "__main__":
    run_arena()
