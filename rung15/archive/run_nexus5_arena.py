"""Official Uncontested NEXUS-5 Arena (`rung15/run_nexus5_arena.py`) on Apple M1 MPS GPU.

Races our locked winning baseline (`NEXUS-Latch-Hybrid 3:1`) against 3 strictly opt-in,
100% Triton-FLA-compatible NEXUS-5 upgrades under identical `Muon+AdamW` on:
  1. 1,000 steps (4.10M unique real Python tokens, 1-epoch streaming) -> val_bpb at L=128, 384, 1024
  2. Equal-Step (220-step) exec()-verified Real Python Bug-Fixing (must preserve 1.000!)
  3. Exact MPS training throughput (tok/s) and gradient norm stability!

Strict Promotion Gate:
  A NEXUS-5 variant ONLY gets promoted to `rung2_gpu/train_cuda.py` if it STRICTLY beats
  `NEXUS-Latch-Hybrid (3:1)` on L=128, L=384, AND L=1,024 without losing 1.000 on BugFix
  and without meaningful speed regression!
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import random
import time
from pathlib import Path

import torch

from bench.protocol import ArchConfig, BaseArchitecture
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test3_real_python import _bug_cases_to_tensors, _build_real_py_bug_cases, _eval_exec_bug_fixes
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.archive.ablation_nexus42 import NEXUS42Hybrid
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic

OUT_PATH = Path("rung15/nexus5_arena_results.json")


def _make_locked_champion(cfg: ArchConfig) -> BaseArchitecture:
    ex = dict(cfg.extra)
    ex.update({"use_latch": True, "use_torus": False, "k_blend_bias_init": -1.2, "name": "NEXUS-Latch-Hybrid (Locked)"})
    return NEXUS42Hybrid(ArchConfig(vocab_size=cfg.vocab_size, d_model=cfg.d_model, max_params=cfg.max_params, seed=cfg.seed, extra=ex))


def _load_variant(mod_path: str):
    mod = importlib.import_module(mod_path)
    return mod.create_model


def run_arena(lm_steps: int = 1000, eval_every: int = 250, bug_steps: int = 220, seed: int = 42):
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

    base_cfg = ArchConfig(
        vocab_size=4096,
        d_model=128,
        max_params=3_000_000,
        seed=seed,
        extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32},
    )

    entrants = [
        ("NEXUS-Latch (Locked)", _make_locked_champion),
        ("NEXUS-5A (DualLatch+Nov)", _load_variant("rung15.archive.nexus5_lab.variant_a_dual_latch")),
        ("NEXUS-5B (VRes+QKLatch)", _load_variant("rung15.archive.nexus5_lab.variant_b_vresid_qlatch")),
        ("NEXUS-5C (X0+Softcap+Ref)", _load_variant("rung15.archive.nexus5_lab.variant_c_adaptive_refine")),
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
        opt = MuonAdamW(m, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)

        curve = []
        max_gn = 0.0
        train_wall = 0.0
        print(f"\n=== [{label}] params={params:,} | {lm_steps} steps ({lm_steps*bs*L/1e6:.2f}M tok, Muon+AdamW) ===")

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

        # Equal-step (220-step) exec() Python BugFix under Muon+AdamW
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

        row = {
            "label": label,
            "params": params,
            "bpb_128": curve[-1]["bpb_128"],
            "bpb_384": curve[-1]["bpb_384"],
            "bpb_1024": round(b1024, 4),
            "bugfix_exec_220st": round(bug_pass, 4),
            "train_wall_s": round(train_wall, 1),
            "tok_per_s": round((lm_steps * bs * L) / max(train_wall, 1e-3), 1),
            "max_grad_norm": round(max_gn, 2),
            "curve": curve,
        }
        results.append(row)
        print(
            f"  [DONE {label}] bpb(128/384/1024)={row['bpb_128']:.4f}/{row['bpb_384']:.4f}/{row['bpb_1024']:.4f} | "
            f"BugFix={bug_pass:.3f} | {row['tok_per_s']:.0f} tok/s ({train_wall:.1f}s)"
        )
        OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")

    return results


if __name__ == "__main__":
    run_arena()
