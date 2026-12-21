"""2026 Frontier Open-Weights Architecture Showdown (`rung15/test_sota_architectures.py`).

Races `NEXUS-5` head-to-head against the remaining Artificial Analysis Top-10 open-weights
2026 blueprints at matched parameter budgets (~1.35M) under identical `Muon+AdamW`:
  - `NEXUS-5 (3:1)`            : Our promoted champion (V-Resid + Batched Dual-K/Q Latch + Bounded Novelty)
  - `Kimi-KDA-Hybrid (3:1)`    : Kimi-Linear / Kimi K3.1 Pro (3× Per-Channel KDA + 1× Gated MLA NoPE)
  - `DeepSeek-MLA (NoPE)`      : DeepSeek-V3/V4 (Full Multi-Head Latent Attention, 4× compressed KV)
  - Plus locked references from identical stream (`Random(seed+909)`):
      `GDN-Hybrid-2026 (3:1)`  (Qwen3.5/Qwen4 blueprint) and `Transformer-2026 (NoPE)`.

Logs val_bpb at L=128, 3× OOD L=384, 8× OOD L=1024, 220-step exec() Python BugFix,
exact per-sequence state/KV RAM (KB) at L=1024, max_grad_norm, and MPS tok/s.
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Callable

import torch

from bench.protocol import ArchConfig, BaseArchitecture
from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test3_real_python import _bug_cases_to_tensors, _build_real_py_bug_cases, _eval_exec_bug_fixes
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.archive.ablation_nexus42 import NEXUS42Hybrid
from rung15.archive.nexus5_lab.nexus5_fusion import NEXUS5Fusion
from rung15.sota_2026_models import DeepSeekMLA, KimiKDAHybrid
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic

OUT_PATH = Path("rung15/sota_architectures_results.json")


def _estimate_state_bytes(state) -> int:
    seen: set[int] = set()

    def _walk(obj) -> int:
        if obj is None:
            return 0
        if isinstance(obj, torch.Tensor):
            oid = id(obj)
            if oid in seen:
                return 0
            seen.add(oid)
            return int(obj.numel() * obj.element_size())
        if isinstance(obj, dict):
            return sum(_walk(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(_walk(x) for x in obj)
        return 0

    return _walk(state)


@torch.no_grad()
def _measure_state_kb_1024(model: BaseArchitecture, device: torch.device) -> float:
    model.eval()
    x1 = torch.randint(1, 4096, (1, 1024), device=device)
    _, st, _ = model.forward_sequence(x1, state=None)
    return round(_estimate_state_bytes(st) / 1024.0, 2)


def run_showdown(lm_steps: int = 1000, eval_every: int = 250, bug_steps: int = 220, seed: int = 42):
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

    def _cfg(extra: dict) -> ArchConfig:
        base = {"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32}
        base.update(extra)
        return ArchConfig(vocab_size=4096, d_model=128, max_params=3_000_000, seed=seed, extra=base)

    # Measure exact state_kb_1024 for locked references on identical config
    tf_ref_m = mk_tf(_cfg({})).to(device)
    gdn_ref_m = NEXUS42Hybrid(_cfg({"use_latch": False, "use_torus": False, "name": "GDN-Hybrid-2026"})).to(device)
    tf_state_kb = _measure_state_kb_1024(tf_ref_m, device)
    gdn_state_kb = _measure_state_kb_1024(gdn_ref_m, device)
    del tf_ref_m, gdn_ref_m

    entrants: list[tuple[str, Callable[[], BaseArchitecture]]] = [
        ("NEXUS-5 (3:1)", lambda: NEXUS5Fusion(_cfg({"use_v_resid": True, "use_novelty": True, "name": "NEXUS-5"}))),
        ("Kimi-KDA-Hybrid (3:1)", lambda: KimiKDAHybrid(_cfg({"kda_chunk_size": 16, "name": "Kimi-KDA-Hybrid (3:1)"}))),
        ("DeepSeek-MLA (NoPE)", lambda: DeepSeekMLA(_cfg({"name": "DeepSeek-MLA (NoPE)"}))),
    ]

    ones_mask = torch.ones((bs, L), device=device)
    warmup = max(25, lm_steps // 20)
    results = []

    for label, factory in entrants:
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        torch.manual_seed(seed)
        m = factory().to(device)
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

        # Equal-step (220-step) exec() Python BugFix under Muon+AdamW
        torch.manual_seed(seed + 200)
        rng_b = random.Random(seed + 201)
        m_b = factory().to(device)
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
            "state_kb_1024": state_kb_1024,
            "train_wall_s": round(train_wall, 1),
            "tok_per_s": round((lm_steps * bs * L) / max(train_wall, 1e-3), 1),
            "max_grad_norm": round(max_gn, 2),
            "curve": curve,
        }
        results.append(row)
        print(
            f"  [DONE {label}] bpb(128/384/1024)={row['bpb_128']:.4f}/{row['bpb_384']:.4f}/{row['bpb_1024']:.4f} | "
            f"BugFix={bug_pass:.3f} | state@1024={state_kb_1024:.1f} KB | {row['tok_per_s']:.0f} tok/s | max_gn={max_gn:.2f}"
        )

        payload = {
            "protocol": "4.10M real Python tokens (1000 steps, BS=32, L=128, Muon+AdamW) + 220-step exec() BugFix",
            "results": results,
            "locked_references_same_stream": [
                {
                    "label": "GDN-Hybrid-2026 (3:1, Qwen3.5/4)",
                    "params": 1348600,
                    "bpb_128": 1.9131,
                    "bpb_384": 1.7216,
                    "bpb_1024": 1.7426,
                    "bugfix_exec_220st": 1.0,
                    "state_kb_1024": gdn_state_kb,
                    "train_wall_s": 295.1,
                    "tok_per_s": round(4096000 / 295.1, 1),
                    "max_grad_norm": 14.62,
                    "source": "rung15/test_muon_ablation_results.json",
                },
                {
                    "label": "Transformer-2026 (NoPE)",
                    "params": 1316736,
                    "bpb_128": 1.9462,
                    "bpb_384": 1.8945,
                    "bpb_1024": 2.1344,
                    "bugfix_exec_220st": 1.0,
                    "state_kb_1024": tf_state_kb,
                    "train_wall_s": 176.7,
                    "tok_per_s": round(4096000 / 176.7, 1),
                    "max_grad_norm": 10.74,
                    "source": "rung15/test_muon_ablation_results.json",
                },
            ],
        }
        OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    run_showdown()
