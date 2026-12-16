"""Mac ($0) Piece-by-Piece Ablation of Zero-Overhead NEXUS-7-KDA (`rung15/run_nexus7_ablation.py`).

Tests 5 zero-overhead, zero-init upgrades individually vs Kimi-KDA + full combo
on matched 8L (`d=128, H=4, d_k=d_v=32, ~2.29M`), `B=8, L=256, 300 steps` (614K real Python tok),
evaluating `L=256 (1x)`, `L=1024 (4x)`, `L=2048 (8x)`, AND `L=4096 (16x)` extrapolation:
  1. `01_kimi_kda`        — Baseline Kimi-KDA (exact)
  2. `02_plus_novelty`    — + Free 1-Step Dual Surprise Gate (beta + alpha, zero-init)
  3. `03_plus_householder`— + Householder Negative-Eigenvalue Delta Rule (beta ∈ (0, 2))
  4. `04_plus_gated_v0`   — + Token-Gated Zero-Init v_0 Value-Residual
  5. `05_plus_logn_mla`   — + Log-N Entropy-Stabilized MLA Scaling (4x/8x/16x cliff fix)
  6. `06_plus_x0_skip`    — + Zero-Init Embedding x_0 Skip
  7. `07_nexus7_all`      — Full NEXUS-7-KDA (all 5 combined)

Saves incremental results to `rung15/ablation_nexus7_kda_results.json` after every variant.
"""

from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from bench.protocol import ArchConfig
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.nexus7_kda import NEXUS7KDA
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic

OUT_JSON = Path("rung15/ablation_nexus7_kda_results.json")


def _build(overrides: dict[str, Any], seed: int = 42) -> NEXUS7KDA:
    extra: dict[str, Any] = {
        "n_layers": 8,
        "n_heads": 4,
        "d_k": 32,
        "d_v": 32,
        "kda_chunk_size": 16,
        "logn_ref_len": 256,
        "use_novelty": False,
        "use_novelty_alpha": False,
        "use_householder": False,
        "use_gated_v0": False,
        "use_logn_mla": False,
        "use_x0_skip": False,
    }
    extra.update(overrides)
    cfg = ArchConfig(vocab_size=4096, d_model=128, max_params=10_000_000, seed=seed, extra=extra)
    return NEXUS7KDA(cfg)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[NEXUS-7-KDA Ablation] device={device}", flush=True)

    tok = FastByteBPE.train_or_load(4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)
    va_main = va_stream[: int(va_stream.size(0) * 0.6)]

    n_steps = 300
    warmup = 25
    bs, L = 8, 256
    n_slots = (tr_stream.size(0) - L - 2) // L
    rng_s = random.Random(2026)
    slot_order = list(range(n_slots))
    rng_s.shuffle(slot_order)

    def _batch(si: int) -> tuple[torch.Tensor, torch.Tensor]:
        base = si * bs
        xs = [tr_stream[slot_order[(base + j) % n_slots] * L : slot_order[(base + j) % n_slots] * L + L] for j in range(bs)]
        ys = [tr_stream[slot_order[(base + j) % n_slots] * L + 1 : slot_order[(base + j) % n_slots] * L + L + 1] for j in range(bs)]
        return torch.stack(xs), torch.stack(ys)

    ones = torch.ones((bs, L), device=device)

    variants: list[tuple[str, str, dict[str, Any]]] = [
        ("01_kimi_kda", "Kimi-KDA (Baseline)", {}),
        ("02_plus_novelty", "+ 1-Step Dual Novelty (beta+alpha)", {"use_novelty": True, "use_novelty_alpha": True}),
        ("03_plus_householder", "+ Householder beta∈(0,2)", {"use_householder": True}),
        ("04_plus_gated_v0", "+ Token-Gated Zero-Init v_0", {"use_gated_v0": True}),
        ("05_plus_logn_mla", "+ Log-N MLA Scaling", {"use_logn_mla": True}),
        ("06_plus_x0_skip", "+ Zero-Init x_0 Skip", {"use_x0_skip": True}),
        (
            "07_nexus7_all",
            "NEXUS-7-KDA (All 5 Zero-Overhead)",
            {
                "use_novelty": True,
                "use_novelty_alpha": True,
                "use_householder": True,
                "use_gated_v0": True,
                "use_logn_mla": True,
                "use_x0_skip": True,
            },
        ),
    ]

    payload: dict[str, Any] = {
        "device": str(device),
        "config": {"n_layers": 8, "d_model": 128, "n_heads": 4, "d_k": 32, "d_v": 32, "bs": bs, "L": L, "n_steps": n_steps},
        "results": [],
    }

    for tag, label, overrides in variants:
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        torch.manual_seed(42)
        m = _build(overrides, seed=42).to(device)
        params = m.count_parameters()
        opt = MuonAdamW(m, muon_lr=1.8e-2, adam_lr=3.0e-3, momentum=0.95, weight_decay=1e-2)
        print(f"\n=== [{tag}] {label} | params={params:,} ===", flush=True)

        t_wall = 0.0
        max_gn = 0.0
        curve: list[dict[str, Any]] = []

        for si in range(1, n_steps + 1):
            m.train()
            scale = (si / warmup) if si <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (si - warmup) / (n_steps - warmup))))
            opt.set_lr_scale(scale)
            xb, yb = _batch(si - 1)
            t0 = time.perf_counter()
            lv, gn = _train_step_generic(m, xb.to(device), yb.to(device), ones, opt)
            if device.type == "mps" and (si in (150, n_steps)):
                torch.mps.synchronize()
            t_wall += time.perf_counter() - t0
            max_gn = max(max_gn, gn)
            assert math.isfinite(lv), f"NaN/Inf at step {si} for {tag}"

            if si in (150, n_steps):
                b256, _ = _eval_val_bpb(m, va_main, 256, bpt, device, n_seqs=20, bs=4)
                b1024, _ = _eval_val_bpb(m, va_main, 1024, bpt, device, n_seqs=8, bs=2)
                curve.append({"step": si, "wall_s": round(t_wall, 1), "bpb_256": round(b256, 4), "bpb_1024": round(b1024, 4)})
                print(
                    f"  step {si:3d}/{n_steps} ({t_wall:5.1f}s) | bpb256={b256:.4f} | bpb1024={b1024:.4f} | max_gn={max_gn:.2f}",
                    flush=True,
                )

        b2048, st2048 = _eval_val_bpb(m, va_main, 2048, bpt, device, n_seqs=4, bs=1)
        b4096, st4096 = _eval_val_bpb(m, va_main, 4096, bpt, device, n_seqs=2, bs=1)

        row = {
            "tag": tag,
            "label": label,
            "params": params,
            "overrides": overrides,
            "train_wall_s": round(t_wall, 1),
            "tok_per_s": round((n_steps * bs * L) / max(t_wall, 1e-3), 1),
            "max_grad_norm": round(max_gn, 2),
            "bpb_256": curve[-1]["bpb_256"],
            "bpb_1024": curve[-1]["bpb_1024"],
            "bpb_2048": round(b2048, 4),
            "bpb_4096": round(b4096, 4),
            "state_kb_4096": round(st4096 / 1024.0, 1),
            "curve": curve,
        }
        payload["results"].append(row)
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
        print(
            f"  [DONE {tag}] bpb(256/1024/2048/4096)={row['bpb_256']:.4f}/{row['bpb_1024']:.4f}/"
            f"{row['bpb_2048']:.4f}/{row['bpb_4096']:.4f} | state4096={row['state_kb_4096']:.1f} KB | "
            f"{row['tok_per_s']:.0f} tok/s | max_gn={max_gn:.2f}",
            flush=True,
        )
        del m, opt
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    print(f"\n[ALL DONE] Saved NEXUS-7-KDA ablation -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
