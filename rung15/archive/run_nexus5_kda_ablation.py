"""Mac ($0) Piece-by-Piece Ablation of NEXUS-5-KDA (`rung15/run_nexus5_kda_ablation.py`).

Clean, matched 8-Layer (`d=128, H=4, d_k=d_v=32, ~2.3M`, 3:1 KDA+MLA) ablation on real Python
(`B=8, L=256, 300 steps = 614.4K unique tokens`, `Muon+AdamW`, identical seed & batch stream):
  1. `01_kimi_kda`          — Baseline Kimi-KDA (no latch, no novelty, no v_0, conv4=True, C=16)
  2. `02_plus_latch`        — + Dual-Timescale Key/Query Latch
  3. `03_plus_novelty`      — + tanh-Bounded Novelty Write Gate
  4. `04_full_nexus5_kda`   — + Cross-Layer v_0 Value-Residual (Full NEXUS-5-KDA)
  5. `05_kimi_plus_v0_only` — Control: Kimi-KDA + v_0 only (isolates v_0 vs Latch+Novelty)
  6. `06_no_conv4`          — Full NEXUS-5-KDA with conv4 removed (qkv = SiLU(qkv_raw))
  7. `07_chunk_size_64`     — Full NEXUS-5-KDA with kda_chunk_size=64 (50-step exact parity + MPS speed)

Saves incremental results to `rung15/ablation_nexus5_kda_results.json` after every variant.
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
from rung15.archive.nexus5_lab.nexus5_kda import NEXUS5KDA
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic

OUT_JSON = Path("rung15/ablation_nexus5_kda_results.json")


def _build_variant(extra_overrides: dict[str, Any], seed: int = 42) -> NEXUS5KDA:
    extra = {
        "n_layers": 8,
        "n_heads": 4,
        "d_k": 32,
        "d_v": 32,
        "kda_chunk_size": 16,
        "use_kda_latch": True,
        "use_novelty": True,
        "use_v_resid": True,
        "use_conv4": True,
    }
    extra.update(extra_overrides)
    cfg = ArchConfig(vocab_size=4096, d_model=128, max_params=10_000_000, seed=seed, extra=extra)
    return NEXUS5KDA(cfg)


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[NEXUS-5-KDA Ablation] device={device}", flush=True)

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

    variants: list[tuple[str, str, int, dict[str, Any]]] = [
        (
            "01_kimi_kda",
            "Kimi-KDA (Baseline)",
            n_steps,
            {"use_kda_latch": False, "use_novelty": False, "use_v_resid": False, "use_conv4": True, "kda_chunk_size": 16},
        ),
        (
            "02_plus_latch",
            "+ Dual-K/Q Latch",
            n_steps,
            {"use_kda_latch": True, "use_novelty": False, "use_v_resid": False, "use_conv4": True, "kda_chunk_size": 16},
        ),
        (
            "03_plus_novelty",
            "+ Latch + Novelty",
            n_steps,
            {"use_kda_latch": True, "use_novelty": True, "use_v_resid": False, "use_conv4": True, "kda_chunk_size": 16},
        ),
        (
            "04_full_nexus5_kda",
            "+ Latch + Novelty + v_0 (Full NEXUS-5-KDA)",
            n_steps,
            {"use_kda_latch": True, "use_novelty": True, "use_v_resid": True, "use_conv4": True, "kda_chunk_size": 16},
        ),
        (
            "05_kimi_plus_v0_only",
            "Control: Kimi-KDA + v_0 only",
            n_steps,
            {"use_kda_latch": False, "use_novelty": False, "use_v_resid": True, "use_conv4": True, "kda_chunk_size": 16},
        ),
        (
            "06_no_conv4",
            "NEXUS-5-KDA (no conv4)",
            n_steps,
            {"use_kda_latch": True, "use_novelty": True, "use_v_resid": True, "use_conv4": False, "kda_chunk_size": 16},
        ),
        (
            "07_chunk_size_64",
            "NEXUS-5-KDA (chunk_size=64, 50-step parity+speed)",
            50,
            {"use_kda_latch": True, "use_novelty": True, "use_v_resid": True, "use_conv4": True, "kda_chunk_size": 64},
        ),
    ]

    payload: dict[str, Any] = {
        "device": str(device),
        "config": {"n_layers": 8, "d_model": 128, "n_heads": 4, "d_k": 32, "d_v": 32, "bs": bs, "L": L, "n_steps": n_steps},
        "results": [],
    }

    for tag, label, run_steps, overrides in variants:
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        torch.manual_seed(42)
        m = _build_variant(overrides, seed=42).to(device)
        params = m.count_parameters()
        opt = MuonAdamW(m, muon_lr=1.8e-2, adam_lr=3.0e-3, momentum=0.95, weight_decay=1e-2)
        print(f"\n=== [{tag}] {label} | params={params:,} | steps={run_steps} ===", flush=True)

        t_wall = 0.0
        max_gn = 0.0
        curve: list[dict[str, Any]] = []
        eval_steps = {50, 150, run_steps}

        for si in range(1, run_steps + 1):
            m.train()
            scale = (si / warmup) if si <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (si - warmup) / (n_steps - warmup))))
            opt.set_lr_scale(scale)
            xb, yb = _batch(si - 1)
            t0 = time.perf_counter()
            lv, gn = _train_step_generic(m, xb.to(device), yb.to(device), ones, opt)
            if device.type == "mps" and (si in eval_steps or si == run_steps):
                torch.mps.synchronize()
            t_wall += time.perf_counter() - t0
            max_gn = max(max_gn, gn)
            assert math.isfinite(lv), f"NaN/Inf at step {si} for {tag}"

            if si in eval_steps:
                b256, _ = _eval_val_bpb(m, va_main, 256, bpt, device, n_seqs=20, bs=4)
                b1024, _ = _eval_val_bpb(m, va_main, 1024, bpt, device, n_seqs=8, bs=2)
                curve.append(
                    {
                        "step": si,
                        "wall_s": round(t_wall, 1),
                        "train_loss": round(lv, 4),
                        "bpb_256": round(b256, 4),
                        "bpb_1024": round(b1024, 4),
                    }
                )
                print(
                    f"  step {si:3d}/{run_steps} ({t_wall:5.1f}s) | loss={lv:.4f} | "
                    f"bpb256={b256:.4f} | bpb1024={b1024:.4f} | max_gn={max_gn:.2f}",
                    flush=True,
                )

        b2048, st2048 = _eval_val_bpb(m, va_main, 2048, bpt, device, n_seqs=4, bs=1)
        row = {
            "tag": tag,
            "label": label,
            "steps": run_steps,
            "params": params,
            "overrides": overrides,
            "train_wall_s": round(t_wall, 1),
            "tok_per_s": round((run_steps * bs * L) / max(t_wall, 1e-3), 1),
            "max_grad_norm": round(max_gn, 2),
            "bpb_256": curve[-1]["bpb_256"],
            "bpb_1024": curve[-1]["bpb_1024"],
            "bpb_2048": round(b2048, 4),
            "state_kb_2048": round(st2048 / 1024.0, 1),
            "curve": curve,
        }
        payload["results"].append(row)
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
        print(
            f"  [DONE {tag}] bpb(256/1024/2048)={row['bpb_256']:.4f}/{row['bpb_1024']:.4f}/{row['bpb_2048']:.4f} | "
            f"state2048={row['state_kb_2048']:.1f} KB | {row['tok_per_s']:.0f} tok/s | max_gn={max_gn:.2f}",
            flush=True,
        )
        del m, opt
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    print(f"\n[ALL DONE] Saved ablation results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
