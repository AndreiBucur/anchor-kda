"""Exact 8-Layer (~4.67M) Pre-GPU Depth-Scaling Verification for NEXUS-5 (`NEXUS-5F2`).

Uses the EXACT same token stream, slot order (`Random(2026)`), `BS=16, L=256`, `800 steps`,
`MuonAdamW(muon_lr=1.8e-2, adam_lr=3.0e-3)`, and `va_main` evaluation windows as
`rung15/phase34_scale_and_pretrained.py` so every metric (`L=256 / 1024 / 2048 / 4096`,
`max_gn`, `state_kb`) is 100% apples-to-apples with our locked 8L baselines:
  - Transformer-2026 (8L, 4.46M): 1.5993 / 1.9244 / 2.0110 / 2.3387 (state 49,154 KB)
  - GDN-Hybrid-2026  (8L, 4.63M): 1.4823 / 1.6572 / 1.6303 / 1.7520 (state 12,472 KB)
  - NEXUS-Latch      (8L, 4.64M): 1.4564 / 1.6129 / 1.5898 / 1.7127 (state 12,477 KB)
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path

import torch

from bench.protocol import ArchConfig
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.archive.nexus5_lab.nexus5_fusion import NEXUS5Fusion
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic

OUT_JSON = Path("rung15/nexus5_8l_verify_results.json")
CKPT_PATH = Path("rung15/ckpts/nexus5_8l_4p6m.pt")


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = FastByteBPE.train_or_load(4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)
    va_main = va_stream[: int(va_stream.size(0) * 0.6)]

    n_steps_8l = 800
    bs_8l, L_8l = 16, 256
    n_slots = (tr_stream.size(0) - L_8l - 2) // L_8l
    rng_s = random.Random(2026)
    slot_order = list(range(n_slots))
    rng_s.shuffle(slot_order)

    def _batch_256(si: int):
        base = si * bs_8l
        xs = [tr_stream[slot_order[(base + j) % n_slots] * L_8l : slot_order[(base + j) % n_slots] * L_8l + L_8l] for j in range(bs_8l)]
        ys = [tr_stream[slot_order[(base + j) % n_slots] * L_8l + 1 : slot_order[(base + j) % n_slots] * L_8l + L_8l + 1] for j in range(bs_8l)]
        return torch.stack(xs), torch.stack(ys)

    ones_256 = torch.ones((bs_8l, L_8l), device=device)
    warmup = 40

    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    cfg = ArchConfig(
        vocab_size=4096,
        d_model=192,
        max_params=20_000_000,
        seed=42,
        extra={
            "n_layers": 8,
            "n_heads": 6,
            "d_k": 32,
            "d_v": 32,
            "chunk_size": 32,
            "hybrid": True,
            "use_v_resid": True,
            "use_novelty": True,
            "name": "NEXUS-5 (8L 3:1, 4.7M)",
        },
    )
    torch.manual_seed(42)
    m = NEXUS5Fusion(cfg).to(device)
    params = m.count_parameters()
    opt = MuonAdamW(m, muon_lr=1.8e-2, adam_lr=3.0e-3, momentum=0.95, weight_decay=1e-2)
    print(f"=== [8L Verify: NEXUS-5 (VRes+DualK+Q+BNov)] params={params:,} | {n_steps_8l} steps x BS=16 x L=256 ===")

    t_wall = 0.0
    max_gn = 0.0
    curve = []
    for si in range(1, n_steps_8l + 1):
        m.train()
        scale = (si / warmup) if si <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (si - warmup) / (n_steps_8l - warmup))))
        opt.set_lr_scale(scale)
        xb, yb = _batch_256(si - 1)
        t0 = time.perf_counter()
        lv, gn = _train_step_generic(m, xb.to(device), yb.to(device), ones_256, opt)
        if device.type == "mps" and (si % 200 == 0 or si == n_steps_8l):
            torch.mps.synchronize()
        t_wall += time.perf_counter() - t0
        max_gn = max(max_gn, gn)
        assert math.isfinite(lv), f"NaN at step {si}"
        if si % 200 == 0 or si == n_steps_8l:
            b256, _ = _eval_val_bpb(m, va_main, 256, bpt, device, n_seqs=20, bs=4)
            b1024, _ = _eval_val_bpb(m, va_main, 1024, bpt, device, n_seqs=8, bs=2)
            curve.append({"step": si, "wall_s": round(t_wall, 1), "bpb_256": round(b256, 4), "bpb_1024": round(b1024, 4)})
            print(f"  step {si:4d}/{n_steps_8l} ({t_wall:5.1f}s) | bpb256={b256:.4f} | bpb1024={b1024:.4f} | max_gn={max_gn:.2f}")

    b2048, st2048 = _eval_val_bpb(m, va_main, 2048, bpt, device, n_seqs=4, bs=1)
    b4096, st4096 = _eval_val_bpb(m, va_main, 4096, bpt, device, n_seqs=2, bs=1)

    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": m.state_dict(), "cfg": cfg.extra, "params": params}, CKPT_PATH)

    res = {
        "label": "NEXUS-5 (8L 3:1, 4.7M)",
        "params": params,
        "train_wall_s": round(t_wall, 1),
        "tok_per_s": round((n_steps_8l * bs_8l * L_8l) / max(t_wall, 1e-3), 1),
        "max_grad_norm": round(max_gn, 2),
        "bpb_256": curve[-1]["bpb_256"],
        "bpb_1024": curve[-1]["bpb_1024"],
        "bpb_2048": round(b2048, 4),
        "bpb_4096": round(b4096, 4),
        "state_kb_2048": round(st2048 / 1024.0, 1),
        "state_kb_4096": round(st4096 / 1024.0, 1),
        "curve": curve,
        "comparison_vs_locked_8l": {
            "locked_nexus_latch": {"bpb_256": 1.4564, "bpb_1024": 1.6129, "bpb_2048": 1.5898, "bpb_4096": 1.7127, "max_gn": 36.1},
            "gdn_hybrid_2026": {"bpb_256": 1.4823, "bpb_1024": 1.6572, "bpb_2048": 1.6303, "bpb_4096": 1.7520, "max_gn": 57.0},
            "transformer_2026": {"bpb_256": 1.5993, "bpb_1024": 1.9244, "bpb_2048": 2.0110, "bpb_4096": 2.3387, "max_gn": 22.9},
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"\n[DONE NEXUS-5 8L] bpb(256/1024/2048/4096)={res['bpb_256']:.4f}/{res['bpb_1024']:.4f}/"
        f"{res['bpb_2048']:.4f}/{res['bpb_4096']:.4f} | state4096={res['state_kb_4096']:.1f} KB | "
        f"max_gn={res['max_grad_norm']:.2f} | {res['train_wall_s']:.1f}s"
    )


if __name__ == "__main__":
    main()
