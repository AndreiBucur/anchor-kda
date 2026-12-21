"""CUDA-accelerated 8-Layer (~4.65M, L=256 -> L=4,096) + 4-Pillar Hard Eval Showdown.

Runs the exact same protocol as `rung15/run_8l_kda_hard_showdown.py` on Nvidia CUDA GPUs
(RTX 4090 / 5090 / H100), including `NEXUS-5` (Scalar-alpha) alongside `Kimi-KDA`,
`NEXUS-5-KDA`, `NEXUS-6C`, `GDN-Hybrid`, and `Transformer-2026`.
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch

from bench.protocol import ArchConfig, BaseArchitecture
from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.archive.ablation_nexus42 import NEXUS42Hybrid
from rung15.archive.hard_eval_suite import run_hard_eval_for_model
from rung15.archive.nexus5_lab.nexus5_fusion import NEXUS5Fusion
from rung15.archive.nexus5_lab.nexus5_kda import NEXUS5KDA
from rung15.archive.nexus6_lab.variant_6c_ttt_nonlinear_kda import NEXUS6CTttKda
from rung15.sota_2026_models import KimiKDAHybrid
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic

CKPT_DIR = Path("rung15/ckpts")
OUT_JSON = Path("rung2_gpu/showdown_8l_cuda_results.json")


def _build_8l(kind: str, seed: int = 42) -> BaseArchitecture:
    base_extra = {
        "n_layers": 8,
        "n_heads": 6,
        "d_k": 32,
        "d_v": 32,
        "chunk_size": 32,
        "kda_chunk_size": 16,
        "use_latch": False,
        "use_torus": False,
        "use_v_resid": True,
        "use_novelty": True,
        "name": kind,
    }
    cfg = ArchConfig(vocab_size=4096, d_model=192, max_params=20_000_000, seed=seed, extra=base_extra)
    if kind == "tf":
        return mk_tf(cfg)
    if kind == "gdn":
        return NEXUS42Hybrid(cfg)
    if kind == "kda":
        return KimiKDAHybrid(cfg)
    if kind == "nexus5":
        return NEXUS5Fusion(cfg)
    if kind == "nexus5_kda":
        return NEXUS5KDA(cfg)
    if kind == "nexus6c":
        return NEXUS6CTttKda(cfg)
    raise ValueError(f"Unknown kind: {kind}")


def _save_payload(payload: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[CUDA Showdown] device={device} ({gpu_name})", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok = FastByteBPE.train_or_load(4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)
    va_main = va_stream[: int(va_stream.size(0) * 0.6)]
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    n_steps = 800
    bs, L = 16, 256
    n_slots = (tr_stream.size(0) - L - 2) // L
    rng_s = random.Random(2026)
    slot_order = list(range(n_slots))
    rng_s.shuffle(slot_order)

    def _batch_256(si: int):
        base = si * bs
        xs = [tr_stream[slot_order[(base + j) % n_slots] * L : slot_order[(base + j) % n_slots] * L + L] for j in range(bs)]
        ys = [tr_stream[slot_order[(base + j) % n_slots] * L + 1 : slot_order[(base + j) % n_slots] * L + L + 1] for j in range(bs)]
        return torch.stack(xs), torch.stack(ys)

    ones_256 = torch.ones((bs, L), device=device)
    warmup = 40

    payload: dict[str, Any] = {
        "device": f"{device} ({gpu_name})",
        "part_a_8l_training": [],
        "part_b_hard_eval_suite": [],
    }

    # Train missing/all 8L finalists on CUDA so we also get real Nvidia tok/s!
    train_targets = [
        ("kda", "Kimi-KDA-Hybrid (8L 3:1)"),
        ("nexus5", "NEXUS-5 Scalar-alpha (8L 3:1)"),
        ("nexus5_kda", "NEXUS-5-KDA (8L 3:1)"),
        ("nexus6c", "NEXUS-6C TTT-SwiGLU-KDA (8L 3:1)"),
    ]

    for kind, label in train_targets:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        torch.manual_seed(42)
        m = _build_8l(kind, seed=42).to(device)
        params = m.count_parameters()
        opt = MuonAdamW(m, muon_lr=1.8e-2, adam_lr=3.0e-3, momentum=0.95, weight_decay=1e-2)
        print(f"\n=== [Part A 8L CUDA: {label}] params={params:,} | {n_steps} steps ===", flush=True)

        t_wall = 0.0
        max_gn = 0.0
        curve = []
        for si in range(1, n_steps + 1):
            m.train()
            scale = (si / warmup) if si <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (si - warmup) / (n_steps - warmup))))
            opt.set_lr_scale(scale)
            xb, yb = _batch_256(si - 1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            lv, gn = _train_step_generic(m, xb.to(device), yb.to(device), ones_256, opt)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_wall += time.perf_counter() - t0
            max_gn = max(max_gn, gn)
            assert math.isfinite(lv), f"NaN at step {si} for {label}"
            if si % 200 == 0 or si == n_steps:
                b256, _ = _eval_val_bpb(m, va_main, 256, bpt, device, n_seqs=20, bs=4)
                b1024, _ = _eval_val_bpb(m, va_main, 1024, bpt, device, n_seqs=8, bs=2)
                curve.append({"step": si, "wall_s": round(t_wall, 1), "bpb_256": round(b256, 4), "bpb_1024": round(b1024, 4)})
                print(f"  step {si:4d}/{n_steps} ({t_wall:5.1f}s) | bpb256={b256:.4f} | bpb1024={b1024:.4f} | max_gn={max_gn:.2f}", flush=True)

        b2048, st2048 = _eval_val_bpb(m, va_main, 2048, bpt, device, n_seqs=4, bs=1)
        b4096, st4096 = _eval_val_bpb(m, va_main, 4096, bpt, device, n_seqs=2, bs=1)

        ckpt_file = CKPT_DIR / f"{kind}_8l_4p6m.pt"
        torch.save({"model": m.state_dict(), "kind": kind, "params": params}, ckpt_file)

        row = {
            "kind": kind,
            "label": label,
            "params": params,
            "train_wall_s": round(t_wall, 1),
            "tok_per_s": round((n_steps * bs * L) / max(t_wall, 1e-3), 1),
            "max_grad_norm": round(max_gn, 2),
            "bpb_256": curve[-1]["bpb_256"],
            "bpb_1024": curve[-1]["bpb_1024"],
            "bpb_2048": round(b2048, 4),
            "bpb_4096": round(b4096, 4),
            "state_kb_2048": round(st2048 / 1024.0, 1),
            "state_kb_4096": round(st4096 / 1024.0, 1),
            "curve": curve,
        }
        payload["part_a_8l_training"].append(row)
        _save_payload(payload)
        print(
            f"  [DONE 8L {label}] bpb(256/1024/2048/4096)={row['bpb_256']:.4f}/{row['bpb_1024']:.4f}/"
            f"{row['bpb_2048']:.4f}/{row['bpb_4096']:.4f} | state4096={row['state_kb_4096']:.1f} KB | "
            f"{row['tok_per_s']:.0f} tok/s | max_gn={max_gn:.2f}",
            flush=True,
        )
        del m, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Part B: Non-saturated 4-pillar Hard Eval Suite on ALL 6 pretrained 8L models
    eval_roster = [
        ("tf", "Transformer-2026 (8L)", CKPT_DIR / "tf_8l_4p6m.pt"),
        ("gdn", "GDN-Hybrid-2026 (8L)", CKPT_DIR / "gdn_8l_4p6m.pt"),
        ("kda", "Kimi-KDA-Hybrid (8L)", CKPT_DIR / "kda_8l_4p6m.pt"),
        ("nexus5", "NEXUS-5 Scalar-alpha (8L)", CKPT_DIR / "nexus5_8l_4p6m.pt"),
        ("nexus5_kda", "NEXUS-5-KDA (8L)", CKPT_DIR / "nexus5_kda_8l_4p6m.pt"),
        ("nexus6c", "NEXUS-6C TTT-SwiGLU-KDA (8L)", CKPT_DIR / "nexus6c_8l_4p6m.pt"),
    ]

    for kind, label, ckpt_path in eval_roster:
        if not ckpt_path.exists():
            print(f"[SKIP Part B] Missing checkpoint {ckpt_path}", flush=True)
            continue
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        m = _build_8l(kind, seed=42)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        m.load_state_dict(sd)
        m = m.to(device)

        print(f"\n=== [Part B Hard Eval Suite: {label}] ===", flush=True)
        t0 = time.perf_counter()
        res = run_hard_eval_for_model(m, tok, device, adapt_steps=80, seed=42)
        wall_s = round(time.perf_counter() - t0, 1)
        entry = {"kind": kind, "label": label, "eval_wall_s": wall_s, **res}
        payload["part_b_hard_eval_suite"].append(entry)
        _save_payload(payload)
        print(
            f"  [HARD EVAL {label}] ({wall_s}s) | "
            f"P1(ID/OOD)={res['pillar1_multifile_bugfix']['id_3to4_files']['exec_pass_rate']:.3f}/"
            f"{res['pillar1_multifile_bugfix']['ood_6to8_files']['exec_pass_rate']:.3f} | "
            f"P2(4b/6b)={res['pillar2_hard_terminal']['id_4bugs']['full_repo_exec_pass']:.3f}/"
            f"{res['pillar2_hard_terminal']['ood_6bugs_noisy']['full_repo_exec_pass']:.3f} | "
            f"P3(64/128/256)={res['pillar3_repo_niah_overwrite']['k64']['niah_acc']:.3f}/"
            f"{res['pillar3_repo_niah_overwrite']['k128']['niah_acc']:.3f}/"
            f"{res['pillar3_repo_niah_overwrite']['k256']['niah_acc']:.3f} | "
            f"P4(Eng256/1024/Math)={res['pillar4_general_noncode']['english_prose_bpb_256']:.4f}/"
            f"{res['pillar4_general_noncode']['english_prose_bpb_1024']:.4f}/"
            f"{res['pillar4_general_noncode']['math_logic_bpb_256']:.4f}",
            flush=True,
        )
        del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[ALL DONE] Saved CUDA 8L + Hard Eval results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
