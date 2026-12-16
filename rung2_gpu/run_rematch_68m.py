"""68M Real-GPU Rematch: Zero-Overhead NEXUS-7-KDA vs Kimi-KDA vs Qwen-GDN (`rung2_gpu/run_rematch_68m.py`).

Runs the EXACT matched Plan 1 protocol (`12L, d=512, V=50304, ~67.7M params`, `L=1024`,
`BS=8 x grad_accum=4 = 32,768 tok/step`, `2,441 steps = 80.0M tokens`, 50% `codeparrot-clean` Python
+ 50% `fineweb-edu` English, `Muon+AdamW`, `bf16` + Triton + `torch.compile`):
  1. `nexus7_kda`   — NEXUS-7-KDA Full (Householder beta∈(0,2) + 1-Step Dual Novelty + Gated Zero-Init v_0 + LogN-MLA + x_0)
  2. `nexus7_clean` — NEXUS-7-Clean (Householder + Gated Zero-Init v_0 + LogN-MLA)
  3. `kda`          — Fresh Kimi-KDA-Hybrid on the exact same GPU (apples-to-apples speed & bpb!)
  4. `gdn`          — Fixed Qwen-GDN-Hybrid (non-fatal if edge-case NaN)

Saves incremental results to `rung2_gpu/rematch_68m_results.json` after EVERY model.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from rung15.test_muon_ablation import MuonAdamW
from rung2_gpu.run_plan1_58m import measure_state_and_speed, prepare_mixed_dataset
from rung2_gpu.train_cuda import PRESETS, MemmapTokenStream, build_arch, evaluate_nll
from rung2_gpu.triton_ops import get_triton_status, run_triton_selftest

OUT_JSON = Path("rung2_gpu/rematch_68m_results.json")


def _summarize_learned_gates(model: torch.nn.Module) -> dict[str, float]:
    """Inspect what the 68M model actually learned for each zero-init / LogN gate."""
    stats: dict[str, list[float]] = {
        "nov_beta_abs": [],
        "nov_alpha_abs": [],
        "v0_bias_abs": [],
        "v0_weight_rms": [],
        "logn_alpha_mean": [],
        "x0_scale_abs": [],
    }
    for name, p in model.named_parameters():
        with torch.no_grad():
            d = p.detach().float()
            if "nov_scale_beta" in name:
                stats["nov_beta_abs"].append(float(d.abs().mean().item()))
            elif "nov_scale_alpha" in name:
                stats["nov_alpha_abs"].append(float(d.abs().mean().item()))
            elif "gates_proj_v0.bias" in name:
                stats["v0_bias_abs"].append(float(d.abs().mean().item()))
            elif "gates_proj_v0.weight" in name:
                stats["v0_weight_rms"].append(float(d.pow(2).mean().sqrt().item()))
            elif "logn_alpha" in name:
                stats["logn_alpha_mean"].append(float(d.mean().item()))
            elif "x0_scale" in name:
                stats["x0_scale_abs"].append(float(d.abs().mean().item()))
    return {k: round(sum(v) / len(v), 5) for k, v in stats.items() if v}


def main() -> None:
    p = argparse.ArgumentParser(description="68M Rematch: NEXUS-7-KDA vs Kimi-KDA vs Qwen-GDN")
    p.add_argument("--preset", default="50m", choices=list(PRESETS.keys()))
    p.add_argument("--data-dir", default="/workspace/data_rematch_mixed")
    p.add_argument("--tokens-per-model", type=int, default=80_000_000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    out_json = OUT_JSON
    if args.dry_run:
        from tempfile import mkdtemp
        scratch = Path(mkdtemp(prefix=Path(__file__).stem + "-"))
        args.data_dir = str(scratch / "data")
        out_json = scratch / "results.json"
        print(f"Isolated dry run in {scratch}", flush=True)

    t_global = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    triton_status = get_triton_status(device)
    print(f"[Rematch68M] device={device} ({gpu_name}) | torch={torch.__version__}", flush=True)
    print(f"[Rematch68M Kernels] {json.dumps(triton_status)}", flush=True)

    if not args.dry_run:
        assert device.type == "cuda", "ABORT: CUDA not available on GPU pod!"

    selftest = run_triton_selftest(device)
    print(f"[Rematch68M Selftest] {json.dumps(selftest)}", flush=True)
    for k, v in selftest["latch_parity"].items():
        assert v < 1e-2, f"Latch parity failed: {k}={v}"
    if not args.dry_run:
        assert triton_status["fla_chunk_kda_active"], "fla.ops.kda.chunk_kda NOT active!"
        assert triton_status["fla_chunk_gdr_active"], "fla.ops.gated_delta_rule NOT active!"
        assert selftest.get("kda_fla_bf16_bwd_ok"), "FLA KDA bf16 backward failed!"
        assert selftest.get("gdr_fla_bf16_bwd_ok"), "FLA GDR bf16 backward failed!"
        for k, v in selftest["kda_fla_parity"].items():
            assert v < 1e-2, f"FLA KDA fp32 parity failed: {k}={v}"
        for k, v in selftest["kda_fla_householder_parity"].items():
            assert v < 5e-2, f"FLA KDA Householder beta∈(0,2) parity failed: {k}={v}"

    if args.dry_run:
        args.preset = "dryrun"
        args.bs = 2
        args.grad_accum = 2
        args.seq_len = 64
        args.tokens_per_model = 2_048

    data_dir = Path(args.data_dir)
    meta = prepare_mixed_dataset(
        data_dir,
        target_train_tokens=max(args.tokens_per_model + 5_000_000, 85_000_000),
        target_val_each=2_500_000,
        dry_run=args.dry_run,
    )
    vocab_size = int(meta["vocab_size"])
    bpt_code = float(meta["bytes_per_tok_code"])
    bpt_eng = float(meta["bytes_per_tok_eng"])

    preset_cfg = dict(PRESETS[args.preset])
    preset_cfg["vocab_size"] = vocab_size
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    use_compile = (not args.no_compile) and (device.type == "cuda")
    kda_cs = 64 if device.type == "cuda" else 16

    tr_stream = MemmapTokenStream(str(data_dir / "train.bin"), vocab_size)
    va_code = MemmapTokenStream(str(data_dir / "val_code.bin"), vocab_size)
    va_eng = MemmapTokenStream(str(data_dir / "val_eng.bin"), vocab_size)

    toks_per_step = args.bs * args.grad_accum * args.seq_len
    n_steps = max(4, args.tokens_per_model // toks_per_step)
    eval_lens_code = [64, 128] if args.dry_run else [args.seq_len, args.seq_len * 4, args.seq_len * 8]
    eval_lens_eng = [64, 128] if args.dry_run else [args.seq_len, args.seq_len * 4]

    roster: list[tuple[str, str, str, dict[str, Any]]] = [
        (
            "nexus7_kda",
            "NEXUS-7-KDA (All 5 Zero-Overhead)",
            "nexus7_kda",
            {
                "kda_chunk_size": kda_cs,
                "logn_ref_len": args.seq_len,
                "use_novelty": True,
                "use_novelty_alpha": True,
                "use_householder": True,
                "use_gated_v0": True,
                "use_logn_mla": True,
                "use_x0_skip": True,
            },
        ),
        (
            "nexus7_clean",
            "NEXUS-7-Clean (HH + Gated-v0 + LogN)",
            "nexus7_kda",
            {
                "kda_chunk_size": kda_cs,
                "logn_ref_len": args.seq_len,
                "use_novelty": False,
                "use_novelty_alpha": False,
                "use_householder": True,
                "use_gated_v0": True,
                "use_logn_mla": True,
                "use_x0_skip": False,
            },
        ),
        ("kda", "Kimi-KDA-Hybrid (3:1 Baseline)", "kda", {"kda_chunk_size": kda_cs}),
        ("gdn", "Qwen-GDN-Hybrid (3:1 Fixed)", "gdn", {"kda_chunk_size": kda_cs}),
    ]

    payload: dict[str, Any] = {
        "device": f"{device} ({gpu_name})",
        "torch": torch.__version__,
        "triton_status": triton_status,
        "selftest": selftest,
        "dataset": meta,
        "config": {
            "preset": args.preset,
            "vocab_size": vocab_size,
            "bs": args.bs,
            "grad_accum": args.grad_accum,
            "seq_len": args.seq_len,
            "toks_per_step": toks_per_step,
            "n_steps": n_steps,
            "tokens_per_model": n_steps * toks_per_step,
            "compile": use_compile,
            "amp": str(amp_dtype),
        },
        "models": [],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")

    warmup = max(2, min(150, n_steps // 15))
    eval_every = max(1, n_steps // 5)

    for tag, label, arch, overrides in roster:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        torch.manual_seed(42)
        model = build_arch(arch, preset_cfg, seed=42, extra_overrides=overrides).to(device)
        params = model.count_parameters()
        opt = MuonAdamW(model, muon_lr=1.5e-2, adam_lr=2.0e-3, momentum=0.95, weight_decay=1e-2)

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            return model.forward_sequence(x, state=None)[0]

        forward_fn = torch.compile(_fwd) if use_compile else _fwd
        rng = np.random.default_rng(2026)

        print(
            f"\n=== [{tag}] {label} | params={params:,} | {n_steps} steps ({n_steps*toks_per_step/1e6:.1f}M tok) ===",
            flush=True,
        )
        t_train = 0.0
        max_gn = 0.0
        curve: list[dict[str, Any]] = []
        failed_err: str | None = None

        try:
            for step in range(1, n_steps + 1):
                model.train()
                scale = (step / warmup) if step <= warmup else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, n_steps - warmup))))
                opt.set_lr_scale(scale)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                accum_loss = 0.0
                for _ in range(args.grad_accum):
                    xb, yb = tr_stream.sample_batch(args.bs, args.seq_len, rng)
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    with amp_ctx:
                        logits = forward_fn(xb)
                        loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1)) / args.grad_accum
                    loss.backward()
                    accum_loss += float(loss.detach().item())

                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                opt.step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_train += time.perf_counter() - t0
                max_gn = max(max_gn, gn)
                if not math.isfinite(accum_loss):
                    raise RuntimeError(f"NaN/Inf loss at step {step} for {tag}")

                if step == 10 or (step % 100 == 0 and step % eval_every != 0):
                    tok_s = (step * toks_per_step) / max(t_train, 1e-3)
                    print(
                        f"  [hb] step {step:4d}/{n_steps} ({t_train:6.1f}s | {tok_s:7,.0f} tok/s) | loss={accum_loss:.4f} | gn={gn:.2f}",
                        flush=True,
                    )

                if step % eval_every == 0 or step == n_steps:
                    nll_c1 = evaluate_nll(model, va_code, args.seq_len, device, amp_dtype, n_batches=8, bs=max(1, args.bs // 2))
                    nll_e1 = evaluate_nll(model, va_eng, args.seq_len, device, amp_dtype, n_batches=8, bs=max(1, args.bs // 2))
                    bpb_c1 = nll_c1 / (math.log(2.0) * bpt_code)
                    bpb_e1 = nll_e1 / (math.log(2.0) * bpt_eng)
                    tok_s = (step * toks_per_step) / max(t_train, 1e-3)
                    curve.append(
                        {
                            "step": step,
                            "tokens": step * toks_per_step,
                            "wall_s": round(t_train, 1),
                            "tok_per_s": round(tok_s, 1),
                            "code_bpb_1x": round(bpb_c1, 4),
                            "eng_bpb_1x": round(bpb_e1, 4),
                        }
                    )
                    print(
                        f"  step {step:4d}/{n_steps} ({t_train:6.1f}s | {tok_s:7,.0f} tok/s) | "
                        f"code_1x={bpb_c1:.4f} | eng_1x={bpb_e1:.4f} | max_gn={max_gn:.2f}",
                        flush=True,
                    )
        except Exception as exc:
            failed_err = f"{type(exc).__name__}: {exc}"
            print(f"  [FAIL {tag}] {failed_err}", flush=True)

        if failed_err is not None:
            payload["models"].append({"tag": tag, "label": label, "arch": arch, "params": params, "error": failed_err})
            payload["total_wall_s"] = round(time.perf_counter() - t_global, 1)
            out_json.write_text(json.dumps(payload, indent=2) + "\n")
            del model, opt, forward_fn
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if device.type == "cuda" else 0.0

        code_eval: dict[str, float] = {}
        for L_ev in eval_lens_code:
            nb = 12 if L_ev == args.seq_len else (4 if L_ev <= args.seq_len * 4 else 2)
            bs_ev = max(1, args.bs // 2) if L_ev == args.seq_len else 1
            nll = evaluate_nll(model, va_code, L_ev, device, amp_dtype, n_batches=nb, bs=bs_ev)
            code_eval[f"bpb_{L_ev}"] = round(nll / (math.log(2.0) * bpt_code), 4)

        eng_eval: dict[str, float] = {}
        for L_ev in eval_lens_eng:
            nb = 12 if L_ev == args.seq_len else 4
            bs_ev = max(1, args.bs // 2) if L_ev == args.seq_len else 1
            nll = evaluate_nll(model, va_eng, L_ev, device, amp_dtype, n_batches=nb, bs=bs_ev)
            eng_eval[f"bpb_{L_ev}"] = round(nll / (math.log(2.0) * bpt_eng), 4)

        inf_stats = measure_state_and_speed(
            model,
            vocab_size,
            device,
            amp_dtype,
            prefill_len=128 if args.dry_run else 4096,
            state_len=256 if args.dry_run else 8192,
        )
        gate_stats = _summarize_learned_gates(model)

        row = {
            "tag": tag,
            "label": label,
            "arch": arch,
            "overrides": overrides,
            "params": params,
            "train_wall_s": round(t_train, 1),
            "train_tok_per_s": round((n_steps * toks_per_step) / max(t_train, 1e-3), 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "max_grad_norm": round(max_gn, 2),
            "code_eval": code_eval,
            "eng_eval": eng_eval,
            "inference": inf_stats,
            "learned_gates": gate_stats,
            "curve": curve,
        }
        payload["models"].append(row)
        payload["total_wall_s"] = round(time.perf_counter() - t_global, 1)
        out_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(
            f"  [DONE {tag}] code={code_eval} | eng={eng_eval} | "
            f"train={row['train_tok_per_s']:,.0f} tok/s | state@8K={inf_stats['state_mb_long']:.2f} MB | "
            f"vram={peak_vram_gb:.2f} GB | gates={gate_stats}",
            flush=True,
        )

        del model, opt, forward_fn
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[Rematch68M ALL DONE] Total wall={time.perf_counter()-t_global:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
