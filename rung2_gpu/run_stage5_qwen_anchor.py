"""Stage 5 (~$2.80 GPU): Cross-Architecture Generalization — AnchorKDA Drop-In on Qwen-GDN (`AnchorGDN`).

Applies the exact ~25-line AnchorKDA upgrade (Token-Gated Zero-Init v_0 Value Residual +
Per-Head Learnable Log-N Query Scaling + Householder beta in (0, 2)) to Qwen3-Next-style
3:1 Gated DeltaNet (`QwenGDNHybrid`) on ONE RTX 4090/5090 pod:

  1. Flagship `68M @ 1.0B` (`anchor_gdn_s42`): exact Stage 3 config (`seed=42`, `bs=8`,
     `grad_accum=4`, `seq_len=1024`, `muon_lr=1.5e-2`, `adam_lr=2.0e-3`) — plugs directly
     into our flagship 1.0B-token Table 2 next to Stage 3 `qwen_gdn_s42`, `kimi_kda`,
     `AnchorKDA`, and `Transformer++`, and saves `rung2_gpu/stage5_ckpts/anchor_gdn_s42_final.pt`.
     (If a matching 68M `qwen_gdn_s42_final.pt` baseline checkpoint is present, also computes
     exact 1.0B paired `z`-scores directly against it.)
  2. Matched same-pod paired check (`80M` tokens each: `qwen_gdn_80m` vs `anchor_gdn_80m`):
     guarantees exact chunk-by-chunk paired `Δbpb ± SE` and `z`-scores across `1K/4K/8K/16K`
     Code + `1K/4K/8K` Eng AND tests `4x`-OOD `S_3` state tracking in the non-stiff regime!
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
from rung2_gpu.gold_eval import evaluate_bpb_with_se, paired_bpb_diff, run_gold_eval
from rung2_gpu.run_plan1_58m import prepare_mixed_dataset
from rung2_gpu.run_rematch_68m import _summarize_learned_gates
from rung2_gpu.train_cuda import PRESETS, MemmapTokenStream, build_arch, evaluate_nll
from rung2_gpu.triton_ops import get_triton_status, run_triton_selftest

OUT_JSON = Path("rung2_gpu/stage5_qwen_anchor_results.json")


def _try_eval_baseline_ckpt(
    ckpt_path: Path,
    preset_name: str,
    preset_cfg: dict[str, Any],
    kda_cs: int,
    va_code: MemmapTokenStream,
    va_eng: MemmapTokenStream,
    bpt_code: float,
    bpt_eng: float,
    code_lens: tuple[int, ...],
    eng_lens: tuple[int, ...],
    target_tokens: int,
    device: torch.device,
    amp_dtype: Any,
) -> tuple[dict[str, list[float]], dict[str, list[float]], dict[str, Any]]:
    """Optionally evaluate a matching saved Stage 3 `qwen_gdn_s42_final.pt` for exact 1.0B paired z-scores."""
    if not ckpt_path.exists():
        print(f"[Stage5] No baseline ckpt at {ckpt_path}; skipping 1.0B baseline re-eval (will use Stage 3 JSON + 80M same-pod pair).", flush=True)
        return {}, {}, {"status": "skipped", "reason": "file_not_found"}

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck_preset = str(ck.get("preset", ""))
    if ck_preset != preset_name:
        print(
            f"[Stage5] Skipping baseline ckpt {ckpt_path} (preset={ck_preset!r} != {preset_name!r}); "
            "will compare 1.0B directly vs Stage 3 JSON and compute exact paired z-scores on the 80M same-pod pair.",
            flush=True,
        )
        return {}, {}, {"status": "skipped", "reason": f"preset_mismatch:{ck_preset}!={preset_name}"}

    print(f"[Stage5] Loading matching Stage 3 baseline checkpoint: {ckpt_path}", flush=True)
    ov = dict(ck.get("extra_overrides", {"kda_chunk_size": kda_cs}))
    ov["kda_chunk_size"] = kda_cs
    m_base = build_arch(str(ck.get("arch", "qwen_gdn")), preset_cfg, seed=int(ck.get("seed", 42)), extra_overrides=ov)
    m_base.load_state_dict(ck["model"])
    m_base = m_base.to(device)
    m_base.eval()

    base_code_seq: dict[str, list[float]] = {}
    base_eng_seq: dict[str, list[float]] = {}
    summary: dict[str, Any] = {
        "status": "ok",
        "source": str(ckpt_path),
        "params": m_base.count_parameters(),
        "code_bpb": {},
        "eng_bpb": {},
    }

    for L in code_lens:
        rec = evaluate_bpb_with_se(
            model=m_base,
            val_arr=va_code.arr,
            seq_len=L,
            bytes_per_tok=bpt_code,
            device=device,
            amp_dtype=amp_dtype,
            target_tokens=target_tokens,
            return_per_seq=True,
        )
        if "per_seq_bpb" in rec:
            base_code_seq[str(L)] = rec.pop("per_seq_bpb")
        summary["code_bpb"][str(L)] = rec

    for L in eng_lens:
        rec = evaluate_bpb_with_se(
            model=m_base,
            val_arr=va_eng.arr,
            seq_len=L,
            bytes_per_tok=bpt_eng,
            device=device,
            amp_dtype=amp_dtype,
            target_tokens=target_tokens,
            return_per_seq=True,
        )
        if "per_seq_bpb" in rec:
            base_eng_seq[str(L)] = rec.pop("per_seq_bpb")
        summary["eng_bpb"][str(L)] = rec

    c_str = {k: f"{v['val_bpb']:.4f}±{v['val_bpb_se']:.4f}" for k, v in summary["code_bpb"].items() if v.get("status") == "ok"}
    e_str = {k: f"{v['val_bpb']:.4f}±{v['val_bpb_se']:.4f}" for k, v in summary["eng_bpb"].items() if v.get("status") == "ok"}
    print(f"[Stage5 Baseline qwen_gdn_s42 verified] code={c_str} | eng={e_str}", flush=True)

    del m_base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return base_code_seq, base_eng_seq, summary


def _train_and_eval_one(
    *,
    tag: str,
    label: str,
    arch: str,
    overrides: dict[str, Any],
    tokens: int,
    seed: int,
    preset_name: str,
    preset_cfg: dict[str, Any],
    args: argparse.Namespace,
    tr_stream: MemmapTokenStream,
    va_code: MemmapTokenStream,
    va_eng: MemmapTokenStream,
    bpt_code: float,
    bpt_eng: float,
    code_lens: tuple[int, ...],
    eng_lens: tuple[int, ...],
    niah_lens: tuple[int, ...],
    state_lens: tuple[int, ...],
    device: torch.device,
    amp_dtype: Any,
    amp_ctx: Any,
    use_compile: bool,
    ckpt_dir: Path,
    save_final_bf16: bool,
    run_public_bench: bool,
    pair_ref_code: dict[str, list[float]],
    pair_ref_eng: dict[str, list[float]],
    pair_key: str,
) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, list[float]]]:
    vocab_size = int(preset_cfg["vocab_size"])
    toks_per_step = args.bs * args.grad_accum * args.seq_len
    n_steps = max(4, tokens // toks_per_step)
    warmup = max(2, min(400, n_steps // 20))
    eval_every = max(1, n_steps // 10)
    save_every = max(1, n_steps // 4)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(seed)
    model = build_arch(arch, preset_cfg, seed=seed, extra_overrides=overrides).to(device)
    params = model.count_parameters()
    opt = MuonAdamW(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, momentum=0.95, weight_decay=1e-2)

    def _fwd(x: torch.Tensor) -> torch.Tensor:
        return model.forward_sequence(x, state=None)[0]

    forward_fn = torch.compile(_fwd) if use_compile else _fwd
    rng = np.random.default_rng(2026 + seed)

    print(
        f"\n=== [{tag}] {label} | params={params:,} | {n_steps:,} steps ({n_steps*toks_per_step/1e6:.1f}M tok) ===",
        flush=True,
    )
    t_train = 0.0
    max_gn = 0.0
    curve: list[dict[str, Any]] = []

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
        assert math.isfinite(accum_loss), f"NaN/Inf loss at step {step} for {tag}"

        if step == 20 or (step % 500 == 0 and step % eval_every != 0):
            tok_s = (step * toks_per_step) / max(t_train, 1e-3)
            print(
                f"  [hb] step {step:5d}/{n_steps} ({t_train:6.1f}s | {tok_s:7,.0f} tok/s) | loss={accum_loss:.4f} | gn={gn:.2f}",
                flush=True,
            )

        if step % eval_every == 0 or step == n_steps:
            nll_c1 = evaluate_nll(model, va_code, args.seq_len, device, amp_dtype, n_batches=16, bs=max(1, args.bs // 2))
            nll_e1 = evaluate_nll(model, va_eng, args.seq_len, device, amp_dtype, n_batches=16, bs=max(1, args.bs // 2))
            bpb_c1 = nll_c1 / (math.log(2.0) * bpt_code)
            bpb_e1 = nll_e1 / (math.log(2.0) * bpt_eng)
            tok_s = (step * toks_per_step) / max(t_train, 1e-3)
            usd = (t_train / 3600.0) * args.hourly_usd
            curve.append(
                {
                    "step": step,
                    "tokens": step * toks_per_step,
                    "wall_s": round(t_train, 1),
                    "gpu_usd": round(usd, 4),
                    "tok_per_s": round(tok_s, 1),
                    "code_bpb_1x": round(bpb_c1, 4),
                    "eng_bpb_1x": round(bpb_e1, 4),
                }
            )
            print(
                f"  step {step:5d}/{n_steps} ({t_train:6.1f}s | ${usd:.2f} | {tok_s:7,.0f} tok/s) | "
                f"code_1x={bpb_c1:.4f} | eng_1x={bpb_e1:.4f} | max_gn={max_gn:.2f}",
                flush=True,
            )

        if save_final_bf16 and (step % save_every == 0 or step == n_steps):
            torch.save(
                {
                    "step": step,
                    "tag": tag,
                    "arch": arch,
                    "preset": preset_name,
                    "seed": seed,
                    "extra_overrides": overrides,
                    "model": model.state_dict(),
                },
                ckpt_dir / f"{tag}_step{step}.pt",
            )
        if save_final_bf16 and step == n_steps and not args.dry_run:
            final_dir = Path("rung2_gpu/stage5_ckpts")
            final_dir.mkdir(parents=True, exist_ok=True)
            bf16_sd = {
                k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
                for k, v in model.state_dict().items()
            }
            torch.save(
                {
                    "step": step,
                    "tag": tag,
                    "arch": arch,
                    "preset": preset_name,
                    "seed": seed,
                    "extra_overrides": overrides,
                    "model": bf16_sd,
                },
                final_dir / f"{tag}_final.pt",
            )

    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if device.type == "cuda" else 0.0
    gate_stats = _summarize_learned_gates(model)
    train_usd = (t_train / 3600.0) * args.hourly_usd

    gold = run_gold_eval(
        model=model,
        vocab_size=vocab_size,
        device=device,
        amp_dtype=amp_dtype,
        val_code=va_code.arr,
        val_eng=va_eng.arr,
        bpt_code=bpt_code,
        bpt_eng=bpt_eng,
        code_lens=code_lens,
        eng_lens=eng_lens,
        niah_lens=niah_lens,
        state_lens=state_lens,
        target_tokens=args.eval_target_tokens,
        niah_cases=args.niah_cases if run_public_bench else min(30, args.niah_cases),
        swap_cases=args.swap_cases,
        run_s3_probe=True,
        s3_probe_steps=args.s3_probe_steps,
        s3_eval_n=args.s3_eval_n,
        public_bench_n=args.public_bench_n if run_public_bench else 0,
        decode_steps=4 if args.dry_run else 16,
        return_per_seq=True,
    )

    my_code_seq: dict[str, list[float]] = {}
    my_eng_seq: dict[str, list[float]] = {}
    paired: dict[str, Any] = {"code": {}, "eng": {}}
    for L_k, rec in gold.get("code_bpb", {}).items():
        seq_v = rec.pop("per_seq_bpb", None)
        if seq_v:
            my_code_seq[L_k] = seq_v
            if L_k in pair_ref_code:
                paired["code"][L_k] = paired_bpb_diff(seq_v, pair_ref_code[L_k])
    for L_k, rec in gold.get("eng_bpb", {}).items():
        seq_v = rec.pop("per_seq_bpb", None)
        if seq_v:
            my_eng_seq[L_k] = seq_v
            if L_k in pair_ref_eng:
                paired["eng"][L_k] = paired_bpb_diff(seq_v, pair_ref_eng[L_k])

    row = {
        "tag": tag,
        "label": label,
        "arch": arch,
        "seed": seed,
        "tokens": n_steps * toks_per_step,
        "overrides": overrides,
        "params": params,
        "train_wall_s": round(t_train, 1),
        "train_gpu_usd": round(train_usd, 4),
        "train_tok_per_s": round((n_steps * toks_per_step) / max(t_train, 1e-3), 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "max_grad_norm": round(max_gn, 2),
        "learned_gates": gate_stats,
        "gold_eval": gold,
        pair_key: paired,
        "curve": curve,
    }

    c_summ = {k: f"{v['val_bpb']:.4f}±{v['val_bpb_se']:.4f}" for k, v in gold.get("code_bpb", {}).items() if v.get("status") == "ok"}
    e_summ = {k: f"{v['val_bpb']:.4f}±{v['val_bpb_se']:.4f}" for k, v in gold.get("eng_bpb", {}).items() if v.get("status") == "ok"}
    z_c = {k: v["z_score"] for k, v in paired["code"].items()}
    z_e = {k: v["z_score"] for k, v in paired["eng"].items()}
    pb = gold.get("public_benchmarks", {})
    pb_str = ""
    if pb:
        lmb = pb.get("lambada_openai", {})
        hs = pb.get("hellaswag", {})
        pb_str = f" | lambada={lmb.get('exact_acc', lmb.get('status'))} (ppl={lmb.get('ppl')}) hellaswag={hs.get('acc_norm', hs.get('status'))}"
    s3 = gold.get("state_s3_probe", {})
    s3_str = f" | s3={s3.get('64', s3.get('acc_L64', 'n/a'))}" if s3 else ""
    st_long = gold.get("inference_scaling", {}).get(str(state_lens[-1]), {}).get("state_mb", 0.0)
    print(
        f"  [DONE {tag}] code={c_summ} (z={z_c}) | eng={e_summ} (z={z_e}){pb_str}{s3_str} | "
        f"state@{state_lens[-1]}={st_long:.2f} MB | train={row['train_tok_per_s']:,.0f} tok/s | ${train_usd:.2f}",
        flush=True,
    )

    del model, opt, forward_fn
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row, my_code_seq, my_eng_seq


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 5: Cross-Architecture Generalization (AnchorGDN on Qwen-GDN @ 68M)")
    p.add_argument("--preset", default="50m", choices=list(PRESETS.keys()))
    p.add_argument("--data-dir", default="/workspace/data_stage5_qwen")
    p.add_argument("--ckpt-dir", default="/workspace/ckpts_stage5")
    p.add_argument("--baseline-ckpt", default="rung2_gpu/stage3_ckpts/qwen_gdn_s42_final.pt")
    p.add_argument("--tokens", type=int, default=1_000_000_000)
    p.add_argument("--pair-tokens", type=int, default=80_000_000, help="Matched same-pod paired z-score + S3 check (0 to skip)")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--muon-lr", type=float, default=1.5e-2)
    p.add_argument("--adam-lr", type=float, default=2.0e-3)
    p.add_argument("--hourly-usd", type=float, default=0.89)
    p.add_argument("--eval-target-tokens", type=int, default=262_144)
    p.add_argument("--niah-cases", type=int, default=90)
    p.add_argument("--swap-cases", type=int, default=64)
    p.add_argument("--s3-probe-steps", type=int, default=150)
    p.add_argument("--s3-eval-n", type=int, default=256)
    p.add_argument("--public-bench-n", type=int, default=500)
    p.add_argument("--out-json", default=str(OUT_JSON))
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        from rung2_gpu.dry_run import isolate_outputs
        isolate_outputs(args, p)

    t_global = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    triton_status = get_triton_status(device)
    print(f"[Stage5] device={device} ({gpu_name}) | torch={torch.__version__}", flush=True)
    print(f"[Stage5 Kernels] {json.dumps(triton_status)}", flush=True)

    if not args.dry_run:
        assert device.type == "cuda", "ABORT: CUDA not available on paid GPU pod!"

    selftest = run_triton_selftest(device)
    print(f"[Stage5 Selftest] {json.dumps(selftest)}", flush=True)
    for k, v in selftest["latch_parity"].items():
        assert v < 1e-2, f"Latch parity failed: {k}={v}"
    if not args.dry_run:
        assert triton_status["fla_chunk_gdr_active"], "fla.ops.gated_delta_rule NOT active!"
        assert selftest.get("gdr_fla_bf16_bwd_ok"), "FLA GDR bf16 backward failed!"
        assert selftest.get("gdr_fla_householder_bf16_bwd_ok"), "FLA GDR Householder bf16 backward failed!"
        assert selftest.get("anchor_gdn_block_bf16_ok"), "AnchorGDNBlock bf16 backward failed!"
        for k, v in selftest["gdr_fla_householder_parity"].items():
            assert v < 5e-2, f"FLA GDR Householder beta in (0,2) parity failed: {k}={v}"

    if args.dry_run:
        args.preset = "dryrun"
        args.bs = 2
        args.grad_accum = 2
        args.seq_len = 64
        args.tokens = 1_024
        args.pair_tokens = 0
        args.eval_target_tokens = 256
        args.niah_cases = 3
        args.swap_cases = 4
        args.s3_probe_steps = 4
        args.s3_eval_n = 16
        args.public_bench_n = 0

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Exact Stage 3 deterministic dataset parameters
    meta = prepare_mixed_dataset(
        data_dir,
        target_train_tokens=args.tokens + 10_000_000,
        target_val_each=3_000_000,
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

    code_lens = (64, 128) if args.dry_run else (1024, 4096, 8192, 16384)
    eng_lens = (64, 128) if args.dry_run else (1024, 4096, 8192)
    niah_lens = (64, 128) if args.dry_run else (1024, 4096, 8192, 16384)
    state_lens = (64, 128) if args.dry_run else (1024, 4096, 8192, 16384)

    base_code_seq, base_eng_seq, base_summary = _try_eval_baseline_ckpt(
        ckpt_path=Path(args.baseline_ckpt),
        preset_name=args.preset,
        preset_cfg=preset_cfg,
        kda_cs=kda_cs,
        va_code=va_code,
        va_eng=va_eng,
        bpt_code=bpt_code,
        bpt_eng=bpt_eng,
        code_lens=code_lens,
        eng_lens=eng_lens,
        target_tokens=args.eval_target_tokens,
        device=device,
        amp_dtype=amp_dtype,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "stage": "stage5_qwen_anchor_1b",
        "device": f"{device} ({gpu_name})",
        "torch": torch.__version__,
        "triton_status": triton_status,
        "selftest": selftest,
        "dataset": meta,
        "baseline_qwen_gdn_s42": base_summary,
        "config": {
            "preset": args.preset,
            "vocab_size": vocab_size,
            "bs": args.bs,
            "grad_accum": args.grad_accum,
            "seq_len": args.seq_len,
            "tokens_1b": args.tokens,
            "pair_tokens": args.pair_tokens,
            "seed": args.seed,
            "muon_lr": args.muon_lr,
            "adam_lr": args.adam_lr,
            "hourly_usd": args.hourly_usd,
            "eval_target_tokens": args.eval_target_tokens,
            "niah_cases": args.niah_cases,
            "swap_cases": args.swap_cases,
            "s3_eval_n": args.s3_eval_n,
            "public_bench_n": args.public_bench_n,
            "compile": use_compile,
            "amp": str(amp_dtype),
        },
        "models": [],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")

    anchor_ov = {
        "kda_chunk_size": kda_cs,
        "logn_ref_len": args.seq_len,
        "use_householder": True,
        "use_gated_v0": True,
        "use_logn_attn": True,
    }
    qwen_ov = {"kda_chunk_size": kda_cs}

    # 1. Flagship 1.0B-token Chinchilla AnchorGDN (matches Stage 3 qwen_gdn_s42 config identically!)
    row_1b, _, _ = _train_and_eval_one(
        tag=f"anchor_gdn_s{args.seed}",
        label=f"AnchorGDN-Hybrid (3:1, HH+v0+LogN, 1.0B, seed={args.seed})",
        arch="anchor_gdn",
        overrides=anchor_ov,
        tokens=args.tokens,
        seed=args.seed,
        preset_name=args.preset,
        preset_cfg=preset_cfg,
        args=args,
        tr_stream=tr_stream,
        va_code=va_code,
        va_eng=va_eng,
        bpt_code=bpt_code,
        bpt_eng=bpt_eng,
        code_lens=code_lens,
        eng_lens=eng_lens,
        niah_lens=niah_lens,
        state_lens=state_lens,
        device=device,
        amp_dtype=amp_dtype,
        amp_ctx=amp_ctx,
        use_compile=use_compile,
        ckpt_dir=ckpt_dir,
        save_final_bf16=True,
        run_public_bench=True,
        pair_ref_code=base_code_seq,
        pair_ref_eng=base_eng_seq,
        pair_key="paired_vs_qwen_gdn_s42",
    )
    payload["models"].append(row_1b)
    payload["total_wall_s"] = round(time.perf_counter() - t_global, 1)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")

    # 2. Fast matched same-pod 80M-token paired check (exact paired z-scores + non-stiff S3 probe!)
    if args.pair_tokens > 0:
        row_q80, q80_code, q80_eng = _train_and_eval_one(
            tag="qwen_gdn_80m",
            label="Qwen-GDN-Hybrid (3:1, 80M paired ref, seed=42)",
            arch="qwen_gdn",
            overrides=qwen_ov,
            tokens=args.pair_tokens,
            seed=args.seed,
            preset_name=args.preset,
            preset_cfg=preset_cfg,
            args=args,
            tr_stream=tr_stream,
            va_code=va_code,
            va_eng=va_eng,
            bpt_code=bpt_code,
            bpt_eng=bpt_eng,
            code_lens=code_lens,
            eng_lens=eng_lens,
            niah_lens=niah_lens,
            state_lens=state_lens,
            device=device,
            amp_dtype=amp_dtype,
            amp_ctx=amp_ctx,
            use_compile=use_compile,
            ckpt_dir=ckpt_dir,
            save_final_bf16=False,
            run_public_bench=True,
            pair_ref_code={},
            pair_ref_eng={},
            pair_key="paired_vs_qwen_gdn_80m",
        )
        payload["models"].append(row_q80)
        payload["total_wall_s"] = round(time.perf_counter() - t_global, 1)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

        row_a80, _, _ = _train_and_eval_one(
            tag="anchor_gdn_80m",
            label="AnchorGDN-Hybrid (3:1, HH+v0+LogN, 80M paired, seed=42)",
            arch="anchor_gdn",
            overrides=anchor_ov,
            tokens=args.pair_tokens,
            seed=args.seed,
            preset_name=args.preset,
            preset_cfg=preset_cfg,
            args=args,
            tr_stream=tr_stream,
            va_code=va_code,
            va_eng=va_eng,
            bpt_code=bpt_code,
            bpt_eng=bpt_eng,
            code_lens=code_lens,
            eng_lens=eng_lens,
            niah_lens=niah_lens,
            state_lens=state_lens,
            device=device,
            amp_dtype=amp_dtype,
            amp_ctx=amp_ctx,
            use_compile=use_compile,
            ckpt_dir=ckpt_dir,
            save_final_bf16=False,
            run_public_bench=True,
            pair_ref_code=q80_code,
            pair_ref_eng=q80_eng,
            pair_key="paired_vs_qwen_gdn_80m",
        )
        payload["models"].append(row_a80)
        payload["total_wall_s"] = round(time.perf_counter() - t_global, 1)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"\n[Stage5 ALL DONE] Total wall={time.perf_counter()-t_global:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
