"""Stage 4 Consolidated Follow-Up Suite (`rung2_gpu/run_stage4_scaling.py`).

Runs all three final reviewer-closing studies on ONE RTX 5090 / 4090 Secure pod,
reusing a single 1.52B-token streamed Code+English dataset on disk:
  - Stage A — 20M Scaling Point (`8L, d=256, 4H`, `19.9M` params, `300M` tok = `15.1 tok/param`, Muon):
      `a1_20m_kimi` vs `a2_20m_nexus7`
  - Stage B — Plain-AdamW Optimizer-Agnostic Check (`68M`, `12L, d=512`, `80M` tok each, pure AdamW):
      `b1_68m_adamw_kimi` vs `b2_68m_adamw_nexus7`
  - Stage C — 164M Full Chinchilla Scaling Point (`16L, d=768, 12H`, `164.0M` params, `1.5B` tok, Muon):
      `c1_150m_kimi` vs `c2_150m_nexus7`

Completes the log-spaced `20M -> 68M -> 164M` (`8.3x` total / `18x` non-embedding) Chinchilla
scaling law AND closes the "does it only work with Muon?" objection.

Safety & Reproducibility:
  - Auto-selects OOM-safe microbatch sizes for 24 GB (4090) vs 32 GB+ (5090) while holding
    effective batch size constant (`32,768` tok/step).
  - Runs the full gold eval suite (`262K` paired `val_bpb ±SE` `1K->16K`, NIAH copy/overwrite,
    zero-shot swap, `S_3` probe, LAMBADA + HellaSwag, inference scaling) after EVERY model.
  - Saves incremental results to `rung2_gpu/stage4_scaling_results.json` after EVERY model
    (and compact `bf16` final checkpoints in `rung2_gpu/stage4_ckpts/`).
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
from rung2_gpu.gold_eval import paired_bpb_diff, run_gold_eval
from rung2_gpu.run_plan1_58m import prepare_mixed_dataset
from rung2_gpu.run_rematch_68m import _summarize_learned_gates
from rung2_gpu.train_cuda import PRESETS, MemmapTokenStream, build_arch, evaluate_nll
from rung2_gpu.triton_ops import get_triton_status, run_triton_selftest

OUT_JSON = Path("rung2_gpu/stage4_scaling_results.json")


def _pick_microbatch(preset: str, vram_gb: float, dry_run: bool) -> tuple[int, int]:
    """Return `(bs, grad_accum)` with constant `bs * grad_accum = 32` (`32,768` tok/step at L=1024)."""
    if dry_run:
        return 2, 2
    if preset == "20m":
        return 16, 2
    if preset == "50m":
        return (16, 2) if vram_gb >= 30.0 else (8, 4)
    # 150m (164M, 16L d=768): bs=8 on 32GB+ 5090 (~19GB VRAM), bs=4 on 24GB 4090 (~11GB VRAM, OOM-proof)
    return (8, 4) if vram_gb >= 30.0 else (4, 8)


def build_stage4_roster(
    kda_cs: int,
    seq_len: int,
    tokens_20m: int,
    tokens_adamw: int,
    tokens_150m: int,
) -> list[dict[str, Any]]:
    n7_clean = {
        "kda_chunk_size": kda_cs,
        "logn_ref_len": seq_len,
        "use_householder": True,
        "use_gated_v0": True,
        "use_logn_mla": True,
        "use_novelty": False,
        "use_novelty_alpha": False,
        "use_x0_skip": False,
    }
    kda_ov = {"kda_chunk_size": kda_cs}
    return [
        # Stage A: 20M scaling point (8L, d=256, Muon)
        {
            "tag": "a1_20m_kimi",
            "stage_group": "stage_a_20m_muon",
            "pair_base": "a1_20m_kimi",
            "label": "Stage A: 20M Kimi-KDA (Muon)",
            "arch": "kda",
            "preset": "20m",
            "optimizer": "muon",
            "muon_lr": 1.5e-2,
            "adam_lr": 2.5e-3,
            "wd": 1e-2,
            "tokens": tokens_20m,
            "overrides": kda_ov,
        },
        {
            "tag": "a2_20m_nexus7",
            "stage_group": "stage_a_20m_muon",
            "pair_base": "a1_20m_kimi",
            "label": "Stage A: 20M NEXUS-7-Clean (Muon)",
            "arch": "nexus7_kda",
            "preset": "20m",
            "optimizer": "muon",
            "muon_lr": 1.5e-2,
            "adam_lr": 2.5e-3,
            "wd": 1e-2,
            "tokens": tokens_20m,
            "overrides": n7_clean,
        },
        # Stage B: 68M Plain-AdamW optimizer check (no Muon!)
        {
            "tag": "b1_68m_adamw_kimi",
            "stage_group": "stage_b_68m_adamw",
            "pair_base": "b1_68m_adamw_kimi",
            "label": "Stage B: 68M Kimi-KDA (Plain AdamW)",
            "arch": "kda",
            "preset": "50m",
            "optimizer": "adamw",
            "muon_lr": 0.0,
            "adam_lr": 1.0e-3,
            "wd": 1e-1,
            "tokens": tokens_adamw,
            "overrides": kda_ov,
        },
        {
            "tag": "b2_68m_adamw_nexus7",
            "stage_group": "stage_b_68m_adamw",
            "pair_base": "b1_68m_adamw_kimi",
            "label": "Stage B: 68M NEXUS-7-Clean (Plain AdamW)",
            "arch": "nexus7_kda",
            "preset": "50m",
            "optimizer": "adamw",
            "muon_lr": 0.0,
            "adam_lr": 1.0e-3,
            "wd": 1e-1,
            "tokens": tokens_adamw,
            "overrides": n7_clean,
        },
        # Stage C: 164M full Chinchilla scaling point (16L, d=768, Muon)
        {
            "tag": "c1_150m_kimi",
            "stage_group": "stage_c_150m_muon",
            "pair_base": "c1_150m_kimi",
            "label": "Stage C: 164M Kimi-KDA (Muon, 1.5B)",
            "arch": "kda",
            "preset": "150m",
            "optimizer": "muon",
            "muon_lr": 1.2e-2,
            "adam_lr": 1.5e-3,
            "wd": 1e-2,
            "tokens": tokens_150m,
            "overrides": kda_ov,
        },
        {
            "tag": "c2_150m_nexus7",
            "stage_group": "stage_c_150m_muon",
            "pair_base": "c1_150m_kimi",
            "label": "Stage C: 164M NEXUS-7-Clean (Muon, 1.5B)",
            "arch": "nexus7_kda",
            "preset": "150m",
            "optimizer": "muon",
            "muon_lr": 1.2e-2,
            "adam_lr": 1.5e-3,
            "wd": 1e-2,
            "tokens": tokens_150m,
            "overrides": n7_clean,
        },
    ]


def _set_opt_lr_scale(opt: Any, opt_kind: str, base_lr: float, scale: float) -> None:
    if opt_kind == "muon":
        opt.set_lr_scale(scale)
    else:
        for pg in opt.param_groups:
            pg["lr"] = base_lr * scale


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 4: Consolidated 20M + 68M Plain-AdamW + 164M Scaling Law Suite")
    p.add_argument("--data-dir", default="/workspace/data_stage4_1p5b")
    p.add_argument("--tokens-20m", type=int, default=300_000_000)
    p.add_argument("--tokens-adamw", type=int, default=80_000_000)
    p.add_argument("--tokens-150m", type=int, default=1_500_000_000)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--hourly-usd", type=float, default=0.95)
    p.add_argument("--eval-target-tokens", type=int, default=262_144)
    p.add_argument("--niah-cases", type=int, default=90)
    p.add_argument("--swap-cases", type=int, default=64)
    p.add_argument("--s3-probe-steps", type=int, default=150)
    p.add_argument("--s3-eval-n", type=int, default=256)
    p.add_argument("--public-bench-n", type=int, default=500)
    p.add_argument("--only", default="", help="Optional comma-separated subset of tags to run")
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
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)) if device.type == "cuda" else 0.0
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    triton_status = get_triton_status(device)
    print(f"[Stage4] device={device} ({gpu_name}, {vram_gb:.1f} GB) | torch={torch.__version__}", flush=True)
    print(f"[Stage4 Kernels] {json.dumps(triton_status)}", flush=True)

    if not args.dry_run:
        assert device.type == "cuda", "ABORT: CUDA not available on paid GPU pod!"

    selftest = run_triton_selftest(device)
    print(f"[Stage4 Selftest] {json.dumps(selftest)}", flush=True)
    for k, v in selftest["latch_parity"].items():
        assert v < 1e-2, f"Latch parity failed: {k}={v}"
    if not args.dry_run:
        assert triton_status["fla_chunk_kda_active"], "fla.ops.kda.chunk_kda NOT active!"
        assert selftest.get("kda_fla_bf16_bwd_ok"), "FLA KDA bf16 backward failed!"

    if args.dry_run:
        args.seq_len = 64
        args.tokens_20m = 1_024
        args.tokens_adamw = 1_024
        args.tokens_150m = 1_024
        args.eval_target_tokens = 256
        args.niah_cases = 3
        args.swap_cases = 4
        args.s3_probe_steps = 4
        args.s3_eval_n = 16
        args.public_bench_n = 0

    data_dir = Path(args.data_dir)
    max_tok = max(args.tokens_20m, args.tokens_adamw, args.tokens_150m)
    meta = prepare_mixed_dataset(
        data_dir,
        target_train_tokens=max_tok + 15_000_000,
        target_val_each=3_000_000,
        dry_run=args.dry_run,
    )
    vocab_size = int(meta["vocab_size"])
    bpt_code = float(meta["bytes_per_tok_code"])
    bpt_eng = float(meta["bytes_per_tok_eng"])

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

    roster = build_stage4_roster(
        kda_cs=kda_cs,
        seq_len=args.seq_len,
        tokens_20m=args.tokens_20m,
        tokens_adamw=args.tokens_adamw,
        tokens_150m=args.tokens_150m,
    )
    if args.only.strip():
        wanted = {t.strip() for t in args.only.split(",") if t.strip()}
        roster = [r for r in roster if r["tag"] in wanted]

    code_lens = (64, 128) if args.dry_run else (1024, 4096, 8192, 16384)
    eng_lens = (64, 128) if args.dry_run else (1024, 4096, 8192)
    niah_lens = (64, 128) if args.dry_run else (1024, 4096, 8192, 16384)
    state_lens = (64, 128) if args.dry_run else (1024, 4096, 8192, 16384)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.dry_run:
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        done_tags = {m["tag"] for m in payload.get("models", []) if "error" not in m}
    else:
        payload = {
            "stage": "stage4_scaling_law_and_adamw",
            "device": f"{device} ({gpu_name}, {vram_gb:.1f} GB)",
            "torch": torch.__version__,
            "triton_status": triton_status,
            "selftest": selftest,
            "dataset": meta,
            "config": {
                "vocab_size": vocab_size,
                "seq_len": args.seq_len,
                "tokens_20m": args.tokens_20m,
                "tokens_adamw": args.tokens_adamw,
                "tokens_150m": args.tokens_150m,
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
        done_tags = set()
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    # Store per-seq bpb per stage baseline so each NEXUS-7 run gets exact paired z-scores vs its matched Kimi baseline
    base_per_seq_code: dict[str, dict[str, list[float]]] = {}
    base_per_seq_eng: dict[str, dict[str, list[float]]] = {}

    for spec in roster:
        tag = spec["tag"]
        if tag in done_tags:
            print(f"[Stage4] Skipping already-completed {tag}", flush=True)
            continue

        preset_name = "dryrun" if args.dry_run else spec["preset"]
        preset_cfg = dict(PRESETS[preset_name])
        preset_cfg["vocab_size"] = vocab_size
        bs, grad_accum = _pick_microbatch(spec["preset"], vram_gb, args.dry_run)
        toks_per_step = bs * grad_accum * args.seq_len
        n_steps = max(4, int(spec["tokens"]) // toks_per_step)
        warmup = max(2, min(400, n_steps // 20))
        eval_every = max(1, n_steps // 8)

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        torch.manual_seed(42)
        model = build_arch(spec["arch"], preset_cfg, seed=42, extra_overrides=spec["overrides"]).to(device)
        params = model.count_parameters()
        opt_kind = spec["optimizer"]
        if opt_kind == "muon":
            opt: Any = MuonAdamW(
                model,
                muon_lr=float(spec["muon_lr"]),
                adam_lr=float(spec["adam_lr"]),
                momentum=0.95,
                weight_decay=float(spec["wd"]),
            )
        else:
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=float(spec["adam_lr"]),
                betas=(0.9, 0.95),
                weight_decay=float(spec["wd"]),
            )

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            return model.forward_sequence(x, state=None)[0]

        forward_fn = torch.compile(_fwd) if use_compile else _fwd
        rng = np.random.default_rng(2026)

        print(
            f"\n=== [{tag}] {spec['label']} | preset={preset_name} params={params:,} | opt={opt_kind} | "
            f"bs={bs}xga={grad_accum} | {n_steps:,} steps ({n_steps*toks_per_step/1e6:.1f}M tok) ===",
            flush=True,
        )
        t_train = 0.0
        max_gn = 0.0
        curve: list[dict[str, Any]] = []

        for step in range(1, n_steps + 1):
            model.train()
            scale = (
                (step / warmup)
                if step <= warmup
                else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, n_steps - warmup))))
            )
            _set_opt_lr_scale(opt, opt_kind, float(spec["adam_lr"]), scale)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum):
                xb, yb = tr_stream.sample_batch(bs, args.seq_len, rng)
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with amp_ctx:
                    logits = forward_fn(xb)
                    loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1)) / grad_accum
                loss.backward()
                accum_loss += float(loss.detach().item())

            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train += time.perf_counter() - t0
            max_gn = max(max_gn, gn)
            assert math.isfinite(accum_loss), f"NaN/Inf loss at step {step} for {tag}"

            hb_every = 250 if n_steps <= 5000 else 500
            if step == 20 or (step % hb_every == 0 and step % eval_every != 0):
                tok_s = (step * toks_per_step) / max(t_train, 1e-3)
                print(
                    f"  [hb] step {step:5d}/{n_steps} ({t_train:6.1f}s | {tok_s:7,.0f} tok/s) | loss={accum_loss:.4f} | gn={gn:.2f}",
                    flush=True,
                )

            if step % eval_every == 0 or step == n_steps:
                nll_c1 = evaluate_nll(model, va_code, args.seq_len, device, amp_dtype, n_batches=16, bs=max(1, min(bs, 4)))
                nll_e1 = evaluate_nll(model, va_eng, args.seq_len, device, amp_dtype, n_batches=16, bs=max(1, min(bs, 4)))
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

        # Save compact bf16 final checkpoint locally on pod (never during --dry-run!)
        if not args.dry_run:
            final_dir = Path("rung2_gpu/stage4_ckpts")
            final_dir.mkdir(parents=True, exist_ok=True)
            bf16_sd = {
                k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
                for k, v in model.state_dict().items()
            }
            torch.save(
                {
                    "step": n_steps,
                    "tag": tag,
                    "arch": spec["arch"],
                    "preset": preset_name,
                    "optimizer": opt_kind,
                    "extra_overrides": spec["overrides"],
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
            niah_cases=args.niah_cases,
            swap_cases=args.swap_cases,
            run_s3_probe=True,
            s3_probe_steps=args.s3_probe_steps,
            s3_eval_n=args.s3_eval_n,
            public_bench_n=args.public_bench_n,
            decode_steps=4 if args.dry_run else 16,
            return_per_seq=True,
        )

        pair_base = spec["pair_base"]
        paired_vs_base: dict[str, Any] = {"code": {}, "eng": {}}
        if tag == pair_base:
            base_per_seq_code[pair_base] = {}
            base_per_seq_eng[pair_base] = {}
            for L_k, rec in gold.get("code_bpb", {}).items():
                if "per_seq_bpb" in rec:
                    base_per_seq_code[pair_base][L_k] = rec.pop("per_seq_bpb")
            for L_k, rec in gold.get("eng_bpb", {}).items():
                if "per_seq_bpb" in rec:
                    base_per_seq_eng[pair_base][L_k] = rec.pop("per_seq_bpb")
        else:
            for L_k, rec in gold.get("code_bpb", {}).items():
                seq_v = rec.pop("per_seq_bpb", None)
                if seq_v and L_k in base_per_seq_code.get(pair_base, {}):
                    paired_vs_base["code"][L_k] = paired_bpb_diff(seq_v, base_per_seq_code[pair_base][L_k])
            for L_k, rec in gold.get("eng_bpb", {}).items():
                seq_v = rec.pop("per_seq_bpb", None)
                if seq_v and L_k in base_per_seq_eng.get(pair_base, {}):
                    paired_vs_base["eng"][L_k] = paired_bpb_diff(seq_v, base_per_seq_eng[pair_base][L_k])

        row = {
            "tag": tag,
            "stage_group": spec["stage_group"],
            "pair_base": pair_base,
            "label": spec["label"],
            "arch": spec["arch"],
            "preset": preset_name,
            "optimizer": opt_kind,
            "muon_lr": spec["muon_lr"],
            "adam_lr": spec["adam_lr"],
            "bs": bs,
            "grad_accum": grad_accum,
            "overrides": spec["overrides"],
            "params": params,
            "tokens": n_steps * toks_per_step,
            "train_wall_s": round(t_train, 1),
            "train_gpu_usd": round(train_usd, 4),
            "train_tok_per_s": round((n_steps * toks_per_step) / max(t_train, 1e-3), 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "max_grad_norm": round(max_gn, 2),
            "learned_gates": gate_stats,
            "gold_eval": gold,
            "paired_vs_base": paired_vs_base,
            "curve": curve,
        }
        payload["models"].append(row)
        payload["total_wall_s"] = round(time.perf_counter() - t_global, 1)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

        c_summ = {k: f"{v['val_bpb']:.4f}±{v['val_bpb_se']:.4f}" for k, v in gold.get("code_bpb", {}).items() if v.get("status") == "ok"}
        pb = gold.get("public_benchmarks", {})
        pb_str = ""
        if pb:
            lmb = pb.get("lambada_openai", {})
            hs = pb.get("hellaswag", {})
            pb_str = f" | lambada={lmb.get('exact_acc')}({lmb.get('word_ppl')}ppl) hs={hs.get('acc_norm')}"
        print(
            f"  [DONE {tag}] code={c_summ}{pb_str} | train={row['train_tok_per_s']:,.0f} tok/s | "
            f"vram={peak_vram_gb:.2f} GB | ${train_usd:.2f}",
            flush=True,
        )

        del model, opt, forward_fn, bf16_sd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[Stage4 ALL DONE] Total wall={time.perf_counter()-t_global:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
