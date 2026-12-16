"""Stage 3 (~$5-$6 GPU): Flagship 1.0B-Token Chinchilla-Scale 68M Showdown.

Trains 68M-param models to true Chinchilla convergence (1.0B real tokens = 14.8 tok/param,
~2B AdamW-equivalent under Muon; 50% `codeparrot-clean` Python + 50% `fineweb-edu` English):
  1. `nexus7_s42`      — Locked NEXUS-7 winner (seed 42)
  2. `kimi_kda_s42`    — Kimi-KDA-Hybrid 3:1 baseline (seed 42)
  3. `transformer_s42` — Param-matched Llama-style Transformer++ NoPE (seed 42)
  4. `qwen_gdn_s42`    — Fixed Qwen3-Next-style 3:1 Gated-DeltaNet Hybrid (seed 42)
  5. `nexus7_s137`     — Locked NEXUS-7 winner (seed 137, multi-seed proof!)
  6. `kimi_kda_s137`   — Kimi-KDA-Hybrid 3:1 baseline (seed 137, multi-seed proof!)

Full Gold-Standard Telemetry & Reproducibility:
  - Resumable per-model & per-checkpoint (`--ckpt-dir`, skips already-completed tags in JSON).
  - Evaluates EVERY finished model with `gold_eval.py`:
      * `>=262K`-token `±SE` Code `val_bpb` (`1K / 4K / 8K / 16K`) + English (`1K / 4K / 8K`)
      * Exact paired `Δbpb ± SE` and `z`-score vs `kimi_kda_s42` on identical held-out chunks
      * Zero-shot `NIAH` copy & KV-overwrite (`1K / 4K / 8K / 16K`)
      * Zero-shot Python swap state-tracking + `S_3` OOD state-tracking probe (`L=16/32/64`)
      * Exact `state_mb`, `prefill_tok_per_s`, `decode_tok_per_s` (`1K / 4K / 8K / 16K`)
      * Exact `gpu_dollars` (using `--hourly-usd`) for dollars-to-accuracy Pareto curves!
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

OUT_JSON = Path("rung2_gpu/stage3_chinchilla_results.json")


def build_stage3_roster(
    kda_cs: int,
    seq_len: int,
    target_params: int,
    nexus7_variant: str = "clean",
) -> list[dict[str, Any]]:
    """Canonical 6-run flagship Stage 3 roster (4 architectures + 2nd seed on top-2)."""
    if nexus7_variant == "full":
        n7_ov = {
            "kda_chunk_size": kda_cs,
            "logn_ref_len": seq_len,
            "use_householder": True,
            "use_gated_v0": True,
            "use_logn_mla": True,
            "use_novelty": True,
            "use_novelty_alpha": True,
            "use_x0_skip": True,
        }
        n7_label = "NEXUS-7-Full (HH+v0+LogN+Nov+x0)"
    elif nexus7_variant == "nohh":
        n7_ov = {
            "kda_chunk_size": kda_cs,
            "logn_ref_len": seq_len,
            "use_householder": False,
            "use_gated_v0": True,
            "use_logn_mla": True,
            "use_novelty": False,
            "use_novelty_alpha": False,
            "use_x0_skip": False,
        }
        n7_label = "NEXUS-7-NoHH (v0+LogN)"
    else:
        n7_ov = {
            "kda_chunk_size": kda_cs,
            "logn_ref_len": seq_len,
            "use_householder": True,
            "use_gated_v0": True,
            "use_logn_mla": True,
            "use_novelty": False,
            "use_novelty_alpha": False,
            "use_x0_skip": False,
        }
        n7_label = "NEXUS-7-Clean (HH+v0+LogN)"

    return [
        {"tag": "kimi_kda_s42", "label": "Kimi-KDA-Hybrid (3:1, seed=42)", "arch": "kda", "seed": 42, "overrides": {"kda_chunk_size": kda_cs}},
        {"tag": "nexus7_s42", "label": f"{n7_label} (seed=42)", "arch": "nexus7_kda", "seed": 42, "overrides": n7_ov},
        {"tag": "transformer_s42", "label": "Transformer++ NoPE (seed=42)", "arch": "transformer", "seed": 42, "overrides": {"tf_target_params": target_params}},
        {"tag": "qwen_gdn_s42", "label": "Qwen-GDN-Hybrid (3:1, seed=42)", "arch": "qwen_gdn", "seed": 42, "overrides": {"kda_chunk_size": kda_cs}},
        {"tag": "nexus7_s137", "label": f"{n7_label} (seed=137)", "arch": "nexus7_kda", "seed": 137, "overrides": n7_ov},
        {"tag": "kimi_kda_s137", "label": "Kimi-KDA-Hybrid (3:1, seed=137)", "arch": "kda", "seed": 137, "overrides": {"kda_chunk_size": kda_cs}},
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3: Flagship 1.0B-Token Chinchilla 68M Showdown")
    p.add_argument("--preset", default="50m", choices=list(PRESETS.keys()))
    p.add_argument("--nexus7-variant", choices=["clean", "nohh", "full"], default="clean", help="Lock winner from Stage 2")
    p.add_argument("--data-dir", default="/workspace/data_stage3_1b")
    p.add_argument("--ckpt-dir", default="/workspace/ckpts_stage3")
    p.add_argument("--tokens-per-model", type=int, default=1_000_000_000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--muon-lr", type=float, default=1.5e-2)
    p.add_argument("--adam-lr", type=float, default=2.0e-3)
    p.add_argument("--hourly-usd", type=float, default=0.69, help="GPU hourly rate for exact dollars-to-accuracy logging")
    p.add_argument("--eval-target-tokens", type=int, default=262_144)
    p.add_argument("--niah-cases", type=int, default=90, help="NIAH cases per length (default: 90 = 30/depth, <±5% SE)")
    p.add_argument("--swap-cases", type=int, default=64, help="Zero-shot Python swap cases per op depth (default: 64)")
    p.add_argument("--s3-probe-steps", type=int, default=150)
    p.add_argument("--s3-eval-n", type=int, default=256, help="S3 state-tracking eval sequences per length (default: 256)")
    p.add_argument("--public-bench-n", type=int, default=500, help="Zero-shot LAMBADA + HellaSwag items per checkpoint (0 to skip)")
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
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    triton_status = get_triton_status(device)
    print(f"[Stage3] device={device} ({gpu_name}) | torch={torch.__version__}", flush=True)
    print(f"[Stage3 Kernels] {json.dumps(triton_status)}", flush=True)

    if not args.dry_run:
        assert device.type == "cuda", "ABORT: CUDA not available on paid GPU pod!"

    selftest = run_triton_selftest(device)
    print(f"[Stage3 Selftest] {json.dumps(selftest)}", flush=True)
    for k, v in selftest["latch_parity"].items():
        assert v < 1e-2, f"Latch parity failed: {k}={v}"
    if not args.dry_run:
        assert triton_status["fla_chunk_kda_active"], "fla.ops.kda.chunk_kda NOT active!"
        assert triton_status["fla_chunk_gdr_active"], "fla.ops.gated_delta_rule NOT active!"
        assert selftest.get("kda_fla_bf16_bwd_ok"), "FLA KDA bf16 backward failed!"
        assert selftest.get("qwen_gdn_block_bf16_ok"), "QwenGDNBlock bf16 backward failed!"

    if args.dry_run:
        args.preset = "dryrun"
        args.bs = 2
        args.grad_accum = 2
        args.seq_len = 64
        args.tokens_per_model = 1_024
        args.eval_target_tokens = 256
        args.niah_cases = 3
        args.swap_cases = 4
        args.s3_probe_steps = 4
        args.s3_eval_n = 16
        args.public_bench_n = 0

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta = prepare_mixed_dataset(
        data_dir,
        target_train_tokens=args.tokens_per_model + 10_000_000,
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

    ref_kda_params = build_arch("kda", preset_cfg, seed=42, extra_overrides={"kda_chunk_size": kda_cs}).count_parameters()
    roster = build_stage3_roster(
        kda_cs=kda_cs,
        seq_len=args.seq_len,
        target_params=ref_kda_params,
        nexus7_variant=args.nexus7_variant,
    )
    if args.only.strip():
        wanted = {t.strip() for t in args.only.split(",") if t.strip()}
        roster = [r for r in roster if r["tag"] in wanted]
    elif args.dry_run:
        roster = roster[:4]  # all 4 distinct architectures!

    toks_per_step = args.bs * args.grad_accum * args.seq_len
    n_steps = max(4, args.tokens_per_model // toks_per_step)
    warmup = max(2, min(400, n_steps // 20))
    eval_every = max(1, n_steps // 10)
    save_every = max(1, n_steps // 4)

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
            "stage": "stage3_chinchilla_1b",
            "device": f"{device} ({gpu_name})",
            "torch": torch.__version__,
            "triton_status": triton_status,
            "selftest": selftest,
            "dataset": meta,
            "config": {
                "preset": args.preset,
                "nexus7_variant": args.nexus7_variant,
                "vocab_size": vocab_size,
                "bs": args.bs,
                "grad_accum": args.grad_accum,
                "seq_len": args.seq_len,
                "toks_per_step": toks_per_step,
                "n_steps": n_steps,
                "tokens_per_model": n_steps * toks_per_step,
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
        done_tags = set()
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    baseline_per_seq_code: dict[str, list[float]] = {}
    baseline_per_seq_eng: dict[str, list[float]] = {}

    for spec in roster:
        tag = spec["tag"]
        if tag in done_tags:
            print(f"[Stage3] Skipping already-completed {tag}", flush=True)
            continue

        label = spec["label"]
        arch = spec["arch"]
        seed = int(spec["seed"])
        overrides = spec["overrides"]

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

            if step % save_every == 0 or step == n_steps:
                ck_path = ckpt_dir / f"{tag}_step{step}.pt"
                torch.save(
                    {
                        "step": step,
                        "tag": tag,
                        "arch": arch,
                        "preset": args.preset,
                        "seed": seed,
                        "extra_overrides": overrides,
                        "model": model.state_dict(),
                    },
                    ck_path,
                )
            if step == n_steps and not args.dry_run:
                final_dir = Path("rung2_gpu/stage3_ckpts")
                final_dir.mkdir(parents=True, exist_ok=True)
                bf16_sd = {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
                torch.save(
                    {
                        "step": step,
                        "tag": tag,
                        "arch": arch,
                        "preset": args.preset,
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
            niah_cases=args.niah_cases,
            swap_cases=args.swap_cases,
            run_s3_probe=True,
            s3_probe_steps=args.s3_probe_steps,
            s3_eval_n=args.s3_eval_n,
            public_bench_n=args.public_bench_n,
            decode_steps=4 if args.dry_run else 16,
            return_per_seq=True,
        )

        paired_vs_kimi: dict[str, Any] = {"code": {}, "eng": {}}
        if tag == "kimi_kda_s42":
            for L_k, rec in gold.get("code_bpb", {}).items():
                if "per_seq_bpb" in rec:
                    baseline_per_seq_code[L_k] = rec.pop("per_seq_bpb")
            for L_k, rec in gold.get("eng_bpb", {}).items():
                if "per_seq_bpb" in rec:
                    baseline_per_seq_eng[L_k] = rec.pop("per_seq_bpb")
        else:
            for L_k, rec in gold.get("code_bpb", {}).items():
                seq_v = rec.pop("per_seq_bpb", None)
                if seq_v and L_k in baseline_per_seq_code:
                    paired_vs_kimi["code"][L_k] = paired_bpb_diff(seq_v, baseline_per_seq_code[L_k])
            for L_k, rec in gold.get("eng_bpb", {}).items():
                seq_v = rec.pop("per_seq_bpb", None)
                if seq_v and L_k in baseline_per_seq_eng:
                    paired_vs_kimi["eng"][L_k] = paired_bpb_diff(seq_v, baseline_per_seq_eng[L_k])

        row = {
            "tag": tag,
            "label": label,
            "arch": arch,
            "seed": seed,
            "overrides": overrides,
            "params": params,
            "train_wall_s": round(t_train, 1),
            "train_gpu_usd": round(train_usd, 4),
            "train_tok_per_s": round((n_steps * toks_per_step) / max(t_train, 1e-3), 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "max_grad_norm": round(max_gn, 2),
            "learned_gates": gate_stats,
            "gold_eval": gold,
            "paired_vs_kimi_s42": paired_vs_kimi,
            "curve": curve,
        }
        payload["models"].append(row)
        payload["total_wall_s"] = round(time.perf_counter() - t_global, 1)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

        c_summ = {k: f"{v['val_bpb']:.4f}±{v['val_bpb_se']:.4f}" for k, v in gold.get("code_bpb", {}).items() if v.get("status") == "ok"}
        niah_summ = {k: v["exact_acc"] for k, v in gold.get("niah_copy", {}).items()}
        pb = gold.get("public_benchmarks", {})
        pb_str = ""
        if pb:
            lmb = pb.get("lambada_openai", {})
            hs = pb.get("hellaswag", {})
            pb_str = f" | lambada={lmb.get('exact_acc', lmb.get('status'))} hellaswag={hs.get('acc_norm', hs.get('status'))}"
        st_long = gold.get("inference_scaling", {}).get(str(state_lens[-1]), {}).get("state_mb", 0.0)
        print(
            f"  [DONE {tag}] code={c_summ} | niah={niah_summ}{pb_str} | state@{state_lens[-1]}={st_long:.2f} MB | "
            f"train={row['train_tok_per_s']:,.0f} tok/s | ${train_usd:.2f}",
            flush=True,
        )

        del model, opt, forward_fn
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[Stage3 ALL DONE] Total wall={time.perf_counter()-t_global:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
