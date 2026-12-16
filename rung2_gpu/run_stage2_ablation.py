"""Stage 2 (~$0.90 GPU): 68M Piece-by-Piece Ablation + Kimi LR Check + Peer bf16 Smoke Test.

Closes Reviewer Holes #1 and #4 before committing to the flagship Chinchilla run:
  1. Pre-flight CUDA `bf16` + `torch.compile` 10-step smoke check of `qwen_gdn` and
     `transformer` (verifies zero NaNs & exact param counts on real GPU in ~15s).
  2. Exact 68M piece-by-piece ablation (40M real Code+English tokens each):
       - `01_kimi_lr1x`      : Kimi-KDA-Hybrid baseline (`muon=1.5e-2, adam=2.0e-3`)
       - `02_plus_hh`        : + Householder `beta ∈ (0, 2)` ONLY
       - `03_plus_hh_v0`     : + Token-Gated Zero-Init `v_0`
       - `04_nexus7_clean`   : + Log-N MLA (`HH + Gated-v0 + LogN`)
       - `05_nexus7_full`    : + 1-Step Dual Novelty + `x_0` Skip
  3. Kimi-KDA learning-rate fairness check (proves Kimi wasn't handicapped by LR):
       - `06_kimi_lr05x`     : Kimi-KDA at `0.5x LR` (`muon=7.5e-3, adam=1.0e-3`)
       - `07_kimi_lr15x`     : Kimi-KDA at `1.5x LR` (`muon=2.25e-2, adam=3.0e-3`)
  4. Gold-standard evaluation on EVERY model:
       - `262K`-token `±SE` held-out Code `val_bpb` (`1K / 4K / 8K / 16K`) + English (`1K / 4K / 8K`)
       - Paired `Δbpb ± SE` and `z`-score vs `01_kimi_lr1x` on identical held-out chunks
       - Zero-shot NIAH (`1K / 4K / 8K`) + KV-Overwrite NIAH + `S_3` State-Tracking Probe (`L=16/32/64`)
       - Exact state/KV RAM & throughput scaling.

Saves incremental results to `rung2_gpu/stage2_ablation_results.json` after EVERY model.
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

OUT_JSON = Path("rung2_gpu/stage2_ablation_results.json")


def _smoke_check_peer_models(
    preset_cfg: dict[str, Any],
    tr_stream: MemmapTokenStream,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_compile: bool,
    bs: int,
    seq_len: int,
    kda_cs: int,
    target_params: int,
    steps: int = 10,
) -> dict[str, Any]:
    """Run a 10-step bf16+Muon+compile smoke test on Qwen-GDN and TransformerPP before Stage 3."""
    vocab_size = int(preset_cfg["vocab_size"])
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    results: dict[str, Any] = {}
    peers = [
        ("qwen_gdn", {"kda_chunk_size": kda_cs}),
        ("transformer", {"tf_target_params": target_params}),
    ]
    for arch, overrides in peers:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        torch.manual_seed(42)
        m = build_arch(arch, preset_cfg, seed=42, extra_overrides=overrides).to(device)
        params = m.count_parameters()
        opt = MuonAdamW(m, muon_lr=1.5e-2, adam_lr=2.0e-3, momentum=0.95, weight_decay=1e-2)

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            return m.forward_sequence(x, state=None)[0]

        fwd = torch.compile(_fwd) if use_compile else _fwd
        rng = np.random.default_rng(777)
        losses: list[float] = []
        max_gn = 0.0
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            opt.set_lr_scale(step / max(steps, 1))
            opt.zero_grad(set_to_none=True)
            xb, yb = tr_stream.sample_batch(bs, seq_len, rng)
            xb, yb = xb.to(device), yb.to(device)
            with amp_ctx:
                logits = fwd(xb)
                loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1))
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
            opt.step()
            lv = float(loss.detach().item())
            assert math.isfinite(lv) and math.isfinite(gn), f"Peer smoke NaN on {arch} step {step} (loss={lv}, gn={gn})"
            losses.append(round(lv, 4))
            max_gn = max(max_gn, gn)
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        results[arch] = {
            "ok": True,
            "params": params,
            "steps": steps,
            "first_loss": losses[0],
            "last_loss": losses[-1],
            "max_grad_norm": round(max_gn, 2),
            "wall_s": round(wall, 1),
        }
        print(f"[Stage2 PeerSmoke] {arch}: OK | params={params:,} | loss {losses[0]}->{losses[-1]} | max_gn={max_gn:.2f} | {wall:.1f}s", flush=True)
        del m, opt, fwd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def build_stage2_roster(kda_cs: int, seq_len: int) -> list[dict[str, Any]]:
    """Canonical 7-run Stage 2 roster (piece-by-piece 68M ablation + 2-LR Kimi sanity check)."""
    base_off = {
        "kda_chunk_size": kda_cs,
        "logn_ref_len": seq_len,
        "use_novelty": False,
        "use_novelty_alpha": False,
        "use_householder": False,
        "use_gated_v0": False,
        "use_logn_mla": False,
        "use_x0_skip": False,
    }
    return [
        {
            "tag": "01_kimi_lr1x",
            "label": "Kimi-KDA Baseline (1.0x LR)",
            "arch": "kda",
            "overrides": {"kda_chunk_size": kda_cs},
            "muon_lr": 1.5e-2,
            "adam_lr": 2.0e-3,
        },
        {
            "tag": "02_plus_hh",
            "label": "Kimi-KDA + Householder beta∈(0,2)",
            "arch": "nexus7_kda",
            "overrides": {**base_off, "use_householder": True},
            "muon_lr": 1.5e-2,
            "adam_lr": 2.0e-3,
        },
        {
            "tag": "03_plus_hh_v0",
            "label": "+ Householder + Token-Gated v_0",
            "arch": "nexus7_kda",
            "overrides": {**base_off, "use_householder": True, "use_gated_v0": True},
            "muon_lr": 1.5e-2,
            "adam_lr": 2.0e-3,
        },
        {
            "tag": "04_nexus7_clean",
            "label": "NEXUS-7-Clean (HH + Gated-v0 + LogN)",
            "arch": "nexus7_kda",
            "overrides": {**base_off, "use_householder": True, "use_gated_v0": True, "use_logn_mla": True},
            "muon_lr": 1.5e-2,
            "adam_lr": 2.0e-3,
        },
        {
            "tag": "05_nexus7_full",
            "label": "NEXUS-7-Full (+ Dual Novelty + x_0)",
            "arch": "nexus7_kda",
            "overrides": {
                **base_off,
                "use_householder": True,
                "use_gated_v0": True,
                "use_logn_mla": True,
                "use_novelty": True,
                "use_novelty_alpha": True,
                "use_x0_skip": True,
            },
            "muon_lr": 1.5e-2,
            "adam_lr": 2.0e-3,
        },
        {
            "tag": "06_kimi_lr05x",
            "label": "Kimi-KDA LR Check (0.5x LR)",
            "arch": "kda",
            "overrides": {"kda_chunk_size": kda_cs},
            "muon_lr": 7.5e-3,
            "adam_lr": 1.0e-3,
        },
        {
            "tag": "07_kimi_lr15x",
            "label": "Kimi-KDA LR Check (1.5x LR)",
            "arch": "kda",
            "overrides": {"kda_chunk_size": kda_cs},
            "muon_lr": 2.25e-2,
            "adam_lr": 3.0e-3,
        },
        {
            "tag": "08_nexus7_nohh",
            "label": "NEXUS-7-NoHH (Gated-v0 + LogN, beta∈(0,1))",
            "arch": "nexus7_kda",
            "overrides": {**base_off, "use_householder": False, "use_gated_v0": True, "use_logn_mla": True},
            "muon_lr": 1.5e-2,
            "adam_lr": 2.0e-3,
        },
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2: 68M Piece-by-Piece Ablation + Kimi LR Check")
    p.add_argument("--preset", default="50m", choices=list(PRESETS.keys()))
    p.add_argument("--data-dir", default="/workspace/data_stage2_mixed")
    p.add_argument("--tokens-per-model", type=int, default=40_000_000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-target-tokens", type=int, default=262_144)
    p.add_argument("--niah-cases", type=int, default=12)
    p.add_argument("--s3-probe-steps", type=int, default=120)
    p.add_argument("--only", default="", help="Optional comma-separated subset of tags to run")
    p.add_argument("--out-json", default=str(OUT_JSON))
    p.add_argument("--skip-peer-smoke", action="store_true")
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
    print(f"[Stage2] device={device} ({gpu_name}) | torch={torch.__version__}", flush=True)
    print(f"[Stage2 Kernels] {json.dumps(triton_status)}", flush=True)

    if not args.dry_run:
        assert device.type == "cuda", "ABORT: CUDA not available on paid GPU pod!"

    selftest = run_triton_selftest(device)
    print(f"[Stage2 Selftest] {json.dumps(selftest)}", flush=True)
    for k, v in selftest["latch_parity"].items():
        assert v < 1e-2, f"Latch parity failed: {k}={v}"
    if not args.dry_run:
        assert triton_status["fla_chunk_kda_active"], "fla.ops.kda.chunk_kda NOT active!"
        assert triton_status["fla_chunk_gdr_active"], "fla.ops.gated_delta_rule NOT active!"
        assert selftest.get("kda_fla_bf16_bwd_ok"), "FLA KDA bf16 backward failed!"
        assert selftest.get("gdr_fla_bf16_bwd_ok"), "FLA GDR bf16 backward failed!"
        assert selftest.get("qwen_gdn_block_bf16_ok"), "QwenGDNBlock bf16 backward failed!"

    if args.dry_run:
        args.preset = "dryrun"
        args.bs = 2
        args.grad_accum = 2
        args.seq_len = 64
        args.tokens_per_model = 1_024
        args.eval_target_tokens = 256
        args.niah_cases = 3
        args.s3_probe_steps = 4

    data_dir = Path(args.data_dir)
    meta = prepare_mixed_dataset(
        data_dir,
        target_train_tokens=max(args.tokens_per_model + 5_000_000, 45_000_000),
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

    # Reference KDA param count for matching TransformerPP
    ref_kda_params = build_arch("kda", preset_cfg, seed=42, extra_overrides={"kda_chunk_size": kda_cs}).count_parameters()
    peer_smoke: dict[str, Any] = {}
    if not args.skip_peer_smoke:
        peer_smoke = _smoke_check_peer_models(
            preset_cfg=preset_cfg,
            tr_stream=tr_stream,
            device=device,
            amp_dtype=amp_dtype,
            use_compile=use_compile,
            bs=args.bs,
            seq_len=args.seq_len,
            kda_cs=kda_cs,
            target_params=ref_kda_params,
            steps=3 if args.dry_run else 10,
        )

    toks_per_step = args.bs * args.grad_accum * args.seq_len
    n_steps = max(4, args.tokens_per_model // toks_per_step)
    warmup = max(2, min(100, n_steps // 15))
    eval_every = max(1, n_steps // 4)

    code_lens = (64, 128) if args.dry_run else (1024, 4096, 8192, 16384)
    eng_lens = (64, 128) if args.dry_run else (1024, 4096, 8192)
    niah_lens = (64, 128) if args.dry_run else (1024, 4096, 8192)
    state_lens = (64, 128) if args.dry_run else (1024, 4096, 8192, 16384)

    roster = build_stage2_roster(kda_cs=kda_cs, seq_len=args.seq_len)
    if args.only.strip():
        wanted = {t.strip() for t in args.only.split(",") if t.strip()}
        roster = [r for r in roster if r["tag"] in wanted]
    elif args.dry_run:
        roster = [roster[0], roster[1], roster[3]]

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "stage": "stage2_68m_ablation_and_lr_check",
        "device": f"{device} ({gpu_name})",
        "torch": torch.__version__,
        "triton_status": triton_status,
        "selftest": selftest,
        "peer_smoke": peer_smoke,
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
            "eval_target_tokens": args.eval_target_tokens,
            "compile": use_compile,
            "amp": str(amp_dtype),
        },
        "models": [],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")

    baseline_per_seq_code: dict[str, list[float]] = {}
    baseline_per_seq_eng: dict[str, list[float]] = {}

    for spec in roster:
        tag = spec["tag"]
        label = spec["label"]
        arch = spec["arch"]
        overrides = spec["overrides"]
        muon_lr = float(spec["muon_lr"])
        adam_lr = float(spec["adam_lr"])

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        torch.manual_seed(42)
        model = build_arch(arch, preset_cfg, seed=42, extra_overrides=overrides).to(device)
        params = model.count_parameters()
        opt = MuonAdamW(model, muon_lr=muon_lr, adam_lr=adam_lr, momentum=0.95, weight_decay=1e-2)

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            return model.forward_sequence(x, state=None)[0]

        forward_fn = torch.compile(_fwd) if use_compile else _fwd
        rng = np.random.default_rng(2026)

        print(
            f"\n=== [{tag}] {label} | params={params:,} | lr=({muon_lr:g},{adam_lr:g}) | "
            f"{n_steps} steps ({n_steps*toks_per_step/1e6:.1f}M tok) ===",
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

            if step == 10 or (step % 200 == 0 and step % eval_every != 0):
                tok_s = (step * toks_per_step) / max(t_train, 1e-3)
                print(
                    f"  [hb] step {step:4d}/{n_steps} ({t_train:5.1f}s | {tok_s:7,.0f} tok/s) | loss={accum_loss:.4f} | gn={gn:.2f}",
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
                    f"  step {step:4d}/{n_steps} ({t_train:5.1f}s | {tok_s:7,.0f} tok/s) | "
                    f"code_1x={bpb_c1:.4f} | eng_1x={bpb_e1:.4f} | max_gn={max_gn:.2f}",
                    flush=True,
                )

        peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if device.type == "cuda" else 0.0
        gate_stats = _summarize_learned_gates(model)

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
            run_s3_probe=True,
            s3_probe_steps=args.s3_probe_steps,
            decode_steps=4 if args.dry_run else 16,
            return_per_seq=True,
        )

        # Compute exact paired Δbpb ± SE vs 01_kimi_lr1x on identical held-out chunks, then strip raw arrays from JSON
        paired_vs_kimi: dict[str, Any] = {"code": {}, "eng": {}}
        if tag == "01_kimi_lr1x":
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
            "overrides": overrides,
            "muon_lr": muon_lr,
            "adam_lr": adam_lr,
            "params": params,
            "train_wall_s": round(t_train, 1),
            "train_tok_per_s": round((n_steps * toks_per_step) / max(t_train, 1e-3), 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "max_grad_norm": round(max_gn, 2),
            "learned_gates": gate_stats,
            "gold_eval": gold,
            "paired_vs_kimi": paired_vs_kimi,
            "curve": curve,
        }
        payload["models"].append(row)
        payload["total_wall_s"] = round(time.perf_counter() - t_global, 1)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

        c_summ = {k: f"{v['val_bpb']:.4f}±{v['val_bpb_se']:.4f}" for k, v in gold.get("code_bpb", {}).items() if v.get("status") == "ok"}
        s3_summ = {k: v["final_acc"] for k, v in gold.get("state_s3_probe", {}).get("horizons", {}).items()}
        print(
            f"  [DONE {tag}] code={c_summ} | s3={s3_summ} | train={row['train_tok_per_s']:,.0f} tok/s | "
            f"vram={peak_vram_gb:.2f} GB | eval_s={gold['eval_wall_s']}s",
            flush=True,
        )

        del model, opt, forward_fn
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[Stage2 ALL DONE] Total wall={time.perf_counter()-t_global:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
