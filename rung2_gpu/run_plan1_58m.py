"""Plan 1 — Budget-Capped 58M/68M CUDA + Triton Shootout (`rung2_gpu/run_plan1_58m.py`).

Runs a matched 4-model shootout on real Python code (`codeparrot/codeparrot-clean`)
+ real English prose (`HuggingFaceFW/fineweb-edu`, `sample-10BT`) with `tiktoken` GPT-2 BPE
(`vocab_size=50304`, uint16, zero tokenizer training overhead):
  1. `kda`              — Kimi-KDA-Hybrid (3:1, Kimi K3.1 Pro blueprint)
  2. `nexus5_kda`       — NEXUS-5-KDA Full (Latch + Novelty + v_0)
  3. `nexus5_kda_nonov` — NEXUS-5-KDA (Latch + v_0, no Novelty — settles Mac ablation at scale)
  4. `gdn`              — Qwen-GDN-Hybrid (3:1, Qwen3.5/4 blueprint)

Safety & Scientific Guarantees:
  - Enforces Triton + FLA (`fla.ops.kda.chunk_kda`, `fla.ops.gated_delta_rule`, `triton_gated_latch`)
    via pre-flight `--triton-selftest` (aborts in <15s if any kernel is missing/broken).
  - Strict hash-based 95/5 train/val holdout on BOTH code (repo-level) and English (doc-level).
  - Evaluates EVERY model on held-out Code `val_bpb` (1K / 4K / 8K), held-out English `val_bpb`
    (1K / 4K), exact GPU `tok/s`, State/KV RAM @ 8K, peak VRAM, and `max_grad_norm`.
  - Saves incremental results to `rung2_gpu/plan1_58m_results.json` after EVERY model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from rung15.test_muon_ablation import MuonAdamW
from rung2_gpu.eval_suite import _estimate_state_bytes
from rung2_gpu.train_cuda import PRESETS, MemmapTokenStream, build_arch, evaluate_nll
from rung2_gpu.triton_ops import get_triton_status, run_triton_selftest

OUT_JSON = Path("rung2_gpu/plan1_58m_results.json")
VOCAB_SIZE = 50304  # Standard GPT-2 BPE padded to multiple of 64 (uint16-safe!)


def _is_val_hash(key: str, mod: int = 20) -> bool:
    return (int(hashlib.md5(key.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % mod) == 0


def prepare_mixed_dataset(
    data_dir: Path,
    target_train_tokens: int = 105_000_000,
    target_val_each: int = 2_500_000,
    dry_run: bool = False,
    require_ids: bool = False,
) -> dict[str, Any]:
    """Stream 50% real Python (`codeparrot-clean`) + 50% real English (`fineweb-edu`) into uint16 .bin files."""
    meta_path = data_dir / "meta.json"
    if (
        meta_path.exists()
        and (data_dir / "train.bin").exists()
        and (data_dir / "val_code.bin").exists()
        and (data_dir / "val_eng.bin").exists()
    ):
        print(f"[Data] Reusing cached dataset in {data_dir}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    data_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        rng = np.random.default_rng(42)
        for name, n in [("train.bin", 40_000), ("val_code.bin", 12_000), ("val_eng.bin", 12_000)]:
            rng.integers(1, 4096, size=n, dtype=np.uint16).tofile(data_dir / name)
        meta = {
            "vocab_size": 4096,
            "train_tokens": 40_000,
            "val_code_tokens": 12_000,
            "val_eng_tokens": 12_000,
            "bytes_per_tok_code": 3.5,
            "bytes_per_tok_eng": 4.2,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        return meta

    import tiktoken
    from datasets import load_dataset

    t0 = time.perf_counter()
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    print(
        f"[Data] Streaming {target_train_tokens/1e6:.1f}M train tokens (50% Python + 50% FineWeb-Edu) "
        f"+ {target_val_each/1e6:.1f}M val each...",
        flush=True,
    )
    ds_code = iter(load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True))
    ds_eng = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))

    half_train = target_train_tokens // 2
    code_tr_tok = code_va_tok = code_va_bytes = 0
    eng_tr_tok = eng_va_tok = eng_va_bytes = 0

    f_tr = (data_dir / "train.bin").open("wb")
    f_vc = (data_dir / "val_code.bin").open("wb")
    f_ve = (data_dir / "val_eng.bin").open("wb")

    buf_tr: list[int] = []
    buf_vc: list[int] = []
    buf_ve: list[int] = []
    FLUSH = 2_000_000

    def _flush(fh, buf: list[int]) -> None:
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(fh)
            buf.clear()

    def _step_code() -> bool:
        nonlocal code_tr_tok, code_va_tok, code_va_bytes
        if code_tr_tok >= half_train and code_va_tok >= target_val_each:
            return False
        row = next(ds_code)
        txt = row.get("content") or ""
        if len(txt) < 120:
            return True
        if require_ids and not (row.get("repo_name") or row.get("path")):
            return True
        repo = str(row.get("repo_name") or row.get("path") or hash(txt[:64]))
        ids = enc.encode_ordinary(txt)
        ids.append(eot)
        if _is_val_hash(repo):
            if code_va_tok < target_val_each:
                buf_vc.extend(ids)
                code_va_tok += len(ids)
                code_va_bytes += len(txt.encode("utf-8", errors="ignore"))
                if len(buf_vc) >= FLUSH:
                    _flush(f_vc, buf_vc)
        else:
            if code_tr_tok < half_train:
                buf_tr.extend(ids)
                code_tr_tok += len(ids)
                if len(buf_tr) >= FLUSH:
                    _flush(f_tr, buf_tr)
        return True

    def _step_eng() -> bool:
        nonlocal eng_tr_tok, eng_va_tok, eng_va_bytes
        if eng_tr_tok >= half_train and eng_va_tok >= target_val_each:
            return False
        row = next(ds_eng)
        txt = row.get("text") or ""
        if len(txt) < 120:
            return True
        if require_ids and not (row.get("id") or row.get("url")):
            return True
        doc_id = str(row.get("id") or row.get("url") or hash(txt[:64]))
        ids = enc.encode_ordinary(txt)
        ids.append(eot)
        if _is_val_hash(doc_id):
            if eng_va_tok < target_val_each:
                buf_ve.extend(ids)
                eng_va_tok += len(ids)
                eng_va_bytes += len(txt.encode("utf-8", errors="ignore"))
                if len(buf_ve) >= FLUSH:
                    _flush(f_ve, buf_ve)
        else:
            if eng_tr_tok < half_train:
                buf_tr.extend(ids)
                eng_tr_tok += len(ids)
                if len(buf_tr) >= FLUSH:
                    _flush(f_tr, buf_tr)
        return True

    last_log = time.perf_counter()
    while True:
        did_code = _step_code()
        did_eng = _step_eng()
        if not did_code and not did_eng:
            break
        if time.perf_counter() - last_log > 15.0:
            last_log = time.perf_counter()
            print(
                f"  [Data] code_tr={code_tr_tok/1e6:.1f}M eng_tr={eng_tr_tok/1e6:.1f}M | "
                f"val_code={code_va_tok/1e6:.2f}M val_eng={eng_va_tok/1e6:.2f}M "
                f"({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )

    _flush(f_tr, buf_tr)
    _flush(f_vc, buf_vc)
    _flush(f_ve, buf_ve)
    f_tr.close()
    f_vc.close()
    f_ve.close()

    meta = {
        "vocab_size": VOCAB_SIZE,
        "train_tokens": code_tr_tok + eng_tr_tok,
        "train_code_tokens": code_tr_tok,
        "train_eng_tokens": eng_tr_tok,
        "val_code_tokens": code_va_tok,
        "val_eng_tokens": eng_va_tok,
        "bytes_per_tok_code": round(code_va_bytes / max(code_va_tok, 1), 6),
        "bytes_per_tok_eng": round(eng_va_bytes / max(eng_va_tok, 1), 6),
        "prep_wall_s": round(time.perf_counter() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[Data] Done in {meta['prep_wall_s']}s: {json.dumps(meta)}", flush=True)
    return meta


@torch.no_grad()
def measure_state_and_speed(
    model: torch.nn.Module,
    vocab_size: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    prefill_len: int = 4096,
    state_len: int = 8192,
) -> dict[str, float]:
    """Measure exact prefill tok/s, decode tok/s, and state/KV RAM at `state_len`."""
    model.eval()
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    # 1. Prefill speed
    x_pre = torch.randint(1, vocab_size, (1, prefill_len), device=device)
    with amp_ctx:
        model.forward_sequence(x_pre, state=None)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with amp_ctx:
        _, st_pre, _ = model.forward_sequence(x_pre, state=None)
    if device.type == "cuda":
        torch.cuda.synchronize()
    prefill_tok_s = prefill_len / max(time.perf_counter() - t0, 1e-6)

    # 2. Decode speed (32 autoregressive steps from L=prefill_len)
    tok_id = torch.randint(1, vocab_size, (1,), device=device)
    st = st_pre
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(32):
        with amp_ctx:
            _, st, _ = model.step(tok_id, st)
    if device.type == "cuda":
        torch.cuda.synchronize()
    decode_tok_s = 32.0 / max(time.perf_counter() - t0, 1e-6)

    # 3. Exact state/KV RAM at state_len
    del st_pre, st
    if device.type == "cuda":
        torch.cuda.empty_cache()
    x_st = torch.randint(1, vocab_size, (1, state_len), device=device)
    with amp_ctx:
        _, st_long, _ = model.forward_sequence(x_st, state=None)
    state_mb = _estimate_state_bytes(st_long) / (1024.0 * 1024.0)
    del st_long
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "prefill_tok_per_s": round(prefill_tok_s, 1),
        "decode_tok_per_s": round(decode_tok_s, 1),
        "state_mb_long": round(state_mb, 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Plan 1 — Budget-capped 58M/68M CUDA+Triton Shootout")
    p.add_argument("--preset", default="50m", choices=list(PRESETS.keys()))
    p.add_argument("--data-dir", default="/workspace/data_plan1_mixed")
    p.add_argument("--tokens-per-model", type=int, default=100_000_000)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--max-total-minutes", type=float, default=180.0, help="Auto-scale steps if slower than expected")
    p.add_argument("--skip-cal", action="store_true", help="Skip 10-step calibration warmup")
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
    print(f"[Plan1] device={device} ({gpu_name}) | torch={torch.__version__}", flush=True)
    print(f"[Plan1 Kernels] {json.dumps(triton_status)}", flush=True)

    # Hard guard: NEVER silently run on CPU on a paid GPU pod!
    if not args.dry_run:
        assert device.type == "cuda", (
            "ABORT: torch.cuda.is_available() is False on this pod! "
            "Refusing to burn paid GPU dollars on CPU."
        )

    # Pre-flight Triton check: fail fast in <15s on CUDA if FLA/Triton missing!
    selftest = run_triton_selftest(device)
    print(f"[Plan1 Selftest] {json.dumps(selftest)}", flush=True)
    for k, v in selftest["latch_parity"].items():
        assert v < 1e-2, f"Latch parity failed: {k}={v}"
    if not args.dry_run:
        assert triton_status["fla_chunk_kda_active"], "fla.ops.kda.chunk_kda NOT active!"
        assert triton_status["triton_gated_latch_active"], "triton_gated_latch NOT active!"
        assert triton_status["fla_chunk_gdr_active"], "fla.ops.gated_delta_rule NOT active!"
        for k, v in selftest["kda_fla_parity"].items():
            assert v < 1e-2, f"FLA KDA parity failed: {k}={v}"

    if args.dry_run:
        args.preset = "dryrun"
        args.bs = 2
        args.grad_accum = 2
        args.seq_len = 64
        args.tokens_per_model = 2_048

    data_dir = Path(args.data_dir)
    meta = prepare_mixed_dataset(
        data_dir,
        target_train_tokens=max(args.tokens_per_model + 5_000_000, 105_000_000),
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

    roster: list[tuple[str, str, str, dict[str, Any]]] = [
        ("kda", "Kimi-KDA-Hybrid (3:1)", "kda", {"kda_chunk_size": kda_cs}),
        ("nexus5_kda", "NEXUS-5-KDA (Full: Latch+Nov+v0)", "nexus5_kda", {"kda_chunk_size": kda_cs, "use_novelty": True}),
        ("nexus5_kda_nonov", "NEXUS-5-KDA (Latch+v0, no Novelty)", "nexus5_kda", {"kda_chunk_size": kda_cs, "use_novelty": False}),
        ("gdn", "Qwen-GDN-Hybrid (3:1)", "gdn", {"kda_chunk_size": kda_cs}),
    ]

    # Budget-aware calibration: measure 8-step steady-state speed on nexus5_kda first!
    if device.type == "cuda" and not args.dry_run and not args.skip_cal:
        torch.manual_seed(42)
        m_cal = build_arch("nexus5_kda", preset_cfg, seed=42, extra_overrides={"kda_chunk_size": kda_cs}).to(device)
        opt_cal = MuonAdamW(m_cal, muon_lr=1.5e-2, adam_lr=2.0e-3, momentum=0.95, weight_decay=1e-2)
        def _fwd_cal(x):
            return m_cal.forward_sequence(x, state=None)[0]
        fwd_cal = torch.compile(_fwd_cal) if use_compile else _fwd_cal
        rng_cal = np.random.default_rng(7)
        # Verify torch.compile compatibility on 1 step before timing; gracefully fall back to eager+Triton if needed
        if use_compile:
            try:
                xb0, yb0 = tr_stream.sample_batch(args.bs, args.seq_len, rng_cal)
                with amp_ctx:
                    lg0 = fwd_cal(xb0.to(device))
                    loss0 = F.cross_entropy(lg0.float().reshape(-1, vocab_size), yb0.to(device).reshape(-1))
                loss0.backward()
                opt_cal.zero_grad(set_to_none=True)
            except Exception as exc:
                print(f"[Calibration] torch.compile failed ({type(exc).__name__}: {exc}); using eager + Triton kernels.", flush=True)
                use_compile = False
                fwd_cal = _fwd_cal
        torch.cuda.reset_peak_memory_stats()
        for it in range(10):
            if it == 4:
                torch.cuda.synchronize()
                t_cal = time.perf_counter()
            opt_cal.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                xb, yb = tr_stream.sample_batch(args.bs, args.seq_len, rng_cal)
                with amp_ctx:
                    lg = fwd_cal(xb.to(device))
                    loss = F.cross_entropy(lg.float().reshape(-1, vocab_size), yb.to(device).reshape(-1)) / args.grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(m_cal.parameters(), 1.0)
            opt_cal.step()
        torch.cuda.synchronize()
        step_s = (time.perf_counter() - t_cal) / 6.0
        cal_tok_s = toks_per_step / max(step_s, 1e-6)
        cal_vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        est_4models_min = (n_steps * step_s * len(roster) * 1.15) / 60.0
        print(
            f"[Calibration] nexus5_kda ({m_cal.count_parameters()/1e6:.2f}M): "
            f"{cal_tok_s:,.0f} tok/s ({step_s*1000:.0f} ms/step) | peak_vram={cal_vram_gb:.2f} GB | "
            f"est_4models={est_4models_min:.1f} min for {n_steps*toks_per_step/1e6:.1f}M tok/model",
            flush=True,
        )
        if est_4models_min > args.max_total_minutes:
            scale_down = args.max_total_minutes / est_4models_min
            n_steps = max(400, int(n_steps * scale_down))
            print(
                f"[Calibration] Auto-adjusting to {n_steps} steps ({n_steps*toks_per_step/1e6:.1f}M tok/model) "
                f"to fit cleanly inside {args.max_total_minutes:.0f} min budget!",
                flush=True,
            )
        del m_cal, opt_cal, fwd_cal
        gc.collect()
        torch.cuda.empty_cache()

    eval_lens_code = [64, 128] if args.dry_run else [args.seq_len, args.seq_len * 4, args.seq_len * 8]
    eval_lens_eng = [64, 128] if args.dry_run else [args.seq_len, args.seq_len * 4]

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

        peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if device.type == "cuda" else 0.0

        # Final Multi-Horizon Evaluation (Code 1x/4x/8x + English 1x/4x)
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
            "curve": curve,
        }
        payload["models"].append(row)
        payload["total_wall_s"] = round(time.perf_counter() - t_global, 1)
        out_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(
            f"  [DONE {tag}] code={code_eval} | eng={eng_eval} | "
            f"train={row['train_tok_per_s']:,.0f} tok/s | state@8K={inf_stats['state_mb_long']:.2f} MB | "
            f"vram={peak_vram_gb:.2f} GB",
            flush=True,
        )

        del model, opt, forward_fn
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[Plan1 ALL DONE] Total wall={time.perf_counter()-t_global:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
