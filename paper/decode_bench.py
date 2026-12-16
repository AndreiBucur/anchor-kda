"""Reproducible inference-only decode benchmark on saved Kimi-KDA and AnchorKDA checkpoints.

Compares three inference modes symmetrically on the exact same frozen checkpoints,
hardware, and prompts:
  1. `eager`          : unmodified `model.step()`
  2. `fused_0byte`    : `FastKDADecoder(..., absorb_mla=False)` (0 extra state bytes)
  3. `fused_absorbed` : `FastKDADecoder(..., absorb_mla=True)` (+H scalars/tok in MLA)

Usage:
  python3 -m paper.decode_bench --out paper/decode_bench.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from fast_decode import FastKDADecoder
from rung2_gpu.eval_suite import _estimate_state_bytes, _load_checkpoint_model

REPO = Path(__file__).resolve().parent.parent

CHECKPOINT_PAIRS: list[dict[str, Any]] = [
    {
        "scale": "68M (s137)",
        "kimi": "rung2_gpu/stage3_ckpts/kimi_kda_s137_final.pt",
        "anchor": "rung2_gpu/stage3_ckpts/nexus7_s137_final.pt",
    },
    {
        "scale": "164M (s42)",
        "kimi": "rung2_gpu/stage4_ckpts/c1_150m_kimi_final.pt",
        "anchor": "rung2_gpu/stage4_ckpts/c2_150m_nexus7_final.pt",
    },
]


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _clear_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _set_chunk_size(model: torch.nn.Module, chunk_size: int) -> None:
    for blk in getattr(model, "blocks", []):
        if hasattr(blk, "chunk_size"):
            blk.chunk_size = chunk_size


def _make_state_at_len(
    model: torch.nn.Module,
    base_state: dict[str, Any],
    target_len: int,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Build a realistic decode state of exact shape (batch_size, target_len) from a B=1 prefill."""
    base_len = int(base_state["pos"])
    assert target_len >= base_len and target_len % base_len == 0
    rep = target_len // base_len
    layers = []
    for bt, st in zip(model.block_types, base_state["layers"]):
        if bt == "mla":
            c_kv = st.repeat(batch_size, rep, 1).contiguous() if (rep > 1 or batch_size > 1) else st.clone()
            layers.append(c_kv)
        else:
            layers.append(
                tuple(
                    None
                    if t is None
                    else (
                        t.repeat(batch_size, *([1] * (t.ndim - 1))).contiguous()
                        if batch_size > 1
                        else t.clone()
                    )
                    for t in st
                )
            )
    return {"layers": layers, "pos": target_len}


@torch.no_grad()
def _verify_parity_fp32(
    model: torch.nn.Module,
    prompt_cpu: torch.Tensor,
    gen_cpu: torch.Tensor,
) -> dict[str, Any]:
    """Verify exact FP32 logit and argmax parity on real trained weights."""
    model_cpu = model.to(device="cpu", dtype=torch.float32).eval()
    _set_chunk_size(model_cpu, 16)
    _, prefill_st, _ = model_cpu.forward_sequence(prompt_cpu)
    out: dict[str, Any] = {}
    for mode, absorb in (("fused_0byte", False), ("fused_absorbed", True)):
        dec = FastKDADecoder(model_cpu, max_seq_len=prompt_cpu.size(1) + gen_cpu.size(1) + 4, absorb_mla=absorb)
        fast_st = dec.init_state_from_prefill(prefill_st)
        ref_st = _make_state_at_len(model_cpu, prefill_st, int(prefill_st["pos"]))
        max_abs = 0.0
        matches = 0
        for t in range(gen_cpu.size(1)):
            tok = gen_cpu[:, t]
            lg_ref, ref_st, _ = model_cpu.step(tok, ref_st)
            lg_fast, fast_st = dec.step(tok, fast_st)
            max_abs = max(max_abs, float((lg_ref - lg_fast).abs().max().item()))
            if torch.equal(lg_ref.argmax(dim=-1), lg_fast.argmax(dim=-1)):
                matches += 1
        out[mode] = {
            "max_abs_logit_diff_fp32": max_abs,
            "argmax_matches": matches,
            "steps": int(gen_cpu.size(1)),
        }
    return out


@torch.no_grad()
def _time_horizon_interleaved(
    model: torch.nn.Module,
    base_state: dict[str, Any],
    ctx_len: int,
    modes: tuple[str, ...],
    device: torch.device,
    decode_steps: int,
    warmup_steps: int,
    n_trials: int,
    seed_tok: torch.Tensor,
    batch_size: int = 1,
) -> dict[str, dict[str, Any]]:
    tok_rates: dict[str, list[float]] = {m: [] for m in modes}
    req_rates: dict[str, list[float]] = {m: [] for m in modes}
    ms_per_step: dict[str, list[float]] = {m: [] for m in modes}
    state_bytes: dict[str, int] = {m: 0 for m in modes}
    peak_mem_bytes: dict[str, int] = {m: 0 for m in modes}
    seed_batch = seed_tok.expand(batch_size).contiguous()

    for trial in range(n_trials):
        # Rotate mode order across trials to eliminate ordering/thermal bias
        ordered = modes[trial % len(modes) :] + modes[: trial % len(modes)]
        for mode in ordered:
            st_in = _make_state_at_len(model, base_state, ctx_len, batch_size=batch_size)
            cur = seed_batch.clone()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            if mode == "eager":
                st = st_in
                for _ in range(warmup_steps):
                    lg, st, _ = model.step(cur, st)
                    cur = lg.argmax(dim=-1)
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(decode_steps):
                    lg, st, _ = model.step(cur, st)
                    cur = lg.argmax(dim=-1)
                _sync(device)
                dt = time.perf_counter() - t0
                state_bytes[mode] = _estimate_state_bytes(st)
                del st
            else:
                absorb = mode == "fused_absorbed"
                dec = FastKDADecoder(model, max_seq_len=ctx_len + warmup_steps + decode_steps + 4, absorb_mla=absorb)
                st = dec.init_state_from_prefill(st_in)
                del st_in
                for _ in range(warmup_steps):
                    lg, st = dec.step(cur, st)
                    cur = lg.argmax(dim=-1)
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(decode_steps):
                    lg, st = dec.step(cur, st)
                    cur = lg.argmax(dim=-1)
                _sync(device)
                dt = time.perf_counter() - t0
                state_bytes[mode] = dec.active_state_bytes(st)
                del st, dec
            if device.type == "cuda":
                peak_mem_bytes[mode] = max(peak_mem_bytes[mode], int(torch.cuda.max_memory_allocated(device)))
            step_rate = decode_steps / max(dt, 1e-9)
            req_rates[mode].append(step_rate)
            tok_rates[mode].append(step_rate * batch_size)
            ms_per_step[mode].append(dt * 1000.0 / decode_steps)
            _clear_cache(device)

    out: dict[str, dict[str, Any]] = {}
    for mode in modes:
        rates = tok_rates[mode]
        steps = req_rates[mode]
        ms = ms_per_step[mode]
        entry: dict[str, Any] = {
            "median_tok_per_s": round(statistics.median(rates), 2),
            "mean_tok_per_s": round(statistics.mean(rates), 2),
            "min_tok_per_s": round(min(rates), 2),
            "max_tok_per_s": round(max(rates), 2),
            "median_step_tok_per_s": round(statistics.median(steps), 2),
            "median_ms_per_tok": round(statistics.median(ms), 3),
            "state_mib": round(state_bytes[mode] / (1024.0 * 1024.0), 3),
            "trials_tok_per_s": [round(r, 2) for r in rates],
        }
        if device.type == "cuda":
            entry["peak_cuda_mib"] = round(peak_mem_bytes[mode] / (1024.0 * 1024.0), 1)
        out[mode] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    default_dev = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    parser.add_argument("--device", default=default_dev)
    parser.add_argument("--dtype", default="fp16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--ctx-lens", default="1024,4096,8192,16384")
    parser.add_argument("--batch-sizes", default="1")
    parser.add_argument("--decode-steps", type=int, default=48)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--ckpt-root", type=Path, default=REPO)
    parser.add_argument("--out", default="paper/decode_bench.json")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    ctx_lens = [int(x) for x in args.ctx_lens.split(",")]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    base_len = min(ctx_lens)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(2026)
    prompt_cpu = torch.randint(0, 50304, (1, 32), dtype=torch.long)
    gen_cpu = torch.randint(0, 50304, (1, 8), dtype=torch.long)
    prefill_toks = torch.randint(0, 50304, (1, base_len), dtype=torch.long, device=device)
    seed_tok = torch.tensor([1337], dtype=torch.long, device=device)

    meta: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "device": str(device),
        "dtype": args.dtype,
        "ctx_lens": ctx_lens,
        "batch_sizes": batch_sizes,
        "decode_steps": args.decode_steps,
        "warmup_steps": args.warmup_steps,
        "trials": args.trials,
    }
    if device.type == "cuda":
        meta["cuda_device_name"] = torch.cuda.get_device_name(device)
        meta["cuda_version"] = torch.version.cuda

    report: dict[str, Any] = {
        "meta": meta,
        "pairs": {},
    }

    for pair in CHECKPOINT_PAIRS:
        scale = pair["scale"]
        print(f"\n=== {scale} ===", flush=True)
        pair_out: dict[str, Any] = {}
        for role in ("kimi", "anchor"):
            ckpt = args.ckpt_root / pair[role]
            sha12 = _sha256_prefix(ckpt)
            model, info = _load_checkpoint_model(ckpt, torch.device("cpu"))
            parity = _verify_parity_fp32(model, prompt_cpu, gen_cpu)
            print(
                f"  [{role}] sha={sha12} parity(fp32): "
                f"0byte={parity['fused_0byte']['max_abs_logit_diff_fp32']:.2e} "
                f"({parity['fused_0byte']['argmax_matches']}/{parity['fused_0byte']['steps']}), "
                f"absorbed={parity['fused_absorbed']['max_abs_logit_diff_fp32']:.2e} "
                f"({parity['fused_absorbed']['argmax_matches']}/{parity['fused_absorbed']['steps']})",
                flush=True,
            )

            model = model.to(device=device, dtype=dtype).eval()
            _set_chunk_size(model, 16)
            with torch.no_grad():
                _, base_state, _ = model.forward_sequence(prefill_toks)
            _sync(device)

            horizons: dict[str, Any] = {}
            by_batch: dict[str, dict[str, Any]] = {}
            for bsz in batch_sizes:
                b_horizons: dict[str, Any] = {}
                for ctx_len in ctx_lens:
                    h_res = _time_horizon_interleaved(
                        model,
                        base_state,
                        ctx_len,
                        ("eager", "fused_0byte", "fused_absorbed"),
                        device,
                        args.decode_steps,
                        args.warmup_steps,
                        args.trials,
                        seed_tok,
                        batch_size=bsz,
                    )
                    b_horizons[str(ctx_len)] = h_res
                    print(
                        f"    B={bsz:2d} ctx={ctx_len:5d} | eager={h_res['eager']['median_tok_per_s']:7.2f} "
                        f"| fused_0b={h_res['fused_0byte']['median_tok_per_s']:7.2f} "
                        f"| fused_abs={h_res['fused_absorbed']['median_tok_per_s']:7.2f} tok/s "
                        f"| state={h_res['fused_0byte']['state_mib']:.2f}->{h_res['fused_absorbed']['state_mib']:.2f} MiB",
                        flush=True,
                    )
                by_batch[str(bsz)] = b_horizons
                if bsz == 1:
                    horizons = b_horizons

            pair_out[role] = {
                "ckpt": pair[role],
                "sha256_prefix": sha12,
                "params": info["params"],
                "parity_fp32": parity,
                "horizons": horizons,
                "by_batch": by_batch,
            }
            del base_state, model
            _clear_cache(device)

        report["pairs"][scale] = pair_out

    out_path = Path(args.out) if Path(args.out).is_absolute() else REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
