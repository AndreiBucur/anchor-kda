"""Synthetic decode microbenchmark on saved Kimi-KDA and AnchorKDA checkpoints.

One random B=1 prefill supplies every row. Longer contexts tile only its MLA
latents and keep the original recurrent state. Timing covers greedy steps
including a per-row logit range check. It excludes prefill and cache setup.

Compares three inference modes symmetrically on the exact same frozen checkpoints,
hardware, and prompts:
  1. `eager`          : unmodified `model.step()`
  2. `fused_0byte`    : `FastKDADecoder(..., absorb_mla=False)` (0 extra state bytes)
  3. `fused_absorbed` : `FastKDADecoder(..., absorb_mla=True)` (+H scalars/tok in MLA)

Usage:
  python3 -m benchmarks.decode --device cuda --dtype bf16 --out runs/decode-new.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from anchor_kda.decode import FastKDADecoder
from experiments.checkpoint import _estimate_state_bytes, _load_checkpoint_model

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


@contextmanager
def _phase(device: torch.device, peaks: dict, name: str):
    """Keep phase boundaries outside the step timer. CUDA peaks are absolute."""
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    yield
    _sync(device)
    if device.type == "cuda":
        peaks[name] = {
            "allocated_bytes": torch.cuda.max_memory_allocated(device),
            "reserved_bytes": torch.cuda.max_memory_reserved(device),
        }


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
    """Tile a B=1 fixture. Only the MLA history grows with target_len."""
    base_len = int(base_state["pos"])
    if base_len <= 0 or target_len < base_len or target_len % base_len or batch_size < 1:
        raise ValueError("Expected positive batch and a positive multiple of prefill length")
    device = model.tok_emb.weight.device
    rep = target_len // base_len
    layers = []
    for bt, st in zip(model.block_types, base_state["layers"]):
        if bt == "mla":
            layers.append(st.to(device).repeat(batch_size, rep, 1))
        else:
            layers.append(
                tuple(
                    None if t is None else t.to(device).repeat(batch_size, *([1] * (t.ndim - 1)))
                    for t in st
                )
            )
    return {"layers": layers, "pos": target_len}


def _check_bounds(lo: torch.Tensor, hi: torch.Tensor, where: str) -> None:
    if not (torch.isfinite(lo) & torch.isfinite(hi) & (hi > lo)).all().item():
        raise ValueError(f"{where}: nonfinite or constant logit row")


def _check_output(logits: torch.Tensor, inputs: torch.Tensor, model: torch.nn.Module) -> None:
    expected = (*inputs.shape, model.tok_emb.num_embeddings)
    if (
        logits.shape != expected
        or logits.device != inputs.device
        or logits.dtype != model.tok_emb.weight.dtype
    ):
        raise ValueError(f"Unexpected logits: {logits.shape}, {logits.device}, {logits.dtype}")


@torch.no_grad()
def _prefill(model: torch.nn.Module, prompt: torch.Tensor) -> dict[str, Any]:
    logits, state, _ = model.forward_sequence(prompt)
    _check_output(logits, prompt, model)
    _check_bounds(logits.amin(-1), logits.amax(-1), "prefill")
    # Keep the reusable fixture off the accelerator during every timed trial.
    layers = [
        st.cpu() if bt == "mla" else tuple(None if t is None else t.cpu() for t in st)
        for bt, st in zip(model.block_types, state["layers"])
    ]
    return {"layers": layers, "pos": state["pos"]}


def _decoder(model: torch.nn.Module, mode: str, capacity: int) -> FastKDADecoder | None:
    if mode == "eager":
        return None
    if mode not in ("fused_0byte", "fused_absorbed"):
        raise ValueError(f"Unknown decode mode {mode}")
    return FastKDADecoder(model, max_seq_len=capacity, absorb_mla=mode == "fused_absorbed")


def _validation_logits(model, base_state, ctx_len, mode, tokens):
    """Run each mode separately. Only CPU reference logits survive between modes."""
    dec = _decoder(model, mode, ctx_len + tokens.size(1))
    state = _make_state_at_len(model, base_state, ctx_len, tokens.size(0))
    if dec is not None:
        state = dec.init_state_from_prefill(state)
    step = model.step if dec is None else dec.step
    rows = []
    for token in tokens.unbind(1):
        logits, state = step(token, state)[:2]
        _check_output(logits, token, model)
        rows.append(logits.cpu())
    logits = torch.stack(rows, dim=1).float()
    _check_bounds(logits.amin(-1), logits.amax(-1), f"{mode} validation")
    return logits


@torch.no_grad()
def _validate_modes(model, base_state, ctx_len, modes, tokens):
    """Teacher-forced diagnostics on identical inputs, independent of greedy timing."""
    ref = _validation_logits(model, base_state, ctx_len, "eager", tokens)
    ref_logp = ref.double().log_softmax(-1)
    inputs = tokens.cpu()
    results = {}
    for mode in modes:
        logits = (
            ref if mode == "eager" else _validation_logits(model, base_state, ctx_len, mode, tokens)
        )
        logp = ref_logp if mode == "eager" else logits.double().log_softmax(-1)
        top = logits.topk(2).values
        errors = (ref - logits).abs().amax(-1)
        # NLL uses only positions with an actual next validation input.
        nll = -logp[:, :-1].gather(-1, inputs[:, 1:].unsqueeze(-1)).squeeze(-1)
        results[mode] = {
            "input_ids": inputs.tolist(),
            "steps": tokens.size(1),
            "rows": tokens.numel(),
            "argmax_matches": int((ref.argmax(-1) == logits.argmax(-1)).sum()),
            "max_abs_logit_diff": errors.max().item(),
            "max_abs_by_row": errors.tolist(),
            "argmax": logits.argmax(-1).tolist(),
            "top2_margin": (top[..., 0] - top[..., 1]).tolist(),
            "kl_eager_to_mode_nats": (ref_logp.exp() * (ref_logp - logp)).sum(-1).tolist(),
            "synthetic_next_token_nll_nats": nll.tolist(),
        }
    return results


@torch.no_grad()
def _verify_parity_fp32(model, prompt_cpu, gen_cpu):
    """Retain the historical short, CPU FP32 comparison as a separate check."""
    model_cpu = model.to(device="cpu", dtype=torch.float32).eval()
    _set_chunk_size(model_cpu, 16)
    state = _prefill(model_cpu, prompt_cpu)
    out = _validate_modes(
        model_cpu, state, state["pos"], ("fused_0byte", "fused_absorbed"), gen_cpu
    )
    for result in out.values():
        result["max_abs_logit_diff_fp32"] = result.pop("max_abs_logit_diff")
    return out


@torch.no_grad()
def _run_trial(
    model, base_state, ctx_len, mode, device, decode_steps, warmup_steps, seed_batch, shared_peaks
):
    """Use one local state binding so neither mode pins its original request cache."""
    peaks = dict(shared_peaks)
    with _phase(device, peaks, "decoder_setup"):
        dec = _decoder(model, mode, ctx_len + warmup_steps + decode_steps + 4)
        step = model.step if dec is None else dec.step
    with _phase(device, peaks, "synthetic_state"):
        state = _make_state_at_len(model, base_state, ctx_len, seed_batch.numel())
        cur = seed_batch.clone()
    with _phase(device, peaks, "cache_conversion"):
        if dec is not None:
            state = dec.init_state_from_prefill(state)
    _clear_cache(device)

    # Keep only two scalars per row and step. Defer host checks and synchronization
    # until each phase ends so validation never retains a full logit vector.
    bounds = []
    for phase, count in (("warmup", warmup_steps), ("steady_decode", decode_steps)):
        with _phase(device, peaks, phase):
            start = time.perf_counter()
            for _ in range(count):
                logits, state = step(cur, state)[:2]
                _check_output(logits, cur, model)
                hi, cur = logits.max(dim=-1)
                bounds.append((logits.amin(dim=-1), hi))
                # Bound queued Metal allocations on small unified-memory Macs.
                if device.type == "mps":
                    _sync(device)
                del logits
            _sync(device)
            elapsed = time.perf_counter() - start
        if bounds:
            lo, hi = zip(*bounds)
            _check_bounds(torch.stack(lo), torch.stack(hi), f"{mode} {phase}")
            bounds.clear()
            del lo, hi

    capacity = _estimate_state_bytes(state)
    result = {
        "elapsed_s": elapsed,
        "active_state_bytes": capacity if dec is None else dec.active_state_bytes(state),
        "state_capacity_bytes": capacity,
    }
    if device.type == "cuda":
        peaks["synthetic_run"] = {
            k: max(p[k] for p in peaks.values()) for k in ("allocated_bytes", "reserved_bytes")
        }
        result["cuda_peaks"] = peaks
    return result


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
    shared_peaks: dict | None = None,
) -> dict[str, dict[str, Any]]:
    if min(batch_size, n_trials, decode_steps) <= 0 or warmup_steps < 0:
        raise ValueError("Invalid trial, step or batch count")
    seed_batch = seed_tok.expand(batch_size).contiguous()
    tokens = torch.randint(
        model.tok_emb.num_embeddings, (batch_size, 8), generator=torch.Generator().manual_seed(2026)
    ).to(device)
    validation = _validate_modes(model, base_state, ctx_len, modes, tokens)
    del tokens

    trials: dict[str, list[dict]] = {m: [] for m in modes}
    for trial in range(n_trials):
        # Rotate modes to reduce order effects. Model order remains fixed.
        ordered = modes[trial % len(modes) :] + modes[: trial % len(modes)]
        for order, mode in enumerate(ordered):
            _clear_cache(device)
            row = _run_trial(
                model,
                base_state,
                ctx_len,
                mode,
                device,
                decode_steps,
                warmup_steps,
                seed_batch,
                shared_peaks or {},
            )
            row["mode_order"] = order
            trials[mode].append(row)

    out: dict[str, dict[str, Any]] = {}
    for mode, rows in trials.items():
        steps = [decode_steps / r["elapsed_s"] for r in rows]
        rates = [s * batch_size for s in steps]
        ms = [1000 / s for s in steps]
        entry: dict[str, Any] = {
            "median_tok_per_s": round(statistics.median(rates), 2),
            "mean_tok_per_s": round(statistics.mean(rates), 2),
            "min_tok_per_s": round(min(rates), 2),
            "max_tok_per_s": round(max(rates), 2),
            "median_step_tok_per_s": round(statistics.median(steps), 2),
            "median_ms_per_tok": round(statistics.median(ms), 3),
            "state_mib": round(rows[0]["active_state_bytes"] / 2**20, 3),
            "trials_tok_per_s": [round(r, 2) for r in rates],
            "trials": rows,
            "validation_timed_dtype": validation[mode],
        }
        if device.type == "cuda":
            peak = max(r["cuda_peaks"]["steady_decode"]["allocated_bytes"] for r in rows)
            entry["steady_decode_peak_allocated_cuda_mib"] = round(peak / 2**20, 1)
        out[mode] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument(
        "--out", type=Path, required=True, help="New report path relative to the repository"
    )
    args = parser.parse_args()

    out_path = REPO / args.out
    if out_path.exists() or out_path.is_symlink():
        parser.error(f"Refusing to overwrite {out_path}. Choose a new --out path.")
    device = torch.device(args.device)
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    try:
        ctx_lens = [int(x) for x in args.ctx_lens.split(",")]
        batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    except ValueError:
        parser.error("Expected comma-separated integer context lengths and batch sizes")
    base_len = min(ctx_lens)
    if (
        min(base_len, min(batch_sizes), args.trials, args.decode_steps) <= 0
        or args.warmup_steps < 0
    ):
        parser.error("Require positive lengths, batches, trials and steps, with nonnegative warmup")
    if any(n % base_len for n in ctx_lens):
        parser.error("Every context length must be a multiple of the shortest prefill")

    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.exit(1, "Error: CUDA requested via --device cuda, but CUDA is not available\n")
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    missing_ckpts = [
        str(args.ckpt_root / pair[role])
        for pair in CHECKPOINT_PAIRS
        for role in ("kimi", "anchor")
        if not (args.ckpt_root / pair[role]).is_file()
    ]
    if missing_ckpts:
        parser.exit(
            1,
            f"Error: missing required checkpoint file(s) under {args.ckpt_root}: "
            + ", ".join(missing_ckpts)
            + "\n",
        )

    torch.manual_seed(2026)
    prompt_cpu = torch.randint(0, 50304, (1, 32), dtype=torch.long)
    gen_cpu = torch.randint(0, 50304, (1, 8), dtype=torch.long)
    prefill_toks = torch.randint(0, 50304, (1, base_len), dtype=torch.long, device=device)
    seed_tok = torch.tensor([1337], dtype=torch.long, device=device)

    meta: dict[str, Any] = {
        "protocol": "synthetic_decode_v2",
        "sync_every_step": device.type == "mps",
        "seed": 2026,
        "seed_token": seed_tok.item(),
        "prefill_length": base_len,
        "prefill_ids": prefill_toks.cpu().tolist(),
        "model_order": "Kimi then Anchor per scale, rotating mode order within trials",
        "context": "One random B=1 prefill. Tile MLA history only, copy recurrent endpoint and seed across batch.",
        "timing": "Greedy warm-cache decode including logit range reductions. No prefill or conversion.",
        "validation": "Eight random teacher-forced tokens per row, compared with same-device/dtype eager.",
        "memory": "Absolute CUDA allocator peaks. Synthetic run is the maximum across phases. "
        "All modes retain model weights. Fast modes additionally retain their fused weights. "
        "State capacity counts tensor payload including unused slots.",
        "prefill_kda_backend": "unverified (FLA or PyTorch)"
        if device.type == "cuda"
        else "PyTorch",
        "decode_backend": "PyTorch model.step / FastKDADecoder.step",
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
            with ckpt.open("rb") as stream:
                sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            sha12 = sha256[:12]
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

            _clear_cache(device)
            shared_peaks = {}
            with _phase(device, shared_peaks, "weight_setup"):
                model = model.to(device=device, dtype=dtype).eval()
                _set_chunk_size(model, 16)
            with torch.no_grad(), _phase(device, shared_peaks, "base_prefill"):
                base_state = _prefill(model, prefill_toks)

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
                        shared_peaks=shared_peaks,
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
                "sha256": sha256,
                "sha256_prefix": sha12,
                "params": info["params"],
                "parity_fp32": parity,
                "horizons": horizons,
                "by_batch": by_batch,
            }
            del base_state, model
            _clear_cache(device)

        report["pairs"][scale] = pair_out

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with out_path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
