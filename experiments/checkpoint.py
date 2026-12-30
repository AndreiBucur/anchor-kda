"""Checkpoint loader and horizon evaluation."""

from __future__ import annotations

import contextlib
import gc
import math
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from experiments.backbone import PRESETS, build_arch


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _estimate_state_bytes(state: Any) -> int:
    """Exact byte size of all unique PyTorch tensors inside an arbitrary state structure."""
    seen: set[int] = set()

    def _walk(obj: Any) -> int:
        if obj is None:
            return 0
        if isinstance(obj, torch.Tensor):
            oid = id(obj)
            if oid in seen:
                return 0
            seen.add(oid)
            return int(obj.numel() * obj.element_size())
        if isinstance(obj, dict):
            return sum(_walk(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(_walk(x) for x in obj)
        return 0

    return _walk(state)


def _get_peak_device_mem_mb(device: torch.device) -> Optional[float]:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
    return None


def _load_checkpoint_model(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not {"model", "arch", "preset"}.issubset(ck):
        raise ValueError(
            f"Unsupported checkpoint format in {ckpt_path}; expected a dictionary with model, arch, and preset"
        )

    arch = str(ck["arch"])
    preset = str(ck["preset"])
    step = int(ck.get("step", 0))
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}' in checkpoint {ckpt_path}")

    preset_cfg = dict(PRESETS[preset])
    sd = ck["model"]
    # Infer exact vocab_size from checkpoint weights in case a custom vocab was trained
    if "tok_emb.weight" in sd:
        preset_cfg["vocab_size"] = int(sd["tok_emb.weight"].shape[0])

    extra_overrides = (
        ck.get("extra_overrides") if isinstance(ck.get("extra_overrides"), dict) else None
    )
    model = build_arch(arch, preset_cfg, seed=0, extra_overrides=extra_overrides)
    model.load_state_dict(sd)
    model = model.to(device)
    model.eval()

    info = {
        "ckpt_path": str(ckpt_path.resolve()),
        "arch": arch,
        "preset": preset,
        "step": step,
        "params": int(model.count_parameters()),
        "vocab_size": int(preset_cfg["vocab_size"]),
        "preset_cfg": preset_cfg,
    }
    return model, info


def _load_val_memmap(val_bin: Path, vocab_size: int) -> np.memmap:
    if not val_bin.exists():
        raise FileNotFoundError(f"Validation binary not found: {val_bin}")
    dtype = np.uint16 if vocab_size <= 65535 else np.int32
    return np.memmap(val_bin, dtype=dtype, mode="r")


def _select_eval_starts(val_len: int, seq_len: int, n_seqs: int) -> list[int]:
    max_start = val_len - seq_len - 1
    if max_start <= 0 or n_seqs <= 0:
        return []
    # Cap n_seqs to the number of non-overlapping or distinct starts available
    effective_n = min(n_seqs, max_start)
    if effective_n == 1:
        return [0]
    stride = max(1, max_start // effective_n)
    return [(i * stride) % max_start for i in range(effective_n)]


@torch.no_grad()
def evaluate_horizon(
    model: torch.nn.Module,
    val_arr: np.memmap,
    seq_len: int,
    bytes_per_tok: float,
    device: torch.device,
    use_bf16: bool,
    n_seqs: int,
    bs: int,
    decode_steps: int,
    warmup: bool = True,
) -> dict[str, Any]:
    val_len = int(len(val_arr))
    if val_len < seq_len + 2:
        return {
            "seq_len": seq_len,
            "status": "skipped",
            "reason": f"val.bin length ({val_len:,}) < seq_len + 2 ({seq_len + 2:,})",
        }

    # Cap batch size for long horizons to prevent unnecessary activation OOMs
    eff_bs = 1 if seq_len >= 2048 else max(1, min(bs, n_seqs))
    starts = _select_eval_starts(val_len, seq_len, n_seqs)
    if not starts:
        raise ValueError(f"n_seqs must be positive, got {n_seqs}")
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16 and device.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )

    _clear_device_cache(device)

    # Warmup pass (untimed) with matching batch size so CUDA/MPS kernels stabilize before timing
    if warmup:
        w_np = np.stack([val_arr[0:seq_len] for _ in range(eff_bs)]).astype(np.int64)
        w_x = torch.from_numpy(w_np).to(device)
        with amp_ctx:
            _, w_st, _ = model.forward_sequence(w_x, state=None)
        del w_x, w_st
        _sync_device(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_nll = 0.0
    total_toks = 0
    prefill_time_s = 0.0
    state_bytes_per_seq = 0
    decode_seed_state = None
    decode_seed_tok: Optional[torch.Tensor] = None

    for i in range(0, len(starts), eff_bs):
        batch_starts = starts[i : i + eff_bs]
        cur_bs = len(batch_starts)
        xb_np = np.stack([val_arr[s : s + seq_len] for s in batch_starts]).astype(np.int64)
        yb_np = np.stack([val_arr[s + 1 : s + seq_len + 1] for s in batch_starts]).astype(np.int64)
        xb = torch.from_numpy(xb_np).to(device)
        yb = torch.from_numpy(yb_np).to(device)

        _sync_device(device)
        t0 = time.perf_counter()
        with amp_ctx:
            logits, st, _ = model.forward_sequence(xb, state=None)
        _sync_device(device)
        prefill_time_s += time.perf_counter() - t0

        nll = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum"
        )
        total_nll += float(nll.item())
        total_toks += int(xb.numel())

        if i == 0:
            state_bytes_per_seq = _estimate_state_bytes(st) // cur_bs
        if cur_bs == 1 and decode_seed_state is None and decode_steps > 0:
            decode_seed_state = st
            decode_seed_tok = yb[:, -1].clone()
        else:
            del st
        del logits, xb, yb

    # Single-stream (bs=1) autoregressive decode benchmark at context length L
    decode_tok_per_s: Optional[float] = None
    peak_state_bytes = state_bytes_per_seq
    if decode_steps > 0:
        if decode_seed_state is None:
            # Obtain exact bs=1 state at length L (also measures exact bs=1 state bytes)
            s0 = starts[0]
            x1 = (
                torch.from_numpy(np.asarray(val_arr[s0 : s0 + seq_len], dtype=np.int64))
                .unsqueeze(0)
                .to(device)
            )
            decode_seed_tok = torch.tensor(
                [int(val_arr[s0 + seq_len])], dtype=torch.long, device=device
            )
            with amp_ctx:
                _, decode_seed_state, _ = model.forward_sequence(x1, state=None)
            state_bytes_per_seq = _estimate_state_bytes(decode_seed_state)
            del x1

        cur_tok = decode_seed_tok
        cur_state = decode_seed_state
        if warmup:
            with amp_ctx:
                w_lg, cur_state, _ = model.step(cur_tok, cur_state)
                cur_tok = w_lg.argmax(dim=-1)
            _sync_device(device)
        _sync_device(device)
        td0 = time.perf_counter()
        with amp_ctx:
            for _ in range(decode_steps):
                step_logits, cur_state, _ = model.step(cur_tok, cur_state)
                cur_tok = step_logits.argmax(dim=-1)
        _sync_device(device)
        decode_elapsed_s = time.perf_counter() - td0
        decode_tok_per_s = decode_steps / max(decode_elapsed_s, 1e-6)
        peak_state_bytes = max(state_bytes_per_seq, _estimate_state_bytes(cur_state))
        del cur_state, decode_seed_state

    peak_device_mem_mb = _get_peak_device_mem_mb(device)
    val_nll = total_nll / max(total_toks, 1)
    val_bpb = (val_nll / math.log(2.0)) / bytes_per_tok
    val_ppl = math.exp(min(val_nll, 50.0))
    prefill_tok_per_s = total_toks / max(prefill_time_s, 1e-6)

    return {
        "seq_len": seq_len,
        "status": "ok",
        "n_seqs": len(starts),
        "batch_size": eff_bs,
        "eval_tokens": total_toks,
        "val_nll": round(val_nll, 6),
        "val_ppl": round(val_ppl, 4),
        "val_bpb": round(val_bpb, 6),
        "prefill_tok_per_s": round(prefill_tok_per_s, 1),
        "decode_steps": decode_steps,
        "decode_tok_per_s": round(decode_tok_per_s, 1) if decode_tok_per_s is not None else None,
        "state_kv_bytes": int(state_bytes_per_seq),
        "state_kv_kb": round(state_bytes_per_seq / 1024.0, 2),
        "state_kv_mb": round(state_bytes_per_seq / (1024.0 * 1024.0), 4),
        "peak_state_kv_kb": round(peak_state_bytes / 1024.0, 2),
        "peak_state_kv_mb": round(peak_state_bytes / (1024.0 * 1024.0), 4),
        "peak_device_mem_mb": round(peak_device_mem_mb, 2)
        if peak_device_mem_mb is not None
        else None,
    }
