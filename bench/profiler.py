"""Hardware-level efficiency & horizon scaling profiler (Apple Silicon / CPU / GPU)."""

from __future__ import annotations

import gc
import math
import time
import tracemalloc
from typing import Callable

import torch

from bench.protocol import BaseArchitecture
from bench.vocab import VOCAB_SIZE


def profile_model_efficiency(
    factory: Callable[[], BaseArchitecture],
    device: torch.device,
    short_len: int = 64,
    long_len: int = 1024,
) -> dict[str, float]:
    """Measure parameter count, short vs long step latency, O(1) scaling ratio, and memory growth."""
    model = factory().to(device)
    model.eval()
    params = model.count_parameters()

    rng = torch.Generator(device="cpu").manual_seed(999)
    seq_short = torch.randint(1, VOCAB_SIZE, (1, short_len), generator=rng, device=device)
    seq_long = torch.randint(1, VOCAB_SIZE, (1, long_len), generator=rng, device=device)

    # Warmup
    with torch.no_grad():
        st = model.init_state(1, device)
        for t in range(8):
            _, st, _ = model.step(seq_short[:, t], st)

    # Measure short horizon step-by-step latency & memory
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        st = model.init_state(1, device)
        for t in range(short_len):
            _, st, _ = model.step(seq_short[:, t], st)
    short_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, short_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    short_ms_per_step = short_elapsed_ms / short_len

    # Measure long horizon step-by-step latency & memory (detects O(N^2) KV blowup!)
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        st = model.init_state(1, device)
        # Track actual state tensor bytes at end of long horizon
        for t in range(long_len):
            _, st, _ = model.step(seq_long[:, t], st)
        state_bytes_long = _estimate_state_bytes(st)
    long_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, long_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    long_ms_per_step = long_elapsed_ms / long_len

    # Measure state bytes at short horizon too
    with torch.no_grad():
        st_s = model.init_state(1, device)
        for t in range(short_len):
            _, st_s, _ = model.step(seq_short[:, t], st_s)
        state_bytes_short = _estimate_state_bytes(st_s)

    latency_scaling_ratio = long_ms_per_step / max(short_ms_per_step, 1e-4)
    state_growth_ratio = (state_bytes_long + 1024.0) / (state_bytes_short + 1024.0)

    # Normalized sub-scores in [0, 1]
    # 1. Horizon scaling: O(1) latency & O(1) state => ~1.0; growing KV cache => penalized strongly
    lat_scale_score = 1.0 / (1.0 + max(0.0, latency_scaling_ratio - 1.15) * 1.5)
    mem_scale_score = 1.0 / (1.0 + max(0.0, math.log2(max(state_growth_ratio, 1.0)) - 0.25) * 0.5)
    horizon_scaling_score = 0.5 * lat_scale_score + 0.5 * mem_scale_score

    # 2. Speed score: reference = 0.25 ms/step at L=1024 on M1 CPU
    speed_score = 1.0 / (1.0 + (long_ms_per_step / 0.35))

    # 3. Compactness: rewards staying well under 500K params & tiny state footprint
    param_score = 1.0 / (1.0 + (params / 250_000.0))
    state_mb = state_bytes_long / (1024.0 * 1024.0)
    state_size_score = 1.0 / (1.0 + state_mb * 2.0)
    compactness_score = 0.65 * param_score + 0.35 * state_size_score

    return {
        "params": float(params),
        "short_ms_per_step": round(short_ms_per_step, 4),
        "long_ms_per_step": round(long_ms_per_step, 4),
        "latency_scaling_ratio": round(latency_scaling_ratio, 3),
        "state_bytes_short": float(state_bytes_short),
        "state_bytes_long": float(state_bytes_long),
        "state_growth_ratio": round(state_growth_ratio, 3),
        "peak_py_mem_mb": round(long_peak_bytes / (1024.0 * 1024.0), 3),
        "horizon_scaling_score": round(horizon_scaling_score, 4),
        "speed_score": round(speed_score, 4),
        "compactness_score": round(compactness_score, 4),
    }


def _estimate_state_bytes(state) -> int:
    seen: set[int] = set()

    def _walk(obj) -> int:
        oid = id(obj)
        if oid in seen:
            return 0
        seen.add(oid)
        if obj is None:
            return 0
        if isinstance(obj, torch.Tensor):
            return obj.numel() * obj.element_size()
        if isinstance(obj, (list, tuple)):
            return sum(_walk(x) for x in obj)
        if isinstance(obj, dict):
            return sum(_walk(v) for v in obj.values())
        if hasattr(obj, "__dict__"):
            return sum(_walk(v) for v in obj.__dict__.values())
        return 0

    return _walk(state)
