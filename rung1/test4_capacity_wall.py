"""Rung 1 Test 4: True O(1) Capacity-Wall Test (K = 16 -> 64 -> 128 -> 256 -> 512 -> 1,024 Unique Keys).

Uses composite 2-token identifiers `(k_hi in 0..31, k_lo in 0..31)` yielding **1,024 truly unique
keys** within a compact vocab (V=128) — identical to multi-token BPE identifiers in real code —
so every architecture cleanly converges to high accuracy at K=16 within 20s on M1 CPU, allowing
us to measure the EXACT capacity-wall cliff as K scales 16 -> 64 -> 128 -> 256 -> 512 -> 1,024!

Compares:
  - Transformer-2026 (NoPE+QKNorm, Full KV Attention)
  - Gated-DeltaNet-2026 (Pure O(1) Matrix State)
  - NEXUS-3-Pure (Pure O(1) Gated-Latch + Unitary WY DeltaNet)
  - NEXUS-3-Hybrid (3:1: 3x Latch-DeltaNet + 1x NoPE Attention)
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable

import torch

from bench.protocol import ArchConfig, BaseArchitecture

VOCAB_CAP = 128
TOK_BOS = 1
TOK_BIND = 3
TOK_QUERY = 4
HI_BASE = 8    # 32 high-key symbols: 8..39
LO_BASE = 40   # 32 low-key symbols:  40..71  -> 32 x 32 = 1,024 unique keys!
VAL_BASE = 72  # 16 value symbols:    72..87


def build_composite_niah(
    n_samples: int,
    n_unique_keys: int,
    n_queries: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream K unique `[BIND, k_hi, k_lo, val]` facts, then query early/mid/late facts `[QUERY, k_hi, k_lo] -> val`."""
    rng = random.Random(seed)
    seq_len = 1 + 4 * n_unique_keys + 3 * n_queries
    x = torch.zeros((n_samples, seq_len), dtype=torch.long)
    y = torch.zeros((n_samples, seq_len), dtype=torch.long)
    m = torch.zeros((n_samples, seq_len), dtype=torch.float32)

    for i in range(n_samples):
        flat_keys = rng.sample(range(1024), n_unique_keys)
        vals = [rng.randrange(16) for _ in range(n_unique_keys)]
        seq = [TOK_BOS]
        tgt = [0]
        msk = [0.0]
        for fk, v in zip(flat_keys, vals):
            hi, lo = fk // 32, fk % 32
            seq.extend([TOK_BIND, HI_BASE + hi, LO_BASE + lo, VAL_BASE + v])
            tgt.extend([0, 0, 0, 0])
            msk.extend([0.0, 0.0, 0.0, 0.0])

        # Balanced queries across early, mid, late portions of the haystack
        q_idx = [
            rng.randrange(0, max(1, n_unique_keys // 3)),
            rng.randrange(max(1, n_unique_keys // 3), max(2, (2 * n_unique_keys) // 3)),
            rng.randrange(max(1, (2 * n_unique_keys) // 3), n_unique_keys),
        ]
        while len(q_idx) < n_queries:
            q_idx.append(rng.randrange(n_unique_keys))
        for qi in q_idx[:n_queries]:
            fk = flat_keys[qi]
            hi, lo = fk // 32, fk % 32
            seq.extend([TOK_QUERY, HI_BASE + hi, LO_BASE + lo])
            tgt.extend([0, 0, VAL_BASE + vals[qi]])
            msk.extend([0.0, 0.0, 1.0])

        x[i] = torch.tensor(seq, dtype=torch.long)
        y[i] = torch.tensor(tgt, dtype=torch.long)
        m[i] = torch.tensor(msk, dtype=torch.float32)
    return x, y, m


def _eval_niah(model: BaseArchitecture, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct, total = 0, 0
    t0 = time.perf_counter()
    bs = 16 if x.size(1) <= 512 else (4 if x.size(1) <= 1200 else 1)
    with torch.no_grad():
        for i in range(0, x.size(0), bs):
            xb, yb, mb = x[i : i + bs].to(device), y[i : i + bs].to(device), m[i : i + bs].to(device) > 0.5
            lg, _, _ = model.forward_sequence(xb)
            correct += int(((lg.argmax(-1) == yb) & mb).sum().item())
            total += int(mb.sum().item())
    ms = (time.perf_counter() - t0) * 1000.0 / max(x.size(0), 1)
    return correct / max(total, 1), ms


def run_test4_capacity_wall(train_steps: int = 180, seed: int = 42) -> list[dict]:
    """Train all 4 architectures for EQUAL optimizer steps (180 steps on K in {12, 32}) so
    every architecture cleanly learns composite-key retrieval, then map the exact capacity wall
    at K = 16, 64, 128, 256, 512, 1024!
    """
    from rung1.baselines_2026.gated_deltanet import create_model as mk_gd
    from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
    from rung1.nexus_chunkwise import create_hybrid_model as mk_h3
    from rung1.nexus_chunkwise import create_model as mk_n3

    device = torch.device("cpu")
    tr_12 = build_composite_niah(800, n_unique_keys=12, n_queries=4, seed=seed + 1)
    tr_32 = build_composite_niah(800, n_unique_keys=32, n_queries=6, seed=seed + 2)

    k_grid = [16, 64, 128, 256, 512, 1024]
    ev_sets = {
        k: build_composite_niah(32 if k <= 256 else (12 if k == 512 else 6), n_unique_keys=k, n_queries=6, seed=seed + 100 + k)
        for k in k_grid
    }

    cfg = lambda extra: ArchConfig(vocab_size=VOCAB_CAP, d_model=96, max_params=1_000_000, seed=seed, extra=extra)
    specs: list[tuple[str, Callable[[], BaseArchitecture]]] = [
        ("Transformer-2026 (NoPE)", lambda: mk_tf(cfg({"n_layers": 4, "n_heads": 4}))),
        ("Gated-DeltaNet-2026 (O(1))", lambda: mk_gd(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 24, "chunk_size": 16}))),
        ("NEXUS-3-Pure (O(1))", lambda: mk_n3(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 24, "chunk_size": 16, "hybrid": False}))),
        ("NEXUS-3-Hybrid (3:1)", lambda: mk_h3(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 24, "chunk_size": 16, "hybrid": True}))),
    ]

    results = []
    for name, factory in specs:
        torch.manual_seed(seed)
        rng = random.Random(seed + 77)
        model = factory().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)
        model.train()
        t0 = time.perf_counter()
        for step in range(train_steps):
            ds = tr_12 if step % 2 == 0 else tr_32
            idx = torch.tensor(rng.sample(range(ds[0].size(0)), 24), dtype=torch.long)
            model.train_batch(ds[0][idx].to(device), ds[1][idx].to(device), ds[2][idx].to(device), opt)
        wall_s = time.perf_counter() - t0

        acc_by_k: dict[str, float] = {}
        ms_by_k: dict[str, float] = {}
        for k in k_grid:
            acc, ms = _eval_niah(model, *ev_sets[k], device)
            acc_by_k[str(k)] = round(acc, 4)
            ms_by_k[str(k)] = round(ms, 2)

        row = {
            "model": name,
            "params": model.count_parameters(),
            "train_steps": train_steps,
            "train_wall_s": round(wall_s, 1),
            "acc_by_K": acc_by_k,
            "ms_per_seq_by_K": ms_by_k,
        }
        results.append(row)
        acc_str = " | ".join(f"K={k}:{acc_by_k[str(k)]:.3f}" for k in k_grid)
        print(f"[Test4-CapWall] {name:26s} | wall={wall_s:4.1f}s | {acc_str}")

    Path("rung1/test4_capacity_wall_results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    run_test4_capacity_wall(train_steps=180)
