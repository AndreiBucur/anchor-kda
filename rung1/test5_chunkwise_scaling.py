"""Rung 1 Test 5: Chunkwise-Parallelism Speedup & Scaling Slopes (300K -> 1M -> 3.5M Params).

Part 5A — Chunkwise-Parallelism Speedup:
  Measures forward+backward training throughput (tokens/sec) of our chunkwise-parallel WY
  Gated-Latch DeltaNet vs a sequential `for t in range(L)` loop at L=128, 256, 512.

Part 5B — FLOP-Normalized Real-Python Scaling Slopes (Predictor for 4B-3T Scale):
  Trains Transformer-2026 (NoPE), Gated-DeltaNet-2026, NEXUS-3-Pure, and NEXUS-3-Hybrid (3:1)
  at 3 matched scales (~350K, ~1.1M, ~3.0M params, vocab=4,096 real Python stdlib BPE)
  with FIXED token/FLOP budgets to test honestly whether NEXUS's advantage widens, holds,
  or narrows with scale!
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture
from rung1.baselines_2026.gated_deltanet import create_model as mk_gd
from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
from rung1.bpe_tokenizer import FastByteBPE
from rung1.nexus_chunkwise import create_hybrid_model as mk_h3
from rung1.nexus_chunkwise import create_model as mk_n3
from rung1.test3_real_python import _eval_lm_bpb, _load_real_python_streams


def benchmark_chunkwise_vs_sequential() -> list[dict]:
    """Compare forward+backward throughput of chunkwise-parallel WY matmul vs sequential token loop."""
    device = torch.device("cpu")
    cfg = ArchConfig(vocab_size=4096, d_model=128, max_params=3_000_000, extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 16})
    model = mk_n3(cfg).to(device)
    rows = []
    for L in (128, 256, 512):
        B = 4
        x = torch.randint(1, 4096, (B, L), device=device)
        y = torch.randint(1, 4096, (B, L), device=device)

        # Warmup chunkwise
        lg, _, _ = model.forward_sequence(x)
        F.cross_entropy(lg.reshape(-1, 4096), y.reshape(-1)).backward()
        model.zero_grad(set_to_none=True)

        # Timed chunkwise-parallel fwd+bwd (3 reps)
        t0 = time.perf_counter()
        for _ in range(3):
            lg, _, _ = model.forward_sequence(x)
            F.cross_entropy(lg.reshape(-1, 4096), y.reshape(-1)).backward()
            model.zero_grad(set_to_none=True)
        t_chunk = (time.perf_counter() - t0) / 3.0

        # Timed sequential Python loop fwd+bwd (1 rep)
        t0 = time.perf_counter()
        st = model.init_state(B, device)
        outs = []
        for t in range(L):
            lt, st, _ = model.step(x[:, t], st)
            outs.append(lt)
        lg_s = torch.stack(outs, dim=1)
        F.cross_entropy(lg_s.reshape(-1, 4096), y.reshape(-1)).backward()
        model.zero_grad(set_to_none=True)
        t_seq = time.perf_counter() - t0

        speedup = t_seq / max(t_chunk, 1e-6)
        row = {
            "seq_len": L,
            "chunkwise_ms": round(t_chunk * 1000.0, 2),
            "sequential_ms": round(t_seq * 1000.0, 2),
            "chunkwise_tok_per_s": round((B * L) / t_chunk, 1),
            "sequential_tok_per_s": round((B * L) / t_seq, 1),
            "speedup_x": round(speedup, 2),
        }
        rows.append(row)
        print(
            f"[Test5A-Chunkwise] L={L:3d} | chunkwise={row['chunkwise_ms']:6.1f}ms ({row['chunkwise_tok_per_s']:7.0f} tok/s) "
            f"vs seq={row['sequential_ms']:7.1f}ms ({row['sequential_tok_per_s']:6.0f} tok/s) -> {speedup:.2f}x SPEEDUP"
        )
    return rows


def estimate_step_flops(model: BaseArchitecture, B: int, L: int) -> float:
    """Analytical FLOPs for one forward+backward step (~6 * N_non_emb * B * L + seq-mixing FLOPs)."""
    non_emb_params = model.count_parameters() - model.tok_emb.weight.numel()
    # Standard 6*N*tokens for linear layers (2 fwd + 4 bwd)
    flops = 6.0 * non_emb_params * B * L
    # Add attention O(L^2 * d) or DeltaNet O(L * C * dk) mixing FLOPs per layer
    if hasattr(model, "block_types"):
        for btype in model.block_types:
            if btype == "attn":
                flops += 6.0 * 2.0 * B * L * L * model.d
            else:
                flops += 6.0 * 2.0 * B * L * 16 * model.d
    elif "Transformer" in model.name:
        flops += len(model.blocks) * 6.0 * 2.0 * B * L * L * model.d
    else:
        flops += len(model.blocks) * 6.0 * 2.0 * B * L * 16 * model.d
    return flops


def run_scaling_slopes(seed: int = 42) -> list[dict]:
    device = torch.device("cpu")
    tok = FastByteBPE.train_or_load(vocab_size=4096)
    tr_stream, va_stream, bpt = _load_real_python_streams(tok)

    # 3 parameter scales (matched across all 4 model families, vocab=4,096!)
    # Note: with vocab=4096, embedding alone is 4096*d; non-emb params scale ~10x across S -> M -> L!
    scales = [
        ("S_~380K", {"d": 64, "n_layers": 4, "n_heads": 4, "d_k": 16, "d_v": 16, "steps": 90, "bs": 16, "lr": 5e-3}),
        ("M_~1.0M", {"d": 128, "n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "steps": 90, "bs": 12, "lr": 3.5e-3}),
        ("L_~2.8M", {"d": 192, "n_layers": 6, "n_heads": 6, "d_k": 24, "d_v": 32, "steps": 75, "bs": 8, "lr": 2.5e-3}),
    ]

    families = [
        ("Transformer-2026", mk_tf, False),
        ("Gated-DeltaNet-2026", mk_gd, False),
        ("NEXUS-3-Pure", mk_n3, False),
        ("NEXUS-3-Hybrid-3:1", mk_h3, True),
    ]

    L = 128
    max_s = tr_stream.size(0) - L - 2
    rows = []

    for scale_lbl, sc in scales:
        # Use identical deterministic batch stream across all 4 families at each scale!
        rng = random.Random(seed + hash(scale_lbl) % 1000)
        batches = []
        for _ in range(sc["steps"]):
            starts = [rng.randrange(max_s) for _ in range(sc["bs"])]
            xb = torch.stack([tr_stream[s : s + L] for s in starts])
            yb = torch.stack([tr_stream[s + 1 : s + L + 1] for s in starts])
            batches.append((xb, yb))

        for fam_name, mk_fn, is_hyb in families:
            torch.manual_seed(seed)
            cfg = ArchConfig(
                vocab_size=4096,
                d_model=sc["d"],
                max_params=10_000_000,
                seed=seed,
                extra={
                    "n_layers": sc["n_layers"],
                    "n_heads": sc["n_heads"],
                    "d_k": sc["d_k"],
                    "d_v": sc["d_v"],
                    "chunk_size": 16,
                    "hybrid": is_hyb,
                },
            )
            model = mk_fn(cfg).to(device)
            params = model.count_parameters()
            non_emb = params - model.tok_emb.weight.numel()
            opt = torch.optim.AdamW(model.parameters(), lr=sc["lr"], weight_decay=1e-2)
            model.train()
            ones_mask = torch.ones((sc["bs"], L), device=device)

            t0 = time.perf_counter()
            for xb, yb in batches:
                model.train_batch(xb.to(device), yb.to(device), ones_mask, opt)
            wall_s = time.perf_counter() - t0

            total_flops = estimate_step_flops(model, sc["bs"], L) * sc["steps"]
            bpb_128 = _eval_lm_bpb(model, va_stream, 128, bpt, device, n_batches=10, batch_size=8)
            bpb_384 = _eval_lm_bpb(model, va_stream, 384, bpt, device, n_batches=5, batch_size=4)

            row = {
                "scale": scale_lbl,
                "model": fam_name,
                "params": params,
                "non_emb_params": non_emb,
                "steps": sc["steps"],
                "tokens_seen": sc["steps"] * sc["bs"] * L,
                "train_flops_giga": round(total_flops / 1e9, 3),
                "train_wall_s": round(wall_s, 2),
                "val_bpb_L128": round(bpb_128, 4),
                "val_bpb_L384_ood": round(bpb_384, 4),
            }
            rows.append(row)
            print(
                f"[Test5B-Scale] {scale_lbl:8s} | {fam_name:20s} | P={params/1e6:.2f}M (nonEmb={non_emb/1e6:.2f}M) | "
                f"GFLOPs={row['train_flops_giga']:7.2f} | wall={wall_s:5.1f}s | bpb128={bpb_128:.4f} | bpb384={bpb_384:.4f}"
            )
    return rows


def main():
    speed = benchmark_chunkwise_vs_sequential()
    slopes = run_scaling_slopes()
    Path("rung1/test5_scaling_results.json").write_text(
        json.dumps({"chunkwise_speedup": speed, "scaling_slopes": slopes}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
