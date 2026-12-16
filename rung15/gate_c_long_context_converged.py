"""Rung 1.5 Gate C: Converged Real-Python LM (368K Tokens, Cosine LR) + 16x Long-Context Extrapolation.

Trains all 4 matched ~1.35M architectures on the EXACT SAME real Python stdlib 4K BPE stream
with linear warmup + cosine LR decay (240 steps x BS=12 x L=128 = 368,640 tokens), then
evaluates held-out real Python `val_bpb`, inference latency, and state/KV memory across:
  L = 128 (1x), L = 512 (4x), L = 1,024 (8x), and L = 2,048 (16x extrapolation!)
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from bench.profiler import _estimate_state_bytes
from bench.protocol import ArchConfig, BaseArchitecture
from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test3_real_python import _load_real_python_streams
from rung1.test5_chunkwise_scaling import estimate_step_flops
from rung15.models import create_gdn_hybrid, create_nexus4_hybrid, create_nexus4_pure


def _eval_bpb_and_speed(
    model: BaseArchitecture,
    stream: torch.Tensor,
    seq_len: int,
    bpt: float,
    device: torch.device,
    n_seqs: int = 8,
) -> tuple[float, float, int]:
    model.eval()
    max_s = stream.size(0) - seq_len - 2
    stride = max(1, max_s // n_seqs)
    xs = [stream[(i * stride) % max_s : (i * stride) % max_s + seq_len] for i in range(n_seqs)]
    ys = [stream[(i * stride) % max_s + 1 : (i * stride) % max_s + seq_len + 1] for i in range(n_seqs)]

    total_nll = 0.0
    total_toks = 0
    state_bytes = 0
    bs = 4 if seq_len <= 512 else 1

    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, n_seqs, bs):
            xb = torch.stack(xs[i : i + bs]).to(device)
            yb = torch.stack(ys[i : i + bs]).to(device)
            lg, st, _ = model.forward_sequence(xb)
            if i == 0:
                state_bytes = _estimate_state_bytes(st) // bs
            nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), reduction="sum")
            total_nll += float(nll.item())
            total_toks += xb.numel()
    ms_per_seq = (time.perf_counter() - t0) * 1000.0 / n_seqs
    bpb = ((total_nll / max(total_toks, 1)) / math.log(2.0)) / bpt
    return bpb, ms_per_seq, state_bytes


def run_gate_c(n_steps: int = 240, bs: int = 12, train_L: int = 128, seed: int = 42) -> list[dict]:
    device = torch.device("cpu")
    tok = FastByteBPE.train_or_load(vocab_size=4096)
    tr_stream, va_stream, bpt = _load_real_python_streams(tok)

    # Identical deterministic batch stream across all 4 models!
    rng = random.Random(seed + 777)
    max_s = tr_stream.size(0) - train_L - 2
    batches = []
    for _ in range(n_steps):
        starts = [rng.randrange(max_s) for _ in range(bs)]
        xb = torch.stack([tr_stream[s : s + train_L] for s in starts])
        yb = torch.stack([tr_stream[s + 1 : s + train_L + 1] for s in starts])
        batches.append((xb, yb))

    cfg = lambda extra: ArchConfig(vocab_size=4096, d_model=128, max_params=3_000_000, seed=seed, extra=extra)
    specs: list[tuple[str, Callable[[], BaseArchitecture]]] = [
        ("Transformer-2026 (NoPE)", lambda: mk_tf(cfg({"n_layers": 4, "n_heads": 4}))),
        ("GDN-Hybrid-2026 (3:1)", lambda: create_gdn_hybrid(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32}))),
        ("NEXUS-4-Pure (O(1))", lambda: create_nexus4_pure(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32}))),
        ("NEXUS-4-Hybrid (3:1)", lambda: create_nexus4_hybrid(cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32}))),
    ]

    eval_lens = [128, 512, 1024, 2048]
    ones_mask = torch.ones((bs, train_L), device=device)
    max_lr = 4e-3
    min_lr = 4e-4
    warmup = 20

    results = []
    for name, factory in specs:
        torch.manual_seed(seed)
        model = factory().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=1e-2)
        model.train()

        t0 = time.perf_counter()
        for step_i, (xb, yb) in enumerate(batches):
            if step_i < warmup:
                lr = max_lr * (step_i + 1) / warmup
            else:
                prog = (step_i - warmup) / max(1, n_steps - warmup)
                lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr
            model.train_batch(xb.to(device), yb.to(device), ones_mask, opt)
        wall_s = time.perf_counter() - t0
        gflops = estimate_step_flops(model, bs, train_L) * n_steps / 1e9

        bpb_map, ms_map, state_kb_map = {}, {}, {}
        for L_ev in eval_lens:
            n_q = 8 if L_ev <= 1024 else 4
            bpb, ms, sbytes = _eval_bpb_and_speed(model, va_stream, L_ev, bpt, device, n_seqs=n_q)
            bpb_map[str(L_ev)] = round(bpb, 4)
            ms_map[str(L_ev)] = round(ms, 1)
            state_kb_map[str(L_ev)] = round(sbytes / 1024.0, 1)

        row = {
            "model": name,
            "params": model.count_parameters(),
            "tokens_seen": n_steps * bs * train_L,
            "train_gflops": round(gflops, 2),
            "train_wall_s": round(wall_s, 1),
            "bpb_by_L": bpb_map,
            "ms_per_seq_by_L": ms_map,
            "state_kb_per_seq_by_L": state_kb_map,
        }
        results.append(row)
        bpb_str = " | ".join(f"L{L}:{bpb_map[str(L)]:.3f}" for L in eval_lens)
        print(
            f"[GateC-LongCtx] {name:23s} | {gflops:6.1f} GF | wall={wall_s:4.1f}s | {bpb_str} | "
            f"State@2048={state_kb_map['2048']:6.1f} KB"
        )

    Path("rung15/gate_c_results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    run_gate_c()
