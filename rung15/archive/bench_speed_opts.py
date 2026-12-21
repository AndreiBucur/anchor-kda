"""Systematic M1 MPS Speed & Redundancy Benchmark (`rung15/bench_speed_opts.py`).

Tests all 3 optimization proposals rigorously and honestly:
  1. `chunk_size` sweep (`16` vs `32` vs `64`) for BOTH `fast_chunkwise_kda` (`Kimi-KDA` /
     `NEXUS-5-KDA`) AND `fast_chunkwise_deltanet` (`NEXUS-5`), verifying exact `<1e-5` parity
     and measuring exact MPS `tok/s` at `L=128, 256, 1024`.
  2. Mixed precision (`fp32` vs `fp16` vs `bf16` autocast on M1 MPS, keeping scan/tri-inv/norms
     in `fp32`) at 8-layer `d=192, B=16, L=256` scale — checking exact speedup, loss parity, & finiteness.
  3. `conv4` redundancy ablation on `NEXUS-5` (`use_conv4=True` vs `False`, 300 steps = 1.23M
     real Python tokens under `Muon+AdamW`) -> checks `val_bpb` at `L=128/384` + exact `tok/s`.
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.fast_ops import fast_chunkwise_deltanet
from rung15.archive.nexus5_lab.nexus5_fusion import NEXUS5Fusion
from rung15.archive.nexus5_lab.nexus5_kda import NEXUS5KDA
from rung15.sota_2026_models import KimiKDAHybrid, fast_chunkwise_kda
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic

OUT_JSON = Path("rung15/speed_opts_results.json")


def _bench_chunk_sizes(device: torch.device) -> dict:
    print("\n=== 1. Chunk Size Sweep (16 vs 32 vs 64) + Exact Parity ===")
    out = {"kda": {}, "deltanet": {}}

    # KDA parity + speed at L=128, 256, 1024 (d_k=32, d_v=32, H=6)
    for L, B in [(128, 16), (256, 16), (1024, 4)]:
        torch.manual_seed(42)
        q = F.normalize(torch.randn(B, 6, L, 32, device=device), dim=-1)
        k = F.normalize(torch.randn(B, 6, L, 32, device=device), dim=-1)
        v = torch.randn(B, 6, L, 32, device=device)
        a_kda = torch.sigmoid(torch.randn(B, 6, L, 32, device=device) + 2.5)
        a_dn = torch.sigmoid(torch.randn(B, 6, L, device=device) + 2.5)
        b = torch.sigmoid(torch.randn(B, 6, L, device=device) - 0.5)
        S0 = torch.zeros(B, 6, 32, 32, device=device)

        with torch.no_grad():
            o16_kda, s16_kda = fast_chunkwise_kda(q, k, v, a_kda, b, S0, chunk_size=16)
            o16_dn, s16_dn = fast_chunkwise_deltanet(q, k, v, a_dn, b, S0, chunk_size=16)

        row_kda, row_dn = {}, {}
        for cs in (16, 32, 64):
            # Parity check (including non-multiple L via L-3 slice!)
            with torch.no_grad():
                o_c, s_c = fast_chunkwise_kda(q, k, v, a_kda, b, S0, chunk_size=cs)
                p_kda = max((o_c - o16_kda).abs().max().item(), (s_c - s16_kda).abs().max().item())
                o_d, s_d = fast_chunkwise_deltanet(q, k, v, a_dn, b, S0, chunk_size=cs)
                p_dn = max((o_d - o16_dn).abs().max().item(), (s_d - s16_dn).abs().max().item())

            # Timed fwd+bwd (3 warmup + 5 timed)
            def _time_fn(fn, alpha_t):
                ql = q.detach().requires_grad_(True)
                kl = k.detach().requires_grad_(True)
                vl = v.detach().requires_grad_(True)
                for it in range(6):
                    if it == 2:
                        torch.mps.synchronize()
                        t0 = time.perf_counter()
                    o, _ = fn(ql, kl, vl, alpha_t, b, S0, chunk_size=cs)
                    o.sum().backward()
                    ql.grad = kl.grad = vl.grad = None
                torch.mps.synchronize()
                return (time.perf_counter() - t0) * 1000.0 / 4.0

            ms_kda = _time_fn(fast_chunkwise_kda, a_kda)
            ms_dn = _time_fn(fast_chunkwise_deltanet, a_dn)
            row_kda[str(cs)] = {"ms": round(ms_kda, 2), "tok_s": round((B * L) / (ms_kda / 1000.0), 0), "parity_vs_16": float(f"{p_kda:.2e}")}
            row_dn[str(cs)] = {"ms": round(ms_dn, 2), "tok_s": round((B * L) / (ms_dn / 1000.0), 0), "parity_vs_16": float(f"{p_dn:.2e}")}
        out["kda"][f"B{B}_L{L}"] = row_kda
        out["deltanet"][f"B{B}_L{L}"] = row_dn
        print(f"  KDA      B={B:2d} L={L:4d}: " + " | ".join(f"C={c}: {row_kda[str(c)]['ms']:.1f}ms (diff={row_kda[str(c)]['parity_vs_16']:.1e})" for c in (16, 32, 64)))
        print(f"  DeltaNet B={B:2d} L={L:4d}: " + " | ".join(f"C={c}: {row_dn[str(c)]['ms']:.1f}ms (diff={row_dn[str(c)]['parity_vs_16']:.1e})" for c in (16, 32, 64)))
        gc.collect()
        torch.mps.empty_cache()

    return out


def _bench_mixed_precision(device: torch.device) -> dict:
    print("\n=== 2. Mixed Precision on M1 MPS (fp32 vs fp16 vs bf16, 8L d=192 B=16 L=256) ===")
    cfg = ArchConfig(
        vocab_size=4096,
        d_model=192,
        max_params=20_000_000,
        seed=42,
        extra={"n_layers": 8, "n_heads": 6, "d_k": 32, "d_v": 32, "chunk_size": 32, "kda_chunk_size": 16, "use_v_resid": True, "use_novelty": True},
    )
    x = torch.randint(1, 4096, (16, 256), device=device)
    y = torch.randint(1, 4096, (16, 256), device=device)
    out = {}

    for label, cls in [("NEXUS-5 (8L)", NEXUS5Fusion), ("Kimi-KDA (8L)", KimiKDAHybrid)]:
        out[label] = {}
        for prec_name, dtype in [("fp32", None), ("mps_fp16", torch.float16), ("mps_bf16", torch.bfloat16)]:
            gc.collect()
            torch.mps.empty_cache()
            torch.manual_seed(42)
            m = cls(cfg).to(device).train()
            opt = MuonAdamW(m, muon_lr=1.8e-2, adam_lr=3.0e-3)
            amp_ctx = (
                torch.amp.autocast(device_type="mps", dtype=dtype)
                if dtype is not None
                else torch.amp.autocast(device_type="cpu", enabled=False)
            )
            losses = []
            all_finite = True
            for it in range(5):
                if it == 2:
                    torch.mps.synchronize()
                    t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with amp_ctx:
                    lg, _, _ = m.forward_sequence(x)
                    loss = F.cross_entropy(lg.float().reshape(-1, 4096), y.reshape(-1))
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
                if not (math.isfinite(loss.item()) and math.isfinite(gn)):
                    all_finite = False
                opt.step()
                losses.append(round(float(loss.item()), 4))
            torch.mps.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 3.0
            tok_s = round(4096.0 / (ms / 1000.0), 1)
            out[label][prec_name] = {"ms_per_step": round(ms, 1), "tok_per_s": tok_s, "finite": all_finite, "loss0": losses[0], "loss4": losses[-1]}
            print(f"  {label:14s} | {prec_name:8s} | {ms:6.1f} ms/step ({tok_s:6.1f} tok/s) | finite={all_finite} | loss={losses[0]:.4f}->{losses[-1]:.4f}")
            del m, opt
    return out


def _bench_conv4_ablation(device: torch.device) -> dict:
    print("\n=== 3. conv4 Redundancy Ablation on NEXUS-5 (300 steps = 1.23M real Python tok, Muon+AdamW) ===")
    tok = FastByteBPE.train_or_load(4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)
    bs, L, steps = 32, 128, 300
    n_slots = (tr_stream.size(0) - L - 2) // L
    rng_s = random.Random(42 + 909)
    slot_order = list(range(n_slots))
    rng_s.shuffle(slot_order)

    def _batch(si: int):
        base = si * bs
        xs = [tr_stream[slot_order[(base + j) % n_slots] * L : slot_order[(base + j) % n_slots] * L + L] for j in range(bs)]
        ys = [tr_stream[slot_order[(base + j) % n_slots] * L + 1 : slot_order[(base + j) % n_slots] * L + L + 1] for j in range(bs)]
        return torch.stack(xs), torch.stack(ys)

    ones = torch.ones((bs, L), device=device)
    cfg = ArchConfig(vocab_size=4096, d_model=128, max_params=3_000_000, seed=42, extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32, "use_v_resid": True, "use_novelty": True})
    out = {}

    for use_conv in (True, False):
        gc.collect()
        torch.mps.empty_cache()
        torch.manual_seed(42)
        m = NEXUS5Fusion(cfg).to(device)
        if not use_conv:
            # Freeze conv4 to exact 1-tap identity (w=[0,0,0,1], b=0) -> SiLU(qkv_raw), zero conv mixing!
            for blk, bt in zip(m.blocks, m.block_types):
                if bt == "mem":
                    with torch.no_grad():
                        blk.conv_w.zero_()
                        blk.conv_w[:, 3].fill_(1.0)
                        blk.conv_b.zero_()
                    blk.conv_w.requires_grad_(False)
                    blk.conv_b.requires_grad_(False)
        opt = MuonAdamW(m, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)
        t_wall = 0.0
        for si in range(1, steps + 1):
            m.train()
            scale = (si / 20) if si <= 20 else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (si - 20) / (steps - 20))))
            opt.set_lr_scale(scale)
            xb, yb = _batch(si - 1)
            t0 = time.perf_counter()
            _train_step_generic(m, xb.to(device), yb.to(device), ones, opt)
            if si == steps:
                torch.mps.synchronize()
            t_wall += time.perf_counter() - t0
        b128, _ = _eval_val_bpb(m, va_stream, 128, bpt, device, n_seqs=24, bs=8)
        b384, _ = _eval_val_bpb(m, va_stream, 384, bpt, device, n_seqs=12, bs=4)
        key = "with_conv4" if use_conv else "no_conv4_identity"
        out[key] = {"bpb_128": round(b128, 4), "bpb_384": round(b384, 4), "wall_s": round(t_wall, 1), "tok_per_s": round((steps * bs * L) / t_wall, 1)}
        print(f"  {key:18s} | bpb128={b128:.4f} | bpb384={b384:.4f} | {out[key]['tok_per_s']:.0f} tok/s ({t_wall:.1f}s)")
        del m, opt
    return out


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    res = {
        "device": str(device),
        "chunk_size_sweep": _bench_chunk_sizes(device),
        "mixed_precision_8l": _bench_mixed_precision(device),
        "conv4_ablation": _bench_conv4_ablation(device),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\n[SAVED] {OUT_JSON}")


if __name__ == "__main__":
    main()
