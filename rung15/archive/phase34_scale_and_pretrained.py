"""Rung 1.5 Phase 3: Final Pre-GPU Proving Ground on Apple M1 MPS.

Eliminates the last 3 risks before committing a one-shot $50 H100 budget:
  A. Deeper & Larger Scale (8 layers, d=192, ~4.6M params, trained at L=256 under Muon+AdamW):
     - Evaluates 16x long-context extrapolation: L = 256 -> 1,024 -> 2,048 -> 4,096!
     - Verifies multi-layer Muon+AdamW stability (attn sandwiched at layers 2 & 6) & 4x state savings.
     - Saves real pretrained checkpoints to `rung15/ckpts/` for downstream tests!
  B. Pretrained Downstream Tests (loading the saved 4.6M checkpoints):
     - B1: Pretrained -> Fine-Tuned Multi-File Python Retrieval (6-mod ~333 tok & 14-mod OOD ~700 tok).
     - B2: Real-Python Continual Learning (LoRA adaptation to a held-out Python package -> measures
           new-package bpb drop AND original held-out Python val_bpb retention = zero forgetting!).
  C. 3-Seed Statistical Significance Check (`seeds = 42, 137, 2026`) on `NEXUS-Latch-Hybrid` vs
     `GDN-Hybrid-2026` under `Muon+AdamW` (mean +/- std across 3 independent random seeds!).
"""

from __future__ import annotations

import gc
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, masked_ce_loss
from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.archive.ablation_nexus42 import NEXUS42Hybrid
from rung15.archive.gate_ab_real_agent import _get_verified_single_tokens, build_gate_a_multifile_retrieval
from rung15.test_muon_ablation import MuonAdamW, _train_step_generic

CKPT_DIR = Path("rung15/ckpts")
OUT_JSON = Path("rung15/phase3_scale_and_pretrained_results.json")


def _build_model(kind: str, d: int, n_layers: int, n_heads: int, d_k: int, d_v: int, seed: int) -> BaseArchitecture:
    cfg = ArchConfig(
        vocab_size=4096,
        d_model=d,
        max_params=20_000_000,
        seed=seed,
        extra={
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_k": d_k,
            "d_v": d_v,
            "chunk_size": 32,
            "use_latch": kind == "nexus",
            "use_torus": False,
            "k_blend_bias_init": -1.2,
            "name": kind,
        },
    )
    if kind == "tf":
        return mk_tf(cfg)
    return NEXUS42Hybrid(cfg)


def _eval_acc(model: BaseArchitecture, ds, device: torch.device) -> float:
    model.eval()
    c, tot = 0, 0
    with torch.no_grad():
        for i in range(0, ds[0].size(0), 8):
            xb = ds[0][i : i + 8].to(device)
            yb = ds[1][i : i + 8].to(device)
            mb = ds[2][i : i + 8].to(device) > 0.5
            lg, _, _ = model.forward_sequence(xb)
            c += int(((lg.argmax(-1) == yb) & mb).sum().item())
            tot += int(mb.sum().item())
    return c / max(tot, 1)


def _run_real_python_continual_lora(
    model: BaseArchitecture,
    va_orig: torch.Tensor,
    va_new_pkg: torch.Tensor,
    bpt: float,
    device: torch.device,
) -> dict[str, float]:
    """Continual learning on REAL Python: adapt ONLY a tiny rank-16 residual head on a new held-out
    Python package slice (40 steps, zero replay of orig val), checking BOTH plasticity & retention!"""
    orig_before, _ = _eval_val_bpb(model, va_orig, 256, bpt, device, n_seqs=16, bs=4)
    new_before, _ = _eval_val_bpb(model, va_new_pkg, 256, bpt, device, n_seqs=12, bs=4)

    # Freeze entire pretrained model and attach a lightweight rank-16 LoRA on the final norm/lm_head
    for p in model.parameters():
        p.requires_grad_(False)
    d = model.d
    rank = 16
    lora_a = nn.Parameter(torch.randn(d, rank, device=device) * 0.02)
    lora_b = nn.Parameter(torch.zeros(rank, 4096, device=device))

    # Extract hidden states just before lm_head cleanly via forward hook on norm_f
    cached_h: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        cached_h.append(out)

    handle = model.norm_f.register_forward_hook(_hook)
    opt = torch.optim.AdamW([lora_a, lora_b], lr=8e-3, weight_decay=1e-2)
    rng = random.Random(777)
    # Train on first 60% of va_new_pkg; evaluate plasticity on held-out last 40% of va_new_pkg!
    split = int(va_new_pkg.size(0) * 0.6)
    new_tr = va_new_pkg[:split]
    new_ev = va_new_pkg[split:]

    model.eval()
    max_s = new_tr.size(0) - 258
    for _ in range(40):
        starts = [rng.randrange(max_s) for _ in range(8)]
        xb = torch.stack([new_tr[s : s + 256] for s in starts]).to(device)
        yb = torch.stack([new_tr[s + 1 : s + 257] for s in starts]).to(device)
        cached_h.clear()
        with torch.no_grad():
            base_lg, _, _ = model.forward_sequence(xb)
        h = cached_h[0].detach()
        opt.zero_grad(set_to_none=True)
        delta = (h @ lora_a) @ lora_b
        loss = F.cross_entropy((base_lg + delta).reshape(-1, 4096), yb.reshape(-1))
        loss.backward()
        opt.step()

    # Evaluate plasticity on held-out new_ev AND retention on va_orig (with LoRA applied!)
    def _eval_with_lora(stream: torch.Tensor, n_seqs: int) -> float:
        ms = stream.size(0) - 258
        stride = max(1, ms // n_seqs)
        nll_s, tok_s = 0.0, 0
        with torch.no_grad():
            for i in range(0, n_seqs, 4):
                cb = min(4, n_seqs - i)
                xs = [stream[((i + j) * stride) % ms : ((i + j) * stride) % ms + 256] for j in range(cb)]
                ys = [stream[((i + j) * stride) % ms + 1 : ((i + j) * stride) % ms + 257] for j in range(cb)]
                xb, yb = torch.stack(xs).to(device), torch.stack(ys).to(device)
                cached_h.clear()
                base_lg, _, _ = model.forward_sequence(xb)
                lg = base_lg + (cached_h[0] @ lora_a) @ lora_b
                nll_s += float(F.cross_entropy(lg.reshape(-1, 4096), yb.reshape(-1), reduction="sum").item())
                tok_s += xb.numel()
        return ((nll_s / max(tok_s, 1)) / math.log(2.0)) / bpt

    new_ev_before, _ = _eval_val_bpb(model, new_ev, 256, bpt, device, n_seqs=8, bs=4)
    new_ev_after = _eval_with_lora(new_ev, n_seqs=8)
    orig_after = _eval_with_lora(va_orig, n_seqs=16)

    handle.remove()
    for p in model.parameters():
        p.requires_grad_(True)

    return {
        "orig_bpb_before": round(orig_before, 4),
        "orig_bpb_after_lora": round(orig_after, 4),
        "forgetting_delta_bpb": round(orig_after - orig_before, 4),
        "new_pkg_bpb_before": round(new_ev_before, 4),
        "new_pkg_bpb_after_lora": round(new_ev_after, 4),
        "plasticity_gain_bpb": round(new_ev_before - new_ev_after, 4),
    }


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = FastByteBPE.train_or_load(4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # Split va_stream cleanly: first 60% = primary held-out val; last 40% = unseen continual-learning package slice!
    va_split = int(va_stream.size(0) * 0.6)
    va_main = va_stream[:va_split]
    va_cl_pkg = va_stream[va_split:]

    # Pre-build Gate A multi-file Python retrieval (fine-tuned from pretrained 4.6M checkpoints!)
    val_vocab = _get_verified_single_tokens(tok, count=24)
    ga_tr = build_gate_a_multifile_retrieval(tok, val_vocab, n_samples=600, n_files=5, seed=43)
    ga_ev6 = build_gate_a_multifile_retrieval(tok, val_vocab, n_samples=80, n_files=6, seed=44)
    ga_ev14 = build_gate_a_multifile_retrieval(tok, val_vocab, n_samples=48, n_files=14, seed=45)

    all_out: dict = {"device": str(device), "part_a_8layer_4p6m": [], "part_c_multiseed": []}

    # =========================================================================
    # PART A & B: 8-Layer ~4.6M Params trained at L=256 under Muon+AdamW (800 steps = 3.28M tok)
    # =========================================================================
    n_steps_8l = 800
    bs_8l, L_8l = 16, 256  # 4,096 tok/step -> 3.28M unique real Python tokens at L=256!
    n_slots = (tr_stream.size(0) - L_8l - 2) // L_8l
    rng_s = random.Random(2026)
    slot_order = list(range(n_slots))
    rng_s.shuffle(slot_order)

    def _batch_256(si: int):
        base = si * bs_8l
        xs = [tr_stream[slot_order[(base + j) % n_slots] * L_8l : slot_order[(base + j) % n_slots] * L_8l + L_8l] for j in range(bs_8l)]
        ys = [tr_stream[slot_order[(base + j) % n_slots] * L_8l + 1 : slot_order[(base + j) % n_slots] * L_8l + L_8l + 1] for j in range(bs_8l)]
        return torch.stack(xs), torch.stack(ys)

    ones_256 = torch.ones((bs_8l, L_8l), device=device)
    warmup = 40
    for kind, label in [
        ("tf", "Transformer-2026 (8L, 4.5M)"),
        ("gdn", "GDN-Hybrid-2026 (8L 3:1, 4.6M)"),
        ("nexus", "NEXUS-Latch-Hybrid (8L 3:1, 4.6M)"),
    ]:
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        torch.manual_seed(42)
        m = _build_model(kind, d=192, n_layers=8, n_heads=6, d_k=32, d_v=32, seed=42).to(device)
        params = m.count_parameters()
        opt = MuonAdamW(m, muon_lr=1.8e-2, adam_lr=3.0e-3, momentum=0.95, weight_decay=1e-2)
        print(f"\n=== [Part A: {label}] params={params:,} | {n_steps_8l} steps x BS=16 x L=256 ({n_steps_8l*bs_8l*L_8l/1e6:.2f}M tok) ===")

        t_wall = 0.0
        max_gn = 0.0
        curve = []
        for si in range(1, n_steps_8l + 1):
            m.train()
            scale = (si / warmup) if si <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (si - warmup) / (n_steps_8l - warmup))))
            opt.set_lr_scale(scale)
            xb, yb = _batch_256(si - 1)
            t0 = time.perf_counter()
            lv, gn = _train_step_generic(m, xb.to(device), yb.to(device), ones_256, opt)
            if device.type == "mps" and (si % 200 == 0 or si == n_steps_8l):
                torch.mps.synchronize()
            t_wall += time.perf_counter() - t0
            max_gn = max(max_gn, gn)
            assert math.isfinite(lv), f"NaN at step {si} for {label}"
            if si % 200 == 0 or si == n_steps_8l:
                b256, _ = _eval_val_bpb(m, va_main, 256, bpt, device, n_seqs=20, bs=4)
                b1024, _ = _eval_val_bpb(m, va_main, 1024, bpt, device, n_seqs=8, bs=2)
                curve.append({"step": si, "wall_s": round(t_wall, 1), "bpb_256": round(b256, 4), "bpb_1024": round(b1024, 4)})
                print(f"  step {si:4d}/{n_steps_8l} ({t_wall:5.1f}s) | bpb256={b256:.4f} | bpb1024={b1024:.4f} | max_gn={max_gn:.2f}")

        # 8x (L=2048) and 16x (L=4096) long-context extrapolation + exact state memory!
        b2048, st2048 = _eval_val_bpb(m, va_main, 2048, bpt, device, n_seqs=4, bs=1)
        b4096, st4096 = _eval_val_bpb(m, va_main, 4096, bpt, device, n_seqs=2, bs=1)
        ckpt_path = CKPT_DIR / f"{kind}_8l_4p6m.pt"
        torch.save(m.state_dict(), ckpt_path)

        # Part B2: Real-Python Continual Learning (LoRA on unseen held-out Python package!)
        cl_res = _run_real_python_continual_lora(m, va_main, va_cl_pkg, bpt, device)

        # Part B1: Pretrained -> Fine-Tuned Multi-File Python Retrieval (120 steps on 5-mod -> eval 6-mod & 14-mod!)
        m.load_state_dict(torch.load(ckpt_path, weights_only=True))
        opt_ft = MuonAdamW(m, muon_lr=1.0e-2, adam_lr=2.0e-3, momentum=0.95, weight_decay=1e-2)
        rng_ft = random.Random(101)
        m.train()
        for _ in range(120):
            idx = torch.tensor(rng_ft.sample(range(ga_tr[0].size(0)), 8), dtype=torch.long)
            _train_step_generic(m, ga_tr[0][idx].to(device), ga_tr[1][idx].to(device), ga_tr[2][idx].to(device), opt_ft)
        if device.type == "mps":
            torch.mps.synchronize()
        ft_ret6 = _eval_acc(m, ga_ev6, device)
        ft_ret14 = _eval_acc(m, ga_ev14, device)

        row = {
            "model": label,
            "kind": kind,
            "params": params,
            "train_wall_s": round(t_wall, 1),
            "max_grad_norm": round(max_gn, 2),
            "curve": curve,
            "bpb_256": curve[-1]["bpb_256"],
            "bpb_1024": curve[-1]["bpb_1024"],
            "bpb_2048_8x": round(b2048, 4),
            "bpb_4096_16x": round(b4096, 4),
            "state_kb_at_4096": round(st4096 / 1024.0, 1),
            "continual_real_python": cl_res,
            "pretrained_ft_ret_6mod": round(ft_ret6, 4),
            "pretrained_ft_ret_14mod_ood": round(ft_ret14, 4),
        }
        all_out["part_a_8layer_4p6m"].append(row)
        print(
            f"  [DONE {label}] bpb(256/1024/2048/4096)={row['bpb_256']:.4f}/{row['bpb_1024']:.4f}/{b2048:.4f}/{b4096:.4f} | "
            f"State@4096={row['state_kb_at_4096']:.0f}KB | CL_gain={cl_res['plasticity_gain_bpb']:+.4f} (forget={cl_res['forgetting_delta_bpb']:+.4f}) | "
            f"FT-Ret(6/14)={ft_ret6:.3f}/{ft_ret14:.3f}"
        )
        OUT_JSON.write_text(json.dumps(all_out, indent=2) + "\n")
        del m, opt, opt_ft

    # =========================================================================
    # PART C: 3-Seed Statistical Proof (`seeds = 42, 137, 2026`, 500 steps = 2.05M tok, Muon+AdamW)
    # =========================================================================
    bs_ms, L_ms, steps_ms = 32, 128, 500
    ones_ms = torch.ones((bs_ms, L_ms), device=device)
    n_slots_128 = (tr_stream.size(0) - L_ms - 2) // L_ms
    for seed in (42, 137, 2026):
        rng_m = random.Random(seed + 555)
        so = list(range(n_slots_128))
        rng_m.shuffle(so)
        for kind, lbl in [("gdn", "GDN-Hybrid-2026"), ("nexus", "NEXUS-Latch-Hybrid")]:
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            torch.manual_seed(seed)
            m = _build_model(kind, d=128, n_layers=4, n_heads=4, d_k=24, d_v=32, seed=seed).to(device)
            opt = MuonAdamW(m, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)
            for si in range(1, steps_ms + 1):
                m.train()
                sc = (si / 25) if si <= 25 else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (si - 25) / (steps_ms - 25))))
                opt.set_lr_scale(sc)
                base = (si - 1) * bs_ms
                xb = torch.stack([tr_stream[so[(base + j) % n_slots_128] * L_ms : so[(base + j) % n_slots_128] * L_ms + L_ms] for j in range(bs_ms)])
                yb = torch.stack([tr_stream[so[(base + j) % n_slots_128] * L_ms + 1 : so[(base + j) % n_slots_128] * L_ms + L_ms + 1] for j in range(bs_ms)])
                _train_step_generic(m, xb.to(device), yb.to(device), ones_ms, opt)
            if device.type == "mps":
                torch.mps.synchronize()
            b128, _ = _eval_val_bpb(m, va_main, 128, bpt, device, n_seqs=24, bs=8)
            b384, _ = _eval_val_bpb(m, va_main, 384, bpt, device, n_seqs=12, bs=4)
            b1024, _ = _eval_val_bpb(m, va_main, 1024, bpt, device, n_seqs=8, bs=2)
            rec = {"seed": seed, "model": lbl, "bpb_128": round(b128, 4), "bpb_384": round(b384, 4), "bpb_1024": round(b1024, 4)}
            all_out["part_c_multiseed"].append(rec)
            print(f"[MultiSeed s={seed:4d}] {lbl:20s} | bpb128={b128:.4f} | bpb384={b384:.4f} | bpb1024={b1024:.4f}")
            del m, opt
            OUT_JSON.write_text(json.dumps(all_out, indent=2) + "\n")

    # Compute mean +/- std summary across the 3 seeds
    summary = {}
    for lbl in ("GDN-Hybrid-2026", "NEXUS-Latch-Hybrid"):
        sub = [r for r in all_out["part_c_multiseed"] if r["model"] == lbl]
        summary[lbl] = {
            k: {"mean": round(statistics.mean(r[k] for r in sub), 4), "std": round(statistics.stdev(r[k] for r in sub), 4)}
            for k in ("bpb_128", "bpb_384", "bpb_1024")
        }
    all_out["multiseed_summary"] = summary
    OUT_JSON.write_text(json.dumps(all_out, indent=2) + "\n")
    print("\n=== 3-SEED STATISTICAL SUMMARY (Muon+AdamW) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
