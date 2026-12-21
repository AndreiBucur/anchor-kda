"""Rung 1.5 Muon Investigation (`rung15/test_muon_ablation.py`): Muon vs. AdamW on M1 MPS.

Implements Keller Jordan's 5-step quintic Newton-Schulz Muon optimizer (applied strictly to
2D hidden projection matrices inside transformer/deltanet/nexus blocks) paired with AdamW
for embeddings, lm_head, 1D norms, convs, biases, and low-rank scalar gate projections.

Tests ALL THREE architectures (`Transformer-2026`, `GDN-Hybrid-2026 (3:1)`, `NEXUS-4.2-Hybrid (3:1)`)
under BOTH AdamW and Muon+AdamW on:
  1. 1,000-step (4.10M unique real Python tokens, 1-epoch streaming) convergence curves
     at L=128, 3x OOD L=384, and 8x OOD L=1,024 (measuring exact speedup & crossover!).
  2. Equal-step (220-step) exec()-verified Real Python Bug-Fixing under BOTH AdamW and Muon
     with calibrated `k_blend_bias_init` (testing whether NEXUS-4.2 hits 1.000!).
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from bench.protocol import ArchConfig, BaseArchitecture, masked_ce_loss


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration for orthogonalizing 2D gradient momentum (Keller Jordan Muon).

    Runs in float32 on MPS/CPU for maximum numerical stability (bf16 on H100 CUDA).
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    # Spectral norm upper bound normalization
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(G.dtype)


class MuonAdamW:
    """Hybrid Muon (2D hidden block weights) + AdamW (embeddings, lm_head, 1D params, convs, scalar gates)."""

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 2.0e-2,
        adam_lr: float = 3.5e-3,
        momentum: float = 0.95,
        weight_decay: float = 1e-2,
        ns_steps: int = 5,
    ):
        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        seen: set[int] = set()

        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            # Apply Muon ONLY to 2D hidden linear matrices inside blocks (exclude emb, lm_head, conv_w, gates_proj, ab_proj)
            is_excluded = (
                "emb" in name
                or "lm_head" in name
                or "conv" in name
                or "gates_proj" in name
                or "ab_proj" in name
                or "lora" in name
                or p.ndim != 2
                or min(p.shape) < 16
            )
            if is_excluded:
                adam_params.append(p)
            else:
                muon_params.append(p)

        self.muon_params = muon_params
        self.muon_lr = muon_lr
        self.base_muon_lr = muon_lr
        self.base_adam_lr = adam_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.bufs = [torch.zeros_like(p) for p in muon_params]
        self.adam = torch.optim.AdamW(adam_params, lr=adam_lr, weight_decay=weight_decay, betas=(0.9, 0.95))

    def set_lr_scale(self, scale: float) -> None:
        self.muon_lr = self.base_muon_lr * scale
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_adam_lr * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.adam.step()
        for p, buf in zip(self.muon_params, self.bufs):
            if p.grad is None:
                continue
            g = p.grad
            buf.mul_(self.momentum).add_(g)
            # Nesterov momentum
            g_nesterov = g.add(buf, alpha=self.momentum)
            orth = zeropower_via_newtonschulz5(g_nesterov, steps=self.ns_steps)
            # Aspect-ratio RMS scaling (standard Muon scaling across rectangular matrices)
            rms_scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            if self.weight_decay > 0:
                p.mul_(1.0 - self.muon_lr * self.weight_decay)
            p.add_(orth, alpha=-self.muon_lr * rms_scale)

    def state_dict(self) -> dict:
        import copy

        adam_sd = copy.deepcopy(self.adam.state_dict())
        return {
            "adam": adam_sd,
            "muon_bufs": [b.detach().cpu().clone() for b in self.bufs],
            "muon_lr": float(self.muon_lr),
            "base_muon_lr": float(self.base_muon_lr),
            "base_adam_lr": float(self.base_adam_lr),
        }

    def load_state_dict(self, state: dict) -> None:
        self.adam.load_state_dict(state["adam"])
        saved_bufs = state["muon_bufs"]
        if len(saved_bufs) != len(self.bufs):
            raise ValueError(f"Muon buffer count mismatch: {len(saved_bufs)} != {len(self.bufs)}")
        for dst, src in zip(self.bufs, saved_bufs):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        self.muon_lr = float(state.get("muon_lr", self.muon_lr))
        self.base_muon_lr = float(state.get("base_muon_lr", self.base_muon_lr))
        self.base_adam_lr = float(state.get("base_adam_lr", self.base_adam_lr))


def _train_step_generic(model: BaseArchitecture, xb: torch.Tensor, yb: torch.Tensor, mask: torch.Tensor, opt) -> tuple[float, float]:
    opt.zero_grad(set_to_none=True)
    logits, _, _ = model.forward_sequence(xb, state=None)
    loss = masked_ce_loss(logits, yb, mask)
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    opt.step()
    return float(loss.detach().item()), gnorm


def run_muon_ablation(lm_steps: int = 1000, eval_every: int = 250, bug_steps: int = 220, seed: int = 42):
    from rung1.baselines_2026.transformer_nope_lora import create_model as mk_tf
    from rung1.bpe_tokenizer import FastByteBPE
    from rung1.test3_real_python import (
        _bug_cases_to_tensors,
        _build_real_py_bug_cases,
        _eval_exec_bug_fixes,
    )
    from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
    from rung15.archive.ablation_nexus42 import NEXUS42Hybrid

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = FastByteBPE.train_or_load(4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)

    bs, L = 32, 128
    n_slots = (tr_stream.size(0) - L - 2) // L
    rng_s = random.Random(seed + 909)
    slot_order = list(range(n_slots))
    rng_s.shuffle(slot_order)

    def _lm_batch(step_i: int):
        base = step_i * bs
        xs = [tr_stream[slot_order[(base + j) % n_slots] * L : slot_order[(base + j) % n_slots] * L + L] for j in range(bs)]
        ys = [tr_stream[slot_order[(base + j) % n_slots] * L + 1 : slot_order[(base + j) % n_slots] * L + L + 1] for j in range(bs)]
        return torch.stack(xs), torch.stack(ys)

    bug_tr = _bug_cases_to_tensors(_build_real_py_bug_cases(tok, 700, seed=seed + 10))
    bug_ev = _build_real_py_bug_cases(tok, 140, seed=seed + 11)

    cfg = lambda ex: ArchConfig(vocab_size=4096, d_model=128, max_params=3_000_000, seed=seed, extra=ex)
    arch_specs: list[tuple[str, Callable[[], BaseArchitecture]]] = [
        ("Transformer-2026 (NoPE)", lambda: mk_tf(cfg({"n_layers": 4, "n_heads": 4}))),
        (
            "GDN-Hybrid-2026 (3:1)",
            lambda: NEXUS42Hybrid(
                cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32, "use_latch": False, "use_torus": False, "name": "GDN-Hybrid-2026"})
            ),
        ),
        (
            "NEXUS-Latch-Hybrid (3:1)",
            lambda: NEXUS42Hybrid(
                cfg({"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32, "use_latch": True, "use_torus": False, "k_blend_bias_init": -1.2, "name": "NEXUS-Latch-Hybrid"})
            ),
        ),
    ]

    ones_mask = torch.ones((bs, L), device=device)
    warmup = max(25, lm_steps // 20)
    results = []

    for arch_name, factory in arch_specs:
        for opt_name in ("AdamW", "Muon+AdamW"):
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

            torch.manual_seed(seed)
            m = factory().to(device)
            params = m.count_parameters()
            if opt_name == "AdamW":
                opt = torch.optim.AdamW(m.parameters(), lr=3.5e-3, weight_decay=1e-2, betas=(0.9, 0.95))
            else:
                opt = MuonAdamW(m, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2, ns_steps=5)

            curve = []
            max_gnorm = 0.0
            train_wall = 0.0
            print(f"\n=== [{arch_name} | {opt_name}] params={params:,} | {lm_steps} steps ({lm_steps*bs*L/1e6:.2f}M tok) ===")

            for si in range(1, lm_steps + 1):
                m.train()
                if si <= warmup:
                    scale = si / warmup
                else:
                    prog = (si - warmup) / max(1, lm_steps - warmup)
                    scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

                if opt_name == "AdamW":
                    for pg in opt.param_groups:
                        pg["lr"] = 3.5e-3 * scale
                else:
                    opt.set_lr_scale(scale)

                xb, yb = _lm_batch(si - 1)
                t0 = time.perf_counter()
                loss_v, gn = _train_step_generic(m, xb.to(device), yb.to(device), ones_mask, opt)
                if device.type == "mps" and (si % eval_every == 0 or si == lm_steps):
                    torch.mps.synchronize()
                train_wall += time.perf_counter() - t0
                max_gnorm = max(max_gnorm, gn)
                assert math.isfinite(loss_v), f"NaN/Inf at step {si} for {arch_name} + {opt_name}"

                if si % eval_every == 0 or si == lm_steps:
                    b128, _ = _eval_val_bpb(m, va_stream, 128, bpt, device, n_seqs=32, bs=8)
                    b384, _ = _eval_val_bpb(m, va_stream, 384, bpt, device, n_seqs=16, bs=4)
                    pt = {
                        "step": si,
                        "tokens": si * bs * L,
                        "wall_s": round(train_wall, 1),
                        "bpb_128": round(b128, 4),
                        "bpb_384": round(b384, 4),
                    }
                    curve.append(pt)
                    print(f"  step {si:4d} ({si*bs*L/1e6:4.2f}M tok, {train_wall:5.1f}s) | bpb128={b128:.4f} | bpb384={b384:.4f} | max_gn={max_gnorm:.2f}")

            b1024, _ = _eval_val_bpb(m, va_stream, 1024, bpt, device, n_seqs=8, bs=2)
            del m, opt
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

            # Equal-step (220-step) exec() Python Bug-Fix under the EXACT SAME optimizer!
            torch.manual_seed(seed + 200)
            rng_b = random.Random(seed + 201)
            m_b = factory().to(device)
            if opt_name == "AdamW":
                opt_b = torch.optim.AdamW(m_b.parameters(), lr=3.5e-3, weight_decay=1e-2)
            else:
                opt_b = MuonAdamW(m_b, muon_lr=2.0e-2, adam_lr=3.5e-3, momentum=0.95, weight_decay=1e-2)
            m_b.train()
            for _ in range(bug_steps):
                idx = torch.tensor(rng_b.sample(range(bug_tr[0].size(0)), 16), dtype=torch.long)
                _train_step_generic(m_b, bug_tr[0][idx].to(device), bug_tr[1][idx].to(device), bug_tr[2][idx].to(device), opt_b)
            if device.type == "mps":
                torch.mps.synchronize()
            bug_pass = _eval_exec_bug_fixes(m_b, tok, bug_ev, device)
            del m_b, opt_b

            row = {
                "arch": arch_name,
                "optimizer": opt_name,
                "params": params,
                "curve": curve,
                "final_bpb_128": curve[-1]["bpb_128"],
                "final_bpb_384": curve[-1]["bpb_384"],
                "final_bpb_1024": round(b1024, 4),
                "train_wall_s": round(train_wall, 1),
                "max_grad_norm": round(max_gnorm, 3),
                "bugfix_exec_220st": round(bug_pass, 4),
            }
            results.append(row)
            print(
                f"  [SUMMARY {arch_name} | {opt_name}] bpb128={row['final_bpb_128']:.4f} | "
                f"bpb384={row['final_bpb_384']:.4f} | bpb1024={row['final_bpb_1024']:.4f} | "
                f"BugFix={bug_pass:.3f} | wall={train_wall:.1f}s"
            )
            Path("rung15/archive/test_muon_ablation_results.json").write_text(json.dumps(results, indent=2) + "\n")

    return results


if __name__ == "__main__":
    run_muon_ablation()
