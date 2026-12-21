"""Rung 1.5 Phase 1: 2x2 Factorial Component Ablation (GDN-Hybrid vs Latch vs Torus vs NEXUS-4.2).

Isolates the EXACT contribution of every mechanism inside our 3:1 Hybrid-Slope stack on M1 MPS:
  A0: GDN-Hybrid-2026       (4-tap SiLU conv + WY Gated DeltaNet + Hybrid-Slope Attn) [Control]
  A1: + Event-Gated Latch   (calibrated k_blend init=-1.2 -> direct-first, opens on variable gaps)
  A2: + Learnable Torus     (per-head learnable torus_alpha init=0.30 on complex unit torus T^C)
  A3: NEXUS-4.2-Hybrid      (BOTH: Calibrated Latch + Learnable Torus + 4-tap SiLU + Hybrid-Slope)

Evaluates ALL 4 identically across:
  1. Real Python LM (600 steps = 2.46M unique tokens -> val_bpb at L=128, L=384, L=1024)
  2. Equal-Step (220-step) exec()-verified Real Python Bug-Fixing (target: 1.000!)
  3. Composite 32x32 NIAH (K=16, 64, 128 — where vanilla GDN struggled!)
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, masked_ce_loss
from bench.run_eval import verify_anti_cheat
from rung1.baselines_2026.gated_deltanet import RMSNorm
from rung1.bpe_tokenizer import FastByteBPE
from rung1.test3_real_python import _bug_cases_to_tensors, _build_real_py_bug_cases, _eval_exec_bug_fixes
from rung1.test4_capacity_wall import VOCAB_CAP, _eval_niah, build_composite_niah
from rung1.test6_mps_convergence import _eval_val_bpb, build_or_load_expanded_python_corpus
from rung15.fast_ops import fast_causal_conv4, fast_chunkwise_deltanet, fast_gated_latch
from rung15.models import ALiBiQKNormBlock, _middle_hybrid_attn_indices


def _torus_unit(x: torch.Tensor) -> torch.Tensor:
    C = x.size(-1) // 2
    re = x[..., :C]
    im = x[..., C:]
    inv_n = torch.rsqrt(re * re + im * im + 1e-4)
    return torch.cat([re * inv_n, im * inv_n], dim=-1)


class UnifiedNexusBlock(nn.Module):
    """Configurable 2x2 factorial block: exact GDN when (use_latch=False, use_torus=False),
    NEXUS-4.2 when (use_latch=True, use_torus=True)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 24,
        d_v: int = 32,
        chunk_size: int = 32,
        use_latch: bool = True,
        use_torus: bool = True,
        k_blend_bias_init: float = -1.2,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
        self.use_latch = use_latch
        self.use_torus = use_torus
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v
        c_qkv = 2 * self.k_total + self.v_total

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, c_qkv, bias=False)
        if use_latch:
            with torch.no_grad():
                self.qkv_proj.weight[self.k_total : 2 * self.k_total].copy_(self.qkv_proj.weight[: self.k_total])

        self.conv_w = nn.Parameter(torch.randn(c_qkv, 4) * 0.05)
        with torch.no_grad():
            self.conv_w[:, 3] = 1.0
        self.conv_b = nn.Parameter(torch.zeros(c_qkv))

        n_gates = 4 * n_heads if use_latch else 2 * n_heads
        self.gates_proj = nn.Linear(d_model, n_gates, bias=True)
        with torch.no_grad():
            self.gates_proj.bias[:n_heads].fill_(3.0)                # slow decay alpha ~ 0.95
            self.gates_proj.bias[n_heads : 2 * n_heads].fill_(-0.5)  # beta
            if use_latch:
                self.gates_proj.bias[2 * n_heads : 3 * n_heads].fill_(0.0)             # lam_latch ~ 0.5
                self.gates_proj.bias[3 * n_heads : 4 * n_heads].fill_(k_blend_bias_init)  # calibrated direct-first!

        if use_torus:
            # Per-head learnable torus blend initialized at sigmoid(-0.85) ~ 0.30 (preserves linear magnitude + phase stability!)
            self.torus_logit = nn.Parameter(torch.full((1, n_heads, 1, 1), -0.85))

        self.g_out = nn.Linear(d_model, self.v_total, bias=False)
        self.head_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(self.v_total, d_model, bias=False)
        with torch.no_grad():
            # Prevent unbounded SiLU output-gate explosion under bf16 + Muon at 12L+ scale
            nn.init.normal_(self.g_out.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02)

    def init_state(self, batch_size: int, device: torch.device):
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        k_latch = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        return (S, conv_buf, k_latch)

    def forward_parallel(self, x: torch.Tensor, state):
        B, L, D = x.shape
        S, conv_buf, k_latch_init = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        qkv, new_conv_buf = fast_causal_conv4(qkv_raw, conv_buf, self.conv_w, self.conv_b)

        q, k_raw, v = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = F.normalize(q.view(B, L, self.n_heads, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k_raw = F.normalize(k_raw.view(B, L, self.n_heads, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_v).transpose(1, 2)

        if self.use_torus:
            a_t = torch.sigmoid(self.torus_logit)
            v = (1.0 - a_t) * v + a_t * _torus_unit(v)

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[..., : self.n_heads]).transpose(1, 2)
        beta = torch.sigmoid(gates[..., self.n_heads : 2 * self.n_heads]).transpose(1, 2)

        if self.use_latch:
            lam = torch.sigmoid(gates[..., 2 * self.n_heads : 3 * self.n_heads]).transpose(1, 2)
            k_blend = torch.sigmoid(gates[..., 3 * self.n_heads : 4 * self.n_heads]).transpose(1, 2)
            k_latched, k_latch_end = fast_gated_latch(k_raw, lam, k_latch_init, chunk_size=max(64, self.chunk_size))
            k_prev = torch.cat([k_latch_init.unsqueeze(2), k_latched[:, :, :-1, :]], dim=2)
            k_eff = F.normalize(
                k_blend.unsqueeze(-1) * k_prev + (1.0 - k_blend).unsqueeze(-1) * k_raw,
                dim=-1,
                eps=1e-6,
            )
        else:
            k_eff = k_raw
            k_latch_end = k_latch_init

        o, S_new = fast_chunkwise_deltanet(q, k_eff, v, alpha, beta, S, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * F.silu(self.g_out(h).clamp(-10.0, 10.0))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_latch_end)

    def forward_step(self, x: torch.Tensor, state):
        B = x.size(0)
        S, conv_buf, k_latch = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        win = torch.cat([conv_buf, qkv_raw.unsqueeze(-1)], dim=-1)
        qkv = F.silu((win * self.conv_w.unsqueeze(0)).sum(dim=-1) + self.conv_b)
        new_conv_buf = win[:, :, 1:]

        q, k_raw, v = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = F.normalize(q.view(B, self.n_heads, self.d_k), dim=-1, eps=1e-6)
        k_raw = F.normalize(k_raw.view(B, self.n_heads, self.d_k), dim=-1, eps=1e-6)
        v = v.view(B, self.n_heads, self.d_v)

        if self.use_torus:
            a_t = torch.sigmoid(self.torus_logit.squeeze(2))  # [1, H, 1]
            v = (1.0 - a_t) * v + a_t * _torus_unit(v)

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[:, : self.n_heads]).view(B, self.n_heads, 1, 1)
        beta = torch.sigmoid(gates[:, self.n_heads : 2 * self.n_heads]).view(B, self.n_heads, 1)

        if self.use_latch:
            lam = torch.sigmoid(gates[:, 2 * self.n_heads : 3 * self.n_heads]).view(B, self.n_heads, 1)
            k_blend = torch.sigmoid(gates[:, 3 * self.n_heads : 4 * self.n_heads]).view(B, self.n_heads, 1)
            k_eff = F.normalize(k_blend * k_latch + (1.0 - k_blend) * k_raw, dim=-1, eps=1e-6)
            k_latch_new = (1.0 - lam) * k_latch + lam * k_raw
        else:
            k_eff = k_raw
            k_latch_new = k_latch

        S_dec = alpha * S
        v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k_eff)
        S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k_eff, beta * (v - v_old))

        o = torch.einsum("bhkd,bhk->bhd", S_new, q)
        o = self.head_norm(o).reshape(B, self.v_total) * F.silu(self.g_out(h).clamp(-10.0, 10.0))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_latch_new)


class NEXUS42Hybrid(BaseArchitecture):
    """NEXUS-4.2 (and 2x2 ablation variants): 3:1 Hybrid-Slope Attention + UnifiedNexusBlock."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(cfg.extra.get("chunk_size", 32))
        use_latch = bool(cfg.extra.get("use_latch", True))
        use_torus = bool(cfg.extra.get("use_torus", True))
        hybrid = bool(cfg.extra.get("hybrid", True))
        k_blend_init = float(cfg.extra.get("k_blend_bias_init", -1.2))

        self.d = d
        self.hybrid = hybrid
        self.name = str(cfg.extra.get("name", f"NEXUS-4.2 (latch={use_latch}, torus={use_torus}, hyb={hybrid})"))
        self.paradigm = "Rung 1.5: NEXUS-4.2 Calibrated Hybrid Architecture"

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        attn_indices = _middle_hybrid_attn_indices(n_layers) if hybrid else set()
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        for idx in range(n_layers):
            if idx in attn_indices:
                blocks.append(ALiBiQKNormBlock(d, n_heads))
                self.block_types.append("attn")
            else:
                blocks.append(
                    UnifiedNexusBlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        use_latch=use_latch,
                        use_torus=use_torus,
                        k_blend_bias_init=k_blend_init,
                    )
                )
                self.block_types.append("mem")
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        layers = [None if bt == "attn" else blk.init_state(batch_size, device) for blk, bt in zip(self.blocks, self.block_types)]
        return {"layers": layers, "pos": 0}

    def step(self, token: torch.Tensor, state: Any, feedback: Optional[torch.Tensor] = None):
        if state is None:
            state = self.init_state(token.size(0), token.device)
        x = self.tok_emb(token)
        new_layers = []
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "attn":
                x3, new_st = blk.forward_step(x.unsqueeze(1), st)
                x = x3.squeeze(1)
            else:
                x, new_st = blk.forward_step(x, st)
            new_layers.append(new_st)
        return self.lm_head(self.norm_f(x)), {"layers": new_layers, "pos": state["pos"] + 1}, {"compute_steps": 1.0}

    def forward_sequence(self, tokens: torch.Tensor, state: Any = None, feedback: Optional[torch.Tensor] = None):
        B, L = tokens.shape
        if state is not None and state["pos"] > 0 and self.hybrid:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        if state is None:
            state = self.init_state(B, tokens.device)
        x = self.tok_emb(tokens)
        new_layers = []
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "attn":
                x, new_st = blk.forward_parallel(x)
            else:
                x, new_st = blk.forward_parallel(x, st)
            new_layers.append(new_st)
        return self.lm_head(self.norm_f(x)), {"layers": new_layers, "pos": state["pos"] + L}, {"compute_steps": 1.0}

    def train_batch(self, tokens, targets, mask, optimizer, feedback=None) -> float:
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = self.forward_sequence(tokens, state=None)
        loss = masked_ce_loss(logits, targets, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        return float(loss.detach().item())


def run_ablation(lm_steps: int = 600, bug_steps: int = 220, niah_steps: int = 240, seed: int = 42):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = FastByteBPE.train_or_load(4096)
    tr_stream, va_stream, bpt = build_or_load_expanded_python_corpus(tok)

    # Identical LM batch order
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

    # BugFix & Composite NIAH datasets
    bug_tr = _bug_cases_to_tensors(_build_real_py_bug_cases(tok, 700, seed=seed + 10))
    bug_ev = _build_real_py_bug_cases(tok, 140, seed=seed + 11)

    niah_tr8 = build_composite_niah(1000, n_unique_keys=8, n_queries=8, seed=seed + 30)
    niah_tr16 = build_composite_niah(1000, n_unique_keys=16, n_queries=12, seed=seed + 31)
    niah_ev16 = build_composite_niah(24, n_unique_keys=16, n_queries=8, seed=seed + 32)
    niah_ev64 = build_composite_niah(24, n_unique_keys=64, n_queries=8, seed=seed + 33)
    niah_ev128 = build_composite_niah(24, n_unique_keys=128, n_queries=8, seed=seed + 34)

    variants = [
        ("A0_GDN_Hybrid_Control", {"use_latch": False, "use_torus": False}),
        ("A1_Plus_Latch_Only",    {"use_latch": True,  "use_torus": False, "k_blend_bias_init": -1.2}),
        ("A2_Plus_Torus_Only",    {"use_latch": False, "use_torus": True}),
        ("A3_NEXUS42_Both",       {"use_latch": True,  "use_torus": True,  "k_blend_bias_init": -1.2}),
    ]

    results = []
    ones_mask = torch.ones((bs, L), device=device)

    for tag, flags in variants:
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        # 0. Anti-cheat parity check
        chk = verify_anti_cheat(
            lambda flags=flags: NEXUS42Hybrid(
                ArchConfig(d_model=96, extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 24, "chunk_size": 32, **flags})
            ),
            torch.device("cpu"),
        )
        assert chk["anti_cheat_passed"]

        # 1. Real Python LM (600 steps = 2.46M unique tokens)
        cfg_lm = ArchConfig(
            vocab_size=4096,
            d_model=128,
            max_params=3_000_000,
            seed=seed,
            extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 32, "chunk_size": 32, "name": tag, **flags},
        )
        torch.manual_seed(seed)
        m_lm = NEXUS42Hybrid(cfg_lm).to(device)
        opt = torch.optim.AdamW(m_lm.parameters(), lr=3.5e-3, weight_decay=1e-2, betas=(0.9, 0.95))
        t0 = time.perf_counter()
        for si in range(1, lm_steps + 1):
            m_lm.train()
            lr = 3.5e-3 * (si / 30) if si <= 30 else 3e-4 + 0.5 * (3.5e-3 - 3e-4) * (1.0 + math.cos(math.pi * (si - 30) / (lm_steps - 30)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            xb, yb = _lm_batch(si - 1)
            m_lm.train_batch(xb.to(device), yb.to(device), ones_mask, opt)
        if device.type == "mps":
            torch.mps.synchronize()
        lm_wall = time.perf_counter() - t0
        bpb128, _ = _eval_val_bpb(m_lm, va_stream, 128, bpt, device, n_seqs=32, bs=8)
        bpb384, _ = _eval_val_bpb(m_lm, va_stream, 384, bpt, device, n_seqs=16, bs=4)
        bpb1024, _ = _eval_val_bpb(m_lm, va_stream, 1024, bpt, device, n_seqs=8, bs=2)
        params = m_lm.count_parameters()
        del m_lm, opt

        # 2. Equal-Step (220-step) Real Python exec() BugFix
        torch.manual_seed(seed + 200)
        rng_b = random.Random(seed + 201)
        m_bug = NEXUS42Hybrid(cfg_lm).to(device)
        opt_b = torch.optim.AdamW(m_bug.parameters(), lr=3.5e-3, weight_decay=1e-2)
        m_bug.train()
        for _ in range(bug_steps):
            idx = torch.tensor(rng_b.sample(range(bug_tr[0].size(0)), 16), dtype=torch.long)
            m_bug.train_batch(bug_tr[0][idx].to(device), bug_tr[1][idx].to(device), bug_tr[2][idx].to(device), opt_b)
        if device.type == "mps":
            torch.mps.synchronize()
        bug_pass = _eval_exec_bug_fixes(m_bug, tok, bug_ev, device)
        del m_bug, opt_b

        # 3. Composite NIAH (K=16, 64, 128) on MPS
        cfg_n = ArchConfig(
            vocab_size=VOCAB_CAP,
            d_model=96,
            max_params=1_000_000,
            seed=seed,
            extra={"n_layers": 4, "n_heads": 4, "d_k": 24, "d_v": 24, "chunk_size": 16, "name": tag, **flags},
        )
        torch.manual_seed(seed + 300)
        rng_n = random.Random(seed + 301)
        m_n = NEXUS42Hybrid(cfg_n).to(device)
        opt_n = torch.optim.AdamW(m_n.parameters(), lr=5e-3, weight_decay=1e-2)
        m_n.train()
        for st in range(niah_steps):
            ds = niah_tr8 if (st < 100 or st % 2 == 0) else niah_tr16
            idx = torch.tensor(rng_n.sample(range(ds[0].size(0)), 24), dtype=torch.long)
            m_n.train_batch(ds[0][idx].to(device), ds[1][idx].to(device), ds[2][idx].to(device), opt_n)
        if device.type == "mps":
            torch.mps.synchronize()
        k16, _ = _eval_niah(m_n, *niah_ev16, device)
        k64, _ = _eval_niah(m_n, *niah_ev64, device)
        k128, _ = _eval_niah(m_n, *niah_ev128, device)
        del m_n, opt_n

        row = {
            "variant": tag,
            "params": params,
            "bpb_128": round(bpb128, 4),
            "bpb_384": round(bpb384, 4),
            "bpb_1024": round(bpb1024, 4),
            "lm_wall_s": round(lm_wall, 1),
            "bugfix_exec_220st": round(bug_pass, 4),
            "niah_K16": round(k16, 4),
            "niah_K64": round(k64, 4),
            "niah_K128": round(k128, 4),
        }
        results.append(row)
        print(
            f"[Phase1-Ablation] {tag:22s} | bpb(128/384/1024)={bpb128:.4f}/{bpb384:.4f}/{bpb1024:.4f} ({lm_wall:4.0f}s) | "
            f"BugFix={bug_pass:.3f} | NIAH(16/64/128)={k16:.3f}/{k64:.3f}/{k128:.3f}"
        )

    Path("rung15/phase1_ablation_results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    run_ablation()
