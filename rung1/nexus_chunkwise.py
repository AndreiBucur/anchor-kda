"""NEXUS-3-Chunkwise & NEXUS-3-Hybrid (3:1): Scalable, Variable-Length-Invariant, Chunkwise-Parallel Architecture.

Engineered specifically for Rung 1 -> Rung 2 (4B-3T scale readiness):
  1. Chunkwise-Parallel Event-Gated Key Latch (`chunkwise_gated_latch`):
     - Replaces brittle fixed 4-tap lag windows (which collapsed on Rung-1 Test 1 jitter!)
       with an associative 1D linear scan:
           k_latch_t = (1 - lam_t) * k_latch_{t-1} + lam_t * k_raw_t
     - Holds a latched key/identifier across 0, 3, 7, or 100 intervening noise/comment/syntax
       tokens in O(1) state, while executing via pure batched BLAS matmuls per chunk!
  2. Exact Chunkwise-Parallel WY Gated Delta-Rule Matrix Memory (Neumann-Doubling):
     - ZERO sequential `for t in range(L)` Python loops during training!
     - Combines L2-normalized latched write keys, unlatched immediate queries, data-dependent
       decay alpha_t, and phase-preserving Unitary-Torus value residual projections.
  3. Optional 3:1 Sparse Hybrid Attention (`hybrid=True`):
     - Interleaves 1 NoPE+QKNorm attention layer per 3 NEXUS Latch-DeltaNet layers to break
       through the O(1) fixed-state capacity wall past K=256..1024 unique facts while keeping
       compute & KV memory 4x smaller than a pure Transformer!
  4. Scales cleanly from 250K -> 1M -> 3.5M+ params and vocab=128 -> 4K..32K BPE!
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, detach_state, masked_ce_loss
from rung1.baselines_2026.gated_deltanet import RMSNorm, chunkwise_gated_deltanet
from rung1.baselines_2026.transformer_nope_lora import NoPEBlock


def _torus_mix(v_raw: torch.Tensor) -> torch.Tensor:
    """Phase-stabilized torus residual normalization on split-half (re, im) pairs."""
    C = v_raw.size(-1) // 2
    re = v_raw[..., :C]
    im = v_raw[..., C:]
    inv_n = torch.rsqrt(re * re + im * im + 1e-4)
    v_unit = torch.cat([re * inv_n, im * inv_n], dim=-1)
    return 0.5 * v_raw + 0.5 * v_unit


def chunkwise_gated_latch(
    x: torch.Tensor,      # [B, H, L, d]
    lam: torch.Tensor,    # [B, H, L] in (0, 1): latch-open gate
    init: torch.Tensor,   # [B, H, d]
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise-parallel 1D associative latch scan: y_t = (1 - lam_t) * y_{t-1} + lam_t * x_t.

    Zero token-by-token Python loops! Runs via pure batched BLAS matmuls per chunk.
    """
    B, H, L, d = x.shape
    device = x.device
    pad_len = (chunk_size - (L % chunk_size)) % chunk_size
    if pad_len > 0:
        x = F.pad(x, (0, 0, 0, pad_len))
        lam = F.pad(lam, (0, pad_len), value=0.0)

    n_chunks = x.size(2) // chunk_size
    C = chunk_size
    x_c = x.view(B, H, n_chunks, C, d)
    l_c = lam.view(B, H, n_chunks, C)
    keep = (1.0 - l_c).clamp_min(1e-5)

    # Cumulative log-retention inside each chunk: g[i] = sum_{j<=i} log(1 - lam_j)
    g = torch.cumsum(torch.log(keep), dim=-1)  # [B, H, n_chunks, C]
    exp_g = torch.exp(g)

    tril_mask = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool))
    diff_g = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(-30.0, 0.0)
    # Weight of input x_j at output i >= j is exp(g[i] - g[j]) * lam_j
    W = torch.exp(diff_g) * tril_mask * l_c.unsqueeze(-2)  # [B, H, n_chunks, C, C]
    intra = torch.matmul(W, x_c)  # [B, H, n_chunks, C, d]

    y = init
    outs = []
    for ci in range(n_chunks):
        y_c = exp_g[:, :, ci].unsqueeze(-1) * y.unsqueeze(2) + intra[:, :, ci]
        outs.append(y_c)
        y = y_c[:, :, -1, :]

    out = torch.cat(outs, dim=2)
    if pad_len > 0:
        out = out[:, :, :L, :]
    return out, y


class NEXUSLatchDeltaBlock(nn.Module):
    """Chunkwise-Parallel Event-Gated Key-Latch + Unitary-Torus Gated DeltaNet Block."""

    def __init__(self, d_model: int, n_heads: int = 4, d_k: int = 16, d_v: int = 24, chunk_size: int = 16):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v

        self.norm1 = RMSNorm(d_model)
        # Shared canonical token-address projection + query/key/value projections
        self.q_proj = nn.Linear(d_model, self.k_total, bias=False)
        self.k_proj = nn.Linear(d_model, self.k_total, bias=False)
        self.v_proj = nn.Linear(d_model, self.v_total, bias=False)
        # Initialize k_proj == q_proj so key/query subspaces align from Step 1!
        with torch.no_grad():
            self.k_proj.weight.copy_(self.q_proj.weight)

        # Gates: [alpha (H), beta (H), lam_k_latch (H), k_blend (H)] = 4 * H
        self.gates_proj = nn.Linear(d_model, 4 * n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj.bias[:n_heads].fill_(3.2)                # alpha ~ 0.96 (long retention)
            self.gates_proj.bias[n_heads : 2 * n_heads].fill_(-0.5)  # beta ~ 0.38
            self.gates_proj.bias[2 * n_heads : 3 * n_heads].fill_(0.0)  # lam_latch ~ 0.5
            self.gates_proj.bias[3 * n_heads : 4 * n_heads].fill_(0.5)  # blend toward latched key

        self.g_out = nn.Linear(d_model, self.v_total, bias=False)
        self.head_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(self.v_total, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        k_latch = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        return (S, k_latch)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L, D = x.shape
        S, k_latch_init = state
        h = self.norm1(x)

        q = F.normalize(self.q_proj(h).view(B, L, self.n_heads, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k_raw = F.normalize(self.k_proj(h).view(B, L, self.n_heads, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v = _torus_mix(self.v_proj(h).view(B, L, self.n_heads, self.d_v)).transpose(1, 2)

        gates = self.gates_proj(h)  # [B, L, 4*H]
        alpha = torch.sigmoid(gates[..., : self.n_heads]).transpose(1, 2)
        beta = torch.sigmoid(gates[..., self.n_heads : 2 * self.n_heads]).transpose(1, 2)
        lam = torch.sigmoid(gates[..., 2 * self.n_heads : 3 * self.n_heads]).transpose(1, 2)
        k_blend = torch.sigmoid(gates[..., 3 * self.n_heads : 4 * self.n_heads]).transpose(1, 2)

        # Shift k_latch by 1 so at step t, the write key can use the PREVIOUSLY latched key
        # (from t-1, t-3, t-7, or t-50!) without leaking current token's own key!
        k_latched_all, k_latch_end = chunkwise_gated_latch(k_raw, lam, k_latch_init, chunk_size=self.chunk_size)
        k_prev_latch = torch.cat([k_latch_init.unsqueeze(2), k_latched_all[:, :, :-1, :]], dim=2)

        # Blend previously-latched key (variable-gap bindings!) with raw key (direct bindings)
        k_eff = F.normalize(
            k_blend.unsqueeze(-1) * k_prev_latch + (1.0 - k_blend).unsqueeze(-1) * k_raw,
            dim=-1,
            eps=1e-6,
        )

        # Exact Chunkwise-Parallel WY Gated DeltaNet!
        o, S_new = chunkwise_gated_deltanet(q, k_eff, v, alpha, beta, S, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total)
        o = o * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, k_latch_end)

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B = x.size(0)
        S, k_latch = state
        h = self.norm1(x)

        q = F.normalize(self.q_proj(h).view(B, self.n_heads, self.d_k), dim=-1, eps=1e-6)
        k_raw = F.normalize(self.k_proj(h).view(B, self.n_heads, self.d_k), dim=-1, eps=1e-6)
        v = _torus_mix(self.v_proj(h).view(B, self.n_heads, self.d_v))

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[:, : self.n_heads]).view(B, self.n_heads, 1, 1)
        beta = torch.sigmoid(gates[:, self.n_heads : 2 * self.n_heads]).view(B, self.n_heads, 1)
        lam = torch.sigmoid(gates[:, 2 * self.n_heads : 3 * self.n_heads]).view(B, self.n_heads, 1)
        k_blend = torch.sigmoid(gates[:, 3 * self.n_heads : 4 * self.n_heads]).view(B, self.n_heads, 1)

        # Write key uses PREVIOUS latch (matching forward_parallel shift!)
        k_eff = F.normalize(k_blend * k_latch + (1.0 - k_blend) * k_raw, dim=-1, eps=1e-6)
        k_latch_new = (1.0 - lam) * k_latch + lam * k_raw

        S_dec = alpha * S
        v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k_eff)
        S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k_eff, beta * (v - v_old))

        o = torch.einsum("bhkd,bhk->bhd", S_new, q)
        o = self.head_norm(o).reshape(B, self.v_total) * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, k_latch_new)


class NEXUS3Chunkwise(BaseArchitecture):
    name = "NEXUS-3-Chunkwise (Gated-Latch + Unitary WY DeltaNet)"
    paradigm = "Rung 1: Chunkwise-Parallel Variable-Gap O(1) Architecture"

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(cfg.extra.get("chunk_size", 16))
        self.hybrid = bool(cfg.extra.get("hybrid", False))
        if self.hybrid:
            self.name = "NEXUS-3-Hybrid-3:1 (3x Latch-DeltaNet + 1x NoPE Attn)"
            self.paradigm = "Rung 1: 3:1 Sparse Hybrid Chunkwise Architecture"

        self.d = d
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        for idx in range(n_layers):
            # 3:1 hybrid places an exact NoPE attention layer at index 2 (or every 4th layer: 3, 7, ...)
            is_attn = self.hybrid and ((idx + 1) % 4 == 0 or (n_layers < 4 and idx == n_layers - 1))
            if is_attn:
                blocks.append(NoPEBlock(d, n_heads))
                self.block_types.append("attn")
            else:
                blocks.append(NEXUSLatchDeltaBlock(d, n_heads=n_heads, d_k=d_k, d_v=d_v, chunk_size=chunk_size))
                self.block_types.append("nexus")
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # Compact LoRA continual adapter (same fair mechanism as 2026 baselines)
        self.lora_rank = int(cfg.extra.get("lora_rank", 24))
        self.lora_in = nn.Parameter(torch.randn(d, self.lora_rank) * 0.05, requires_grad=False)
        self.lora_b1 = nn.Parameter(torch.zeros(self.lora_rank), requires_grad=False)
        self.lora_out = nn.Parameter(torch.zeros(self.lora_rank, cfg.vocab_size), requires_grad=False)
        self.register_buffer("base_proto_bank", torch.zeros(128, d))
        self.register_buffer("base_proto_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("lora_proto_bank", torch.zeros(128, d))
        self.register_buffer("lora_proto_count", torch.zeros((), dtype=torch.long))
        self._lora_active = False

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        states = []
        for blk, btype in zip(self.blocks, self.block_types):
            if btype == "attn":
                states.append(None)
            else:
                states.append(blk.init_state(batch_size, device))
        return {"layers": states, "pos": 0}

    def _apply_lora_if_active(self, h_norm: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self._lora_active:
            return logits
        n_l = int(self.lora_proto_count.item())
        if n_l == 0:
            return logits
        h_unit = F.normalize(h_norm, dim=-1)
        sim_new = torch.matmul(h_unit, self.lora_proto_bank[:n_l].t()).max(dim=-1, keepdim=True).values
        n_b = int(self.base_proto_count.item())
        if n_b > 0:
            sim_old = torch.matmul(h_unit, self.base_proto_bank[:n_b].t()).max(dim=-1, keepdim=True).values
            gate = torch.sigmoid((sim_new - sim_old - 0.02) * 30.0)
        else:
            gate = torch.sigmoid((sim_new - 0.80) * 30.0)
        delta = torch.matmul(F.silu(torch.matmul(h_norm, self.lora_in) + self.lora_b1), self.lora_out)
        return logits + gate * delta

    def _forward_hidden(self, tokens: torch.Tensor, state: Any = None):
        B, L = tokens.shape
        if state is None:
            state = self.init_state(B, tokens.device)
        x = self.tok_emb(tokens)
        new_layers = []
        for blk, btype, st in zip(self.blocks, self.block_types, state["layers"]):
            if btype == "attn":
                x, new_st = blk.forward_parallel(x)
            else:
                x, new_st = blk.forward_parallel(x, st)
            new_layers.append(new_st)
        return self.norm_f(x), {"layers": new_layers, "pos": state["pos"] + L}

    def step(
        self,
        token: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is None:
            state = self.init_state(token.size(0), token.device)
        x = self.tok_emb(token)
        new_layers = []
        for blk, btype, st in zip(self.blocks, self.block_types, state["layers"]):
            if btype == "attn":
                x_3, new_st = blk.forward_step(x.unsqueeze(1), st)
                x = x_3.squeeze(1)
            else:
                x, new_st = blk.forward_step(x, st)
            new_layers.append(new_st)
        h_norm = self.norm_f(x)
        logits = self._apply_lora_if_active(h_norm, self.lm_head(h_norm))
        return logits, {"layers": new_layers, "pos": state["pos"] + 1}, {"compute_steps": 1.0}

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is not None and state["pos"] > 0 and self.hybrid:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        h_norm, new_state = self._forward_hidden(tokens, state=state)
        logits = self._apply_lora_if_active(h_norm, self.lm_head(h_norm))
        return logits, new_state, {"compute_steps": 1.0}

    def train_batch(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        feedback: Optional[torch.Tensor] = None,
    ) -> float:
        optimizer.zero_grad(set_to_none=True)
        h_norm, _ = self._forward_hidden(tokens, state=None)
        logits = self.lm_head(h_norm)
        loss = masked_ce_loss(logits, targets, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        return float(loss.detach().item())


def create_model(cfg: ArchConfig) -> BaseArchitecture:
    return NEXUS3Chunkwise(cfg)


def create_hybrid_model(cfg: ArchConfig) -> BaseArchitecture:
    extra = dict(cfg.extra)
    extra["hybrid"] = True
    return NEXUS3Chunkwise(ArchConfig(vocab_size=cfg.vocab_size, d_model=cfg.d_model, max_params=cfg.max_params, seed=cfg.seed, extra=extra))
