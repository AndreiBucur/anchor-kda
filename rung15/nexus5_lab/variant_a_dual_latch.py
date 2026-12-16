"""NEXUS-5A: Dual-Timescale Key-Latch + Novelty-Modulated Delta-Rule.

Builds directly on our locked winning `NEXUS-Latch-Hybrid (3:1)` backbone:
  - 3:1 middle-sandwiched Hybrid-Slope `ALiBiQKNormBlock` (half NoPE global heads + half gentle ALiBi)
  - 4-tap SiLU causal depthwise syntax conv (`fast_causal_conv4`)
  - Exact WY / Triton-FLA Gated DeltaNet (`fast_chunkwise_deltanet`, 100% CUDA FLA compatible)
  - No `_torus_unit` (Phase 1 proved unconstrained amplitudes beat torus clipping on real Python)

Core Innovations:
  1. Dual-Timescale Event-Gated Key-Latch (single batched zero-loop `fast_gated_latch` scan):
     - `k_fast`: bias `+0.8` (~0.69), tracks short 2-6 token expression bindings (`x = a + b`)
     - `k_slow`: bias `-1.2` (~0.23), holds long 15-100 token scope/function identifiers (`def compute_tax(...)`)
     - Direct-first 3-way softmax key blend over `[k_raw, k_prev_fast, k_prev_slow]` initialized at
       `[+1.2, -0.4, -0.8]` (~75% direct / 15% fast / 10% slow) so step-0 keys stay crisp while
       both short-span and long-span latches open smoothly as needed.
  2. Novelty-Modulated Write Learning Rate (`beta`):
     - Local key novelty `nov = (1.0 - (k_raw * k_prev_fast).sum(dim=-1)).detach()` scaled by a
       learnable per-head gain `nov_scale` (init `0.0` so step 0 starts identically to proven
       `NEXUS-Latch`) added to the `beta` logit before sigmoid:
       `beta = sigmoid(beta_raw + nov_scale * nov)`.
     - Opens writes cleanly on unexpected symbols while keeping repetitive boilerplate quiet.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, masked_ce_loss
from rung1.baselines_2026.gated_deltanet import RMSNorm
from rung15.fast_ops import fast_causal_conv4, fast_chunkwise_deltanet, fast_gated_latch
from rung15.models import ALiBiQKNormBlock, _middle_hybrid_attn_indices


class DualLatchNoveltyDeltaBlock(nn.Module):
    """4-tap SiLU Conv + Dual-Timescale Batched Key-Latch + Novelty-Modulated WY/FLA Gated DeltaNet."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 24,
        d_v: int = 32,
        chunk_size: int = 32,
        lam_fast_bias_init: float = 0.8,
        lam_slow_bias_init: float = -1.2,
        w_k_bias_init: tuple[float, float, float] = (1.2, -0.4, -0.8),
        nov_scale_init: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v
        c_qkv = 2 * self.k_total + self.v_total

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, c_qkv, bias=False)
        with torch.no_grad():
            # Align initial key subspace with query subspace for crisp associative startup
            self.qkv_proj.weight[self.k_total : 2 * self.k_total].copy_(self.qkv_proj.weight[: self.k_total])

        self.conv_w = nn.Parameter(torch.randn(c_qkv, 4) * 0.05)
        with torch.no_grad():
            self.conv_w[:, 3] = 1.0  # identity-centered causal tap init
        self.conv_b = nn.Parameter(torch.zeros(c_qkv))

        # Gates: [alpha (H), beta_raw (H), lam_fast (H), lam_slow (H), w_k_logits (3*H)] = 7*H
        # Named `gates_proj` so MuonAdamW routes it to AdamW automatically.
        self.gates_proj = nn.Linear(d_model, 7 * n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj.bias[:n_heads].fill_(3.0)                              # slow decay alpha ~ 0.95
            self.gates_proj.bias[n_heads : 2 * n_heads].fill_(-0.5)                # base write gate beta
            self.gates_proj.bias[2 * n_heads : 3 * n_heads].fill_(lam_fast_bias_init)  # fast latch ~ 0.69
            self.gates_proj.bias[3 * n_heads : 4 * n_heads].fill_(lam_slow_bias_init)  # slow latch ~ 0.23
            w_bias = self.gates_proj.bias[4 * n_heads : 7 * n_heads].view(n_heads, 3)
            w_bias[:, 0].fill_(w_k_bias_init[0])  # direct key k_raw
            w_bias[:, 1].fill_(w_k_bias_init[1])  # fast latch k_prev_fast
            w_bias[:, 2].fill_(w_k_bias_init[2])  # slow latch k_prev_slow

        # Per-head learnable novelty gain (1D -> routed to AdamW; init 0.0 matches NEXUS-Latch at step 0)
        self.nov_scale = nn.Parameter(torch.full((n_heads,), float(nov_scale_init)))

        self.g_out = nn.Linear(d_model, self.v_total, bias=False)
        self.head_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(self.v_total, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        k_fast = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        k_slow = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        return (S, conv_buf, k_fast, k_slow)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        B, L, _ = x.shape
        H = self.n_heads
        S, conv_buf, k_fast_init, k_slow_init = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        qkv, new_conv_buf = fast_causal_conv4(qkv_raw, conv_buf, self.conv_w, self.conv_b)

        q, k_raw, v = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = F.normalize(q.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k_raw = F.normalize(k_raw.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v = v.view(B, L, H, self.d_v).transpose(1, 2)

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[..., :H]).transpose(1, 2)
        beta_raw = gates[..., H : 2 * H].transpose(1, 2)
        lam_pair = torch.sigmoid(gates[..., 2 * H : 4 * H]).transpose(1, 2)  # [B, 2*H, L] = [fast, slow]
        w_k = F.softmax(gates[..., 4 * H : 7 * H].view(B, L, H, 3), dim=-1).permute(0, 2, 1, 3)  # [B, H, L, 3]

        # Compute both fast and slow latches in ONE batched zero-loop matmul scan
        k_pair = torch.cat([k_raw, k_raw], dim=1)                 # [B, 2*H, L, d_k]
        init_pair = torch.cat([k_fast_init, k_slow_init], dim=1)  # [B, 2*H, d_k]
        k_latched_pair, k_end_pair = fast_gated_latch(
            k_pair,
            lam_pair,
            init_pair,
            chunk_size=max(64, self.chunk_size),
        )
        k_prev_pair = torch.cat([init_pair.unsqueeze(2), k_latched_pair[:, :, :-1, :]], dim=2)
        k_prev_fast, k_prev_slow = k_prev_pair.split(H, dim=1)
        k_fast_end, k_slow_end = k_end_pair.split(H, dim=1)

        k_eff = F.normalize(
            w_k[..., 0:1] * k_raw + w_k[..., 1:2] * k_prev_fast + w_k[..., 2:3] * k_prev_slow,
            dim=-1,
            eps=1e-6,
        )

        # Novelty-modulated write gate (detached surprise signal keeps key geometry clean)
        nov = (1.0 - (k_raw * k_prev_fast).sum(dim=-1)).detach()  # [B, H, L]
        beta = torch.sigmoid(beta_raw + self.nov_scale.view(1, H, 1) * nov)

        o, S_new = fast_chunkwise_deltanet(q, k_eff, v, alpha, beta, S, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_fast_end, k_slow_end)

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        B = x.size(0)
        H = self.n_heads
        S, conv_buf, k_fast, k_slow = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        win = torch.cat([conv_buf, qkv_raw.unsqueeze(-1)], dim=-1)
        qkv = F.silu((win * self.conv_w.unsqueeze(0)).sum(dim=-1) + self.conv_b)
        new_conv_buf = win[:, :, 1:]

        q, k_raw, v = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = F.normalize(q.view(B, H, self.d_k), dim=-1, eps=1e-6)
        k_raw = F.normalize(k_raw.view(B, H, self.d_k), dim=-1, eps=1e-6)
        v = v.view(B, H, self.d_v)

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[:, :H]).view(B, H, 1, 1)
        beta_raw = gates[:, H : 2 * H]
        lam_fast = torch.sigmoid(gates[:, 2 * H : 3 * H]).unsqueeze(-1)  # [B, H, 1]
        lam_slow = torch.sigmoid(gates[:, 3 * H : 4 * H]).unsqueeze(-1)  # [B, H, 1]
        w_k = F.softmax(gates[:, 4 * H : 7 * H].view(B, H, 3), dim=-1)   # [B, H, 3]

        k_eff = F.normalize(
            w_k[:, :, 0:1] * k_raw + w_k[:, :, 1:2] * k_fast + w_k[:, :, 2:3] * k_slow,
            dim=-1,
            eps=1e-6,
        )

        nov = (1.0 - (k_raw * k_fast).sum(dim=-1)).detach()  # [B, H]
        beta = torch.sigmoid(beta_raw + self.nov_scale.view(1, H) * nov).unsqueeze(-1)  # [B, H, 1]

        k_fast_new = (1.0 - lam_fast) * k_fast + lam_fast * k_raw
        k_slow_new = (1.0 - lam_slow) * k_slow + lam_slow * k_raw

        S_dec = alpha * S
        v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k_eff)
        S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k_eff, beta * (v - v_old))

        o = torch.einsum("bhkd,bhk->bhd", S_new, q)
        o = self.head_norm(o).reshape(B, self.v_total) * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_fast_new, k_slow_new)


class NEXUS5ADualLatch(BaseArchitecture):
    """NEXUS-5A: 3:1 Hybrid-Slope Attention + Dual-Timescale Key-Latch + Novelty-Modulated Delta-Rule."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(cfg.extra.get("chunk_size", 32))
        hybrid = bool(cfg.extra.get("hybrid", True))
        lam_fast_init = float(cfg.extra.get("lam_fast_bias_init", 0.8))
        lam_slow_init = float(cfg.extra.get("lam_slow_bias_init", -1.2))
        w_k_init = tuple(float(v) for v in cfg.extra.get("w_k_bias_init", (1.2, -0.4, -0.8)))
        nov_scale_init = float(cfg.extra.get("nov_scale_init", 0.0))

        self.d = d
        self.hybrid = hybrid
        self.name = str(cfg.extra.get("name", f"NEXUS-5A-DualLatch (hyb={hybrid})"))
        self.paradigm = "Rung 1.5 NEXUS-5A: Dual-Timescale Key-Latch + Novelty-Modulated DeltaNet"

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
                    DualLatchNoveltyDeltaBlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        lam_fast_bias_init=lam_fast_init,
                        lam_slow_bias_init=lam_slow_init,
                        w_k_bias_init=w_k_init,
                        nov_scale_init=nov_scale_init,
                    )
                )
                self.block_types.append("mem")
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        layers = [
            None if bt == "attn" else blk.init_state(batch_size, device)
            for blk, bt in zip(self.blocks, self.block_types)
        ]
        return {"layers": layers, "pos": 0}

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
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "attn":
                x3, new_st = blk.forward_step(x.unsqueeze(1), st)
                x = x3.squeeze(1)
            else:
                x, new_st = blk.forward_step(x, st)
            new_layers.append(new_st)
        logits = self.lm_head(self.norm_f(x))
        return logits, {"layers": new_layers, "pos": state["pos"] + 1}, {"compute_steps": 1.0}

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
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
        logits = self.lm_head(self.norm_f(x))
        return logits, {"layers": new_layers, "pos": state["pos"] + L}, {"compute_steps": 1.0}

    def train_batch(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        feedback: Optional[torch.Tensor] = None,
    ) -> float:
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = self.forward_sequence(tokens, state=None)
        loss = masked_ce_loss(logits, targets, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        return float(loss.detach().item())


def create_model(cfg: ArchConfig) -> BaseArchitecture:
    return NEXUS5ADualLatch(cfg)
