"""NEXUS-5B: Cross-Layer Value-Residual (V-Res) + Dual Event-Gated Q/K Latch.

Builds directly on the locked NEXUS-Latch-Hybrid (3:1) backbone:
  - 3:1 middle-sandwiched Hybrid-Slope `ALiBiQKNormBlock` (half NoPE global + half gentle ALiBi)
  - 4-tap nonlinear `fast_causal_conv4` + exact `fast_chunkwise_deltanet` (100% Triton-FLA CUDA compatible)
  - NO `_torus_unit` (unconstrained value amplitudes for real code / language modeling)

Two zero-bloat architectural innovations:
  1. Cross-Layer Value-Residual (`v_0` skip, modded-nanogpt / Qwen3-Next inspired):
     Captures the first memory layer's post-conv value representation `v_0` (`[B, H, L, d_v]` in
     parallel; `[B, H, d_v]` in `step()`) and injects it into every deeper memory layer `l >= 1`
     via a learnable per-head residual gate `lam_v = sigmoid(v_resid_logit)` (init `-1.5` => ~0.18):
       `v_l = (1 - lam_v) * v_l + lam_v * v_0`
     Adds virtually zero FLOPs, zero extra recurrent state, and only `n_heads` params per deeper
     memory layer while giving deep layers direct access to crisp lexical token values.
  2. Dual Event-Gated Query-Latch (`q_latch`) + Key-Latch (`k_latch`):
     Real code identifiers span multiple BPE tokens on BOTH writes (`def get_user_score`) and
     reads (`assert get_user_score() ==`). Applies a fused single-call `fast_gated_latch` to both
     keys (`k_blend_bias_init=-1.2` => ~77% direct `k_raw`) and queries (`q_blend_bias_init=-1.5`
     => ~82% direct `q_raw`), keeping `step()` state strictly O(1): `(S, conv_buf, k_latch, q_latch)`.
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


class VResidDualLatchDeltaBlock(nn.Module):
    """NEXUS-5B memory block: 4-tap SiLU conv + V-Residual (`v_0` skip) + Dual Q/K Latch + WY DeltaNet."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 24,
        d_v: int = 32,
        chunk_size: int = 32,
        use_v_resid: bool = True,
        use_q_latch: bool = True,
        k_blend_bias_init: float = -1.2,
        q_blend_bias_init: float = -1.5,
        v_resid_bias_init: float = -1.5,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
        self.use_v_resid = use_v_resid
        self.use_q_latch = use_q_latch
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v
        c_qkv = 2 * self.k_total + self.v_total

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, c_qkv, bias=False)
        with torch.no_grad():
            # Align initial K subspace with Q subspace for crisp early associative matching
            self.qkv_proj.weight[self.k_total : 2 * self.k_total].copy_(self.qkv_proj.weight[: self.k_total])

        self.conv_w = nn.Parameter(torch.randn(c_qkv, 4) * 0.05)
        with torch.no_grad():
            self.conv_w[:, 3] = 1.0  # identity-centered causal tap init
        self.conv_b = nn.Parameter(torch.zeros(c_qkv))

        # Gates: [alpha, beta, lam_k, k_blend, (lam_q, q_blend)] -> named `gates_proj` for AdamW routing under Muon
        n_gates = 6 * n_heads if use_q_latch else 4 * n_heads
        self.gates_proj = nn.Linear(d_model, n_gates, bias=True)
        with torch.no_grad():
            self.gates_proj.bias[0 * n_heads : 1 * n_heads].fill_(3.0)                # slow retention alpha ~ 0.953
            self.gates_proj.bias[1 * n_heads : 2 * n_heads].fill_(-0.5)               # write strength beta ~ 0.378
            self.gates_proj.bias[2 * n_heads : 3 * n_heads].fill_(0.0)                # lam_k ~ 0.50
            self.gates_proj.bias[3 * n_heads : 4 * n_heads].fill_(k_blend_bias_init)  # direct-first k_blend (~0.23)
            if use_q_latch:
                self.gates_proj.bias[4 * n_heads : 5 * n_heads].fill_(0.0)                # lam_q ~ 0.50
                self.gates_proj.bias[5 * n_heads : 6 * n_heads].fill_(q_blend_bias_init)  # direct-first q_blend (~0.18)

        if use_v_resid:
            # Per-head learnable V-residual gate initialized at sigmoid(-1.5) ~ 0.182
            self.v_resid_logit = nn.Parameter(torch.full((n_heads,), v_resid_bias_init))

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
        k_latch = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        q_latch = torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
        return (S, conv_buf, k_latch, q_latch)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        B, L, _ = x.shape
        H = self.n_heads
        S, conv_buf, k_latch_init, q_latch_init = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        qkv, new_conv_buf = fast_causal_conv4(qkv_raw, conv_buf, self.conv_w, self.conv_b)

        q_raw, k_raw, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q_raw = F.normalize(q_raw.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k_raw = F.normalize(k_raw.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v_raw = v_raw.view(B, L, H, self.d_v).transpose(1, 2)  # [B, H, L, d_v]

        if self.use_v_resid and v0 is not None:
            lam_v = torch.sigmoid(self.v_resid_logit).to(v_raw.dtype).view(1, H, 1, 1)
            v = (1.0 - lam_v) * v_raw + lam_v * v0
        else:
            v = v_raw

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[..., 0 * H : 1 * H]).transpose(1, 2)
        beta = torch.sigmoid(gates[..., 1 * H : 2 * H]).transpose(1, 2)
        lam_k = torch.sigmoid(gates[..., 2 * H : 3 * H]).transpose(1, 2)
        k_blend = torch.sigmoid(gates[..., 3 * H : 4 * H]).transpose(1, 2)

        latch_chunk = max(64, self.chunk_size)
        if self.use_q_latch:
            lam_q = torch.sigmoid(gates[..., 4 * H : 5 * H]).transpose(1, 2)
            q_blend = torch.sigmoid(gates[..., 5 * H : 6 * H]).transpose(1, 2)

            # Fuse K and Q latch scans along the head axis (1 kernel dispatch instead of 2; exact parity!)
            kq_raw = torch.cat([k_raw, q_raw], dim=1)                    # [B, 2H, L, d_k]
            lam_kq = torch.cat([lam_k, lam_q], dim=1)                    # [B, 2H, L]
            init_kq = torch.cat([k_latch_init, q_latch_init], dim=1)     # [B, 2H, d_k]
            if init_kq.dtype != kq_raw.dtype:
                init_kq = init_kq.to(kq_raw.dtype)
            kq_latched, kq_latch_end = fast_gated_latch(kq_raw, lam_kq, init_kq, chunk_size=latch_chunk)
            kq_prev = torch.cat([init_kq.unsqueeze(2), kq_latched[:, :, :-1, :]], dim=2)
            kq_blend = torch.cat([k_blend, q_blend], dim=1).unsqueeze(-1)
            kq_eff = F.normalize(kq_blend * kq_prev + (1.0 - kq_blend) * kq_raw, dim=-1, eps=1e-6)
            k_eff, q_eff = kq_eff.split(H, dim=1)
            k_latch_end, q_latch_end = kq_latch_end.split(H, dim=1)
        else:
            if k_latch_init.dtype != k_raw.dtype:
                k_latch_init = k_latch_init.to(k_raw.dtype)
            k_latched, k_latch_end = fast_gated_latch(k_raw, lam_k, k_latch_init, chunk_size=latch_chunk)
            k_prev = torch.cat([k_latch_init.unsqueeze(2), k_latched[:, :, :-1, :]], dim=2)
            k_eff = F.normalize(
                k_blend.unsqueeze(-1) * k_prev + (1.0 - k_blend).unsqueeze(-1) * k_raw,
                dim=-1,
                eps=1e-6,
            )
            q_eff = q_raw
            q_latch_end = q_latch_init

        if S.dtype != q_eff.dtype:
            S = S.to(q_eff.dtype)
        o, S_new = fast_chunkwise_deltanet(q_eff, k_eff, v, alpha, beta, S, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_latch_end, q_latch_end), v_raw

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        B = x.size(0)
        H = self.n_heads
        S, conv_buf, k_latch, q_latch = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        win = torch.cat([conv_buf, qkv_raw.unsqueeze(-1)], dim=-1)
        qkv = F.silu((win * self.conv_w.unsqueeze(0)).sum(dim=-1) + self.conv_b)
        new_conv_buf = win[:, :, 1:]

        q_raw, k_raw, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q_raw = F.normalize(q_raw.view(B, H, self.d_k), dim=-1, eps=1e-6)
        k_raw = F.normalize(k_raw.view(B, H, self.d_k), dim=-1, eps=1e-6)
        v_raw = v_raw.view(B, H, self.d_v)  # [B, H, d_v]

        if self.use_v_resid and v0 is not None:
            lam_v = torch.sigmoid(self.v_resid_logit).to(v_raw.dtype).view(1, H, 1)
            v = (1.0 - lam_v) * v_raw + lam_v * v0
        else:
            v = v_raw

        gates = self.gates_proj(h)
        alpha = torch.sigmoid(gates[:, 0 * H : 1 * H]).view(B, H, 1, 1)
        beta = torch.sigmoid(gates[:, 1 * H : 2 * H]).view(B, H, 1)
        lam_k = torch.sigmoid(gates[:, 2 * H : 3 * H]).view(B, H, 1)
        k_blend = torch.sigmoid(gates[:, 3 * H : 4 * H]).view(B, H, 1)

        if k_latch.dtype != k_raw.dtype:
            k_latch = k_latch.to(k_raw.dtype)
        k_eff = F.normalize(k_blend * k_latch + (1.0 - k_blend) * k_raw, dim=-1, eps=1e-6)
        k_latch_new = (1.0 - lam_k) * k_latch + lam_k * k_raw

        if self.use_q_latch:
            lam_q = torch.sigmoid(gates[:, 4 * H : 5 * H]).view(B, H, 1)
            q_blend = torch.sigmoid(gates[:, 5 * H : 6 * H]).view(B, H, 1)
            if q_latch.dtype != q_raw.dtype:
                q_latch = q_latch.to(q_raw.dtype)
            q_eff = F.normalize(q_blend * q_latch + (1.0 - q_blend) * q_raw, dim=-1, eps=1e-6)
            q_latch_new = (1.0 - lam_q) * q_latch + lam_q * q_raw
        else:
            q_eff = q_raw
            q_latch_new = q_latch

        if S.dtype != q_eff.dtype:
            S = S.to(q_eff.dtype)
        S_dec = alpha * S
        v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k_eff)
        S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k_eff, beta * (v - v_old))

        o = torch.einsum("bhkd,bhk->bhd", S_new, q_eff)
        o = self.head_norm(o).reshape(B, self.v_total) * F.silu(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_latch_new, q_latch_new), v_raw


class NEXUS5BVResidQLatch(BaseArchitecture):
    """NEXUS-5B: Cross-Layer Value-Residual (v_0 skip) + Dual Event-Gated Q/K Latch (3:1 Hybrid)."""

    name = "NEXUS-5B (V-Resid + Dual Q/K Latch 3:1 Hybrid)"
    paradigm = "NEXUS-5 Lab Variant B: Value-Residual + Dual Event-Gated Q/K Latch"

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(cfg.extra.get("chunk_size", 32))
        hybrid = bool(cfg.extra.get("hybrid", True))
        use_v_resid = bool(cfg.extra.get("use_v_resid", True))
        use_q_latch = bool(cfg.extra.get("use_q_latch", True))
        k_blend_bias_init = float(cfg.extra.get("k_blend_bias_init", -1.2))
        q_blend_bias_init = float(cfg.extra.get("q_blend_bias_init", -1.5))
        v_resid_bias_init = float(cfg.extra.get("v_resid_bias_init", -1.5))

        self.d = d
        self.hybrid = hybrid
        if "name" in cfg.extra:
            self.name = str(cfg.extra["name"])

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        attn_indices = _middle_hybrid_attn_indices(n_layers) if hybrid else set()
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        seen_first_mem = False
        for idx in range(n_layers):
            if idx in attn_indices:
                blocks.append(ALiBiQKNormBlock(d, n_heads))
                self.block_types.append("attn")
            else:
                block_use_v_resid = use_v_resid and seen_first_mem
                seen_first_mem = True
                blocks.append(
                    VResidDualLatchDeltaBlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        use_v_resid=block_use_v_resid,
                        use_q_latch=use_q_latch,
                        k_blend_bias_init=k_blend_bias_init,
                        q_blend_bias_init=q_blend_bias_init,
                        v_resid_bias_init=v_resid_bias_init,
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
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "attn":
                x3, new_st = blk.forward_step(x.unsqueeze(1), st)
                x = x3.squeeze(1)
            else:
                x, new_st, v_raw = blk.forward_step(x, st, v0=v0)
                if v0 is None:
                    v0 = v_raw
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
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "attn":
                x, new_st = blk.forward_parallel(x)
            else:
                x, new_st, v_raw = blk.forward_parallel(x, st, v0=v0)
                if v0 is None:
                    v0 = v_raw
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
    return NEXUS5BVResidQLatch(cfg)
