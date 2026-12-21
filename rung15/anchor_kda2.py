"""AnchorKDA-2: Dual-Anchor Depth Routing, Stochastic KDA State Reset (SSR), and
Exact O(1)-Decode Ping-Pong SWLA (PP-SWLA) for 3:1 KDA--NoPE MLA Hybrids.

Cleanly ablates three orthogonal, zero-KV-overhead additions on top of local Kimi-KDA:
  1. `use_block_attnres` (Piece 1, peer control from Moonshot AI arXiv:2603.15031):
     Block Attention Residuals over 2-layer half-cycles with isolated embedding block b_0
     and zero-initialized per-sublayer pseudo-queries q_l.
  2. `use_signed_v0` (AnchorKDA-v1) + `use_mla_v0_anchor` (Piece 2):
     Zero-initialized signed per-head token-gated injection of strictly local Layer-0
     values v^{(0)} into deeper KDA layers AND into every sparse NoPE MLA layer's
     pre-norm compressed latent c_kv (0 extra KV-cache bytes, 100% QK-Normed MLA
     absorption compatible).
  3. `ssr_prob` / `ssr_windows` (Piece 3A, training) + `pp_swla_window` (Piece 3B, inference):
     Stochastic KDA State Reset (SSR) resets KDA recurrent states across random chunk-aligned
     segments during training while keeping sparse MLA causal attention unbroken across [0, L),
     inducing crisp MLA retrieval heads at short L_train. Ping-Pong SWLA (PP-SWLA) maintains
     two staggered O(1) KDA states (S_A, S_B) offset by W/2 for bounded-horizon 2x-KDA prefill
     with bit-exact O(1) autoregressive decode parity.

All optional parameters are scoped inside `torch.random.fork_rng` so matched-initialization
ablation arms A0..A7 share bit-identical baseline tensors (`shared_sha256`).
"""

from __future__ import annotations

import math
import random
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, masked_ce_loss
from rung1.baselines_2026.gated_deltanet import RMSNorm
from rung15.fast_ops import fast_causal_conv4
from rung15.models import _middle_hybrid_attn_indices
from rung15.sota_2026_models import fast_chunkwise_kda
from rung15.triton_attnres import (
    MAX_TRITON_C,
    _HAS_TRITON as _HAS_TRITON_ATTNRES,
    fused_block_attnres,
    resolve_attnres_work_dtype,
)


def _unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS normalization with FP32 variance stability and zero FP32 tensor copy on bf16/fp32."""
    if x.dtype == torch.float16:
        return F.rms_norm(x.float(), (x.size(-1),), eps=eps).to(x.dtype)
    return F.rms_norm(x, (x.size(-1),), eps=eps)


class _BlockWeightedSum(torch.autograd.Function):
    """Memory-lean weighted sum over C block tensors without materializing [C, B, ..., D]."""

    @staticmethod
    def forward(ctx, weights: torch.Tensor, *cands: torch.Tensor) -> torch.Tensor:
        # weights: [C, B, ...], cands: C tensors of [B, ..., D]
        work_dtype = resolve_attnres_work_dtype(cands)
        w = weights.to(work_dtype)
        out = cands[0].to(work_dtype) * w[0].unsqueeze(-1)
        for i in range(1, len(cands)):
            c_i = cands[i] if cands[i].dtype == work_dtype else cands[i].to(work_dtype)
            out.addcmul_(c_i, w[i].unsqueeze(-1))
        ctx.save_for_backward(weights, *cands)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        weights = saved[0]
        cands = saved[1:]
        acc_dtype = torch.promote_types(grad_out.dtype, torch.float32)
        for c in cands:
            acc_dtype = torch.promote_types(acc_dtype, c.dtype)
        g_acc = grad_out.to(acc_dtype)
        grad_w = torch.stack(
            [(g_acc * c.to(acc_dtype)).sum(dim=-1).to(weights.dtype) for c in cands],
            dim=0,
        )
        grad_cands = tuple((g_acc * weights[i].to(acc_dtype).unsqueeze(-1)).to(cands[i].dtype) for i in range(len(cands)))
        return (grad_w, *grad_cands)


class BlockAttnResMixer(nn.Module):
    """Depth-wise softmax aggregation over completed blocks + active partial block.

    Implements Moonshot AI's Block AttnRes (arXiv:2603.15031):
        alpha_i = softmax_i(q^T RMSNorm(B_i)),   h_in = sum_i alpha_i B_i
    with q initialized to zero. Uses the exact algebraic identity
        q^T (gamma * rms_unit(B_i)) == (q * gamma)^T rms_unit(B_i)
    with fused Triton kernels on CUDA (and cached `rms_unit(B_i)` + zero-stack
    `_BlockWeightedSum` fallback on CPU/MPS).
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.key_norm = RMSNorm(d_model)
        self.query = nn.Parameter(torch.zeros(d_model))

    def forward(
        self,
        blocks: list[torch.Tensor],
        partial: Optional[torch.Tensor],
        *,
        blocks_u: Optional[list[torch.Tensor]] = None,
        partial_u: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        candidates = blocks if partial is None else [*blocks, partial]
        if len(candidates) == 1:
            return candidates[0]
        work_dtype = resolve_attnres_work_dtype(candidates)
        acc_dtype = torch.promote_types(work_dtype, torch.float32)
        eps = float(self.key_norm.eps)
        if (
            _HAS_TRITON_ATTNRES
            and self.query.is_cuda
            and all(c.is_cuda for c in candidates)
            and len(candidates) <= MAX_TRITON_C
            and candidates[0].size(-1) <= 4096
            and work_dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            q_eff = self.query.to(acc_dtype) * self.key_norm.weight.to(acc_dtype)
            return fused_block_attnres(q_eff, candidates, eps=eps)
        if work_dtype == torch.float16:
            # Keep intermediate grad_logit / grad_u in fp32 so large-scale fp16 activations cannot overflow.
            q_eff = self.query.to(acc_dtype) * self.key_norm.weight.to(acc_dtype)
            return fused_block_attnres(q_eff, candidates, eps=eps, force_pytorch=True)
        if blocks_u is not None:
            norm_cands = (
                blocks_u
                if partial is None
                else [*blocks_u, partial_u if partial_u is not None else _unit_rms_norm(partial, eps=eps)]
            )
        else:
            norm_cands = [_unit_rms_norm(c, eps=eps) for c in candidates]
        q_eff = (self.query.to(acc_dtype) * self.key_norm.weight.to(acc_dtype)).to(work_dtype)
        logits = torch.stack(
            [torch.matmul(u if u.dtype == work_dtype else u.to(work_dtype), q_eff) for u in norm_cands],
            dim=0,
        )
        weights = torch.softmax(logits.to(acc_dtype), dim=0)
        return _BlockWeightedSum.apply(weights, *candidates)


def _run_kda_segments(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
    seg_len: int,
    shift: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run stock `fast_chunkwise_kda` with zero-state resets at `shift + m * seg_len`.

    Batches all full-width interior segments into a single parallel kernel call.
    """
    B, H, L, d_k = q.shape
    d_v = v.size(-1)
    if seg_len >= L and shift == 0:
        S0 = torch.zeros(B, H, d_k, d_v, device=q.device, dtype=v.dtype)
        return fast_chunkwise_kda(q, k, v, alpha, beta, S0, chunk_size=chunk_size)

    pieces: list[torch.Tensor] = []
    S_end: Optional[torch.Tensor] = None
    pos = 0

    if shift > 0:
        end0 = min(shift, L)
        S0 = torch.zeros(B, H, d_k, d_v, device=q.device, dtype=v.dtype)
        o0, S_end = fast_chunkwise_kda(
            q[:, :, :end0], k[:, :, :end0], v[:, :, :end0],
            alpha[:, :, :end0], beta[:, :, :end0], S0, chunk_size=chunk_size,
        )
        pieces.append(o0)
        pos = end0

    rem = L - pos
    n_full = rem // seg_len
    if n_full > 0:
        end_full = pos + n_full * seg_len
        q_f = q[:, :, pos:end_full].reshape(B, H, n_full, seg_len, d_k).transpose(1, 2).reshape(B * n_full, H, seg_len, d_k).contiguous()
        k_f = k[:, :, pos:end_full].reshape(B, H, n_full, seg_len, d_k).transpose(1, 2).reshape(B * n_full, H, seg_len, d_k).contiguous()
        v_f = v[:, :, pos:end_full].reshape(B, H, n_full, seg_len, d_v).transpose(1, 2).reshape(B * n_full, H, seg_len, d_v).contiguous()
        a_f = alpha[:, :, pos:end_full].reshape(B, H, n_full, seg_len, d_k).transpose(1, 2).reshape(B * n_full, H, seg_len, d_k).contiguous()
        b_f = beta[:, :, pos:end_full].reshape(B, H, n_full, seg_len).transpose(1, 2).reshape(B * n_full, H, seg_len).contiguous()
        S0 = torch.zeros(B * n_full, H, d_k, d_v, device=q.device, dtype=v.dtype)
        o_f, S_f = fast_chunkwise_kda(q_f, k_f, v_f, a_f, b_f, S0, chunk_size=chunk_size)
        o_f = o_f.view(B, n_full, H, seg_len, d_v).transpose(1, 2).reshape(B, H, n_full * seg_len, d_v)
        pieces.append(o_f)
        S_end = S_f.view(B, n_full, H, d_k, d_v)[:, -1]
        pos = end_full

    if pos < L:
        S0 = torch.zeros(B, H, d_k, d_v, device=q.device, dtype=v.dtype)
        ot, S_end = fast_chunkwise_kda(
            q[:, :, pos:L], k[:, :, pos:L], v[:, :, pos:L],
            alpha[:, :, pos:L], beta[:, :, pos:L], S0, chunk_size=chunk_size,
        )
        pieces.append(ot)

    assert S_end is not None
    return torch.cat(pieces, dim=2), S_end


def pp_swla_chunkwise_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Ping-Pong SWLA parallel prefill starting from position 0.

    Maintains two staggered KDA states (S_A, S_B) offset by H_w = window_size // 2:
      - S_A resets before t = 0, W, 2W, ...
      - S_B resets before t = H_w, H_w + W, H_w + 2W, ...
    Reads from S_A for t < W, and thereafter reads from whichever state has age in [H_w+1, W].
    Matches `AnchorKDA2Block.forward_step` bit-for-bit across all reset boundaries!
    """
    if window_size <= 0 or window_size % 2 != 0:
        raise ValueError(f"pp_swla window_size must be a positive even integer, got {window_size}")
    B, H, L, d_k = q.shape
    d_v = v.size(-1)
    half_w = window_size // 2

    # Pass A: resets at 0, W, 2W, ...
    o_a, S_a = _run_kda_segments(q, k, v, alpha, beta, chunk_size, window_size, shift=0)

    # Pass B: resets at H_w, H_w + W, ... (not needed until t >= H_w)
    if L <= half_w:
        S_b = torch.zeros(B, H, d_k, d_v, device=q.device, dtype=v.dtype)
        return o_a, S_a, S_b

    o_b_tail, S_b = _run_kda_segments(
        q[:, :, half_w:], k[:, :, half_w:], v[:, :, half_w:],
        alpha[:, :, half_w:], beta[:, :, half_w:], chunk_size, window_size, shift=0,
    )
    if L <= window_size:
        return o_a, S_a, S_b

    o_b_full = torch.cat([o_a[:, :, :half_w], o_b_tail], dim=2)
    t_idx = torch.arange(L, device=q.device)
    use_b = ((t_idx >= window_size) & ((t_idx % window_size) < half_w)).view(1, 1, L, 1)
    o = torch.where(use_b, o_b_full, o_a)
    return o, S_a, S_b


class AnchorMLA2Block(nn.Module):
    """Sparse NoPE Gated MLA block with optional Zero-Byte Signed `v0 -> c_kv` Lexical Anchor
    and training-free Fixed Log-N scaling at inference.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_kv_latent: Optional[int] = None,
        use_output_gate: bool = True,
        logn_ref_len: int = 1024,
        use_mla_v0_anchor: bool = False,
        ffn_mult: float = 8.0 / 3.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_kv_latent = d_kv_latent if d_kv_latent is not None else max(32, d_model // 2)
        self.use_output_gate = use_output_gate
        self.fixed_logn = False
        self.logn_ref_log = math.log(float(logn_ref_len) + 1.0)
        self.use_mla_v0_anchor = use_mla_v0_anchor
        self.n_c0_groups = n_heads if (self.d_kv_latent % n_heads == 0) else 1

        self.norm1 = RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_dkv = nn.Linear(d_model, self.d_kv_latent, bias=False)
        self.norm_kv = RMSNorm(self.d_kv_latent)
        self.w_uk = nn.Linear(self.d_kv_latent, d_model, bias=False)
        self.w_uv = nn.Linear(self.d_kv_latent, d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        if use_output_gate:
            self.g_out = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * ffn_mult) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

        if use_mla_v0_anchor:
            with torch.random.fork_rng(devices=[]):
                self.gates_proj_c0 = nn.Linear(d_model, self.n_c0_groups, bias=True)
            nn.init.zeros_(self.gates_proj_c0.weight)
            nn.init.zeros_(self.gates_proj_c0.bias)

    def _inject_u0(self, c_pre: torch.Tensor, h: torch.Tensor, u0: Optional[torch.Tensor]) -> torch.Tensor:
        if not self.use_mla_v0_anchor or u0 is None:
            return c_pre
        g = torch.tanh(self.gates_proj_c0(h)).to(c_pre.dtype)  # [B, ..., G]
        G = self.n_c0_groups
        c_grp = self.d_kv_latent // G
        u_scaled = (g.unsqueeze(-1) * u0.to(c_pre.dtype).view(*c_pre.shape[:-1], G, c_grp)).reshape_as(c_pre)
        return c_pre + u_scaled

    def _apply_fixed_logn(self, q: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        ratio = (torch.log(pos + 1.0) / self.logn_ref_log).clamp_min(1.0).to(q.dtype)
        return q * ratio

    def attn_parallel(
        self,
        x_in: torch.Tensor,
        u0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute attention residual delta + cached latent c_kv (no extra bytes)."""
        B, L, D = x_in.shape
        H, dh = self.n_heads, self.d_head
        h = self.norm1(x_in)

        q = self.q_norm(self.w_q(h).view(B, L, H, dh)).transpose(1, 2)
        if self.fixed_logn:
            pos = torch.arange(1, L + 1, device=x_in.device, dtype=torch.float32).view(1, 1, L, 1)
            q = self._apply_fixed_logn(q, pos)

        c_pre = self._inject_u0(self.w_dkv(h), h, u0)
        c_kv = self.norm_kv(c_pre)
        k = self.k_norm(self.w_uk(c_kv).view(B, L, H, dh)).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, L, H, dh).transpose(1, 2)

        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).contiguous().view(B, L, D)
        if self.use_output_gate:
            o = o * torch.sigmoid(self.g_out(h))
        return self.out_proj(o), c_kv

    def attn_step(
        self,
        x_in: torch.Tensor,
        kv_cache: Optional[torch.Tensor],
        u0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step attention residual delta + updated latent cache."""
        B, _, D = x_in.shape
        H, dh = self.n_heads, self.d_head
        h = self.norm1(x_in)

        q = self.q_norm(self.w_q(h).view(B, 1, H, dh)).transpose(1, 2)
        c_pre = self._inject_u0(self.w_dkv(h), h, u0)
        c_new = self.norm_kv(c_pre)
        c_kv = c_new if kv_cache is None else torch.cat([kv_cache, c_new], dim=1)
        T = c_kv.size(1)

        if self.fixed_logn:
            pos = torch.tensor(float(T), device=x_in.device, dtype=torch.float32).view(1, 1, 1, 1)
            q = self._apply_fixed_logn(q, pos)

        k = self.k_norm(self.w_uk(c_kv).view(B, T, H, dh)).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, T, H, dh).transpose(1, 2)

        o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        o = o.transpose(1, 2).contiguous().view(B, 1, D)
        if self.use_output_gate:
            o = o * torch.sigmoid(self.g_out(h))
        return self.out_proj(o), c_kv

    def ffn(self, x_in: torch.Tensor) -> torch.Tensor:
        h2 = self.norm2(x_in)
        return self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class AnchorKDA2Block(nn.Module):
    """Per-channel KDA block supporting signed v_0, SSR training resets, and exact PP-SWLA decode."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        chunk_size: int = 64,
        use_gated_v0: bool = False,
        ffn_mult: float = 8.0 / 3.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
        self.use_gated_v0 = use_gated_v0
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v
        c_qkv = 2 * self.k_total + self.v_total

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, c_qkv, bias=False)
        with torch.no_grad():
            self.qkv_proj.weight[self.k_total : 2 * self.k_total].copy_(self.qkv_proj.weight[: self.k_total])

        self.conv_w = nn.Parameter(torch.randn(c_qkv, 4) * 0.05)
        with torch.no_grad():
            self.conv_w[:, 3] = 1.0
        self.conv_b = nn.Parameter(torch.zeros(c_qkv))

        rank_a = max(16, min(self.k_total // 2, d_model // 4))
        self.gates_proj_a_down = nn.Linear(d_model, rank_a, bias=False)
        self.gates_proj_a_up = nn.Linear(rank_a, self.k_total, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.gates_proj_a_up.weight, mean=0.0, std=0.02)
            self.gates_proj_a_up.bias.fill_(3.0)

        # Standard beta in (0, 1) — expanded beta in (0, 2) was demoted in AnchorKDA-v1.
        self.gates_proj_beta = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj_beta.bias.fill_(-0.5)

        if use_gated_v0:
            with torch.random.fork_rng(devices=[]):
                self.gates_proj_v0 = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.gates_proj_v0.weight)
            nn.init.zeros_(self.gates_proj_v0.bias)

        self.g_out = nn.Linear(d_model, self.v_total, bias=False)
        self.head_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(self.v_total, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * ffn_mult) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        *,
        pp_swla: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        S_a = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        S_b = torch.zeros_like(S_a) if pp_swla else None
        return (S_a, conv_buf, S_b)

    def attn_parallel(
        self,
        x_in: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        *,
        v0: Optional[torch.Tensor] = None,
        ssr_spec: Optional[tuple[int, int]] = None,
        pp_swla_window: Optional[int] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]:
        B, L, _ = x_in.shape
        H = self.n_heads
        S_a, conv_buf, _ = state
        h = self.norm1(x_in)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        qkv, new_conv_buf = fast_causal_conv4(qkv_raw, conv_buf, self.conv_w, self.conv_b)

        q, k, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = F.normalize(q.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k = F.normalize(k.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v_raw = v_raw.view(B, L, H, self.d_v).transpose(1, 2)

        if self.use_gated_v0 and v0 is not None:
            g_v0 = torch.tanh(self.gates_proj_v0(h)).transpose(1, 2).unsqueeze(-1).to(v_raw.dtype)
            v = v_raw + g_v0 * v0
        else:
            v = v_raw

        alpha_logit = self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h))).view(B, L, H, self.d_k).transpose(1, 2)
        beta_logit = self.gates_proj_beta(h).transpose(1, 2)
        alpha = torch.sigmoid(alpha_logit)
        beta = torch.sigmoid(beta_logit)

        if pp_swla_window is not None:
            o, S_a_new, S_b_new = pp_swla_chunkwise_kda(
                q, k, v, alpha, beta, chunk_size=self.chunk_size, window_size=pp_swla_window,
            )
            new_state = (S_a_new, new_conv_buf, S_b_new)
        elif ssr_spec is not None:
            seg_len, shift = ssr_spec
            o, S_a_new = _run_kda_segments(q, k, v, alpha, beta, self.chunk_size, seg_len, shift=shift)
            new_state = (S_a_new, new_conv_buf, None)
        else:
            if S_a.dtype != v.dtype:
                S_a = S_a.to(v.dtype)
            o, S_a_new = fast_chunkwise_kda(q, k, v, alpha, beta, S_a, chunk_size=self.chunk_size)
            new_state = (S_a_new, new_conv_buf, None)

        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * torch.sigmoid(self.g_out(h))
        return self.out_proj(o), new_state, v_raw

    def attn_step(
        self,
        x_in: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        *,
        pos: int,
        v0: Optional[torch.Tensor] = None,
        pp_swla_window: Optional[int] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]:
        B = x_in.size(0)
        H = self.n_heads
        S_a, conv_buf, S_b = state
        h = self.norm1(x_in)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        win = torch.cat([conv_buf, qkv_raw.unsqueeze(-1)], dim=-1)
        qkv = F.silu((win * self.conv_w.unsqueeze(0)).sum(dim=-1) + self.conv_b)
        new_conv_buf = win[:, :, 1:]

        q, k, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = F.normalize(q.view(B, H, self.d_k), dim=-1, eps=1e-6)
        k = F.normalize(k.view(B, H, self.d_k), dim=-1, eps=1e-6)
        v_raw = v_raw.view(B, H, self.d_v)

        if self.use_gated_v0 and v0 is not None:
            g_v0 = torch.tanh(self.gates_proj_v0(h)).unsqueeze(-1).to(v_raw.dtype)
            v = v_raw + g_v0 * v0
        else:
            v = v_raw

        alpha_logit = self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h))).view(B, H, self.d_k)
        beta_logit = self.gates_proj_beta(h)
        alpha = torch.sigmoid(alpha_logit).clamp(min=1e-4, max=1.0 - 1e-6).unsqueeze(-1)
        beta = torch.sigmoid(beta_logit).unsqueeze(-1)

        if S_a.dtype != v.dtype:
            S_a = S_a.to(v.dtype)

        if pp_swla_window is not None:
            half_w = pp_swla_window // 2
            if S_b is None:
                S_b = torch.zeros_like(S_a)
            elif S_b.dtype != v.dtype:
                S_b = S_b.to(v.dtype)
            r = pos % pp_swla_window
            if r == 0:
                S_a = torch.zeros_like(S_a)
            if r == half_w:
                S_b = torch.zeros_like(S_b)

            # Update S_a always; update S_b once pos >= half_w (batched delta-rule step!).
            S_a_dec = alpha * S_a
            v_old_a = torch.einsum("bhkd,bhk->bhd", S_a_dec, k)
            S_a_new = S_a_dec + torch.einsum("bhk,bhd->bhkd", k, beta * (v - v_old_a))

            if pos >= half_w:
                S_b_dec = alpha * S_b
                v_old_b = torch.einsum("bhkd,bhk->bhd", S_b_dec, k)
                S_b_new = S_b_dec + torch.einsum("bhk,bhd->bhkd", k, beta * (v - v_old_b))
            else:
                S_b_new = S_b

            S_read = S_b_new if (pos >= pp_swla_window and r < half_w) else S_a_new
            o = torch.einsum("bhkd,bhk->bhd", S_read, q)
            new_state = (S_a_new, new_conv_buf, S_b_new)
        else:
            S_dec = alpha * S_a
            v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k)
            S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k, beta * (v - v_old))
            o = torch.einsum("bhkd,bhk->bhd", S_new, q)
            new_state = (S_new, new_conv_buf, None)

        o = self.head_norm(o).reshape(B, self.v_total) * torch.sigmoid(self.g_out(h))
        return self.out_proj(o), new_state, v_raw

    def ffn(self, x_in: torch.Tensor) -> torch.Tensor:
        h2 = self.norm2(x_in)
        return self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class AnchorKDA2(BaseArchitecture):
    """AnchorKDA-2 3:1 Hybrid Architecture with clean Piece 1 / 2 / 3 ablation switches."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 12))
        n_heads = int(cfg.extra.get("n_heads", 8))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(cfg.extra.get("kda_chunk_size", int(cfg.extra.get("chunk_size", 64))))
        d_kv_latent = int(cfg.extra.get("d_kv_latent", max(32, d // 2)))
        logn_ref_len = int(cfg.extra.get("logn_ref_len", 1024))

        self.use_block_attnres = bool(cfg.extra.get("use_block_attnres", False))
        self.attnres_block_size = int(cfg.extra.get("attnres_block_size", 2))
        self.use_signed_v0 = bool(cfg.extra.get("use_signed_v0", False))
        self.use_mla_v0_anchor = bool(cfg.extra.get("use_mla_v0_anchor", False))
        self.ssr_prob = float(cfg.extra.get("ssr_prob", 0.0))
        self.ssr_windows = tuple(int(w) for w in cfg.extra.get("ssr_windows", (128, 256, 512)))
        self.pp_swla_window: Optional[int] = cfg.extra.get("pp_swla_window", None)
        if self.pp_swla_window is not None:
            self.pp_swla_window = int(self.pp_swla_window)
        self.detach_v0 = bool(cfg.extra.get("detach_v0", False))

        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.d_kv_latent = d_kv_latent
        self.chunk_size = chunk_size
        self.name = str(cfg.extra.get("name", "AnchorKDA-2 (3:1)"))
        self.paradigm = "AnchorKDA-2: BlockAttnRes + Dual Signed v0/c_kv Anchor + SSR / PP-SWLA"
        self._ssr_rng = random.Random(int(cfg.seed) + 77777)

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        attn_indices = _middle_hybrid_attn_indices(n_layers)
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        seen_first_kda = False
        for idx in range(n_layers):
            if idx in attn_indices:
                blocks.append(
                    AnchorMLA2Block(
                        d,
                        n_heads=n_heads,
                        d_kv_latent=d_kv_latent,
                        use_output_gate=True,
                        logn_ref_len=logn_ref_len,
                        use_mla_v0_anchor=self.use_mla_v0_anchor,
                    )
                )
                self.block_types.append("mla")
            else:
                blk_v0 = self.use_signed_v0 and seen_first_kda
                seen_first_kda = True
                blocks.append(
                    AnchorKDA2Block(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        use_gated_v0=blk_v0,
                    )
                )
                self.block_types.append("kda")
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # Scoped RNG for optional AnchorKDA-2 modules so shared baseline tensors match bit-for-bit.
        if self.use_mla_v0_anchor:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(cfg.seed) + 31337)
                self.v0_to_ckv = nn.Linear(n_heads * d_v, d_kv_latent, bias=False)
                self.v0_ckv_norm = RMSNorm(d_kv_latent)

        if self.use_block_attnres:
            with torch.random.fork_rng(devices=[]):
                # Layer 0 has only 1 candidate ([tok_emb]), so omit a dead mixer at index 0.
                self.attn_mixers = nn.ModuleList(
                    [nn.Identity() if i == 0 else BlockAttnResMixer(d) for i in range(n_layers)]
                )
                self.ffn_mixers = nn.ModuleList([BlockAttnResMixer(d) for _ in range(n_layers)])
                self.final_mixer = BlockAttnResMixer(d)

        if self.pp_swla_window is not None:
            self._validate_pp_swla_window(self.pp_swla_window)

    @staticmethod
    def _validate_pp_swla_window(window: int) -> int:
        w = int(window)
        if w <= 0 or w % 2 != 0:
            raise ValueError(f"pp_swla_window must be a positive even integer, got {window}")
        return w

    def set_inference_controls(
        self,
        *,
        fixed_logn: Optional[bool] = None,
        pp_swla_window: Optional[int] = None,
        clear_pp_swla: bool = False,
    ) -> None:
        """Toggle training-free Fixed Log-N and/or Ping-Pong SWLA at inference."""
        if fixed_logn is not None:
            for bt, blk in zip(self.block_types, self.blocks):
                if bt == "mla":
                    blk.fixed_logn = bool(fixed_logn)
        if clear_pp_swla:
            self.pp_swla_window = None
        elif pp_swla_window is not None:
            self.pp_swla_window = self._validate_pp_swla_window(pp_swla_window)

    def _sample_ssr_spec(self, seq_len: int) -> Optional[tuple[int, int]]:
        if not self.training or self.ssr_prob <= 0.0:
            return None
        valid = [w for w in self.ssr_windows if 0 < w < seq_len and w % self.chunk_size == 0]
        if not valid or self._ssr_rng.random() >= self.ssr_prob:
            return None
        w = self._ssr_rng.choice(valid)
        half = w // 2
        shift = half if (half >= self.chunk_size and half % self.chunk_size == 0 and self._ssr_rng.random() < 0.5) else 0
        return (w, shift)

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        use_pp = self.pp_swla_window is not None
        layers = [
            None if bt == "mla" else blk.init_state(batch_size, device, pp_swla=use_pp)
            for blk, bt in zip(self.blocks, self.block_types)
        ]
        return {"layers": layers, "pos": 0}

    def _project_u0(self, v0: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if not self.use_mla_v0_anchor or v0 is None:
            return None
        if v0.ndim == 4:
            # [B, H, L, d_v] -> [B, L, H*d_v]
            B, H, L, dv = v0.shape
            flat = v0.transpose(1, 2).contiguous().view(B, L, H * dv)
        else:
            # [B, H, d_v] -> [B, 1, H*d_v]
            B, H, dv = v0.shape
            flat = v0.contiguous().view(B, 1, H * dv)
        return self.v0_ckv_norm(self.v0_to_ckv(flat))

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
        *,
        ssr_override: Optional[tuple[int, int]] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        B, L = tokens.shape
        if state is not None and state["pos"] > 0:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        if state is None:
            state = self.init_state(B, tokens.device)

        x = self.tok_emb(tokens)
        ar_work_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.is_cuda and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )
        max_cands = 1 + math.ceil(self.n_layers / max(1, self.attnres_block_size))
        use_fused_triton_ar = (
            self.use_block_attnres
            and _HAS_TRITON_ATTNRES
            and x.is_cuda
            and max_cands <= MAX_TRITON_C
            and x.size(-1) <= 4096
            and ar_work_dtype in (torch.bfloat16, torch.float16, torch.float32)
        )
        # Under CUDA autocast, cast tok_emb ONCE so all mixers share one tensor (0 duplicate copies).
        x_b0 = (x.to(ar_work_dtype) if (self.use_block_attnres and x.dtype != ar_work_dtype) else x)
        completed: list[torch.Tensor] = [x_b0] if self.use_block_attnres else []
        completed_u: Optional[list[torch.Tensor]] = (
            [_unit_rms_norm(x_b0)] if (self.use_block_attnres and not use_fused_triton_ar) else None
        )
        partial: Optional[torch.Tensor] = None
        partial_u: Optional[torch.Tensor] = None

        ssr_spec = ssr_override if ssr_override is not None else self._sample_ssr_spec(L)
        pp_win = None if self.training else self.pp_swla_window

        new_layers = []
        v0: Optional[torch.Tensor] = None
        u0: Optional[torch.Tensor] = None

        for idx, (blk, bt, st) in enumerate(zip(self.blocks, self.block_types, state["layers"])):
            x_attn_in = (
                (x if idx == 0 else self.attn_mixers[idx](completed, partial, blocks_u=completed_u, partial_u=partial_u))
                if self.use_block_attnres
                else x
            )
            if bt == "mla":
                delta_attn, new_st = blk.attn_parallel(x_attn_in, u0=u0)
            else:
                delta_attn, new_st, v_raw = blk.attn_parallel(
                    x_attn_in, st, v0=v0, ssr_spec=ssr_spec, pp_swla_window=pp_win,
                )
                if v0 is None:
                    v0 = v_raw.detach() if self.detach_v0 else v_raw
                    u0 = self._project_u0(v0)
            new_layers.append(new_st)

            if self.use_block_attnres:
                partial = delta_attn if partial is None else (partial + delta_attn)
                partial_u = None if use_fused_triton_ar else _unit_rms_norm(partial)
                x_ffn_in = self.ffn_mixers[idx](completed, partial, blocks_u=completed_u, partial_u=partial_u)
                delta_ffn = blk.ffn(x_ffn_in)
                partial = partial + delta_ffn
                if (idx + 1) % self.attnres_block_size == 0 or (idx + 1) == self.n_layers:
                    completed.append(partial)
                    if completed_u is not None:
                        completed_u.append(_unit_rms_norm(partial))
                    partial = None
                    partial_u = None
                else:
                    partial_u = None if use_fused_triton_ar else _unit_rms_norm(partial)
            else:
                x = x + delta_attn
                x = x + blk.ffn(x)

        x_out = self.final_mixer(completed, partial, blocks_u=completed_u, partial_u=partial_u) if self.use_block_attnres else x
        logits = self.lm_head(self.norm_f(x_out))
        return logits, {"layers": new_layers, "pos": state["pos"] + L}, {"compute_steps": 1.0, "ssr_spec": ssr_spec}

    def forward(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        return self.forward_sequence(tokens, state=state, feedback=feedback)

    def step(
        self,
        token: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is None:
            state = self.init_state(token.size(0), token.device)
        pos = int(state["pos"])
        x = self.tok_emb(token)
        ar_work_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.is_cuda and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )
        max_cands = 1 + math.ceil(self.n_layers / max(1, self.attnres_block_size))
        use_fused_triton_ar = (
            self.use_block_attnres
            and _HAS_TRITON_ATTNRES
            and x.is_cuda
            and max_cands <= MAX_TRITON_C
            and x.size(-1) <= 4096
            and ar_work_dtype in (torch.bfloat16, torch.float16, torch.float32)
        )
        x_b0 = (x.to(ar_work_dtype) if (self.use_block_attnres and x.dtype != ar_work_dtype) else x)
        completed: list[torch.Tensor] = [x_b0] if self.use_block_attnres else []
        completed_u: Optional[list[torch.Tensor]] = (
            [_unit_rms_norm(x_b0)] if (self.use_block_attnres and not use_fused_triton_ar) else None
        )
        partial: Optional[torch.Tensor] = None
        partial_u: Optional[torch.Tensor] = None

        pp_win = None if self.training else self.pp_swla_window
        new_layers = []
        v0: Optional[torch.Tensor] = None
        u0: Optional[torch.Tensor] = None

        for idx, (blk, bt, st) in enumerate(zip(self.blocks, self.block_types, state["layers"])):
            x_attn_in = (
                (x if idx == 0 else self.attn_mixers[idx](completed, partial, blocks_u=completed_u, partial_u=partial_u))
                if self.use_block_attnres
                else x
            )
            if bt == "mla":
                delta3, new_st = blk.attn_step(x_attn_in.unsqueeze(1), st, u0=u0)
                delta_attn = delta3.squeeze(1)
            else:
                delta_attn, new_st, v_raw = blk.attn_step(
                    x_attn_in, st, pos=pos, v0=v0, pp_swla_window=pp_win,
                )
                if v0 is None:
                    v0 = v_raw.detach() if self.detach_v0 else v_raw
                    u0 = self._project_u0(v0)
            new_layers.append(new_st)

            if self.use_block_attnres:
                partial = delta_attn if partial is None else (partial + delta_attn)
                partial_u = None if use_fused_triton_ar else _unit_rms_norm(partial)
                x_ffn_in = self.ffn_mixers[idx](completed, partial, blocks_u=completed_u, partial_u=partial_u)
                delta_ffn = blk.ffn(x_ffn_in)
                partial = partial + delta_ffn
                if (idx + 1) % self.attnres_block_size == 0 or (idx + 1) == self.n_layers:
                    completed.append(partial)
                    if completed_u is not None:
                        completed_u.append(_unit_rms_norm(partial))
                    partial = None
                    partial_u = None
                else:
                    partial_u = None if use_fused_triton_ar else _unit_rms_norm(partial)
            else:
                x = x + delta_attn
                x = x + blk.ffn(x)

        x_out = self.final_mixer(completed, partial, blocks_u=completed_u, partial_u=partial_u) if self.use_block_attnres else x
        logits = self.lm_head(self.norm_f(x_out))
        return logits, {"layers": new_layers, "pos": pos + 1}, {"compute_steps": 1.0}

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


# Pre-registered Stage-1 9-arm matched-init ablation table
ANCHORKDA2_ARMS: dict[str, dict[str, Any]] = {
    "A0_kimi_base": dict(
        use_block_attnres=False, use_signed_v0=False, use_mla_v0_anchor=False, ssr_prob=0.0,
    ),
    "A1_signed_v0": dict(
        use_block_attnres=False, use_signed_v0=True, use_mla_v0_anchor=False, ssr_prob=0.0,
    ),
    "A2_block_attnres": dict(
        use_block_attnres=True, use_signed_v0=False, use_mla_v0_anchor=False, ssr_prob=0.0,
    ),
    "A3_attnres_signed_v0": dict(
        use_block_attnres=True, use_signed_v0=True, use_mla_v0_anchor=False, ssr_prob=0.0,
    ),
    "A4_dual_anchor": dict(
        use_block_attnres=True, use_signed_v0=True, use_mla_v0_anchor=True, ssr_prob=0.0,
    ),
    "A5_anchorkda2_ssr": dict(
        use_block_attnres=True, use_signed_v0=True, use_mla_v0_anchor=True, ssr_prob=0.5,
    ),
    "A5b_base_ssr": dict(
        use_block_attnres=False, use_signed_v0=False, use_mla_v0_anchor=False, ssr_prob=0.5,
    ),
    "A6_fast_dual_ssr": dict(
        use_block_attnres=False, use_signed_v0=True, use_mla_v0_anchor=True, ssr_prob=0.5,
    ),
    "A7_fast_dual_nossr": dict(
        use_block_attnres=False, use_signed_v0=True, use_mla_v0_anchor=True, ssr_prob=0.0,
    ),
}

SCALE_PRESETS_V2: dict[str, dict[str, Any]] = {
    "dryrun": dict(vocab_size=256, d_model=64, n_layers=4, n_heads=4, d_k=16, d_v=16, chunk_size=16, max_params=2_000_000),
    "68m": dict(vocab_size=50304, d_model=512, n_layers=12, n_heads=8, d_k=64, d_v=64, chunk_size=64, max_params=75_000_000),
    "164m": dict(vocab_size=50304, d_model=768, n_layers=16, n_heads=12, d_k=64, d_v=64, chunk_size=64, max_params=180_000_000),
}


def create_anchor_kda2(
    arm: str = "A5_anchorkda2_ssr",
    scale: str = "68m",
    *,
    seed: int = 42,
    logn_ref_len: int = 1024,
    overrides: Optional[dict[str, Any]] = None,
) -> AnchorKDA2:
    """Deterministic matched-init factory for AnchorKDA-2 arms (`A0..A7`)."""
    if arm not in ANCHORKDA2_ARMS:
        raise ValueError(f"Unknown arm {arm!r}. Choose from {sorted(ANCHORKDA2_ARMS)}")
    if scale not in SCALE_PRESETS_V2:
        raise ValueError(f"Unknown scale {scale!r}. Choose from {sorted(SCALE_PRESETS_V2)}")
    preset = dict(SCALE_PRESETS_V2[scale])
    extra: dict[str, Any] = {
        "n_layers": preset["n_layers"],
        "n_heads": preset["n_heads"],
        "d_k": preset["d_k"],
        "d_v": preset["d_v"],
        "kda_chunk_size": preset["chunk_size"],
        "logn_ref_len": logn_ref_len,
        "name": f"AnchorKDA2-{arm} ({scale})",
        **ANCHORKDA2_ARMS[arm],
    }
    if overrides:
        extra.update(overrides)
    vocab_size = int(extra.pop("vocab_size", preset["vocab_size"]))
    d_model = int(extra.pop("d_model", preset["d_model"]))
    max_params = int(extra.pop("max_params", preset["max_params"]))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return AnchorKDA2(
            ArchConfig(vocab_size=vocab_size, d_model=d_model, max_params=max_params, seed=seed, extra=extra)
        )
