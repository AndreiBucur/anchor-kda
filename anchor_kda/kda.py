"""Kimi KDA and latent attention reference models."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from anchor_kda.core import (
    ArchConfig,
    BaseArchitecture,
    RMSNorm,
    _middle_hybrid_attn_indices,
    l2_normalize,
    masked_ce_loss,
)
from anchor_kda.ops import fast_causal_conv4

try:
    from anchor_kda.cuda import HAS_FLA_KDA
    from anchor_kda.cuda import try_fla_chunk_kda as _try_fla_chunk_kda
except Exception:
    HAS_FLA_KDA = False
    _try_fla_chunk_kda = None

_KDA_MASK_CACHE: dict[
    tuple[str, int, int, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _get_kda_masks(
    cl: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index if device.index is not None else -1, cl, dtype)
    cached = _KDA_MASK_CACHE.get(key)
    if cached is None:
        # These constants may be reused by autograd after an inference-only first call.
        with torch.inference_mode(False):
            eye4 = torch.eye(min(4, cl), device=device, dtype=dtype).unsqueeze(0)
            tril = torch.tril(torch.ones((cl, cl), device=device, dtype=dtype)).view(1, cl, cl, 1)
            strict_tril = torch.tril(
                torch.ones((cl, cl), device=device, dtype=dtype), diagonal=-1
            ).unsqueeze(0)
        cached = (eye4, tril, strict_tril)
        _KDA_MASK_CACHE[key] = cached
    return cached


def _kda_unit_lower_tri_inv(A: torch.Tensor, eye4: torch.Tensor) -> torch.Tensor:
    """Exact well-conditioned (I + A)^{-1} via recursive 4->8->16 block-triangular inversion."""
    N, C, _ = A.shape
    if C == 16:
        A4 = torch.stack(
            (A[:, 0:4, 0:4], A[:, 4:8, 4:8], A[:, 8:12, 8:12], A[:, 12:16, 12:16]),
            dim=1,
        ).reshape(N * 4, 4, 4)
        inv4 = torch.bmm(eye4 - A4, eye4 + torch.bmm(A4, A4)).view(N, 4, 4, 4)
        I0, I1, I2, I3 = inv4.unbind(dim=1)
        I_bot = torch.cat((I1, I3), dim=0)
        I_top = torch.cat((I0, I2), dim=0)
        L10_4 = torch.cat((A[:, 4:8, 0:4], A[:, 12:16, 8:12]), dim=0)
        B4 = -torch.bmm(torch.bmm(I_bot, L10_4), I_top)
        B01, B23 = B4.split(N, dim=0)
        z4 = torch.zeros_like(I0)
        J0 = torch.cat((torch.cat((I0, z4), dim=-1), torch.cat((B01, I1), dim=-1)), dim=-2)
        J1 = torch.cat((torch.cat((I2, z4), dim=-1), torch.cat((B23, I3), dim=-1)), dim=-2)
        B01_8 = -torch.bmm(torch.bmm(J1, A[:, 8:16, 0:8]), J0)
        z8 = torch.zeros_like(J0)
        return torch.cat((torch.cat((J0, z8), dim=-1), torch.cat((B01_8, J1), dim=-1)), dim=-2)
    if C <= 4:
        eye_c = eye4[:, :C, :C]
        inv = eye_c - A
        if C > 2:
            inv = torch.bmm(inv, eye_c + torch.bmm(A, A))
        return inv
    m = C // 2
    J0 = _kda_unit_lower_tri_inv(A[:, :m, :m], eye4)
    J1 = _kda_unit_lower_tri_inv(A[:, m:, m:], eye4)
    B10 = -torch.bmm(torch.bmm(J1, A[:, m:, :m]), J0)
    z = torch.zeros((N, m, C - m), device=A.device, dtype=A.dtype)
    return torch.cat((torch.cat((J0, z), dim=-1), torch.cat((B10, J1), dim=-1)), dim=-2)


def fast_chunkwise_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    S0: torch.Tensor,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise-parallel WY Kimi Delta Attention (per-channel decay `alpha`).

    Auto-dispatches to `fla.ops.kda.chunk_kda` fused Triton kernel on CUDA when installed;
    otherwise runs the block-triangular WY solve and state recurrence in FP32.

    Shapes:
        q, k:  [B, H, L, d_k]
        v:     [B, H, L, d_v]
        alpha: [B, H, L, d_k]  (per-channel decay in (0, 1))
        beta:  [B, H, L]       (per-head write rate in (0, 2))
        S0:    [B, H, d_k, d_v]
    """
    if q.size(2) == 0:
        raise ValueError("Expected at least one token")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if _try_fla_chunk_kda is not None and q.is_cuda:
        fla_out = _try_fla_chunk_kda(q, k, v, alpha, beta, S0)
        if fla_out is not None:
            return fla_out

    # Autocast would downcast bmm even with explicit float32 inputs.
    with torch.autocast(device_type=q.device.type, enabled=False):
        return _kda_fallback(q, k, v, alpha, beta, S0, chunk_size)


def _kda_fallback(q, k, v, alpha, beta, S0, chunk_size):
    B, H, L, d_k = q.shape
    d_v = v.size(-1)
    orig_dtype = v.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    BH = B * H
    qf = q.to(work_dtype).reshape(BH, L, d_k)
    kf = k.to(work_dtype).reshape(BH, L, d_k)
    vf = v.to(work_dtype).reshape(BH, L, d_v)
    gf = torch.log(alpha.to(work_dtype).clamp(min=1e-4, max=1.0 - 1e-6)).reshape(BH, L, d_k)
    bf = beta.to(work_dtype).reshape(BH, L)
    S = S0.to(work_dtype).reshape(BH, d_k, d_v)

    C = chunk_size
    pad = (C - (L % C)) % C
    if pad > 0:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        gf = F.pad(
            gf, (0, 0, 0, pad)
        )  # log(1.0) = 0.0 -> identity state pass-through on padded tail
        bf = F.pad(bf, (0, pad))  # beta = 0.0 -> zero write on padded tail

    L_pad = L + pad
    nc = L_pad // C
    N = BH * nc

    # Batch ALL intra-chunk computations across [BH * nc] in parallel!
    qc = qf.reshape(N, C, d_k)
    kc = kf.reshape(N, C, d_k)
    vc = vf.reshape(N, C, d_v)
    gc = gf.reshape(N, C, d_k)
    bc = bf.reshape(N, C)

    G = torch.cumsum(gc, dim=1)  # [N, C, d_k] <= 0
    exp_G = torch.exp(G)

    eye4, tril_4d, strict_tril = _get_kda_masks(C, q.device, work_dtype)

    diff_G = (G.unsqueeze(2) - G.unsqueeze(1)).clamp(max=0.0)
    D = torch.exp(diff_G) * tril_4d  # [N, C, C, d_k]
    Dk = D * kc.unsqueeze(1)

    A = (Dk * kc.unsqueeze(2)).sum(dim=-1) * strict_tril * bc.unsqueeze(-1)
    M = (Dk * qc.unsqueeze(2)).sum(dim=-1)
    inv = _kda_unit_lower_tri_inv(A, eye4)

    k_scaled = exp_G * kc
    q_scaled = exp_G * qc
    # Fused intra-chunk WY factors: U = W_v - W_k @ S
    rhs_all = torch.cat(
        (bc.unsqueeze(-1) * k_scaled, bc.unsqueeze(-1) * vc), dim=-1
    )  # [N, C, d_k + d_v]
    W_all = torch.bmm(inv, rhs_all)
    W_k, W_v = W_all.split((d_k, d_v), dim=-1)

    G_end = G[:, -1:, :]
    exp_G_end = torch.exp(G_end).transpose(1, 2)  # [N, d_k, 1]
    k_decay_end = torch.exp((G_end - G).clamp(max=0.0)) * kc  # [N, C, d_k]

    # Reshape back to [BH, nc, ...] for ultra-lightweight inter-chunk state recurrence
    q_scaled_c = q_scaled.view(BH, nc, C, d_k)
    M_c = M.view(BH, nc, C, C)
    W_k_c = W_k.view(BH, nc, C, d_k)
    W_v_c = W_v.view(BH, nc, C, d_v)
    exp_G_end_c = exp_G_end.view(BH, nc, d_k, 1)
    k_decay_end_t = k_decay_end.transpose(1, 2).view(BH, nc, d_k, C)

    outs: list[torch.Tensor] = []
    for ci in range(nc):
        U = W_v_c[:, ci] - torch.bmm(W_k_c[:, ci], S)  # [BH, C, d_v]
        Oc = torch.bmm(q_scaled_c[:, ci], S) + torch.bmm(M_c[:, ci], U)  # [BH, C, d_v]
        outs.append(Oc)
        S = exp_G_end_c[:, ci] * S + torch.bmm(k_decay_end_t[:, ci], U)  # [BH, d_k, d_v]

    O = torch.cat(outs, dim=1)[:, :L, :].reshape(B, H, L, d_v).to(orig_dtype)
    return O, S.reshape(B, H, d_k, d_v).to(orig_dtype)


class KimiKDABlock(nn.Module):
    """Kimi Delta Attention (KDA) block: 4-tap SiLU conv + low-rank per-channel decay + WY Delta-Rule."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 24,
        d_v: int = 32,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        self.chunk_size = chunk_size
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v
        c_qkv = 2 * self.k_total + self.v_total

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, c_qkv, bias=False)
        with torch.no_grad():
            self.qkv_proj.weight[self.k_total : 2 * self.k_total].copy_(
                self.qkv_proj.weight[: self.k_total]
            )

        self.conv_w = nn.Parameter(torch.randn(c_qkv, 4) * 0.05)
        with torch.no_grad():
            self.conv_w[:, 3] = 1.0
        self.conv_b = nn.Parameter(torch.zeros(c_qkv))

        # Fine-grained per-channel decay alpha via Kimi-Linear low-rank bottleneck (named `gates_proj_*` for AdamW under Muon)
        rank_a = max(16, min(self.k_total // 2, d_model // 4))
        self.gates_proj_a_down = nn.Linear(d_model, rank_a, bias=False)
        self.gates_proj_a_up = nn.Linear(rank_a, self.k_total, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.gates_proj_a_up.weight, mean=0.0, std=0.02)
            self.gates_proj_a_up.bias.fill_(3.0)  # slow per-channel retention ~0.953 at init

        # Per-head write rate beta (routed to AdamW)
        self.gates_proj_beta = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj_beta.bias.fill_(-0.5)

        # Kimi-Linear uses sigmoid output gating on low-rank/full output gate
        self.g_out = nn.Linear(d_model, self.v_total, bias=False)
        self.head_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(self.v_total, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def init_state(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        return (S, conv_buf)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if state is None:
            state = self.init_state(x.size(0), x.device)
        return self.forward_parallel(x, state)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L, _ = x.shape
        if L == 0:
            raise ValueError("Expected at least one token")
        H = self.n_heads
        S, conv_buf = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        qkv, new_conv_buf = fast_causal_conv4(qkv_raw, conv_buf, self.conv_w, self.conv_b)

        q, k, v = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = l2_normalize(q.view(B, L, H, self.d_k), eps=1e-6).transpose(1, 2)
        k = l2_normalize(k.view(B, L, H, self.d_k), eps=1e-6).transpose(1, 2)
        v = v.view(B, L, H, self.d_v).transpose(1, 2)

        alpha = (
            torch.sigmoid(self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h))))
            .view(B, L, H, self.d_k)
            .transpose(1, 2)
        )
        beta = torch.sigmoid(self.gates_proj_beta(h)).transpose(1, 2)

        if S.dtype != q.dtype:
            S = S.to(q.dtype)
        o, S_new = fast_chunkwise_kda(q, k, v, alpha, beta, S, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * torch.sigmoid(
            self.g_out(h)
        )
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf)

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B = x.size(0)
        H = self.n_heads
        S, conv_buf = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        win = torch.cat([conv_buf, qkv_raw.unsqueeze(-1)], dim=-1)
        qkv = F.silu((win * self.conv_w.unsqueeze(0)).sum(dim=-1) + self.conv_b)
        new_conv_buf = win[:, :, 1:]

        q, k, v = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = l2_normalize(q.view(B, H, self.d_k), eps=1e-6)
        k = l2_normalize(k.view(B, H, self.d_k), eps=1e-6)
        v = v.view(B, H, self.d_v)

        alpha_raw = torch.sigmoid(self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h)))).view(
            B, H, self.d_k, 1
        )
        beta = torch.sigmoid(self.gates_proj_beta(h)).view(B, H, 1)

        orig_dtype = v.dtype
        if orig_dtype in (torch.float16, torch.bfloat16):
            with torch.autocast(device_type=v.device.type, enabled=False):
                alpha = alpha_raw.float().clamp(min=1e-4, max=1.0 - 1e-6)
                S_dec = alpha * S.float()
                kf, vf, qf, bf = k.float(), v.float(), q.float(), beta.float()
                v_old = torch.einsum("bhkd,bhk->bhd", S_dec, kf)
                S_new_f = S_dec + torch.einsum("bhk,bhd->bhkd", kf, bf * (vf - v_old))
                o = torch.einsum("bhkd,bhk->bhd", S_new_f, qf).to(orig_dtype)
                S_new = S_new_f.to(orig_dtype)
        else:
            with torch.autocast(device_type=v.device.type, enabled=False):
                alpha = alpha_raw.clamp(min=1e-4, max=1.0 - 1e-6)
                if S.dtype != q.dtype:
                    S = S.to(q.dtype)
                S_dec = alpha * S
                v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k)
                S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k, beta * (v - v_old))
                o = torch.einsum("bhkd,bhk->bhd", S_new, q)
        o = self.head_norm(o).reshape(B, self.v_total) * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf)


class MLABlock(nn.Module):
    """Multi-Head Latent Attention (MLA) block (DeepSeek-V3/V4 & Kimi Gated-MLA NoPE).

    Compresses KV into a low-rank latent `c_kv ∈ R^{d_c}` (default `d_c = d // 2` => 4x smaller
    KV cache than storing full K and V) with QK-Norm, NoPE, optional low-rank Q compression,
    and optional Kimi-style sigmoid output gate.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_kv_latent: Optional[int] = None,
        d_q_latent: Optional[int] = None,
        use_output_gate: bool = False,
        ffn_mult: float = 8.0 / 3.0,
    ):
        super().__init__()
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by positive n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_kv_latent = d_kv_latent if d_kv_latent is not None else max(32, d_model // 2)
        self.d_q_latent = d_q_latent
        self.use_output_gate = use_output_gate

        self.norm1 = RMSNorm(d_model)

        # Query path (either compressed DeepSeek-MLA or direct for hybrid Gated-MLA)
        if self.d_q_latent is not None:
            self.w_dq = nn.Linear(d_model, self.d_q_latent, bias=False)
            self.norm_q = RMSNorm(self.d_q_latent)
            self.w_uq = nn.Linear(self.d_q_latent, d_model, bias=False)
        else:
            self.w_q = nn.Linear(d_model, d_model, bias=False)

        # Compressed KV latent path (ONLY c_kv is cached in state!)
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

    def _project_q(self, h: torch.Tensor) -> torch.Tensor:
        if self.d_q_latent is not None:
            return self.w_uq(self.norm_q(self.w_dq(h)))
        return self.w_q(h)

    def forward_parallel(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        H, dh = self.n_heads, self.d_head
        h = self.norm1(x)

        q = self.q_norm(self._project_q(h).view(B, L, H, dh)).transpose(1, 2)
        c_kv = self.norm_kv(self.w_dkv(h))  # [B, L, d_kv_latent] — ONLY tensor cached!
        k = self.k_norm(self.w_uk(c_kv).view(B, L, H, dh)).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, L, H, dh).transpose(1, 2)

        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).contiguous().view(B, L, D)
        if self.use_output_gate:
            o = o * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, c_kv

    forward = forward_parallel

    def forward_step(
        self, x: torch.Tensor, kv_cache: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 1, D]
        B, _, D = x.shape
        H, dh = self.n_heads, self.d_head
        h = self.norm1(x)

        q = self.q_norm(self._project_q(h).view(B, 1, H, dh)).transpose(1, 2)
        c_new = self.norm_kv(self.w_dkv(h))  # [B, 1, d_kv_latent]
        c_kv = (
            c_new
            if kv_cache is None
            else torch.cat([kv_cache.to(c_new.dtype), c_new], dim=1)
        )
        T = c_kv.size(1)

        k = self.k_norm(self.w_uk(c_kv).view(B, T, H, dh)).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, T, H, dh).transpose(1, 2)

        o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        o = o.transpose(1, 2).contiguous().view(B, 1, D)
        if self.use_output_gate:
            o = o * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, c_kv


class KimiKDAHybrid(BaseArchitecture):
    """Kimi-KDA-Hybrid (3:1): 3× Kimi Delta Attention (per-channel decay) + 1× Gated MLA (NoPE)."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        # KDA chunk_size=16 keeps [B*H, C, C, d_k] small & fast on MPS while staying exact
        chunk_size = int(
            cfg.extra.get("kda_chunk_size", min(16, int(cfg.extra.get("chunk_size", 16))))
        )
        d_kv_latent = int(cfg.extra.get("d_kv_latent", max(32, d // 2)))

        self.d = d
        self.name = str(cfg.extra.get("name", "Kimi-KDA-Hybrid (3:1)"))
        self.paradigm = (
            "2026 Frontier Baseline: Kimi-Linear 3:1 KDA (Per-Channel Decay) + Gated MLA (NoPE)"
        )

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        attn_indices = _middle_hybrid_attn_indices(n_layers)
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        for idx in range(n_layers):
            if idx in attn_indices:
                blocks.append(
                    MLABlock(
                        d,
                        n_heads=n_heads,
                        d_kv_latent=d_kv_latent,
                        d_q_latent=None,
                        use_output_gate=True,
                    )
                )
                self.block_types.append("mla")
            else:
                blocks.append(
                    KimiKDABlock(d, n_heads=n_heads, d_k=d_k, d_v=d_v, chunk_size=chunk_size)
                )
                self.block_types.append("kda")
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        layers = [
            None if bt == "mla" else blk.init_state(batch_size, device)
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
            if bt == "mla":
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
        if not L:
            raise ValueError("Expected at least one token")
        if state is not None and state["pos"] > 0:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        if state is None:
            state = self.init_state(B, tokens.device)
        x = self.tok_emb(tokens)
        new_layers = []
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "mla":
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


class DeepSeekMLA(BaseArchitecture):
    """DeepSeek-MLA (V3/V4 blueprint): Full Multi-Head Latent Attention (compressed KV + QK-Norm NoPE)."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_kv_latent = int(cfg.extra.get("d_kv_latent", max(32, d // 2)))
        d_q_latent = int(cfg.extra.get("d_q_latent", max(32, (3 * d) // 4)))
        # Parameter-matched FFN width for small reference models
        ffn_mult = float(cfg.extra.get("ffn_mult", 3.0))

        self.d = d
        self.name = str(cfg.extra.get("name", "DeepSeek-MLA (NoPE)"))
        self.paradigm = (
            "2026 Frontier Baseline: DeepSeek-V4 Multi-Head Latent Attention (4x Compressed KV)"
        )

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [
                MLABlock(
                    d,
                    n_heads=n_heads,
                    d_kv_latent=d_kv_latent,
                    d_q_latent=d_q_latent,
                    use_output_gate=False,
                    ffn_mult=ffn_mult,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        return {"layers": [None for _ in self.blocks], "pos": 0}

    def step(
        self,
        token: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is None:
            state = self.init_state(token.size(0), token.device)
        x = self.tok_emb(token).unsqueeze(1)
        new_layers = []
        for blk, st in zip(self.blocks, state["layers"]):
            x, new_st = blk.forward_step(x, st)
            new_layers.append(new_st)
        logits = self.lm_head(self.norm_f(x.squeeze(1)))
        return logits, {"layers": new_layers, "pos": state["pos"] + 1}, {"compute_steps": 1.0}

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        B, L = tokens.shape
        if not L:
            raise ValueError("Expected at least one token")
        if state is not None and state["pos"] > 0:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        x = self.tok_emb(tokens)
        new_layers = []
        for blk in self.blocks:
            x, new_st = blk.forward_parallel(x)
            new_layers.append(new_st)
        logits = self.lm_head(self.norm_f(x))
        return logits, {"layers": new_layers, "pos": L}, {"compute_steps": 1.0}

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


def create_kimi_kda(cfg: ArchConfig) -> BaseArchitecture:
    return KimiKDAHybrid(cfg)


def create_deepseek_mla(cfg: ArchConfig) -> BaseArchitecture:
    return DeepSeekMLA(cfg)
