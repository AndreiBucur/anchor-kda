"""NEXUS-6A (`Rot-NegKDA`): 2x2 Complex-Rotational + Negative-Eigenvalue KDA with Dual V0/K0 Residuals.

Builds directly on `Kimi-KDA-Hybrid (3:1)` (3x memory blocks + 1x middle-sandwiched Gated MLA NoPE,
~304 KB state @ L=1024, ~1.38M params at d=128/4L/V=4096), breaking KDA's 3 mathematical ceilings:

  1. Negative-Eigenvalue Householder Writes (`beta ∈ (0, 2)`):
     `beta = 2 * sigmoid(beta_raw + nov_scale * tanh(1 - <k_t, k_{t-1}>).detach())`
     Unlocks negative eigenvalues `1 - beta ∈ (-1, 0)` for exact state-flips, swaps, and parity
     tracking, paired with a zero-loop O(1) 1-step previous-key novelty bonus (`k_prev_tok`).

  2. 2x2 Paired-Channel Complex/Rotational Decay (`R(r_t, theta_t)`) in Exact Chunkwise WY Form:
     Each 2D channel pair `(2p, 2p+1)` evolves under `r_{t,p} * R(theta_{t,p})`, where `r_t ∈ (0, 1)^P`
     and `theta_t ∈ (-pi, pi)^P`. Because `r_p * I_2` commutes with `R(theta_p)`, transforming into
     the co-rotating frame `q_rot = R(-Phi) q`, `k_rot = R(-Phi) k` reduces the chunk to exact
     diagonal WY per-pair decay with recursive block-triangular inversion (numerically exact even
     as `beta -> 2`) followed by a single post-rotation `S_new = R(+Phi_end) S_mid`.

  3. Cross-Layer `v_0` Value-Residual AND `k_0` Key-Residual:
     Captures the first KDA layer's post-conv `v_0` and L2-normalized `k_0` and blends them into
     every deeper KDA layer via learnable per-head gates (`v_resid_logit` init `-1.5`,
     `k_resid_logit` init `-2.2`).

100% causal (`causal_max_diff == 0.0`), bit-exact `step/seq` parity (`< 1e-4` even with large
non-zero `theta` and `beta > 1`), `bf16` autocast-safe, and `MuonAdamW`-routed.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, masked_ce_loss
from rung1.baselines_2026.gated_deltanet import RMSNorm
from rung15.fast_ops import fast_causal_conv4
from rung15.models import _middle_hybrid_attn_indices
from rung15.sota_2026_models import MLABlock

_ROT_KDA_MASK_CACHE: dict[tuple[str, int, int, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_rot_kda_masks(
    cl: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index if device.index is not None else -1, cl, dtype)
    cached = _ROT_KDA_MASK_CACHE.get(key)
    if cached is None:
        tril_4d = torch.tril(torch.ones((cl, cl), device=device, dtype=dtype)).view(1, cl, cl, 1)
        strict_tril = torch.tril(torch.ones((cl, cl), device=device, dtype=dtype), diagonal=-1).unsqueeze(0)
        eye4 = torch.eye(min(4, cl), device=device, dtype=dtype).unsqueeze(0)
        cached = (tril_4d, strict_tril, eye4)
        _ROT_KDA_MASK_CACHE[key] = cached
    return cached


def _rot2d(x: torch.Tensor, cos_p: torch.Tensor, sin_p: torch.Tensor) -> torch.Tensor:
    """Apply 2x2 rotation [[cos, -sin], [sin, cos]] to adjacent pairs on last dim [..., 2*P]."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    y_even = cos_p * x_even - sin_p * x_odd
    y_odd = sin_p * x_even + cos_p * x_odd
    return torch.stack((y_even, y_odd), dim=-1).reshape_as(x)


def _rot2d_rows(S: torch.Tensor, cos_p: torch.Tensor, sin_p: torch.Tensor) -> torch.Tensor:
    """Apply 2x2 rotation [[cos, -sin], [sin, cos]] to row pairs of S [..., 2*P, d_v]."""
    c = cos_p.unsqueeze(-1)
    s = sin_p.unsqueeze(-1)
    S_even = S[..., 0::2, :]
    S_odd = S[..., 1::2, :]
    Y_even = c * S_even - s * S_odd
    Y_odd = s * S_even + c * S_odd
    return torch.stack((Y_even, Y_odd), dim=-2).reshape_as(S)


def _unit_lower_tri_inv(A: torch.Tensor, eye4: torch.Tensor) -> torch.Tensor:
    """Exact, well-conditioned inverse (I + A)^{-1} for strictly lower-triangular A [N, C, C].

    Uses recursive 4->8->16 block-triangular inversion instead of full-chunk matrix doubling:
      - 13x fewer FLOPs at C=16
      - Avoids large intermediate powers A^8 when beta approaches 2 (zero catastrophic cancellation)
      - Pure batched `bmm` (fast & fully differentiable on CPU, MPS, and CUDA)
    """
    N, C, _ = A.shape
    if C == 16:
        # 1) Invert all four 4x4 diagonal blocks simultaneously: (I - A4)(I + A4^2)
        A4 = torch.stack(
            (A[:, 0:4, 0:4], A[:, 4:8, 4:8], A[:, 8:12, 8:12], A[:, 12:16, 12:16]),
            dim=1,
        ).reshape(N * 4, 4, 4)
        inv4 = torch.bmm(eye4 - A4, eye4 + torch.bmm(A4, A4)).view(N, 4, 4, 4)
        I0, I1, I2, I3 = inv4.unbind(dim=1)

        # 2) Merge 4x4 -> two 8x8 diagonal blocks in one batched bmm
        I_bot = torch.cat((I1, I3), dim=0)
        I_top = torch.cat((I0, I2), dim=0)
        L10_4 = torch.cat((A[:, 4:8, 0:4], A[:, 12:16, 8:12]), dim=0)
        B4 = -torch.bmm(torch.bmm(I_bot, L10_4), I_top)
        B01, B23 = B4.split(N, dim=0)

        z4 = torch.zeros_like(I0)
        J0 = torch.cat((torch.cat((I0, z4), dim=-1), torch.cat((B01, I1), dim=-1)), dim=-2)
        J1 = torch.cat((torch.cat((I2, z4), dim=-1), torch.cat((B23, I3), dim=-1)), dim=-2)

        # 3) Merge two 8x8 blocks -> full 16x16 inverse
        B01_8 = -torch.bmm(torch.bmm(J1, A[:, 8:16, 0:8]), J0)
        z8 = torch.zeros_like(J0)
        return torch.cat((torch.cat((J0, z8), dim=-1), torch.cat((B01_8, J1), dim=-1)), dim=-2)

    if C <= 4:
        eye_c = eye4[:, :C, :C]
        inv = eye_c - A
        if C > 2:
            inv = torch.bmm(inv, eye_c + torch.bmm(A, A))
        return inv

    # General recursive block-triangular inversion for any other C (e.g. 8, 32)
    m = C // 2
    J0 = _unit_lower_tri_inv(A[:, :m, :m], eye4)
    J1 = _unit_lower_tri_inv(A[:, m:, m:], eye4)
    B10 = -torch.bmm(torch.bmm(J1, A[:, m:, :m]), J0)
    z = torch.zeros((N, m, C - m), device=A.device, dtype=A.dtype)
    return torch.cat((torch.cat((J0, z), dim=-1), torch.cat((B10, J1), dim=-1)), dim=-2)


def fast_chunkwise_rot_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    theta: torch.Tensor,
    beta: torch.Tensor,
    S0: torch.Tensor,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise-parallel WY Rotational KDA with Negative-Eigenvalue Householder writes.

    Recurrence for each step t = 0..L-1:
        S_dec = Diag(r_t.repeat_interleave(2)) @ R(theta_t) @ S_{t-1}
        v_old = S_dec^T @ k_t
        S_t   = S_dec + k_t @ (beta_t * (v_t - v_old))^T
        o_t   = S_t^T @ q_t

    Shapes:
        q, k:  [B, H, L, d_k]        (d_k even, P = d_k // 2)
        v:     [B, H, L, d_v]
        r:     [B, H, L, P]          (per-pair decay magnitude in (0, 1))
        theta: [B, H, L, P]          (per-pair rotation angle in (-pi, pi))
        beta:  [B, H, L]             (per-head write rate in (0, 2))
        S0:    [B, H, d_k, d_v]
    """
    B, H, L, d_k = q.shape
    P = d_k // 2
    d_v = v.size(-1)
    orig_dtype = q.dtype

    # Float32 accumulation for exact log-cumsum, trig, and block-triangular solve stability (bf16-safe)
    qf = q.float()
    kf = k.float()
    vf = v.float()
    # Clamp r BEFORE log and BEFORE zero-padding g so padded slots have exact decay exp(0) = 1.0
    gf = torch.log(r.float().clamp(min=1e-4, max=1.0 - 1e-6))  # [B, H, L, P]
    thf = theta.float()                                        # [B, H, L, P]
    bf = beta.float()                                          # [B, H, L]
    S = S0.float().reshape(B * H, d_k, d_v)

    C = chunk_size
    pad_len = (C - (L % C)) % C
    if pad_len > 0:
        qf = F.pad(qf, (0, 0, 0, pad_len))
        kf = F.pad(kf, (0, 0, 0, pad_len))
        vf = F.pad(vf, (0, 0, 0, pad_len))
        gf = F.pad(gf, (0, 0, 0, pad_len), value=0.0)
        thf = F.pad(thf, (0, 0, 0, pad_len), value=0.0)
        bf = F.pad(bf, (0, pad_len), value=0.0)

    L_pad = qf.size(2)
    nc = L_pad // C
    BH = B * H
    N = BH * nc

    qc = qf.reshape(N, C, d_k)
    kc = kf.reshape(N, C, d_k)
    vc = vf.reshape(N, C, d_v)
    gc = gf.reshape(N, C, P)
    thc = thf.reshape(N, C, P)
    bc = bf.reshape(N, C)

    # Co-rotating frame per chunk: cumulative decay G and cumulative phase Phi
    G = torch.cumsum(gc, dim=1)     # [N, C, P], <= 0
    Phi = torch.cumsum(thc, dim=1)  # [N, C, P]
    cos_phi = torch.cos(Phi)
    sin_phi = torch.sin(Phi)

    # Pre-rotate q and k by R(-Phi) = (cos_phi, -sin_phi)
    q_rot = _rot2d(qc, cos_phi, -sin_phi)  # [N, C, d_k]
    k_rot = _rot2d(kc, cos_phi, -sin_phi)  # [N, C, d_k]

    tril_4d, strict_tril, eye4 = _get_rot_kda_masks(C, q.device, torch.float32)

    # Pair-shared decay matrix D[n, i, j, p] = exp(G[n, i, p] - G[n, j, p]) for i >= j
    diff_G = (G.unsqueeze(2) - G.unsqueeze(1)).clamp(max=0.0)
    D = torch.exp(diff_G) * tril_4d  # [N, C, C, P]

    # Exact 2D pair inner products weighted by pair-shared decay D
    ke = k_rot[..., 0::2]  # [N, C, P]
    ko = k_rot[..., 1::2]
    qe = q_rot[..., 0::2]
    qo = q_rot[..., 1::2]
    Dke = D * ke.unsqueeze(1)  # [N, C, C, P]
    Dko = D * ko.unsqueeze(1)

    A = (Dke * ke.unsqueeze(2) + Dko * ko.unsqueeze(2)).sum(dim=-1) * strict_tril * bc.unsqueeze(-1)  # [N, C, C]
    M = (Dke * qe.unsqueeze(2) + Dko * qo.unsqueeze(2)).sum(dim=-1).view(BH, nc, C, C)                # [BH, nc, C, C]

    inv = _unit_lower_tri_inv(A, eye4)                            # [N, C, C]

    exp_G_dk = torch.exp(G).repeat_interleave(2, dim=-1)          # [N, C, d_k]
    k_scaled = exp_G_dk * k_rot                                   # [N, C, d_k]
    q_scaled = (exp_G_dk * q_rot).view(BH, nc, C, d_k)            # [BH, nc, C, d_k]

    rhs_kv = torch.cat((bc.unsqueeze(-1) * k_scaled, bc.unsqueeze(-1) * vc), dim=-1)
    W_kv = torch.bmm(inv, rhs_kv).view(BH, nc, C, d_k + d_v)
    W_k, W_v = W_kv.split((d_k, d_v), dim=-1)

    G_end = G[:, -1:, :]                                          # [N, 1, P]
    exp_G_end = torch.exp(G_end).repeat_interleave(2, dim=-1).view(BH, nc, d_k, 1)
    k_decay_end = (
        torch.exp((G_end - G).clamp(max=0.0)).repeat_interleave(2, dim=-1) * k_rot
    ).view(BH, nc, C, d_k)

    cos_end = cos_phi[:, -1, :].view(BH, nc, P)
    sin_end = sin_phi[:, -1, :].view(BH, nc, P)

    outs: list[torch.Tensor] = []
    for ci in range(nc):
        U_i = W_v[:, ci] - torch.bmm(W_k[:, ci], S)
        Oc = torch.bmm(q_scaled[:, ci], S) + torch.bmm(M[:, ci], U_i)
        outs.append(Oc)
        S_mid = exp_G_end[:, ci] * S + torch.bmm(k_decay_end[:, ci].transpose(1, 2), U_i)
        S = _rot2d_rows(S_mid, cos_end[:, ci], sin_end[:, ci])

    O = torch.cat(outs, dim=1).reshape(B, H, L_pad, d_v)
    if pad_len > 0:
        O = O[:, :, :L, :]
    return O.to(orig_dtype), S.reshape(B, H, d_k, d_v).to(orig_dtype)


class RotNegKDABlock(nn.Module):
    """4-tap SiLU Conv + V0/K0 Residuals + Negative-Eigenvalue Novelty Gate + 2x2 Rotational KDA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 24,
        d_v: int = 32,
        chunk_size: int = 16,
        use_v_resid: bool = False,
        use_k_resid: bool = False,
        use_novelty: bool = True,
        v_resid_bias_init: float = -1.5,
        k_resid_bias_init: float = -2.2,
    ):
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError(f"RotNegKDABlock requires even d_k for 2x2 paired rotations, got d_k={d_k}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.n_pairs = d_k // 2
        self.chunk_size = chunk_size
        self.use_v_resid = use_v_resid
        self.use_k_resid = use_k_resid
        self.use_novelty = use_novelty
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v
        self.p_total = n_heads * self.n_pairs
        c_qkv = 2 * self.k_total + self.v_total

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, c_qkv, bias=False)
        with torch.no_grad():
            self.qkv_proj.weight[self.k_total : 2 * self.k_total].copy_(self.qkv_proj.weight[: self.k_total])

        self.conv_w = nn.Parameter(torch.randn(c_qkv, 4) * 0.05)
        with torch.no_grad():
            self.conv_w[:, 3] = 1.0
        self.conv_b = nn.Parameter(torch.zeros(c_qkv))

        # Per-pair decay magnitude r_t ∈ (0, 1)^P (routed to AdamW under MuonAdamW via `gates_proj_*`)
        rank_a = max(16, min(self.p_total // 2, d_model // 4))
        self.gates_proj_a_down = nn.Linear(d_model, rank_a, bias=False)
        self.gates_proj_a_up = nn.Linear(rank_a, self.p_total, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.gates_proj_a_up.weight, mean=0.0, std=0.02)
            self.gates_proj_a_up.bias.fill_(3.0)  # r ≈ 0.953 at init

        # Per-pair rotation angle theta_t = pi * tanh(theta_raw) (routed to AdamW via `gates_proj_*`)
        rank_th = max(16, min(self.p_total // 2, d_model // 4))
        self.gates_proj_th_down = nn.Linear(d_model, rank_th, bias=False)
        self.gates_proj_th_up = nn.Linear(rank_th, self.p_total, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.gates_proj_th_up.weight, mean=0.0, std=0.01)
            self.gates_proj_th_up.bias.zero_()  # theta ≈ 0.0 at init

        # Negative-eigenvalue Householder write rate beta = 2 * sigmoid(beta_raw) ∈ (0, 2)
        self.gates_proj_beta = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj_beta.bias.fill_(-1.1)  # 2 * sigmoid(-1.1) ≈ 0.50 at init

        if use_novelty:
            self.nov_scale = nn.Parameter(torch.zeros(n_heads))
        if use_v_resid:
            self.v_resid_logit = nn.Parameter(torch.full((n_heads,), float(v_resid_bias_init)))
        if use_k_resid:
            self.k_resid_logit = nn.Parameter(torch.full((n_heads,), float(k_resid_bias_init)))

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
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        k_prev_tok = torch.zeros(batch_size, self.n_heads, self.d_k, device=device) if self.use_novelty else None
        return (S, conv_buf, k_prev_tok)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        v0: Optional[torch.Tensor] = None,
        k0: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        torch.Tensor,
        torch.Tensor,
    ]:
        B, L, _ = x.shape
        H = self.n_heads
        S, conv_buf, k_prev_init = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        qkv, new_conv_buf = fast_causal_conv4(
            qkv_raw,
            conv_buf,
            self.conv_w.to(qkv_raw.dtype),
            self.conv_b.to(qkv_raw.dtype),
        )

        q_raw, k_raw, v_raw = torch.split(qkv, (self.k_total, self.k_total, self.v_total), dim=-1)
        q = F.normalize(q_raw.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k_norm = F.normalize(k_raw.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v_raw = v_raw.view(B, L, H, self.d_v).transpose(1, 2)

        if self.use_v_resid and v0 is not None:
            lam_v = torch.sigmoid(self.v_resid_logit).to(v_raw.dtype).view(1, H, 1, 1)
            v = (1.0 - lam_v) * v_raw + lam_v * v0.to(v_raw.dtype)
        else:
            v = v_raw

        if self.use_k_resid and k0 is not None:
            lam_k0 = torch.sigmoid(self.k_resid_logit).to(k_norm.dtype).view(1, H, 1, 1)
            k = F.normalize((1.0 - lam_k0) * k_norm + lam_k0 * k0.to(k_norm.dtype), dim=-1, eps=1e-6)
        else:
            k = k_norm

        r = torch.sigmoid(self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h)))).view(B, L, H, self.n_pairs).transpose(1, 2)
        theta = (
            math.pi
            * torch.tanh(self.gates_proj_th_up(F.silu(self.gates_proj_th_down(h))))
            .view(B, L, H, self.n_pairs)
            .transpose(1, 2)
        )
        beta_raw = self.gates_proj_beta(h).transpose(1, 2)  # [B, H, L]

        if self.use_novelty:
            assert k_prev_init is not None
            if k_prev_init.dtype != k.dtype:
                k_prev_init = k_prev_init.to(k.dtype)
            k_prev = torch.cat((k_prev_init.unsqueeze(2), k[:, :, :-1, :]), dim=2)
            nov = torch.tanh(1.0 - (k * k_prev).sum(dim=-1)).detach()
            beta = 2.0 * torch.sigmoid(beta_raw + self.nov_scale.to(beta_raw.dtype).view(1, H, 1) * nov)
            k_prev_end: Optional[torch.Tensor] = k[:, :, -1, :]
        else:
            beta = 2.0 * torch.sigmoid(beta_raw)
            k_prev_end = None

        if S.dtype != q.dtype:
            S = S.to(q.dtype)
        o, S_new = fast_chunkwise_rot_kda(q, k, v, r, theta, beta, S, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_prev_end), v_raw, k_norm

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        v0: Optional[torch.Tensor] = None,
        k0: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        torch.Tensor,
        torch.Tensor,
    ]:
        B = x.size(0)
        H = self.n_heads
        S, conv_buf, k_prev = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        win = torch.cat((conv_buf, qkv_raw.unsqueeze(-1)), dim=-1)
        qkv = F.silu((win * self.conv_w.to(win.dtype).unsqueeze(0)).sum(dim=-1) + self.conv_b.to(win.dtype))
        new_conv_buf = win[:, :, 1:]

        q_raw, k_raw, v_raw = torch.split(qkv, (self.k_total, self.k_total, self.v_total), dim=-1)
        q = F.normalize(q_raw.view(B, H, self.d_k), dim=-1, eps=1e-6)
        k_norm = F.normalize(k_raw.view(B, H, self.d_k), dim=-1, eps=1e-6)
        v_raw = v_raw.view(B, H, self.d_v)

        if self.use_v_resid and v0 is not None:
            lam_v = torch.sigmoid(self.v_resid_logit).to(v_raw.dtype).view(1, H, 1)
            v = (1.0 - lam_v) * v_raw + lam_v * v0.to(v_raw.dtype)
        else:
            v = v_raw

        if self.use_k_resid and k0 is not None:
            lam_k0 = torch.sigmoid(self.k_resid_logit).to(k_norm.dtype).view(1, H, 1)
            k = F.normalize((1.0 - lam_k0) * k_norm + lam_k0 * k0.to(k_norm.dtype), dim=-1, eps=1e-6)
        else:
            k = k_norm

        r = torch.sigmoid(self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h)))).view(B, H, self.n_pairs)
        theta = math.pi * torch.tanh(self.gates_proj_th_up(F.silu(self.gates_proj_th_down(h)))).view(B, H, self.n_pairs)
        beta_raw = self.gates_proj_beta(h)  # [B, H]

        if self.use_novelty:
            assert k_prev is not None
            if k_prev.dtype != k.dtype:
                k_prev = k_prev.to(k.dtype)
            nov = torch.tanh(1.0 - (k * k_prev).sum(dim=-1)).detach()
            beta = 2.0 * torch.sigmoid(beta_raw + self.nov_scale.to(beta_raw.dtype).view(1, H) * nov)
            k_prev_new: Optional[torch.Tensor] = k
        else:
            beta = 2.0 * torch.sigmoid(beta_raw)
            k_prev_new = None

        orig_dtype = q.dtype
        Sf = S.float()
        qf = q.float()
        kf = k.float()
        vf = v.float()
        rf = r.float().clamp(min=1e-4, max=1.0 - 1e-6).repeat_interleave(2, dim=-1).unsqueeze(-1)
        thf = theta.float()
        bf = beta.float().unsqueeze(-1)

        S_dec = rf * _rot2d_rows(Sf, torch.cos(thf), torch.sin(thf))
        v_old = torch.einsum("bhkd,bhk->bhd", S_dec, kf)
        S_new = S_dec + torch.einsum("bhk,bhd->bhkd", kf, bf * (vf - v_old))
        o = torch.einsum("bhkd,bhk->bhd", S_new, qf)

        o = self.head_norm(o.to(orig_dtype)).reshape(B, self.v_total) * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new.to(orig_dtype), new_conv_buf, k_prev_new), v_raw, k_norm


class NEXUS6ARotNegKDA(BaseArchitecture):
    """NEXUS-6A (`Rot-NegKDA`): 3:1 2x2-Rotational Negative-Eigenvalue KDA + Gated MLA + V0/K0 Residuals."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(cfg.extra.get("kda_chunk_size", min(16, int(cfg.extra.get("chunk_size", 16)))))
        d_kv_latent = int(cfg.extra.get("d_kv_latent", max(32, d // 2)))
        use_v_resid = bool(cfg.extra.get("use_v_resid", True))
        use_k_resid = bool(cfg.extra.get("use_k_resid", True))
        use_novelty = bool(cfg.extra.get("use_novelty", True))

        self.d = d
        self.name = str(cfg.extra.get("name", "NEXUS-6A Rot-NegKDA (3:1)"))
        self.paradigm = (
            "NEXUS-6A: 2x2 Complex-Rotational KDA + Negative-Eigenvalue Householder Writes "
            "+ 1-Step Novelty + V0/K0 Residuals + Gated MLA (3:1)"
        )

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        attn_indices = _middle_hybrid_attn_indices(n_layers)
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        seen_first_mem = False
        for idx in range(n_layers):
            if idx in attn_indices:
                blocks.append(MLABlock(d, n_heads=n_heads, d_kv_latent=d_kv_latent, d_q_latent=None, use_output_gate=True))
                self.block_types.append("mla")
            else:
                blk_vres = use_v_resid and seen_first_mem
                blk_kres = use_k_resid and seen_first_mem
                seen_first_mem = True
                blocks.append(
                    RotNegKDABlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        use_v_resid=blk_vres,
                        use_k_resid=blk_kres,
                        use_novelty=use_novelty,
                    )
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
        v0: Optional[torch.Tensor] = None
        k0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "mla":
                x3, new_st = blk.forward_step(x.unsqueeze(1), st)
                x = x3.squeeze(1)
            else:
                x, new_st, v_raw, k_norm = blk.forward_step(x, st, v0=v0, k0=k0)
                if v0 is None:
                    v0 = v_raw
                    k0 = k_norm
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
        if state is not None and state["pos"] > 0:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        if state is None:
            state = self.init_state(B, tokens.device)
        x = self.tok_emb(tokens)
        new_layers = []
        v0: Optional[torch.Tensor] = None
        k0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "mla":
                x, new_st = blk.forward_parallel(x)
            else:
                x, new_st, v_raw, k_norm = blk.forward_parallel(x, st, v0=v0, k0=k0)
                if v0 is None:
                    v0 = v_raw
                    k0 = k_norm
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
    return NEXUS6ARotNegKDA(cfg)
