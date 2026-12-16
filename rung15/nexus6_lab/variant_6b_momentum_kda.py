"""NEXUS-6B (`Momentum-KDA`): Exact Chunkwise WY 2nd-Order Momentum-KDA + Negative-Eigenvalue Beta + Cross-Layer V-Residual.

Upgrades `Kimi-KDA-Hybrid (3:1)` (3× memory blocks + 1× middle-sandwiched Gated MLA NoPE)
from 1st-order SGD associative writes to exact 2nd-order Momentum-KDA (Titans/Atlas-inspired):
  1. Per-step 2nd-order associative momentum recurrence:
         S_dec = Diag(alpha_t) @ S_{t-1}                    (per-channel decay alpha_t in (1e-4, 1-1e-6)^{d_k})
         v_old = S_dec^T @ k_t
         u_t   = beta_t * (v_t - v_old)                     (negative-eigenvalue beta_t = 2*sigmoid(beta_raw) in (0, 2))
         M_t   = eta_t * M_{t-1} + k_t @ u_t^T              (per-head momentum decay eta_t = 0.90*sigmoid(eta_raw) in (0, 0.90))
         S_t   = S_dec + M_t
         o_t   = S_t^T @ q_t
     Reduces identically to standard KDA when eta_t -> 0, and carries 2nd-order associative
     write momentum M_t across tokens when eta_t > 0.
  2. Exact chunkwise-parallel WY form (`fast_chunkwise_momentum_kda`, chunk_size=16, float32
     internal accum) with combined double-decay kernel P = D_alpha @ D_eta and exact log2(cl)
     Neumann matrix-doubling for (I + A)^{-1}.
  3. Cross-Layer `v_0` Value-Residual from the first Momentum-KDA block into all deeper
     Momentum-KDA blocks via learnable per-head `v_resid_logit` (init -1.5).
  4. Clean `MuonAdamW` routing: all gate projections named `gates_proj_*` (`gates_proj_a_down`,
     `gates_proj_a_up`, `gates_proj_beta_eta`) plus `conv_*` and 1D `v_resid_logit` route to AdamW.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, masked_ce_loss
from rung1.baselines_2026.gated_deltanet import RMSNorm
from rung15.fast_ops import fast_causal_conv4
from rung15.models import _middle_hybrid_attn_indices
from rung15.sota_2026_models import MLABlock

_MKDA_MASK_CACHE: dict[tuple[str, int, int, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_mkda_masks(
    cl: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index if device.index is not None else -1, cl, dtype)
    cached = _MKDA_MASK_CACHE.get(key)
    if cached is None:
        eye = torch.eye(cl, device=device, dtype=dtype).unsqueeze(0)
        tril = torch.tril(torch.ones((cl, cl), device=device, dtype=dtype)).unsqueeze(0)
        strict_tril = torch.tril(torch.ones((cl, cl), device=device, dtype=dtype), diagonal=-1).unsqueeze(0)
        cached = (eye, tril, strict_tril)
        _MKDA_MASK_CACHE[key] = cached
    return cached


def _run_mkda_chunk_group(
    qf: torch.Tensor,
    kf: torch.Tensor,
    vf: torch.Tensor,
    gf: torch.Tensor,
    bf: torch.Tensor,
    ef: torch.Tensor,
    S: torch.Tensor,
    M: torch.Tensor,
    n_chunks: int,
    cl: int,
    outs: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Process `n_chunks` equal-length chunks of size `cl` with parallel intra-chunk WY kernels."""
    BH, _, d_k = qf.shape
    d_v = vf.size(-1)
    N = BH * n_chunks

    qc = qf.reshape(N, cl, d_k)
    kc = kf.reshape(N, cl, d_k)
    vc = vf.reshape(N, cl, d_v)
    gc = gf.reshape(N, cl, d_k)
    bc = bf.reshape(N, cl)
    ec = ef.reshape(N, cl)

    G = torch.cumsum(gc, dim=1)  # [N, cl, d_k]
    exp_G = torch.exp(G)         # [N, cl, d_k]
    E = torch.cumsum(ec, dim=1)  # [N, cl]
    exp_E = torch.exp(E)         # [N, cl]

    eye, tril, strict_tril = _get_mkda_masks(cl, qf.device, torch.float32)

    # D_eta[n, m, j] = exp(E[n, m] - E[n, j]) * tril[m >= j], [N, cl, cl]
    D_eta = torch.exp((E.unsqueeze(2) - E.unsqueeze(1)).clamp(max=0.0)) * tril

    # Channel-first layout [N, d_k, cl, cl] -> pure 3D torch.bmm for P and B_M (zero broadcast copy)
    Gt = G.transpose(1, 2)  # [N, d_k, cl]
    D_alpha_t = torch.exp((Gt.unsqueeze(-1) - Gt.unsqueeze(-2)).clamp(max=0.0)) * tril.unsqueeze(1)
    D_alpha_flat = D_alpha_t.reshape(N, d_k * cl, cl)

    # Combined double-decay kernel P_t[n, c, i, j] = sum_{m=j}^i D_alpha[n, i, m, c] * D_eta[n, m, j]
    P_t = torch.bmm(D_alpha_flat, D_eta).view(N, d_k, cl, cl)

    # Contribution of initial M_{-1} to S_i: B_M[n, i, c] = sum_{m=0}^i D_alpha[n, i, m, c] * exp_E[n, m]
    B_M = torch.bmm(D_alpha_flat, exp_E.unsqueeze(-1)).view(N, d_k, cl).transpose(1, 2)  # [N, cl, d_k]
    B_M_prev = B_M - exp_E.unsqueeze(-1)  # [N, cl, d_k], zero at i = 0

    kt = kc.transpose(1, 2)  # [N, d_k, cl]
    qt = qc.transpose(1, 2)  # [N, d_k, cl]
    P_k = P_t * kt.unsqueeze(-2)  # [N, d_k, cl, cl]: P[n, i, j, c] * k[n, j, c]

    # Output kernel M_out[n, i, j] = sum_c q[n, i, c] * P[n, i, j, c] * k[n, j, c]
    M_out = (P_k * qt.unsqueeze(-1)).sum(dim=1)  # [N, cl, cl]

    # Strictly lower-triangular WY matrix A:
    # P_prev[i, j, c] = P[i, j, c] - D_eta[i, j] for i > j, so
    # sum_c k[i, c] * P_prev[i, j, c] * k[j, c] = (sum_c k[i, c] * P[i, j, c] * k[j, c]) - D_eta[i, j] * (k[i] . k[j])
    kk_dot = torch.bmm(kc, kt)  # [N, cl, cl]
    A = ((P_k * kt.unsqueeze(-1)).sum(dim=1) - D_eta * kk_dot) * strict_tril * bc.unsqueeze(-1)

    # Exact log2(cl) Neumann matrix-doubling for (I + A)^{-1} since A^{cl} = 0
    inv = eye - A
    Ap = torch.bmm(A, A)
    if cl > 2:
        inv = torch.bmm(inv, eye + Ap)
        Ap = torch.bmm(Ap, Ap)
    if cl > 4:
        inv = torch.bmm(inv, eye + Ap)
        Ap = torch.bmm(Ap, Ap)
    if cl > 8:
        inv = torch.bmm(inv, eye + Ap)
        Ap = torch.bmm(Ap, Ap)
    if cl > 16:
        inv = torch.bmm(inv, eye + Ap)
        Ap = torch.bmm(Ap, Ap)
    if cl > 32:
        inv = torch.bmm(inv, eye + Ap)

    k_expG = (exp_G * kc).view(BH, n_chunks, cl, d_k)
    k_BMp = (B_M_prev * kc).view(BH, n_chunks, cl, d_k)
    q_expG = (exp_G * qc).view(BH, n_chunks, cl, d_k)
    q_BM = (B_M * qc).view(BH, n_chunks, cl, d_k)
    vc_v = vc.view(BH, n_chunks, cl, d_v)
    bc_v = bc.view(BH, n_chunks, cl, 1)
    inv_v = inv.view(BH, n_chunks, cl, cl)
    M_out_v = M_out.view(BH, n_chunks, cl, cl)
    exp_E_end = exp_E[:, -1].view(BH, n_chunks, 1, 1)
    exp_G_end = exp_G[:, -1, :].view(BH, n_chunks, d_k, 1)
    B_M_end = B_M[:, -1, :].view(BH, n_chunks, d_k, 1)
    k_Deta_end = (D_eta[:, -1, :].unsqueeze(-1) * kc).transpose(1, 2).view(BH, n_chunks, d_k, cl)
    Pk_end = P_k[:, :, -1, :].view(BH, n_chunks, d_k, cl)

    for ci in range(n_chunks):
        rhs = bc_v[:, ci] * (vc_v[:, ci] - torch.bmm(k_expG[:, ci], S) - torch.bmm(k_BMp[:, ci], M))
        U = torch.bmm(inv_v[:, ci], rhs)
        Oc = torch.bmm(q_expG[:, ci], S) + torch.bmm(q_BM[:, ci], M) + torch.bmm(M_out_v[:, ci], U)
        outs.append(Oc)

        # End-of-chunk state updates (i = cl - 1); compute both from pre-chunk (S, M)
        M_new = exp_E_end[:, ci] * M + torch.bmm(k_Deta_end[:, ci], U)
        S_new = exp_G_end[:, ci] * S + B_M_end[:, ci] * M + torch.bmm(Pk_end[:, ci], U)
        S, M = S_new, M_new

    return S, M


def fast_chunkwise_momentum_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eta: torch.Tensor,
    S0: torch.Tensor,
    M0: torch.Tensor,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact chunkwise-parallel WY 2nd-Order Momentum-KDA (float32 internal accum).

    Recurrence for each step t = 0..L-1:
        S_dec = Diag(alpha_t) @ S_{t-1}
        v_old = S_dec^T @ k_t
        u_t   = beta_t * (v_t - v_old)
        M_t   = eta_t * M_{t-1} + k_t @ u_t^T
        S_t   = S_dec + M_t
        o_t   = S_t^T @ q_t

    Shapes:
        q, k:   [B, H, L, d_k]
        v:      [B, H, L, d_v]
        alpha:  [B, H, L, d_k]  (per-channel decay in (1e-4, 1 - 1e-6))
        beta:   [B, H, L]       (per-head write rate in (0, 2))
        eta:    [B, H, L]       (per-head momentum decay in (1e-4, 0.90))
        S0, M0: [B, H, d_k, d_v]
    """
    B, H, L, d_k = q.shape
    d_v = v.size(-1)
    orig_dtype = q.dtype

    BH = B * H
    qf = q.float().reshape(BH, L, d_k)
    kf = k.float().reshape(BH, L, d_k)
    vf = v.float().reshape(BH, L, d_v)
    gf = torch.log(alpha.float().clamp(min=1e-4, max=1.0 - 1e-6)).reshape(BH, L, d_k)
    bf = beta.float().reshape(BH, L)
    ef = torch.log(eta.float().clamp(min=1e-4)).reshape(BH, L)
    S = S0.float().reshape(BH, d_k, d_v)
    M = M0.float().reshape(BH, d_k, d_v)

    outs: list[torch.Tensor] = []
    n_full = L // chunk_size
    max_chunks_per_batch = 16
    pos = 0
    for c_start in range(0, n_full, max_chunks_per_batch):
        nc = min(max_chunks_per_batch, n_full - c_start)
        seg_len = nc * chunk_size
        end = pos + seg_len
        S, M = _run_mkda_chunk_group(
            qf[:, pos:end, :],
            kf[:, pos:end, :],
            vf[:, pos:end, :],
            gf[:, pos:end, :],
            bf[:, pos:end],
            ef[:, pos:end],
            S,
            M,
            n_chunks=nc,
            cl=chunk_size,
            outs=outs,
        )
        pos = end

    if pos < L:
        rem = L - pos
        S, M = _run_mkda_chunk_group(
            qf[:, pos:L, :],
            kf[:, pos:L, :],
            vf[:, pos:L, :],
            gf[:, pos:L, :],
            bf[:, pos:L],
            ef[:, pos:L],
            S,
            M,
            n_chunks=1,
            cl=rem,
            outs=outs,
        )

    O = torch.cat(outs, dim=1).reshape(B, H, L, d_v).to(orig_dtype)
    return O, S.reshape(B, H, d_k, d_v).to(orig_dtype), M.reshape(B, H, d_k, d_v).to(orig_dtype)


class MomentumKDABlock(nn.Module):
    """4-tap SiLU Conv + Cross-Layer V-Resid (`v_0`) + 2nd-Order Momentum-KDA + Negative-Eigenvalue Beta."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 24,
        d_v: int = 32,
        chunk_size: int = 16,
        use_v_resid: bool = True,
        v_resid_bias_init: float = -1.5,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
        self.use_v_resid = use_v_resid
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

        # Per-channel decay alpha via Kimi-Linear low-rank bottleneck (named `gates_proj_*` -> AdamW under MuonAdamW)
        rank_a = max(16, min(self.k_total // 2, d_model // 4))
        self.gates_proj_a_down = nn.Linear(d_model, rank_a, bias=False)
        self.gates_proj_a_up = nn.Linear(rank_a, self.k_total, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.gates_proj_a_up.weight, mean=0.0, std=0.02)
            self.gates_proj_a_up.bias.fill_(3.0)  # slow per-channel retention ~0.953 at init

        # Per-head write rate beta in (0, 2) and momentum decay eta in (0, 0.90) (routed to AdamW)
        self.gates_proj_beta_eta = nn.Linear(d_model, 2 * n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj_beta_eta.bias[:n_heads].fill_(-1.1)  # beta = 2 * sigmoid(-1.1) ≈ 0.50
            self.gates_proj_beta_eta.bias[n_heads:].fill_(-0.8)  # eta  = 0.90 * sigmoid(-0.8) ≈ 0.28

        if use_v_resid:
            self.v_resid_logit = nn.Parameter(torch.full((n_heads,), float(v_resid_bias_init)))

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        M = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        return (S, M, conv_buf)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        B, L, _ = x.shape
        H = self.n_heads
        S, M, conv_buf = state
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        qkv, new_conv_buf = fast_causal_conv4(qkv_raw, conv_buf, self.conv_w, self.conv_b)

        q, k, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = F.normalize(q.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k = F.normalize(k.view(B, L, H, self.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v_raw = v_raw.view(B, L, H, self.d_v).transpose(1, 2)

        if self.use_v_resid and v0 is not None:
            lam_v = torch.sigmoid(self.v_resid_logit).to(v_raw.dtype).view(1, H, 1, 1)
            v = (1.0 - lam_v) * v_raw + lam_v * v0
        else:
            v = v_raw

        alpha = torch.sigmoid(self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h)))).view(B, L, H, self.d_k).transpose(1, 2)
        be = self.gates_proj_beta_eta(h)
        beta = 2.0 * torch.sigmoid(be[..., :H]).transpose(1, 2)
        eta = 0.90 * torch.sigmoid(be[..., H:]).transpose(1, 2)

        if S.dtype != q.dtype:
            S = S.to(q.dtype)
        if M.dtype != q.dtype:
            M = M.to(q.dtype)
        o, S_new, M_new = fast_chunkwise_momentum_kda(
            q, k, v, alpha, beta, eta, S, M, chunk_size=self.chunk_size
        )
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, M_new, new_conv_buf), v_raw

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        B = x.size(0)
        H = self.n_heads
        S, M, conv_buf = state
        h = self.norm1(x)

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

        if self.use_v_resid and v0 is not None:
            lam_v = torch.sigmoid(self.v_resid_logit).to(v_raw.dtype).view(1, H, 1)
            v = (1.0 - lam_v) * v_raw + lam_v * v0
        else:
            v = v_raw

        orig_dtype = q.dtype
        alpha = torch.sigmoid(self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h)))).view(B, H, self.d_k, 1)
        be = self.gates_proj_beta_eta(h)
        beta = (2.0 * torch.sigmoid(be[:, :H])).view(B, H, 1)
        eta = (0.90 * torch.sigmoid(be[:, H:])).view(B, H, 1, 1)

        # Accumulate state recurrence in float32 to mirror chunkwise WY internal accum
        qf = q.float()
        kf = k.float()
        vf = v.float()
        af = alpha.float().clamp(min=1e-4, max=1.0 - 1e-6)
        bf = beta.float()
        ef = eta.float().clamp(min=1e-4)
        Sf = S.float()
        Mf = M.float()

        S_dec = af * Sf
        v_old = torch.einsum("bhkd,bhk->bhd", S_dec, kf)
        u_t = bf * (vf - v_old)
        M_new = ef * Mf + torch.einsum("bhk,bhd->bhkd", kf, u_t)
        S_new = S_dec + M_new
        o = torch.einsum("bhkd,bhk->bhd", S_new, qf).to(orig_dtype)

        o = self.head_norm(o).reshape(B, self.v_total) * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new.to(orig_dtype), M_new.to(orig_dtype), new_conv_buf), v_raw


class NEXUS6BMomentumKDA(BaseArchitecture):
    """NEXUS-6B (Momentum-KDA): 3× 2nd-Order Momentum-KDA (beta in (0,2) + V-Resid) + 1× Gated MLA (NoPE)."""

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

        self.d = d
        self.name = str(cfg.extra.get("name", "NEXUS-6B (Momentum-KDA 3:1)"))
        self.paradigm = (
            "NEXUS-6B: 3:1 Exact Chunkwise WY 2nd-Order Momentum-KDA (Negative-Eigenvalue Beta + Cross-Layer V-Resid) + Gated MLA (NoPE)"
        )

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        attn_indices = _middle_hybrid_attn_indices(n_layers)
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        seen_first_mem = False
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
                blk_vres = use_v_resid and seen_first_mem
                seen_first_mem = True
                blocks.append(
                    MomentumKDABlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        use_v_resid=blk_vres,
                    )
                )
                self.block_types.append("mkda")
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
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "mla":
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
        if state is not None and state["pos"] > 0:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        if state is None:
            state = self.init_state(B, tokens.device)
        x = self.tok_emb(tokens)
        new_layers = []
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "mla":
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
    return NEXUS6BMomentumKDA(cfg)
