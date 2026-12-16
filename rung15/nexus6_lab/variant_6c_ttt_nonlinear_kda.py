"""NEXUS-6C (`TTT-SwiGLU-KDA`): Dual-Path Per-Channel KDA + Chunkwise Analytical Nonlinear TTT-MLP.

Breaks Kimi-KDA's linear O(d_k) associative-matrix capacity wall by pairing:
  1. Path 1 — Exact Intra-Token Per-Channel KDA (`fast_chunkwise_kda`, `beta ∈ (0, 2)`):
     Instant token-by-token linear delta-rule lookup with Householder negative-eigenvalue write
     capacity (`beta = 2 * sigmoid(beta_raw)`, init bias `-1.1`) and fine-grained per-channel
     decay gating (`alpha ∈ (0, 1)^{H × d_k}`).
  2. Path 2 — Chunkwise Analytical Nonlinear Fast-Weight MLP (`W1, W2` with `SiLU`, O(1) RAM):
     Per-head 2-layer fast-weight MLP (`W1: [B, H, d_k, d_m]`, `W2: [B, H, d_m, d_v]`) initialized
     from learned meta-initial weights (`W1_init`, `W2_init`) and updated strictly causally at
     every completed chunk boundary (`C = 16`) via exact analytical bmm gradients (zero
     double-backprop, 100% bf16 & compile safe) with soft Frobenius norm-clipping and normalized
     value targets.
  3. Cross-Layer `v_0` Value-Residual + Middle-Sandwiched Gated MLA (`3:1` hybrid):
     Captures the first memory block's post-conv `v_0` and blends it into deeper memory blocks via
     learnable per-head `v_resid_logit` (init `-1.5`), with 1 middle-sandwiched `MLABlock`.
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
from rung15.sota_2026_models import MLABlock, fast_chunkwise_kda


def _ttt_chunk_update(
    W1: torch.Tensor,
    W2: torch.Tensor,
    K_c: torch.Tensor,
    V_c: torch.Tensor,
    eta_c: torch.Tensor,
    gamma_c: torch.Tensor,
    v_tgt: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytical chunkwise fast-weight MLP gradient step (zero double-backprop).

    Shapes:
        W1:      [BH, d_k, d_m]
        W2:      [BH, d_m, d_v]
        K_c:     [BH, C, d_k]
        V_c:     [BH, C, d_v]
        eta_c:   [BH, 1, 1]
        gamma_c: [BH, 1, 1]
    """
    C = K_c.size(1)
    d_v = V_c.size(-1)

    # Forward through nonlinear fast-weight MLP on chunk K_c
    z = torch.bmm(K_c, W1)                                # [BH, C, d_m]
    sig_z = torch.sigmoid(z)
    a = z * sig_z                                         # SiLU(z), [BH, C, d_m]
    pred = torch.bmm(a, W2)                               # [BH, C, d_v]

    # Stabilized normalized value targets (prevents fast-weight explosion)
    if v_tgt is None:
        v_tgt = F.layer_norm(V_c, (d_v,))                 # [BH, C, d_v]
    err = (pred - v_tgt) / float(C)                       # [BH, C, d_v]

    # Exact analytical gradients w.r.t. W2 and W1 (pure bmm, bf16 & compile safe)
    dW2 = torch.bmm(a.transpose(1, 2), err)               # [BH, d_m, d_v]
    da = torch.bmm(err, W2.transpose(1, 2))               # [BH, C, d_m]
    dz = da * (sig_z * (1.0 + z * (1.0 - sig_z)))         # exact dSiLU/dz
    dW1 = torch.bmm(K_c.transpose(1, 2), dz)              # [BH, d_k, d_m]

    # Soft Frobenius norm-clip with smooth eps at zero for NaN-proof outer backprop
    dW1_norm = torch.sqrt((dW1 * dW1).sum(dim=(-2, -1), keepdim=True) + 1e-12).clamp(min=1.0)
    dW2_norm = torch.sqrt((dW2 * dW2).sum(dim=(-2, -1), keepdim=True) + 1e-12).clamp(min=1.0)
    dW1 = dW1 / dW1_norm
    dW2 = dW2 / dW2_norm

    W1_new = gamma_c * W1 - eta_c * dW1
    W2_new = gamma_c * W2 - eta_c * dW2
    return W1_new, W2_new


class TttKdaBlock(nn.Module):
    """Dual-Path Memory Block: Per-Channel KDA (beta ∈ (0,2)) + Analytical Chunkwise TTT-MLP + V-Residual."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 24,
        d_v: int = 32,
        d_m: int = 16,
        chunk_size: int = 16,
        ttt_chunk_size: int = 16,
        use_v_resid: bool = False,
        v_resid_bias_init: float = -1.5,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.d_m = d_m
        self.chunk_size = chunk_size
        self.ttt_chunk_size = ttt_chunk_size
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

        # Fine-grained per-channel decay alpha via Kimi-Linear low-rank bottleneck (routed to AdamW under Muon)
        rank_a = max(16, min(self.k_total // 2, d_model // 4))
        self.gates_proj_a_down = nn.Linear(d_model, rank_a, bias=False)
        self.gates_proj_a_up = nn.Linear(rank_a, self.k_total, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.gates_proj_a_up.weight, mean=0.0, std=0.02)
            self.gates_proj_a_up.bias.fill_(3.0)  # slow per-channel retention ~0.953 at init

        # Per-head write rate beta ∈ (0, 2) via 2 * sigmoid(beta_raw) (routed to AdamW)
        self.gates_proj_beta = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj_beta.bias.fill_(-1.1)

        # Path 2: Analytical Chunkwise Nonlinear Fast-Weight MLP (TTT-MLP)
        # 3D meta-init parameters automatically route to AdamW under MuonAdamW (p.ndim != 2)
        self.W1_init = nn.Parameter(torch.randn(n_heads, d_k, d_m) * 0.08)
        self.W2_init = nn.Parameter(torch.randn(n_heads, d_m, d_v) * 0.02)
        self.ttt_scale = nn.Parameter(torch.full((n_heads,), 0.25))

        # Per-head TTT step-size eta ∈ (0, 0.5) and retention gamma ∈ (0.5, 1.0) (routed to AdamW)
        self.gates_proj_ttt = nn.Linear(d_model, 2 * n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj_ttt.bias[:n_heads].fill_(-1.5)
            self.gates_proj_ttt.bias[n_heads:].fill_(2.0)

        if use_v_resid:
            self.v_resid_logit = nn.Parameter(torch.full((n_heads,), float(v_resid_bias_init)))

        # Kimi-Linear sigmoid output gating + SwiGLU FFN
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
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
    ]:
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device, dtype=torch.float32)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device, dtype=torch.float32)
        W1 = self.W1_init.to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        W2 = self.W2_init.to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        k_buf = torch.zeros(batch_size, self.n_heads, self.ttt_chunk_size, self.d_k, device=device, dtype=torch.float32)
        v_buf = torch.zeros(batch_size, self.n_heads, self.ttt_chunk_size, self.d_v, device=device, dtype=torch.float32)
        eta_buf = torch.zeros(batch_size, self.n_heads, self.ttt_chunk_size, device=device, dtype=torch.float32)
        gamma_buf = torch.zeros(batch_size, self.n_heads, self.ttt_chunk_size, device=device, dtype=torch.float32)
        return (S, conv_buf, W1, W2, k_buf, v_buf, eta_buf, gamma_buf, 0)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
        ],
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
        ],
        torch.Tensor,
    ]:
        B, L, _ = x.shape
        H = self.n_heads
        C = self.ttt_chunk_size
        S, conv_buf, W1, W2, k_buf, v_buf, eta_buf, gamma_buf, buf_pos = state
        assert buf_pos == 0, "forward_parallel requires empty TTT chunk buffer (buf_pos == 0)"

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
        beta = 2.0 * torch.sigmoid(self.gates_proj_beta(h)).transpose(1, 2)

        ttt_gates = self.gates_proj_ttt(h)
        eta = 0.5 * torch.sigmoid(ttt_gates[..., :H]).transpose(1, 2)           # [B, H, L]
        gamma = 0.5 + 0.5 * torch.sigmoid(ttt_gates[..., H:]).transpose(1, 2)  # [B, H, L]

        # Path 1: Exact Intra-Token Per-Channel KDA
        if S.dtype != q.dtype:
            S = S.to(q.dtype)
        o_lin, S_new = fast_chunkwise_kda(q, k, v, alpha, beta, S, chunk_size=self.chunk_size)

        # Path 2: Chunkwise Analytical Nonlinear Fast-Weight MLP (strictly causal, float32 accum)
        BH = B * H
        orig_dtype = q.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            qf = q.float().reshape(BH, L, self.d_k)
            kf = k.float().reshape(BH, L, self.d_k)
            vf = v.float().reshape(BH, L, self.d_v)
            ef = eta.float().reshape(BH, L)
            gf = gamma.float().reshape(BH, L)
            W1_f = W1.float().reshape(BH, self.d_k, self.d_m)
            W2_f = W2.float().reshape(BH, self.d_m, self.d_v)

            new_k_buf = torch.zeros_like(k_buf, dtype=torch.float32)
            new_v_buf = torch.zeros_like(v_buf, dtype=torch.float32)
            new_eta_buf = torch.zeros_like(eta_buf, dtype=torch.float32)
            new_gamma_buf = torch.zeros_like(gamma_buf, dtype=torch.float32)
            new_buf_pos = 0

            n_full = L // C
            if n_full > 0:
                full_len = n_full * C
                v_tgt_full = F.layer_norm(vf[:, :full_len, :], (self.d_v,))
                eta_chunks = ef[:, :full_len].view(BH, n_full, C).mean(dim=2)
                gamma_chunks = gf[:, :full_len].view(BH, n_full, C).mean(dim=2)
            else:
                v_tgt_full = None
                eta_chunks = None
                gamma_chunks = None

            ttt_outs: list[torch.Tensor] = []
            for ci in range(n_full):
                s = ci * C
                e = s + C
                qc = qf[:, s:e, :]                                            # [BH, C, d_k]
                # Read strictly causally from CURRENT (W1_f, W2_f) (updated only from chunks < s)
                ttt_outs.append(torch.bmm(F.silu(torch.bmm(qc, W1_f)), W2_f))
                K_c = kf[:, s:e, :]
                V_c = vf[:, s:e, :]
                eta_c = eta_chunks[:, ci].view(BH, 1, 1)
                gamma_c = gamma_chunks[:, ci].view(BH, 1, 1)
                W1_f, W2_f = _ttt_chunk_update(
                    W1_f, W2_f, K_c, V_c, eta_c, gamma_c, v_tgt=v_tgt_full[:, s:e, :]
                )

            rem = L - n_full * C
            if rem > 0:
                s = n_full * C
                qc = qf[:, s:L, :]                                            # [BH, rem, d_k]
                ttt_outs.append(torch.bmm(F.silu(torch.bmm(qc, W1_f)), W2_f))
                # Partial tail chunk: store into accumulation buffer for exact step/seq parity
                new_k_buf[:, :, :rem, :] = kf[:, s:L, :].reshape(B, H, rem, self.d_k)
                new_v_buf[:, :, :rem, :] = vf[:, s:L, :].reshape(B, H, rem, self.d_v)
                new_eta_buf[:, :, :rem] = ef[:, s:L].reshape(B, H, rem)
                new_gamma_buf[:, :, :rem] = gf[:, s:L].reshape(B, H, rem)
                new_buf_pos = rem

            o_ttt = torch.cat(ttt_outs, dim=1).reshape(B, H, L, self.d_v).to(orig_dtype)
            W1_new = W1_f.reshape(B, H, self.d_k, self.d_m)
            W2_new = W2_f.reshape(B, H, self.d_m, self.d_v)

        o = o_lin + self.ttt_scale.to(o_lin.dtype).view(1, H, 1, 1) * o_ttt
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        new_state = (S_new, new_conv_buf, W1_new, W2_new, new_k_buf, new_v_buf, new_eta_buf, new_gamma_buf, new_buf_pos)
        return x, new_state, v_raw

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
        ],
        v0: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor,
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
        ],
        torch.Tensor,
    ]:
        B = x.size(0)
        H = self.n_heads
        C = self.ttt_chunk_size
        S, conv_buf, W1, W2, k_buf, v_buf, eta_buf, gamma_buf, buf_pos = state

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

        alpha = torch.sigmoid(self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h)))).view(B, H, self.d_k, 1)
        beta = 2.0 * torch.sigmoid(self.gates_proj_beta(h)).view(B, H, 1)

        ttt_gates = self.gates_proj_ttt(h)
        eta = 0.5 * torch.sigmoid(ttt_gates[:, :H])           # [B, H]
        gamma = 0.5 + 0.5 * torch.sigmoid(ttt_gates[:, H:])   # [B, H]

        orig_dtype = q.dtype
        BH = B * H
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            # Path 1: Exact float32 single-step KDA (matches fast_chunkwise_kda float32 internal math)
            qf = q.float()
            kf = k.float()
            vf = v.float()
            alpha_f = alpha.float().clamp(min=1e-4, max=1.0 - 1e-6)
            beta_f = beta.float()
            S_dec = alpha_f * S.float()
            v_old = torch.einsum("bhkd,bhk->bhd", S_dec, kf)
            S_new_f = S_dec + torch.einsum("bhk,bhd->bhkd", kf, beta_f * (vf - v_old))
            o_lin = torch.einsum("bhkd,bhk->bhd", S_new_f, qf).to(orig_dtype)
            S_new = S_new_f.to(orig_dtype)

            # Path 2: Read from current (W1, W2), accumulate into chunk buffer, update when full
            W1_f = W1.float().reshape(BH, self.d_k, self.d_m)
            W2_f = W2.float().reshape(BH, self.d_m, self.d_v)
            q_read = qf.reshape(BH, 1, self.d_k)
            o_ttt = torch.bmm(F.silu(torch.bmm(q_read, W1_f)), W2_f).reshape(B, H, self.d_v).to(orig_dtype)

            k_buf_new = k_buf.float().clone()
            v_buf_new = v_buf.float().clone()
            eta_buf_new = eta_buf.float().clone()
            gamma_buf_new = gamma_buf.float().clone()

            k_buf_new[:, :, buf_pos, :] = kf
            v_buf_new[:, :, buf_pos, :] = vf
            eta_buf_new[:, :, buf_pos] = eta.float()
            gamma_buf_new[:, :, buf_pos] = gamma.float()
            next_pos = buf_pos + 1

            if next_pos == C:
                K_c = k_buf_new.reshape(BH, C, self.d_k)
                V_c = v_buf_new.reshape(BH, C, self.d_v)
                eta_c = eta_buf_new.reshape(BH, C).mean(dim=1).view(BH, 1, 1)
                gamma_c = gamma_buf_new.reshape(BH, C).mean(dim=1).view(BH, 1, 1)
                W1_f, W2_f = _ttt_chunk_update(W1_f, W2_f, K_c, V_c, eta_c, gamma_c)
                k_buf_new = torch.zeros_like(k_buf_new)
                v_buf_new = torch.zeros_like(v_buf_new)
                eta_buf_new = torch.zeros_like(eta_buf_new)
                gamma_buf_new = torch.zeros_like(gamma_buf_new)
                next_pos = 0

            W1_new = W1_f.reshape(B, H, self.d_k, self.d_m)
            W2_new = W2_f.reshape(B, H, self.d_m, self.d_v)

        o = o_lin + self.ttt_scale.to(o_lin.dtype).view(1, H, 1) * o_ttt
        o = self.head_norm(o).reshape(B, self.v_total) * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        new_state = (S_new, new_conv_buf, W1_new, W2_new, k_buf_new, v_buf_new, eta_buf_new, gamma_buf_new, next_pos)
        return x, new_state, v_raw


class NEXUS6CTttKda(BaseArchitecture):
    """NEXUS-6C (`TTT-SwiGLU-KDA`): 3× Dual-Path (KDA + Analytical TTT-MLP + V-Residual) + 1× Gated MLA."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        d_m = int(cfg.extra.get("d_m", max(16, d_k // 2)))
        chunk_size = int(cfg.extra.get("kda_chunk_size", min(16, int(cfg.extra.get("chunk_size", 16)))))
        ttt_chunk_size = int(cfg.extra.get("ttt_chunk_size", 16))
        d_kv_latent = int(cfg.extra.get("d_kv_latent", max(32, d // 2)))
        use_v_resid = bool(cfg.extra.get("use_v_resid", True))
        v_resid_bias_init = float(cfg.extra.get("v_resid_bias_init", -1.5))

        self.d = d
        self.name = str(cfg.extra.get("name", "NEXUS-6C (TTT-SwiGLU-KDA)"))
        self.paradigm = "NEXUS-6C: Dual-Path Per-Channel KDA (beta in (0,2)) + Analytical Chunkwise TTT-MLP + V-Residual + Gated MLA"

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
                    TttKdaBlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        d_m=d_m,
                        chunk_size=chunk_size,
                        ttt_chunk_size=ttt_chunk_size,
                        use_v_resid=blk_vres,
                        v_resid_bias_init=v_resid_bias_init,
                    )
                )
                self.block_types.append("ttt_kda")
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
    return NEXUS6CTttKda(cfg)
