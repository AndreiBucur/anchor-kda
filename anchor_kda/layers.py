"""Value reuse and gated MLA layers for AnchorKDA."""

from __future__ import annotations

import math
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
from anchor_kda.kda import fast_chunkwise_kda
from anchor_kda.ops import fast_causal_conv4


class LogNMLABlock(nn.Module):
    """Gated MLA (NoPE, 4x compressed `c_kv`) with optional Log-N Entropy-Stabilized Query Scaling."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_kv_latent: Optional[int] = None,
        use_output_gate: bool = True,
        use_logn_mla: bool = True,
        logn_ref_len: int = 256,
        use_x0_skip: bool = False,
        ffn_mult: float = 8.0 / 3.0,
    ):
        super().__init__()
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by positive n_heads ({n_heads})")
        if logn_ref_len <= 0:
            raise ValueError(f"logn_ref_len must be positive, got {logn_ref_len}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_kv_latent = d_kv_latent if d_kv_latent is not None else max(32, d_model // 2)
        self.use_output_gate = use_output_gate
        self.use_logn_mla = use_logn_mla
        self.fixed_logn = False
        self.logn_ref_log = math.log(float(logn_ref_len) + 1.0)
        self.use_x0_skip = use_x0_skip

        if use_x0_skip:
            self.x0_scale = nn.Parameter(torch.zeros(1))

        self.norm1 = RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_dkv = nn.Linear(d_model, self.d_kv_latent, bias=False)
        self.norm_kv = RMSNorm(self.d_kv_latent)
        self.w_uk = nn.Linear(self.d_kv_latent, d_model, bias=False)
        self.w_uv = nn.Linear(self.d_kv_latent, d_model, bias=False)

        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        if use_logn_mla:
            # Per-head learnable affine Log-N linear scaling coefficient (0.5 = first-order Taylor approx to sqrt-log)
            self.logn_alpha = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5))
        if use_output_gate:
            self.g_out = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * ffn_mult) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def _apply_logn(self, q: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # q: [B, H, T_q, dh], pos: [1, 1, T_q, 1] (1-indexed token position)
        ratio = torch.log(pos + 1.0) / self.logn_ref_log
        if self.fixed_logn:
            return q * ratio.clamp_min(1.0).to(q.dtype)
        ratio = ratio - 1.0
        scale = (1.0 + self.logn_alpha.to(q.dtype) * ratio.to(q.dtype)).clamp(min=0.5, max=2.5)
        return q * scale

    def forward_parallel(
        self, x: torch.Tensor, x0: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        H, dh = self.n_heads, self.d_head
        if self.use_x0_skip and x0 is not None:
            x = x + self.x0_scale.to(x.dtype) * x0
        h = self.norm1(x)

        q = self.q_norm(self.w_q(h).view(B, L, H, dh)).transpose(1, 2)
        if self.use_logn_mla or self.fixed_logn:
            pos_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            pos = torch.arange(1, L + 1, device=x.device, dtype=pos_dtype).view(1, 1, L, 1)
            q = self._apply_logn(q, pos)

        c_kv = self.norm_kv(self.w_dkv(h))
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
        self,
        x: torch.Tensor,
        kv_cache: Optional[torch.Tensor],
        x0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, D = x.shape
        H, dh = self.n_heads, self.d_head
        if self.use_x0_skip and x0 is not None:
            x = x + self.x0_scale.to(x.dtype) * x0
        h = self.norm1(x)

        q = self.q_norm(self.w_q(h).view(B, 1, H, dh)).transpose(1, 2)
        c_new = self.norm_kv(self.w_dkv(h))
        c_kv = (
            c_new
            if kv_cache is None
            else torch.cat([kv_cache.to(c_new.dtype), c_new], dim=1)
        )
        T = c_kv.size(1)

        if self.use_logn_mla or self.fixed_logn:
            pos_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            pos = torch.tensor(float(T), device=x.device, dtype=pos_dtype).view(1, 1, 1, 1)
            q = self._apply_logn(q, pos)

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


class NEXUS7KDABlock(nn.Module):
    """KDA block with optional write modulation, value residual and embedding skip."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_k: int = 32,
        d_v: int = 32,
        chunk_size: int = 16,
        use_novelty: bool = True,
        use_novelty_alpha: bool = False,
        use_householder: bool = True,
        use_gated_v0: bool = True,
        use_x0_skip: bool = False,
        gate_kind: str = "signed",
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        self.chunk_size = chunk_size
        self.use_novelty = use_novelty
        self.use_novelty_alpha = use_novelty_alpha
        self.use_householder = use_householder
        self.use_gated_v0 = use_gated_v0
        self.use_x0_skip = use_x0_skip
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v
        c_qkv = 2 * self.k_total + self.v_total

        if use_x0_skip:
            self.x0_scale = nn.Parameter(torch.zeros(1))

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

        # Per-channel decay alpha via Kimi-Linear low-rank bottleneck (AdamW-routed via `gates_proj_*`)
        rank_a = max(16, min(self.k_total // 2, d_model // 4))
        self.gates_proj_a_down = nn.Linear(d_model, rank_a, bias=False)
        self.gates_proj_a_up = nn.Linear(rank_a, self.k_total, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.gates_proj_a_up.weight, mean=0.0, std=0.02)
            self.gates_proj_a_up.bias.fill_(3.0)

        # Per-head write rate beta (AdamW-routed via `gates_proj_*`)
        # Under Householder beta = 2 * sigmoid(logit), init bias=-1.2 -> beta ~ 0.46 (matching standard ~0.38!)
        self.gates_proj_beta = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj_beta.bias.fill_(-1.2 if use_householder else -0.5)

        if use_novelty:
            self.nov_scale_beta = nn.Parameter(torch.zeros(n_heads))
        if use_novelty_alpha:
            self.nov_scale_alpha = nn.Parameter(torch.zeros(n_heads))
        self.gate_kind = gate_kind
        if gate_kind not in {"signed", "static", "positive", "half_tanh", "rectified", "convex"}:
            raise ValueError(f"Unknown gate kind {gate_kind}")
        if use_gated_v0 and gate_kind == "static":
            self.static_gate = nn.Parameter(torch.zeros(n_heads))
        elif use_gated_v0:
            # Keep shared initial weights identical when adding the optional gate.
            with torch.random.fork_rng(devices=[]):
                self.gates_proj_v0 = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.gates_proj_v0.weight)
            nn.init.constant_(
                self.gates_proj_v0.bias,
                math.log(0.05 / 0.95) if gate_kind in {"positive", "convex"} else 0.0,
            )

        self.g_out = nn.Linear(d_model, self.v_total, bias=False)
        self.head_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(self.v_total, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def value_gate(self, h: torch.Tensor) -> torch.Tensor:
        if self.gate_kind == "static":
            return self.static_gate.tanh().expand(*h.shape[:-1], self.n_heads)
        z = self.gates_proj_v0(h)
        # Explicit right derivative at zero (u < 0 -> 0 else u) so zero-init opens while NaNs propagate.
        if self.gate_kind == "half_tanh":
            u = torch.tanh(z)
            return torch.where(u < 0.0, torch.zeros_like(u), u)
        if self.gate_kind == "rectified":
            return torch.where(z < 0.0, torch.zeros_like(z), z)
        return torch.sigmoid(z) if self.gate_kind in {"positive", "convex"} else torch.tanh(z)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        k_prev = (
            torch.zeros(batch_size, self.n_heads, self.d_k, device=device)
            if (self.use_novelty or self.use_novelty_alpha)
            else None
        )
        return (S, conv_buf, k_prev)

    def forward(
        self,
        x: torch.Tensor,
        state=None,
        v0: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
    ):
        if state is None:
            state = self.init_state(x.size(0), x.device)
        return self.forward_parallel(x, state, v0=v0, x0=x0)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        v0: Optional[torch.Tensor] = None,
        x0: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor
    ]:
        B, L, _ = x.shape
        if L == 0:
            raise ValueError("Expected at least one token")
        H = self.n_heads
        S, conv_buf, k_prev_init = state
        if self.use_x0_skip and x0 is not None:
            x = x + self.x0_scale.to(x.dtype) * x0
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        qkv, new_conv_buf = fast_causal_conv4(qkv_raw, conv_buf, self.conv_w, self.conv_b)

        q, k, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = l2_normalize(q.view(B, L, H, self.d_k), eps=1e-6).transpose(1, 2)
        k = l2_normalize(k.view(B, L, H, self.d_k), eps=1e-6).transpose(1, 2)
        v_raw = v_raw.view(B, L, H, self.d_v).transpose(1, 2)

        if self.use_gated_v0 and v0 is not None:
            g_v0 = self.value_gate(h).transpose(1, 2).unsqueeze(-1).to(v_raw.dtype)
            if self.gate_kind == "convex":
                v = v_raw + g_v0 * (v0 - v_raw)
            else:
                v = v_raw + g_v0 * v0
        else:
            v = v_raw

        alpha_logit = (
            self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h)))
            .view(B, L, H, self.d_k)
            .transpose(1, 2)
        )
        beta_logit = self.gates_proj_beta(h).transpose(1, 2)

        if self.use_novelty or self.use_novelty_alpha:
            if k_prev_init is None:
                raise ValueError("Novelty modulation requires a previous key in the state")
            if k_prev_init.dtype != k.dtype:
                k_prev_init = k_prev_init.to(k.dtype)
            k_prev = torch.cat([k_prev_init.unsqueeze(2), k[:, :, :-1, :]], dim=2)
            nov = torch.tanh(1.0 - (k * k_prev).sum(dim=-1)).detach()  # [B, H, L]
            k_prev_end: Optional[torch.Tensor] = k[:, :, -1, :]
            if self.use_novelty:
                beta_logit = beta_logit + self.nov_scale_beta.to(beta_logit.dtype).view(
                    1, H, 1
                ) * nov.to(beta_logit.dtype)
            if self.use_novelty_alpha:
                alpha_logit = alpha_logit + self.nov_scale_alpha.to(alpha_logit.dtype).view(
                    1, H, 1, 1
                ) * nov.unsqueeze(-1).to(alpha_logit.dtype)
        else:
            k_prev_end = None

        alpha = torch.sigmoid(alpha_logit)
        beta = (
            (2.0 * torch.sigmoid(beta_logit)) if self.use_householder else torch.sigmoid(beta_logit)
        )

        if S.dtype != v.dtype:
            S = S.to(v.dtype)
        o, S_new = fast_chunkwise_kda(q, k, v, alpha, beta, S, chunk_size=self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * torch.sigmoid(
            self.g_out(h)
        )
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_prev_end), v_raw

    def forward_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        v0: Optional[torch.Tensor] = None,
        x0: Optional[torch.Tensor] = None,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor
    ]:
        B = x.size(0)
        H = self.n_heads
        S, conv_buf, k_prev = state
        if self.use_x0_skip and x0 is not None:
            x = x + self.x0_scale.to(x.dtype) * x0
        h = self.norm1(x)

        qkv_raw = self.qkv_proj(h)
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
        win = torch.cat([conv_buf, qkv_raw.unsqueeze(-1)], dim=-1)
        qkv = F.silu((win * self.conv_w.unsqueeze(0)).sum(dim=-1) + self.conv_b)
        new_conv_buf = win[:, :, 1:]

        q, k, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = l2_normalize(q.view(B, H, self.d_k), eps=1e-6)
        k = l2_normalize(k.view(B, H, self.d_k), eps=1e-6)
        v_raw = v_raw.view(B, H, self.d_v)

        if self.use_gated_v0 and v0 is not None:
            g_v0 = self.value_gate(h).unsqueeze(-1).to(v_raw.dtype)
            if self.gate_kind == "convex":
                v = v_raw + g_v0 * (v0 - v_raw)
            else:
                v = v_raw + g_v0 * v0
        else:
            v = v_raw

        alpha_logit = self.gates_proj_a_up(F.silu(self.gates_proj_a_down(h))).view(B, H, self.d_k)
        beta_logit = self.gates_proj_beta(h)  # [B, H]

        if self.use_novelty or self.use_novelty_alpha:
            if k_prev is None:
                raise ValueError("Novelty modulation requires a previous key in the state")
            if k_prev.dtype != k.dtype:
                k_prev = k_prev.to(k.dtype)
            nov = torch.tanh(1.0 - (k * k_prev).sum(dim=-1)).detach()  # [B, H]
            k_prev_new: Optional[torch.Tensor] = k
            if self.use_novelty:
                beta_logit = beta_logit + self.nov_scale_beta.to(beta_logit.dtype).view(
                    1, H
                ) * nov.to(beta_logit.dtype)
            if self.use_novelty_alpha:
                alpha_logit = alpha_logit + self.nov_scale_alpha.to(alpha_logit.dtype).view(
                    1, H, 1
                ) * nov.unsqueeze(-1).to(alpha_logit.dtype)
        else:
            k_prev_new = None

        beta = (
            (2.0 * torch.sigmoid(beta_logit)) if self.use_householder else torch.sigmoid(beta_logit)
        ).unsqueeze(-1)

        orig_dtype = v.dtype
        if orig_dtype in (torch.float16, torch.bfloat16):
            with torch.autocast(device_type=v.device.type, enabled=False):
                alpha = (
                    torch.sigmoid(alpha_logit.float()).clamp(min=1e-4, max=1.0 - 1e-6).unsqueeze(-1)
                )
                S_dec = alpha * S.float()
                kf, vf, qf, bf = k.float(), v.float(), q.float(), beta.float()
                v_old = torch.einsum("bhkd,bhk->bhd", S_dec, kf)
                S_new_f = S_dec + torch.einsum("bhk,bhd->bhkd", kf, bf * (vf - v_old))
                o = torch.einsum("bhkd,bhk->bhd", S_new_f, qf).to(orig_dtype)
                S_new = S_new_f.to(orig_dtype)
        else:
            with torch.autocast(device_type=v.device.type, enabled=False):
                alpha = (
                    torch.sigmoid(alpha_logit).clamp(min=1e-4, max=1.0 - 1e-6).unsqueeze(-1)
                )  # [B, H, d_k, 1]
                if S.dtype != v.dtype:
                    S = S.to(v.dtype)
                S_dec = alpha * S
                v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k)
                S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k, beta * (v - v_old))
                o = torch.einsum("bhkd,bhk->bhd", S_new, q)
        o = self.head_norm(o).reshape(B, self.v_total) * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (S_new, new_conv_buf, k_prev_new), v_raw


class NEXUS7KDA(BaseArchitecture):
    """Hybrid KDA/MLA stack with optional first-layer value reuse."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 8))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(
            cfg.extra.get("kda_chunk_size", min(16, int(cfg.extra.get("chunk_size", 16))))
        )
        d_kv_latent = int(cfg.extra.get("d_kv_latent", max(32, d // 2)))

        use_novelty = bool(cfg.extra.get("use_novelty", True))
        use_novelty_alpha = bool(cfg.extra.get("use_novelty_alpha", False))
        use_householder = bool(cfg.extra.get("use_householder", True))
        use_gated_v0 = bool(cfg.extra.get("use_gated_v0", True))
        use_logn_mla = bool(cfg.extra.get("use_logn_mla", True))
        logn_ref_len = int(cfg.extra.get("logn_ref_len", 256))
        use_x0_skip = bool(cfg.extra.get("use_x0_skip", False))

        self.detach_v0 = bool(cfg.extra.get("detach_v0", False))
        self.d = d
        self.name = str(cfg.extra.get("name", "NEXUS-7-KDA (3:1)"))
        self.paradigm = "Hybrid KDA and MLA"

        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        attn_indices = _middle_hybrid_attn_indices(n_layers)
        blocks: list[nn.Module] = []
        self.block_types: list[str] = []
        seen_first_kda = False
        for idx in range(n_layers):
            if idx in attn_indices:
                blocks.append(
                    LogNMLABlock(
                        d,
                        n_heads=n_heads,
                        d_kv_latent=d_kv_latent,
                        use_output_gate=True,
                        use_logn_mla=use_logn_mla,
                        logn_ref_len=logn_ref_len,
                        use_x0_skip=use_x0_skip and idx > 0,
                    )
                )
                self.block_types.append("mla")
            else:
                blk_v0 = use_gated_v0 and seen_first_kda
                seen_first_kda = True
                blocks.append(
                    NEXUS7KDABlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        use_novelty=use_novelty,
                        use_novelty_alpha=use_novelty_alpha,
                        use_householder=use_householder,
                        use_gated_v0=blk_v0,
                        gate_kind=cfg.extra.get("gate_kind", "signed"),
                        use_x0_skip=use_x0_skip and idx > 0,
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
        x0 = x
        new_layers = []
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "mla":
                x3, new_st = blk.forward_step(x.unsqueeze(1), st, x0=x0.unsqueeze(1))
                x = x3.squeeze(1)
            else:
                x, new_st, v_raw = blk.forward_step(x, st, v0=v0, x0=x0)
                if v0 is None:
                    v0 = v_raw.detach() if self.detach_v0 else v_raw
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
        x0 = x
        new_layers = []
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "mla":
                x, new_st = blk.forward_parallel(x, x0=x0)
            else:
                x, new_st, v_raw = blk.forward_parallel(x, st, v0=v0, x0=x0)
                if v0 is None:
                    v0 = v_raw.detach() if self.detach_v0 else v_raw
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
    return NEXUS7KDA(cfg)
