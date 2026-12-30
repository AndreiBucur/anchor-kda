"""Fused projections and absorbed MLA for incremental decoding."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from anchor_kda.core import inverse_rms, l2_normalize
from anchor_kda.core import rms_norm as _rms_norm
from anchor_kda.kda import KimiKDABlock, KimiKDAHybrid, MLABlock
from anchor_kda.layers import NEXUS7KDA, LogNMLABlock, NEXUS7KDABlock


def _cat_linear(linears: list[nn.Linear]) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fuse multiple Linear(d_in, out_i) modules sharing one input into (W, b)."""
    weights = [m.weight.detach() for m in linears]
    w = torch.cat(weights, dim=0).contiguous()
    if any(m.bias is not None for m in linears):
        biases = [
            m.bias.detach()
            if m.bias is not None
            else torch.zeros(m.out_features, device=w.device, dtype=w.dtype)
            for m in linears
        ]
        b: Optional[torch.Tensor] = torch.cat(biases, dim=0).contiguous()
    else:
        b = None
    return w, b


class _FastKDABlock:
    """Inference-only fused wrapper around `KimiKDABlock` or `NEXUS7KDABlock`."""

    def __init__(self, blk: KimiKDABlock | NEXUS7KDABlock):
        self.blk = blk
        self.is_nexus = isinstance(blk, NEXUS7KDABlock)
        self.n_heads = blk.n_heads
        self.d_k = blk.d_k
        self.d_v = blk.d_v
        self.k_total = blk.k_total
        self.v_total = blk.v_total
        self.c_qkv = 2 * self.k_total + self.v_total

        self.use_householder = bool(getattr(blk, "use_householder", False))
        self.use_gated_v0 = bool(getattr(blk, "use_gated_v0", False))
        self.gate_kind = str(getattr(blk, "gate_kind", "signed"))
        self.use_novelty = bool(getattr(blk, "use_novelty", False))
        self.use_novelty_alpha = bool(getattr(blk, "use_novelty_alpha", False))
        self.use_x0_skip = bool(getattr(blk, "use_x0_skip", False))

        self.norm1_w = blk.norm1.weight.detach()
        self.norm1_eps = float(blk.norm1.eps)
        self.head_norm_w = blk.head_norm.weight.detach()
        self.head_norm_eps = float(blk.head_norm.eps)
        self.norm2_w = blk.norm2.weight.detach()
        self.norm2_eps = float(blk.norm2.eps)

        # Fuse all projections of `h` into a single GEMV
        proj_list: list[nn.Linear] = [
            blk.qkv_proj,
            blk.gates_proj_a_down,
            blk.gates_proj_beta,
            blk.g_out,
        ]
        self.has_dyn_v0 = self.use_gated_v0 and self.gate_kind != "static"
        if self.has_dyn_v0:
            proj_list.append(blk.gates_proj_v0)

        self.in_w, self.in_b = _cat_linear(proj_list)
        self.rank_a = blk.gates_proj_a_down.out_features
        self.splits = [self.c_qkv, self.rank_a, self.n_heads, self.v_total]
        if self.has_dyn_v0:
            self.splits.append(self.n_heads)

        self.a_up_w = blk.gates_proj_a_up.weight.detach()
        self.a_up_b = blk.gates_proj_a_up.bias.detach()
        # Transpose conv_w to [4, c_qkv] so each tap is contiguous in memory
        self.conv_w_t = blk.conv_w.detach().transpose(0, 1).contiguous()
        self.conv_b = blk.conv_b.detach().contiguous()
        self.out_w = blk.out_proj.weight.detach()

        if self.use_gated_v0 and self.gate_kind == "static":
            self.static_g = blk.static_gate.detach().tanh().view(1, self.n_heads, 1)
        else:
            self.static_g = None

        if self.use_x0_skip:
            self.x0_scale = blk.x0_scale.detach()
        if self.use_novelty:
            self.nov_scale_beta = blk.nov_scale_beta.detach().view(1, self.n_heads)
        if self.use_novelty_alpha:
            self.nov_scale_alpha = blk.nov_scale_alpha.detach().view(1, self.n_heads, 1)

        self.ffn_wu_w, _ = _cat_linear([blk.w_gate, blk.w_up])
        self.ffn_hidden = blk.w_gate.out_features
        self.ffn_down_w = blk.w_down.weight.detach()

    def step(
        self,
        x: torch.Tensor,
        state: dict[str, Any],
        v0: Optional[torch.Tensor] = None,
        x0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)
        H = self.n_heads
        if self.use_x0_skip and x0 is not None:
            x = x + self.x0_scale.to(x.dtype) * x0
        h = _rms_norm(x, self.norm1_w, self.norm1_eps)

        fused = F.linear(h, self.in_w, self.in_b)
        parts = torch.split(fused, self.splits, dim=-1)
        qkv_raw, a_down, beta_logit, g_out_raw = parts[0], parts[1], parts[2], parts[3]

        # Contiguous [B, 3, c_qkv] ring buffer (no strided element copies)
        conv_buf = state["conv_buf"]
        if conv_buf.dtype != qkv_raw.dtype:
            conv_buf = conv_buf.to(qkv_raw.dtype)
            state["conv_buf"] = conv_buf
        c0, c1, c2 = conv_buf[:, 0], conv_buf[:, 1], conv_buf[:, 2]
        cw = self.conv_w_t
        qkv_pre = c0 * cw[0] + c1 * cw[1] + c2 * cw[2] + qkv_raw * cw[3] + self.conv_b
        conv_buf[:, 0].copy_(c1)
        conv_buf[:, 1].copy_(c2)
        conv_buf[:, 2].copy_(qkv_raw)
        qkv = F.silu(qkv_pre)

        q, k, v_raw = torch.split(qkv, [self.k_total, self.k_total, self.v_total], dim=-1)
        q = l2_normalize(q.view(B, H, self.d_k), eps=1e-6)
        k = l2_normalize(k.view(B, H, self.d_k), eps=1e-6)
        v_raw = v_raw.view(B, H, self.d_v)

        if self.use_gated_v0 and v0 is not None:
            if self.has_dyn_v0:
                z = parts[4]
                if self.gate_kind == "half_tanh":
                    g_v0 = torch.tanh(z).clamp_min(0.0)
                elif self.gate_kind == "rectified":
                    g_v0 = z.clamp_min(0.0)
                elif self.gate_kind in {"positive", "convex"}:
                    g_v0 = torch.sigmoid(z)
                else:
                    g_v0 = torch.tanh(z)
                g_u = g_v0.unsqueeze(-1).to(v_raw.dtype)
                v = (
                    (v_raw + g_u * (v0 - v_raw))
                    if self.gate_kind == "convex"
                    else (v_raw + g_u * v0)
                )
            else:
                v = v_raw + self.static_g.to(v_raw.dtype) * v0
        else:
            v = v_raw

        alpha_logit = F.linear(F.silu(a_down), self.a_up_w, self.a_up_b).view(B, H, self.d_k)
        if self.use_novelty or self.use_novelty_alpha:
            k_prev = state["k_prev"]
            if k_prev is None:
                raise ValueError("Novelty modulation requires a previous key in the state")
            if k_prev.dtype != k.dtype:
                k_prev = k_prev.to(k.dtype)
            nov = torch.tanh(1.0 - (k * k_prev).sum(dim=-1))
            state["k_prev"] = k
            if self.use_novelty:
                beta_logit = beta_logit + self.nov_scale_beta.to(beta_logit.dtype) * nov.to(
                    beta_logit.dtype
                )
            if self.use_novelty_alpha:
                alpha_logit = alpha_logit + self.nov_scale_alpha.to(
                    alpha_logit.dtype
                ) * nov.unsqueeze(-1).to(alpha_logit.dtype)

        beta = (
            2.0 * torch.sigmoid(beta_logit) if self.use_householder else torch.sigmoid(beta_logit)
        ).unsqueeze(-1)

        S = state["S"]
        orig_dtype = v.dtype
        BH = B * H
        if orig_dtype in (torch.float16, torch.bfloat16):
            with torch.autocast(device_type=v.device.type, enabled=False):
                alpha = torch.sigmoid(alpha_logit.float()).clamp(min=1e-4, max=1.0 - 1e-6).unsqueeze(-1)
                S_f = S.float() * alpha
                kf, vf, qf, bf = k.float(), v.float(), q.float(), beta.float()
                S3 = S_f.view(BH, self.d_k, self.d_v)
                v_old = torch.bmm(kf.view(BH, 1, self.d_k), S3).view(B, H, self.d_v)
                delta = bf * (vf - v_old)
                S_f.add_(kf.unsqueeze(-1) * delta.unsqueeze(-2))
                o = torch.bmm(qf.view(BH, 1, self.d_k), S3).view(B, H, self.d_v).to(orig_dtype)
                if S.dtype != orig_dtype:
                    state["S"] = S_f.to(orig_dtype)
                else:
                    S.copy_(S_f.to(orig_dtype))
        else:
            with torch.autocast(device_type=v.device.type, enabled=False):
                alpha = torch.sigmoid(alpha_logit).clamp(min=1e-4, max=1.0 - 1e-6).unsqueeze(-1)
                if S.dtype != orig_dtype:
                    S = S.to(orig_dtype)
                    state["S"] = S
                S.mul_(alpha)
                S3 = S.view(BH, self.d_k, self.d_v)
                v_old = torch.bmm(k.view(BH, 1, self.d_k), S3).view(B, H, self.d_v)
                delta = beta * (v - v_old)
                S.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
                o = torch.bmm(q.view(BH, 1, self.d_k), S3).view(B, H, self.d_v)
        o = _rms_norm(o, self.head_norm_w, self.head_norm_eps).reshape(
            B, self.v_total
        ) * torch.sigmoid(g_out_raw)
        x = x + F.linear(o, self.out_w)

        h2 = _rms_norm(x, self.norm2_w, self.norm2_eps)
        gu = F.linear(h2, self.ffn_wu_w)
        g, u = gu.split(self.ffn_hidden, dim=-1)
        x = x + F.linear(F.silu(g) * u, self.ffn_down_w)
        return x, v_raw


class _FastMLABlock:
    """Inference-only fused wrapper around `MLABlock` or `LogNMLABlock`.

    When `absorb_mla=True`, uses Exact Scalar-Factored Absorbed QK-Norm MLA:
    stores `c_kv` [B, T, d_c] and contiguous per-head key inverse-RMS scalars
    `k_inv_rms` [B, T, H] so `w_uk` and `w_uv` never run over the T-length history.
    """

    def __init__(self, blk: MLABlock | LogNMLABlock, absorb_mla: bool = True):
        self.blk = blk
        self.absorb_mla = absorb_mla
        self.d_model = blk.d_model
        self.n_heads = blk.n_heads
        self.d_head = blk.d_head
        self.d_kv_latent = blk.d_kv_latent
        self.inv_sqrt_dh = 1.0 / math.sqrt(float(self.d_head))
        self.use_output_gate = bool(blk.use_output_gate)
        self.use_logn_mla = bool(getattr(blk, "use_logn_mla", False))
        self.fixed_logn = bool(getattr(blk, "fixed_logn", False))
        self.logn_ref_log = float(getattr(blk, "logn_ref_log", 1.0))
        self.use_x0_skip = bool(getattr(blk, "use_x0_skip", False))

        self.norm1_w = blk.norm1.weight.detach()
        self.norm1_eps = float(blk.norm1.eps)
        self.norm_kv_w = blk.norm_kv.weight.detach()
        self.norm_kv_eps = float(blk.norm_kv.eps)
        self.q_norm_w = blk.q_norm.weight.detach()
        self.q_norm_eps = float(blk.q_norm.eps)
        self.k_norm_w = blk.k_norm.weight.detach()
        self.k_norm_eps = float(blk.k_norm.eps)
        self.norm2_w = blk.norm2.weight.detach()
        self.norm2_eps = float(blk.norm2.eps)

        if self.use_logn_mla:
            self.logn_alpha = blk.logn_alpha.detach().view(1, self.n_heads, 1).contiguous()
        if self.use_x0_skip:
            self.x0_scale = blk.x0_scale.detach()

        if getattr(blk, "d_q_latent", None) is not None:
            raise NotImplementedError(
                "FastKDADecoder does not support compressed query latents (d_q_latent)"
            )
        proj_list: list[nn.Linear] = [blk.w_q, blk.w_dkv]
        self.splits = [self.d_model, self.d_kv_latent]
        if self.use_output_gate:
            proj_list.append(blk.g_out)
            self.splits.append(self.d_model)
        self.in_w, _ = _cat_linear(proj_list)

        self.w_uk_w = blk.w_uk.weight.detach()
        self.w_uv_w = blk.w_uv.weight.detach()
        self.out_w = blk.out_proj.weight.detach()

        # Precompute per-head absorbed matrices only when absorption is enabled:
        # w_uk_gamma[h] = diag(k_norm_w) @ W_{uk,h} -> [H, dh, d_c]
        # w_uv_heads_t[h] = W_{uv,h}^T               -> [H, d_c, dh]
        if self.absorb_mla:
            w_uk_h = self.w_uk_w.view(self.n_heads, self.d_head, self.d_kv_latent)
            self.w_uk_gamma: Optional[torch.Tensor] = (
                w_uk_h * self.k_norm_w.view(1, self.d_head, 1)
            ).contiguous()
            self.w_uv_heads_t: Optional[torch.Tensor] = (
                self.w_uv_w.view(self.n_heads, self.d_head, self.d_kv_latent)
                .transpose(1, 2)
                .contiguous()
            )
        else:
            self.w_uk_gamma = None
            self.w_uv_heads_t = None

        self.ffn_wu_w, _ = _cat_linear([blk.w_gate, blk.w_up])
        self.ffn_hidden = blk.w_gate.out_features
        self.ffn_down_w = blk.w_down.weight.detach()

    def _compute_k_inv_rms(self, c_kv: torch.Tensor) -> torch.Tensor:
        """Compute per-head inverse RMS s_{h,j} for `c_kv` [B, T, d_c] -> contiguous [B, T, H]."""
        B, T, _ = c_kv.shape
        chunk = 1024
        if T <= chunk:
            u = F.linear(c_kv, self.w_uk_w).view(B, T, self.n_heads, self.d_head)
            return inverse_rms(u, self.k_norm_eps).squeeze(-1).to(u.dtype).contiguous()
        out = torch.empty((B, T, self.n_heads), device=c_kv.device, dtype=c_kv.dtype)
        for start in range(0, T, chunk):
            end = min(start + chunk, T)
            u = F.linear(c_kv[:, start:end], self.w_uk_w).view(
                B, end - start, self.n_heads, self.d_head
            )
            out[:, start:end].copy_(inverse_rms(u, self.k_norm_eps).squeeze(-1).to(u.dtype))
        return out

    def init_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        prefill_c_kv: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        t0 = 0 if prefill_c_kv is None else int(prefill_c_kv.size(1))
        cap = max(max_seq_len, t0 + 1)
        c_buf = torch.empty((batch_size, cap, self.d_kv_latent), device=device, dtype=dtype)
        s_buf: Optional[torch.Tensor] = (
            torch.empty((batch_size, cap, self.n_heads), device=device, dtype=dtype)
            if self.absorb_mla
            else None
        )
        if prefill_c_kv is not None and t0 > 0:
            c_pref = prefill_c_kv.to(device=device, dtype=dtype)
            c_buf[:, :t0].copy_(c_pref)
            if s_buf is not None:
                s_buf[:, :t0].copy_(self._compute_k_inv_rms(c_pref))
        return {"c_buf": c_buf, "s_buf": s_buf, "len": t0}

    def step(
        self,
        x: torch.Tensor,
        cache: dict[str, Any],
        x0: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, D = x.shape
        H, dh = self.n_heads, self.d_head
        if self.use_x0_skip and x0 is not None:
            x = x + self.x0_scale.to(x.dtype) * x0
        h = _rms_norm(x, self.norm1_w, self.norm1_eps)

        parts = torch.split(F.linear(h, self.in_w), self.splits, dim=-1)
        q_raw, c_raw = parts[0], parts[1]
        g_out_raw = parts[2] if self.use_output_gate else None

        q = _rms_norm(q_raw.view(B, H, dh), self.q_norm_w, self.q_norm_eps)  # [B, H, dh]
        c_new = _rms_norm(c_raw, self.norm_kv_w, self.norm_kv_eps)  # [B, d_c]

        pos = cache["len"]
        T = pos + 1
        c_buf = cache["c_buf"]
        if T > c_buf.size(1):
            new_cap = max(T, c_buf.size(1) * 2)
            new_c = torch.empty(
                (B, new_cap, self.d_kv_latent), device=c_buf.device, dtype=c_buf.dtype
            )
            new_c[:, :pos].copy_(c_buf[:, :pos])
            c_buf = new_c
            cache["c_buf"] = c_buf
            if cache["s_buf"] is not None:
                new_s = torch.empty((B, new_cap, H), device=c_buf.device, dtype=c_buf.dtype)
                new_s[:, :pos].copy_(cache["s_buf"][:, :pos])
                cache["s_buf"] = new_s

        c_buf[:, pos] = c_new
        cache["len"] = T
        c_kv = c_buf[:, :T]  # [B, T, d_c] (per-batch row-contiguous)

        if self.fixed_logn:
            q = q * max(1.0, math.log1p(T) / self.logn_ref_log)
        elif self.use_logn_mla:
            # Pure host-side Python scalar log — zero H2D tensor allocation!
            ratio = math.log(float(T) + 1.0) / self.logn_ref_log - 1.0
            scale = (1.0 + self.logn_alpha.to(q.dtype) * ratio).clamp(min=0.5, max=2.5)
            q = q * scale

        if self.absorb_mla:
            assert self.w_uk_gamma is not None and self.w_uv_heads_t is not None
            u_new = F.linear(c_new, self.w_uk_w).view(B, H, dh)
            s_new = inverse_rms(u_new, self.k_norm_eps).squeeze(-1).to(u_new.dtype)  # [B, H]
            s_buf = cache["s_buf"]
            s_buf[:, pos] = s_new
            s_all = s_buf[:, :T]  # [B, T, H] (per-batch row-contiguous)

            q_scaled = q * self.inv_sqrt_dh
            sm_dtype = torch.float64 if c_kv.dtype == torch.float64 else torch.float32
            if B == 1:
                # Fast 2D/3D Metal/cuBLAS path (avoids 4D batched matmul overhead)
                if c_kv.dtype == torch.float16:
                    # Upcast absorbed query projection and dot product in FP32 to avoid 65504 overflow.
                    with torch.autocast(device_type=c_kv.device.type, enabled=False):
                        q_abs = torch.bmm(
                            q_scaled.float().view(H, 1, dh), self.w_uk_gamma.float()
                        ).squeeze(1)
                        scores = F.linear(q_abs, c_kv[0].float()) * s_all[0].t().float()
                else:
                    q_abs = torch.bmm(q_scaled.view(H, 1, dh), self.w_uk_gamma).squeeze(1)  # [H, d_c]
                    scores = F.linear(q_abs, c_kv[0]) * s_all[0].t()  # [H, T]
                probs = F.softmax(scores, dim=-1, dtype=sm_dtype).to(c_kv.dtype)
                o_c = torch.mm(probs, c_kv[0])  # [H, d_c]
                o = torch.bmm(o_c.unsqueeze(1), self.w_uv_heads_t).reshape(1, D)
            else:
                # Pure 3D bmm across heads/batch (avoids slow 4D broadcast GEMM on MPS/cuBLAS)
                if c_kv.dtype == torch.float16:
                    with torch.autocast(device_type=c_kv.device.type, enabled=False):
                        q_abs = (
                            torch.bmm(
                                q_scaled.float().transpose(0, 1).contiguous(),
                                self.w_uk_gamma.float(),
                            )
                            .transpose(0, 1)
                            .contiguous()
                        )
                        scores = (
                            torch.bmm(q_abs, c_kv.transpose(1, 2).float())
                            * s_all.transpose(1, 2).float()
                        )
                else:
                    q_abs = (
                        torch.bmm(q_scaled.transpose(0, 1).contiguous(), self.w_uk_gamma)
                        .transpose(0, 1)
                        .contiguous()
                    )
                    scores = torch.bmm(q_abs, c_kv.transpose(1, 2)) * s_all.transpose(1, 2)
                probs = F.softmax(scores, dim=-1, dtype=sm_dtype).to(c_kv.dtype)
                o_c = torch.bmm(probs, c_kv)
                o = (
                    torch.bmm(o_c.transpose(0, 1).contiguous(), self.w_uv_heads_t)
                    .transpose(0, 1)
                    .contiguous()
                    .reshape(B, D)
                )
        else:
            k = _rms_norm(
                F.linear(c_kv, self.w_uk_w).view(B, T, H, dh), self.k_norm_w, self.k_norm_eps
            ).transpose(1, 2)
            v = F.linear(c_kv, self.w_uv_w).view(B, T, H, dh).transpose(1, 2)
            o = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, is_causal=False)
            o = o.transpose(1, 2).contiguous().view(B, D)

        if g_out_raw is not None:
            o = o * torch.sigmoid(g_out_raw)
        x = x + F.linear(o, self.out_w)

        h2 = _rms_norm(x, self.norm2_w, self.norm2_eps)
        gu = F.linear(h2, self.ffn_wu_w)
        g, u = gu.split(self.ffn_hidden, dim=-1)
        x = x + F.linear(F.silu(g) * u, self.ffn_down_w)
        return x


class FastKDADecoder:
    """Zero-retraining fused inference decoder for `KimiKDAHybrid` and `NEXUS7KDA`/`AnchorKDA`.

    Fused projection matrices are snapshotted at construction time; load weights,
    move to target device/dtype, and set `fixed_logn` before wrapping a model.
    """

    def __init__(
        self,
        model: KimiKDAHybrid | NEXUS7KDA,
        *,
        max_seq_len: int = 16384,
        absorb_mla: bool = True,
    ):
        if not isinstance(model, (KimiKDAHybrid, NEXUS7KDA)):
            raise TypeError(
                f"FastKDADecoder supports KimiKDAHybrid and NEXUS7KDA/AnchorKDA models, got {type(model).__name__}"
            )
        self.model = model
        self.max_seq_len = int(max_seq_len)
        self.absorb_mla = bool(absorb_mla)
        self.is_nexus = isinstance(model, NEXUS7KDA)
        self.tok_emb_w = model.tok_emb.weight.detach()
        self.norm_f_w = model.norm_f.weight.detach()
        self.norm_f_eps = float(model.norm_f.eps)
        self.lm_head_w = model.lm_head.weight.detach()

        self.block_types = list(model.block_types)
        self.blocks: list[_FastKDABlock | _FastMLABlock] = []
        for blk, bt in zip(model.blocks, self.block_types):
            if bt == "mla":
                self.blocks.append(_FastMLABlock(blk, absorb_mla=absorb_mla))
            else:
                self.blocks.append(_FastKDABlock(blk))

    @torch.no_grad()
    def init_state(
        self,
        batch_size: int = 1,
        *,
        max_seq_len: Optional[int] = None,
    ) -> dict[str, Any]:
        """Allocate an empty fast decode state for decoding from position 0."""
        bsz = int(batch_size)
        empty_state = self.model.init_state(bsz, self.tok_emb_w.device)
        return self.init_state_from_prefill(
            empty_state, max_seq_len=max_seq_len, batch_size=bsz
        )

    @torch.no_grad()
    def init_state_from_prefill(
        self,
        prefill_state: dict[str, Any],
        *,
        max_seq_len: Optional[int] = None,
        batch_size: Optional[int] = None,
    ) -> dict[str, Any]:
        """Convert a standard `model.forward_sequence(...)` or `model.init_state(...)` state into a fast decode state."""
        cap = int(max_seq_len if max_seq_len is not None else self.max_seq_len)
        dtype = self.tok_emb_w.dtype
        device = self.tok_emb_w.device
        inferred_bsz = int(batch_size) if batch_size is not None else 1
        for bt, st in zip(self.block_types, prefill_state["layers"]):
            if bt == "mla":
                if st is not None:
                    inferred_bsz = int(st.size(0))
                    break
            elif st is not None:
                inferred_bsz = int(st[0].size(0))
                break
        layers: list[dict[str, Any]] = []
        for blk, bt, st in zip(self.blocks, self.block_types, prefill_state["layers"]):
            if bt == "mla":
                assert isinstance(blk, _FastMLABlock)
                bsz = inferred_bsz if st is None else int(st.size(0))
                layers.append(blk.init_cache(bsz, cap, device, dtype, prefill_c_kv=st))
            else:
                if len(st) == 3:
                    S, conv_buf, k_prev = st
                else:
                    S, conv_buf = st
                    k_prev = None
                # Store conv_buf as contiguous [B, 3, c_qkv]
                cb_t = conv_buf.detach().transpose(1, 2).contiguous().to(device=device, dtype=dtype)
                layers.append(
                    {
                        "S": S.detach().clone().to(device=device, dtype=dtype).contiguous(),
                        "conv_buf": cb_t,
                        "k_prev": None
                        if k_prev is None
                        else k_prev.detach().clone().to(device=device, dtype=dtype),
                    }
                )
        return {"layers": layers, "pos": int(prefill_state["pos"])}

    def active_state_bytes(self, state: dict[str, Any]) -> int:
        """Exact byte count of active persistent state tensors at current sequence length."""
        total = 0
        for bt, st in zip(self.block_types, state["layers"]):
            if bt == "mla":
                T = int(st["len"])
                c_buf = st["c_buf"]
                total += int(c_buf.size(0) * T * c_buf.size(2) * c_buf.element_size())
                if st["s_buf"] is not None:
                    s_buf = st["s_buf"]
                    total += int(s_buf.size(0) * T * s_buf.size(2) * s_buf.element_size())
            else:
                total += int(st["S"].numel() * st["S"].element_size())
                total += int(st["conv_buf"].numel() * st["conv_buf"].element_size())
                if st["k_prev"] is not None:
                    total += int(st["k_prev"].numel() * st["k_prev"].element_size())
        return total

    @torch.no_grad()
    def step(
        self,
        token: torch.Tensor,
        state: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run one decode step, mutating `state` in place for zero-allocation serving."""
        if token.ndim != 1:
            raise ValueError(
                f"FastKDADecoder.step expects 1D token IDs [B], got shape {tuple(token.shape)}"
            )
        x = F.embedding(token, self.tok_emb_w)
        x0 = x
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "mla":
                assert isinstance(blk, _FastMLABlock)
                x = blk.step(x, st, x0=x0)
            else:
                assert isinstance(blk, _FastKDABlock)
                x, v_raw = blk.step(x, st, v0=v0, x0=x0)
                if v0 is None and self.is_nexus:
                    v0 = v_raw
        logits = F.linear(_rms_norm(x, self.norm_f_w, self.norm_f_eps), self.lm_head_w)
        state["pos"] += 1
        return logits, state
