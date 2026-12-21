"""Zero-retraining fused + QK-Normed MLA-absorbed inference decoder for AnchorKDA-2.

Preserves exact mathematical predictions of frozen `AnchorKDA2` checkpoints across all
ablation arms (`A0..A7`), including:
  - Block Attention Residuals (`use_block_attnres=True`, pre-folded `q_eff = q * gamma`)
  - Signed `v_0` injection into KDA blocks (`use_signed_v0=True`, fused into input GEMV)
  - Zero-KV-overhead signed `v_0 -> c_kv` injection into MLA (`use_mla_v0_anchor=True`,
    fused into MLA input GEMV BEFORE `norm_kv`, 100% compatible with MLA absorption)
  - Training-free Fixed Log-N scaling (host-side scalar log, zero H2D sync)
  - Exact O(1) Ping-Pong SWLA (`pp_swla_window`), matching parallel `forward_sequence`
    across every half-window state reset boundary
  - Chunked `_compute_k_inv_rms` during `init_state_from_prefill` (eliminating the
    unchunked `[B, T, H, dh]` cache-conversion VRAM spike documented in AnchorKDA-v1).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fast_decode import _cat_linear
from rung1.baselines_2026.gated_deltanet import inverse_rms, rms_norm as _rms_norm
from rung15.anchor_kda2 import AnchorKDA2, AnchorKDA2Block, AnchorMLA2Block, BlockAttnResMixer
from rung15.triton_attnres import resolve_attnres_work_dtype


def _safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalize along last dim with FP32 norm stability for FP16 inputs."""
    if x.dtype == torch.float16:
        return F.normalize(x.float(), dim=-1, eps=eps).to(x.dtype)
    return F.normalize(x, dim=-1, eps=eps)


class _FastAttnResMixer:
    """Zero-allocation single-step BlockAttnRes mixer with pre-folded `q_eff = query * key_norm.weight`."""

    def __init__(self, mixer: nn.Module):
        self.is_identity = isinstance(mixer, nn.Identity)
        if not self.is_identity:
            assert isinstance(mixer, BlockAttnResMixer)
            self.eps = float(mixer.key_norm.eps)
            acc_dt = torch.promote_types(
                torch.promote_types(mixer.query.dtype, mixer.key_norm.weight.dtype),
                torch.float32,
            )
            self.q_eff_acc = (
                mixer.query.detach().to(acc_dt) * mixer.key_norm.weight.detach().to(acc_dt)
            ).contiguous()
        else:
            self.eps = 1e-6
            self.q_eff_acc = None

    def mix(self, blocks: list[torch.Tensor], partial: Optional[torch.Tensor]) -> torch.Tensor:
        if self.is_identity:
            return blocks[0]
        cands = blocks if partial is None else [*blocks, partial]
        if len(cands) == 1:
            return cands[0]
        assert self.q_eff_acc is not None
        work_dtype = resolve_attnres_work_dtype(cands)
        acc_dtype = torch.promote_types(work_dtype, self.q_eff_acc.dtype)
        q = self.q_eff_acc.to(device=cands[0].device, dtype=acc_dtype)
        logits_list = []
        for c in cands:
            cf = c.to(acc_dtype)
            r = torch.rsqrt((cf * cf).mean(dim=-1, keepdim=True) + self.eps)
            logits_list.append((cf * q).sum(dim=-1, keepdim=True) * r)
        logits = torch.cat(logits_list, dim=-1)  # [B, C]
        weights = torch.softmax(logits, dim=-1)  # [B, C]
        out = cands[0].to(acc_dtype) * weights[:, 0:1]
        for i in range(1, len(cands)):
            out = out + cands[i].to(acc_dtype) * weights[:, i : i + 1]
        return out.to(work_dtype)


class _FastKDA2Block:
    """Inference-only fused wrapper around `AnchorKDA2Block` with O(1) PP-SWLA support."""

    def __init__(self, blk: AnchorKDA2Block):
        self.n_heads = blk.n_heads
        self.d_k = blk.d_k
        self.d_v = blk.d_v
        self.k_total = blk.k_total
        self.v_total = blk.v_total
        self.c_qkv = 2 * self.k_total + self.v_total
        self.use_gated_v0 = bool(blk.use_gated_v0)

        self.norm1_w = blk.norm1.weight.detach()
        self.norm1_eps = float(blk.norm1.eps)
        self.head_norm_w = blk.head_norm.weight.detach()
        self.head_norm_eps = float(blk.head_norm.eps)
        self.norm2_w = blk.norm2.weight.detach()
        self.norm2_eps = float(blk.norm2.eps)

        proj_list: list[nn.Linear] = [
            blk.qkv_proj,
            blk.gates_proj_a_down,
            blk.gates_proj_beta,
            blk.g_out,
        ]
        self.rank_a = blk.gates_proj_a_down.out_features
        self.splits = [self.c_qkv, self.rank_a, self.n_heads, self.v_total]
        if self.use_gated_v0:
            proj_list.append(blk.gates_proj_v0)
            self.splits.append(self.n_heads)
        self.in_w, self.in_b = _cat_linear(proj_list)

        self.a_up_w = blk.gates_proj_a_up.weight.detach()
        self.a_up_b = blk.gates_proj_a_up.bias.detach()
        self.conv_w_t = blk.conv_w.detach().transpose(0, 1).contiguous()
        self.conv_b = blk.conv_b.detach().contiguous()
        self.out_w = blk.out_proj.weight.detach()

        self.ffn_wu_w, _ = _cat_linear([blk.w_gate, blk.w_up])
        self.ffn_hidden = blk.w_gate.out_features
        self.ffn_down_w = blk.w_down.weight.detach()

    def attn_step(
        self,
        x_in: torch.Tensor,
        state: dict[str, Any],
        *,
        pos: int,
        v0: Optional[torch.Tensor] = None,
        pp_swla_window: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = x_in.size(0)
        H = self.n_heads
        h = _rms_norm(x_in, self.norm1_w, self.norm1_eps)

        fused = F.linear(h, self.in_w, self.in_b)
        parts = torch.split(fused, self.splits, dim=-1)
        qkv_raw, a_down, beta_logit, g_out_raw = parts[0], parts[1], parts[2], parts[3]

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
        q = _safe_l2_normalize(q.view(B, H, self.d_k), eps=1e-6)
        k = _safe_l2_normalize(k.view(B, H, self.d_k), eps=1e-6)
        v_raw = v_raw.view(B, H, self.d_v)

        if self.use_gated_v0 and v0 is not None:
            g_v0 = torch.tanh(parts[4]).unsqueeze(-1).to(v_raw.dtype)
            v = v_raw + g_v0 * v0
        else:
            v = v_raw

        alpha_logit = F.linear(F.silu(a_down), self.a_up_w, self.a_up_b).view(B, H, self.d_k)
        alpha = torch.sigmoid(alpha_logit).clamp(min=1e-4, max=1.0 - 1e-6).unsqueeze(-1)
        beta = torch.sigmoid(beta_logit).unsqueeze(-1)

        S_a = state["S_a"]
        if S_a.dtype != v.dtype:
            S_a = S_a.to(v.dtype)
            state["S_a"] = S_a

        BH = B * H
        k_3 = k.view(BH, 1, self.d_k)
        q_3 = q.view(BH, 1, self.d_k)

        if pp_swla_window is not None:
            half_w = pp_swla_window // 2
            S_b = state["S_b"]
            if S_b is None:
                if pos > half_w:
                    raise ValueError(
                        f"Cannot enable pp_swla_window={pp_swla_window} mid-cycle at pos={pos} "
                        f"(> half_w={half_w}) on a state prefilled without S_b"
                    )
                S_b = torch.zeros_like(S_a)
                state["S_b"] = S_b
            elif S_b.dtype != v.dtype:
                S_b = S_b.to(v.dtype)
                state["S_b"] = S_b
            r = pos % pp_swla_window
            if r == 0:
                S_a.zero_()
            if r == half_w:
                S_b.zero_()

            S_a.mul_(alpha)
            Sa3 = S_a.view(BH, self.d_k, self.d_v)
            v_old_a = torch.bmm(k_3, Sa3).view(B, H, self.d_v)
            S_a.add_(k.unsqueeze(-1) * (beta * (v - v_old_a)).unsqueeze(-2))

            if pos >= half_w:
                S_b.mul_(alpha)
                Sb3 = S_b.view(BH, self.d_k, self.d_v)
                v_old_b = torch.bmm(k_3, Sb3).view(B, H, self.d_v)
                S_b.add_(k.unsqueeze(-1) * (beta * (v - v_old_b)).unsqueeze(-2))
                read_3 = Sb3 if (pos >= pp_swla_window and r < half_w) else Sa3
            else:
                read_3 = Sa3
            o = torch.bmm(q_3, read_3).view(B, H, self.d_v)
        else:
            if state["S_b"] is not None:
                state["S_b"] = None
            S_a.mul_(alpha)
            Sa3 = S_a.view(BH, self.d_k, self.d_v)
            v_old = torch.bmm(k_3, Sa3).view(B, H, self.d_v)
            S_a.add_(k.unsqueeze(-1) * (beta * (v - v_old)).unsqueeze(-2))
            o = torch.bmm(q_3, Sa3).view(B, H, self.d_v)

        o = _rms_norm(o, self.head_norm_w, self.head_norm_eps).reshape(B, self.v_total) * torch.sigmoid(g_out_raw)
        return F.linear(o, self.out_w), v_raw

    def ffn(self, x_in: torch.Tensor) -> torch.Tensor:
        h2 = _rms_norm(x_in, self.norm2_w, self.norm2_eps)
        gu = F.linear(h2, self.ffn_wu_w)
        g, u = gu.split(self.ffn_hidden, dim=-1)
        return F.linear(F.silu(g) * u, self.ffn_down_w)


class _FastMLA2Block:
    """Inference-only fused + absorbed wrapper around `AnchorMLA2Block` with zero-byte `v0 -> c_kv`."""

    def __init__(self, blk: AnchorMLA2Block, absorb_mla: bool = True, inv_rms_chunk_size: int = 512):
        self._blk = blk
        self.absorb_mla = bool(absorb_mla)
        self.inv_rms_chunk_size = int(inv_rms_chunk_size)
        self.d_model = blk.d_model
        self.n_heads = blk.n_heads
        self.d_head = blk.d_head
        self.d_kv_latent = blk.d_kv_latent
        self.inv_sqrt_dh = 1.0 / math.sqrt(float(self.d_head))
        self.use_output_gate = bool(blk.use_output_gate)
        self.use_mla_v0_anchor = bool(blk.use_mla_v0_anchor)
        self.n_c0_groups = int(blk.n_c0_groups)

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

        proj_list: list[nn.Linear] = [blk.w_q, blk.w_dkv]
        self.splits = [self.d_model, self.d_kv_latent]
        if self.use_output_gate:
            proj_list.append(blk.g_out)
            self.splits.append(self.d_model)
        if self.use_mla_v0_anchor:
            proj_list.append(blk.gates_proj_c0)
            self.splits.append(self.n_c0_groups)
        self.in_w, self.in_b = _cat_linear(proj_list)

        self.w_uk_w = blk.w_uk.weight.detach()
        self.w_uv_w = blk.w_uv.weight.detach()
        self.out_w = blk.out_proj.weight.detach()

        w_uk_h = self.w_uk_w.view(self.n_heads, self.d_head, self.d_kv_latent)
        self.w_uk_gamma = (w_uk_h * self.k_norm_w.view(1, self.d_head, 1)).contiguous()
        self.w_uv_heads_t = self.w_uv_w.view(self.n_heads, self.d_head, self.d_kv_latent).transpose(1, 2).contiguous()

        self.ffn_wu_w, _ = _cat_linear([blk.w_gate, blk.w_up])
        self.ffn_hidden = blk.w_gate.out_features
        self.ffn_down_w = blk.w_down.weight.detach()

    def _compute_k_inv_rms_chunked(self, c_kv: torch.Tensor) -> torch.Tensor:
        """Compute per-head key inv-RMS in bounded chunks so cache conversion never spikes VRAM."""
        B, T, _ = c_kv.shape
        out = torch.empty((B, T, self.n_heads), device=c_kv.device, dtype=c_kv.dtype)
        step = max(1, self.inv_rms_chunk_size)
        for s in range(0, T, step):
            e = min(T, s + step)
            u = F.linear(c_kv[:, s:e], self.w_uk_w).view(B, e - s, self.n_heads, self.d_head)
            out[:, s:e] = inverse_rms(u, self.k_norm_eps).squeeze(-1).to(c_kv.dtype)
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
                s_buf[:, :t0].copy_(self._compute_k_inv_rms_chunked(c_pref))
        return {"c_buf": c_buf, "s_buf": s_buf, "len": t0}

    def attn_step(
        self,
        x_in: torch.Tensor,
        cache: dict[str, Any],
        u0: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, D = x_in.shape
        H, dh = self.n_heads, self.d_head
        h = _rms_norm(x_in, self.norm1_w, self.norm1_eps)

        parts = torch.split(F.linear(h, self.in_w, self.in_b), self.splits, dim=-1)
        q_raw, c_pre = parts[0], parts[1]
        idx = 2
        g_out_raw = parts[idx] if self.use_output_gate else None
        if self.use_output_gate:
            idx += 1
        if self.use_mla_v0_anchor and u0 is not None:
            g_c0 = torch.tanh(parts[idx]).to(c_pre.dtype)  # [B, G]
            G = self.n_c0_groups
            c_grp = self.d_kv_latent // G
            c_pre = c_pre + (g_c0.unsqueeze(-1) * u0.to(c_pre.dtype).view(B, G, c_grp)).reshape_as(c_pre)

        q = _rms_norm(q_raw.view(B, H, dh), self.q_norm_w, self.q_norm_eps)
        c_new = _rms_norm(c_pre, self.norm_kv_w, self.norm_kv_eps)

        pos = cache["len"]
        T = pos + 1
        c_buf = cache["c_buf"]
        if T > c_buf.size(1):
            new_cap = max(T, c_buf.size(1) * 2)
            new_c = torch.empty((B, new_cap, self.d_kv_latent), device=c_buf.device, dtype=c_buf.dtype)
            new_c[:, :pos].copy_(c_buf[:, :pos])
            c_buf = new_c
            cache["c_buf"] = c_buf
            if cache["s_buf"] is not None:
                new_s = torch.empty((B, new_cap, H), device=c_buf.device, dtype=c_buf.dtype)
                new_s[:, :pos].copy_(cache["s_buf"][:, :pos])
                cache["s_buf"] = new_s

        c_buf[:, pos] = c_new
        cache["len"] = T
        c_kv = c_buf[:, :T]

        if bool(self._blk.fixed_logn):
            q = q * max(1.0, math.log1p(T) / float(self._blk.logn_ref_log))

        if self.absorb_mla:
            u_new = F.linear(c_new, self.w_uk_w).view(B, H, dh)
            s_new = inverse_rms(u_new, self.k_norm_eps).squeeze(-1).to(u_new.dtype)
            s_buf = cache["s_buf"]
            s_buf[:, pos] = s_new
            s_all = s_buf[:, :T]

            q_scaled = q * self.inv_sqrt_dh
            # For FP16, keep unnormalized absorbed dot product in FP32 so large c_kv cannot overflow
            # before multiplying by key inverse-RMS `s_all`.
            score_fp32 = c_kv.dtype == torch.float16
            if B == 1:
                if score_fp32:
                    q_abs = torch.bmm(q_scaled.float().view(H, 1, dh), self.w_uk_gamma.float()).squeeze(1)
                    scores = F.linear(q_abs, c_kv[0].float()) * s_all[0].float().t()
                else:
                    q_abs = torch.bmm(q_scaled.view(H, 1, dh), self.w_uk_gamma).squeeze(1)
                    scores = F.linear(q_abs, c_kv[0]) * s_all[0].t()
                probs = F.softmax(scores, dim=-1, dtype=torch.promote_types(scores.dtype, torch.float32)).to(c_kv.dtype)
                o_c = torch.mm(probs, c_kv[0])
                o = torch.bmm(o_c.unsqueeze(1), self.w_uv_heads_t).reshape(1, D)
            else:
                if score_fp32:
                    q_abs = torch.bmm(
                        q_scaled.float().transpose(0, 1).contiguous(), self.w_uk_gamma.float()
                    ).transpose(0, 1).contiguous()
                    scores = torch.bmm(q_abs, c_kv.float().transpose(1, 2)) * s_all.float().transpose(1, 2)
                else:
                    q_abs = torch.bmm(q_scaled.transpose(0, 1).contiguous(), self.w_uk_gamma).transpose(0, 1).contiguous()
                    scores = torch.bmm(q_abs, c_kv.transpose(1, 2)) * s_all.transpose(1, 2)
                probs = F.softmax(scores, dim=-1, dtype=torch.promote_types(scores.dtype, torch.float32)).to(c_kv.dtype)
                o_c = torch.bmm(probs, c_kv)
                o = torch.bmm(o_c.transpose(0, 1).contiguous(), self.w_uv_heads_t).transpose(0, 1).contiguous().reshape(B, D)
        else:
            k = _rms_norm(F.linear(c_kv, self.w_uk_w).view(B, T, H, dh), self.k_norm_w, self.k_norm_eps).transpose(1, 2)
            v = F.linear(c_kv, self.w_uv_w).view(B, T, H, dh).transpose(1, 2)
            o = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, is_causal=False)
            o = o.transpose(1, 2).contiguous().view(B, D)

        if g_out_raw is not None:
            o = o * torch.sigmoid(g_out_raw)
        return F.linear(o, self.out_w)

    def ffn(self, x_in: torch.Tensor) -> torch.Tensor:
        h2 = _rms_norm(x_in, self.norm2_w, self.norm2_eps)
        gu = F.linear(h2, self.ffn_wu_w)
        g, u = gu.split(self.ffn_hidden, dim=-1)
        return F.linear(F.silu(g) * u, self.ffn_down_w)


class FastAnchorKDA2Decoder:
    """Zero-retraining fused + absorbed inference decoder for all `AnchorKDA2` arms (`A0..A7`)."""

    def __init__(
        self,
        model: AnchorKDA2,
        *,
        max_seq_len: int = 16384,
        absorb_mla: bool = True,
        inv_rms_chunk_size: int = 512,
    ):
        if not isinstance(model, AnchorKDA2):
            raise TypeError(f"FastAnchorKDA2Decoder requires AnchorKDA2, got {type(model).__name__}")
        self.model = model
        self.max_seq_len = int(max_seq_len)
        self.absorb_mla = bool(absorb_mla)
        self.use_block_attnres = bool(model.use_block_attnres)
        self.attnres_block_size = int(model.attnres_block_size)
        self.use_mla_v0_anchor = bool(model.use_mla_v0_anchor)
        self.n_layers = int(model.n_layers)

        self.tok_emb_w = model.tok_emb.weight.detach()
        self.norm_f_w = model.norm_f.weight.detach()
        self.norm_f_eps = float(model.norm_f.eps)
        self.lm_head_w = model.lm_head.weight.detach()

        if self.use_mla_v0_anchor:
            self.v0_to_ckv_w = model.v0_to_ckv.weight.detach()
            self.v0_ckv_norm_w = model.v0_ckv_norm.weight.detach()
            self.v0_ckv_norm_eps = float(model.v0_ckv_norm.eps)
        else:
            self.v0_to_ckv_w = None
            self.v0_ckv_norm_w = None
            self.v0_ckv_norm_eps = 1e-6

        if self.use_block_attnres:
            self.attn_mixers = [_FastAttnResMixer(m) for m in model.attn_mixers]
            self.ffn_mixers = [_FastAttnResMixer(m) for m in model.ffn_mixers]
            self.final_mixer = _FastAttnResMixer(model.final_mixer)
        else:
            self.attn_mixers = []
            self.ffn_mixers = []
            self.final_mixer = None

        self.block_types = list(model.block_types)
        self.blocks: list[_FastKDA2Block | _FastMLA2Block] = []
        for blk, bt in zip(model.blocks, self.block_types):
            if bt == "mla":
                assert isinstance(blk, AnchorMLA2Block)
                self.blocks.append(_FastMLA2Block(blk, absorb_mla=absorb_mla, inv_rms_chunk_size=inv_rms_chunk_size))
            else:
                assert isinstance(blk, AnchorKDA2Block)
                self.blocks.append(_FastKDA2Block(blk))

    @torch.no_grad()
    def init_state(self, batch_size: int = 1, *, max_seq_len: Optional[int] = None) -> dict[str, Any]:
        empty_state = self.model.init_state(int(batch_size), self.tok_emb_w.device)
        return self.init_state_from_prefill(empty_state, max_seq_len=max_seq_len)

    @torch.no_grad()
    def init_state_from_prefill(
        self,
        prefill_state: dict[str, Any],
        *,
        max_seq_len: Optional[int] = None,
    ) -> dict[str, Any]:
        cap = int(max_seq_len if max_seq_len is not None else self.max_seq_len)
        dtype = self.tok_emb_w.dtype
        device = self.tok_emb_w.device
        inferred_bsz = 1
        for bt, st in zip(self.block_types, prefill_state["layers"]):
            if bt == "mla" and st is not None:
                inferred_bsz = int(st.size(0))
                break
            if bt != "mla" and st is not None:
                inferred_bsz = int(st[0].size(0))
                break

        layers: list[dict[str, Any]] = []
        for blk, bt, st in zip(self.blocks, self.block_types, prefill_state["layers"]):
            if bt == "mla":
                assert isinstance(blk, _FastMLA2Block)
                bsz = inferred_bsz if st is None else int(st.size(0))
                layers.append(blk.init_cache(bsz, cap, device, dtype, prefill_c_kv=st))
            else:
                S_a, conv_buf, S_b = st
                cb_t = conv_buf.detach().transpose(1, 2).contiguous().to(device=device, dtype=dtype)
                layers.append(
                    {
                        "S_a": S_a.detach().clone().to(device=device, dtype=dtype).contiguous(),
                        "conv_buf": cb_t,
                        "S_b": None if S_b is None else S_b.detach().clone().to(device=device, dtype=dtype).contiguous(),
                    }
                )
        return {"layers": layers, "pos": int(prefill_state["pos"])}

    def active_state_bytes(self, state: dict[str, Any]) -> int:
        total = 0
        pp_active = (not self.model.training) and (self.model.pp_swla_window is not None)
        for bt, st in zip(self.block_types, state["layers"]):
            if bt == "mla":
                T = int(st["len"])
                c_buf = st["c_buf"]
                total += int(c_buf.size(0) * T * c_buf.size(2) * c_buf.element_size())
                if st["s_buf"] is not None:
                    s_buf = st["s_buf"]
                    total += int(s_buf.size(0) * T * s_buf.size(2) * s_buf.element_size())
            else:
                total += int(st["S_a"].numel() * st["S_a"].element_size())
                total += int(st["conv_buf"].numel() * st["conv_buf"].element_size())
                if pp_active and st["S_b"] is not None:
                    total += int(st["S_b"].numel() * st["S_b"].element_size())
        return total

    def _project_u0(self, v0: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if not self.use_mla_v0_anchor or v0 is None:
            return None
        assert self.v0_to_ckv_w is not None and self.v0_ckv_norm_w is not None
        B = v0.size(0)
        flat = v0.contiguous().view(B, -1)
        return _rms_norm(F.linear(flat, self.v0_to_ckv_w), self.v0_ckv_norm_w, self.v0_ckv_norm_eps)

    @torch.no_grad()
    def step(
        self,
        token: torch.Tensor,
        state: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        pos = int(state["pos"])
        raw_pp = None if self.model.training else self.model.pp_swla_window
        pp_win = None if raw_pp is None else AnchorKDA2._validate_pp_swla_window(raw_pp)
        x = F.embedding(token, self.tok_emb_w)
        completed: list[torch.Tensor] = [x] if self.use_block_attnres else []
        partial: Optional[torch.Tensor] = None

        v0: Optional[torch.Tensor] = None
        u0: Optional[torch.Tensor] = None

        for idx, (blk, bt, st) in enumerate(zip(self.blocks, self.block_types, state["layers"])):
            x_attn_in = self.attn_mixers[idx].mix(completed, partial) if self.use_block_attnres else x
            if bt == "mla":
                assert isinstance(blk, _FastMLA2Block)
                delta_attn = blk.attn_step(x_attn_in, st, u0=u0)
            else:
                assert isinstance(blk, _FastKDA2Block)
                delta_attn, v_raw = blk.attn_step(
                    x_attn_in, st, pos=pos, v0=v0, pp_swla_window=pp_win,
                )
                if v0 is None:
                    v0 = v_raw
                    u0 = self._project_u0(v0)

            if self.use_block_attnres:
                partial = delta_attn if partial is None else (partial + delta_attn)
                x_ffn_in = self.ffn_mixers[idx].mix(completed, partial)
                partial = partial + blk.ffn(x_ffn_in)
                if (idx + 1) % self.attnres_block_size == 0 or (idx + 1) == self.n_layers:
                    completed.append(partial)
                    partial = None
            else:
                x = x + delta_attn
                x = x + blk.ffn(x)

        x_out = self.final_mixer.mix(completed, partial) if self.use_block_attnres else x
        logits = F.linear(_rms_norm(x_out, self.norm_f_w, self.norm_f_eps), self.lm_head_w)
        state["pos"] = pos + 1
        return logits, state
