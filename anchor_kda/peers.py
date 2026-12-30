"""Gated DeltaNet and Transformer comparison models."""

from __future__ import annotations

import inspect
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
from anchor_kda.ops import fast_causal_conv4, fast_chunkwise_deltanet

try:  # Fused Triton GDR kernel on CUDA (flash-linear-attention)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _FLA_CHUNK_GDR  # type: ignore

    try:
        _FLA_GDR_PARAMS = set(inspect.signature(_FLA_CHUNK_GDR).parameters.keys())
    except Exception:
        _FLA_GDR_PARAMS = set()
except Exception:  # pragma: no cover - CPU/MPS
    _FLA_CHUNK_GDR = None
    _FLA_GDR_PARAMS = set()


def gdn_chunk(
    q: torch.Tensor,  # [B, H, L, dk]  (L2-normalized)
    k: torch.Tensor,  # [B, H, L, dk]  (L2-normalized)
    v: torch.Tensor,  # [B, H, L, dv]
    g: torch.Tensor,  # [B, H, L] fp32 log-decay (<= 0)
    beta: torch.Tensor,  # [B, H, L]
    S0: torch.Tensor,  # [B, H, dk, dv]
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated delta rule with log-space decay. FLA Triton on CUDA, exact PyTorch WY elsewhere."""
    if q.size(2) == 0:
        raise ValueError("Expected at least one token")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if _FLA_CHUNK_GDR is not None and q.is_cuda and torch.float64 not in (q.dtype, k.dtype, v.dtype):
        orig_dtype = v.dtype
        if torch.bfloat16 in (q.dtype, k.dtype, v.dtype):
            cdt = torch.bfloat16
        elif torch.float16 in (q.dtype, k.dtype, v.dtype):
            cdt = torch.float16
        else:
            cdt = torch.float32
        kwargs: dict[str, Any] = {
            "q": q.to(cdt).transpose(1, 2).contiguous(),
            "k": k.to(cdt).transpose(1, 2).contiguous(),
            "v": v.to(cdt).transpose(1, 2).contiguous(),
            "g": g.float().transpose(1, 2).contiguous(),
            "beta": beta.float().transpose(1, 2).contiguous(),
            "scale": 1.0,
            "initial_state": S0.float().contiguous(),
            "output_final_state": True,
        }
        if "use_qk_l2norm_in_kernel" in _FLA_GDR_PARAMS:
            kwargs["use_qk_l2norm_in_kernel"] = False
        with torch.cuda.device(q.device):
            o, S = _FLA_CHUNK_GDR(**kwargs)
        return o.transpose(1, 2).contiguous().to(orig_dtype), S.to(orig_dtype)
    g_work = g.to(torch.float64 if v.dtype == torch.float64 else torch.float32)
    return fast_chunkwise_deltanet(q, k, v, torch.exp(g_work), beta, S0, chunk_size=chunk_size)


class QwenGDNBlock(nn.Module):
    """Qwen3-Next / FLA Gated DeltaNet block (scalar per-head decay, Mamba-2 gate param)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        chunk_size: int = 64,
        use_householder: bool = False,
        use_gated_v0: bool = False,
    ):
        super().__init__()
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size
        self.use_householder = use_householder
        self.use_gated_v0 = use_gated_v0
        self.k_total = n_heads * d_k
        self.v_total = n_heads * d_v
        c_qkv = 2 * self.k_total + self.v_total

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, c_qkv, bias=False)
        # Short conv: identical init to KimiKDABlock (controlled comparison)
        self.conv_w = nn.Parameter(torch.randn(c_qkv, 4) * 0.05)
        with torch.no_grad():
            self.conv_w[:, 3] = 1.0
        self.conv_b = nn.Parameter(torch.zeros(c_qkv))

        # Mamba-2 / FLA GatedDeltaNet decay: g = -exp(A_log) * softplus(a(x) + dt_bias)
        self.gates_proj_a = nn.Linear(d_model, n_heads, bias=False)
        A = torch.empty(n_heads).uniform_(1.0, 16.0)
        self.A_log = nn.Parameter(torch.log(A))
        dt = torch.exp(
            torch.rand(n_heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus

        # Write rate beta: sigmoid(-0.5) ~ 0.38, or Householder 2*sigmoid(-1.2) ~ 0.46
        self.gates_proj_beta = nn.Linear(d_model, n_heads, bias=True)
        with torch.no_grad():
            self.gates_proj_beta.bias.fill_(-1.2 if use_householder else -0.5)

        if use_gated_v0:
            # Strict zero-init token-dependent gate: v = v_raw + tanh(gates_proj_v0(h)) * v0 -> exact identity at step 0
            # The optional projection must not advance the shared initialization stream.
            with torch.random.fork_rng(devices=[]):
                self.gates_proj_v0 = nn.Linear(d_model, n_heads, bias=True)
            with torch.no_grad():
                self.gates_proj_v0.weight.zero_()
                self.gates_proj_v0.bias.zero_()

        self.g_out = nn.Linear(d_model, self.v_total, bias=False)
        self.head_norm = RMSNorm(d_v)
        self.out_proj = nn.Linear(self.v_total, d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.g_out.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02)

    def init_state(self, batch_size: int, device: torch.device):
        S = torch.zeros(batch_size, self.n_heads, self.d_k, self.d_v, device=device)
        conv_buf = torch.zeros(batch_size, 2 * self.k_total + self.v_total, 3, device=device)
        return (S, conv_buf)

    def _log_decay(self, h: torch.Tensor) -> torch.Tensor:
        wdt = torch.float64 if h.dtype == torch.float64 else torch.float32
        a = self.gates_proj_a(h).to(wdt)
        g = -torch.exp(self.A_log.to(wdt).clamp(-10.0, 4.0)) * F.softplus(a + self.dt_bias.to(wdt))
        # Bound per-step log-decay to [-10, -1e-6] (alpha in [4.5e-5, 1-1e-6]), preventing bf16 Triton cumsum underflow/NaN
        return g.clamp(min=-10.0, max=-1e-6)

    def forward(
        self,
        x: torch.Tensor,
        state=None,
        v0: torch.Tensor | None = None,
        return_v_raw: bool = False,
    ):
        if state is None:
            state = self.init_state(x.size(0), x.device)
        return self.forward_parallel(x, state, v0=v0, return_v_raw=return_v_raw)

    def forward_parallel(
        self,
        x: torch.Tensor,
        state,
        v0: Optional[torch.Tensor] = None,
        return_v_raw: bool = False,
    ):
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
        v_raw = v.view(B, L, H, self.d_v).transpose(1, 2)
        if self.use_gated_v0 and v0 is not None:
            g_v0 = torch.tanh(self.gates_proj_v0(h)).transpose(1, 2).unsqueeze(-1).to(v_raw.dtype)
            v = v_raw + g_v0 * v0
        else:
            v = v_raw

        g = self._log_decay(h).transpose(1, 2)  # [B, H, L]
        beta_raw = torch.sigmoid(self.gates_proj_beta(h)).transpose(1, 2)
        beta = (2.0 * beta_raw) if self.use_householder else beta_raw  # [B, H, L]
        if S.dtype != v.dtype:
            S = S.to(v.dtype)
        o, S_new = gdn_chunk(q, k, v, g, beta, S, self.chunk_size)
        o = self.head_norm(o).transpose(1, 2).contiguous().view(B, L, self.v_total) * F.silu(
            self.g_out(h).clamp(-10.0, 10.0)
        )
        x = x + self.out_proj(o)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        if return_v_raw:
            return x, (S_new, new_conv_buf), v_raw
        return x, (S_new, new_conv_buf)

    def forward_step(
        self,
        x: torch.Tensor,
        state,
        v0: Optional[torch.Tensor] = None,
        return_v_raw: bool = False,
    ):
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
        v_raw = v.view(B, H, self.d_v)
        if self.use_gated_v0 and v0 is not None:
            g_v0 = torch.tanh(self.gates_proj_v0(h)).unsqueeze(-1).to(v_raw.dtype)
            v = v_raw + g_v0 * v0
        else:
            v = v_raw
        alpha = torch.exp(self._log_decay(h)).view(B, H, 1, 1)
        beta_raw = torch.sigmoid(self.gates_proj_beta(h)).view(B, H, 1)
        beta = (2.0 * beta_raw) if self.use_householder else beta_raw
        orig_dtype = v.dtype
        if orig_dtype in (torch.float16, torch.bfloat16):
            with torch.autocast(device_type=v.device.type, enabled=False):
                S_dec = alpha.float() * S.float()
                kf, vf, qf, bf = k.float(), v.float(), q.float(), beta.float()
                v_old = torch.einsum("bhkd,bhk->bhd", S_dec, kf)
                S_new_f = S_dec + torch.einsum("bhk,bhd->bhkd", kf, bf * (vf - v_old))
                o = torch.einsum("bhkd,bhk->bhd", S_new_f, qf).to(orig_dtype)
                S_new = S_new_f.to(orig_dtype)
        else:
            with torch.autocast(device_type=v.device.type, enabled=False):
                if S.dtype != v.dtype:
                    S = S.to(v.dtype)
                S_dec = alpha.to(S.dtype) * S
                v_old = torch.einsum("bhkd,bhk->bhd", S_dec, k)
                S_new = S_dec + torch.einsum("bhk,bhd->bhkd", k, beta * (v - v_old))
                o = torch.einsum("bhkd,bhk->bhd", S_new, q)
        o = self.head_norm(o).reshape(B, self.v_total) * F.silu(self.g_out(h).clamp(-10.0, 10.0))
        x = x + self.out_proj(o)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        if return_v_raw:
            return x, (S_new, new_conv_buf), v_raw
        return x, (S_new, new_conv_buf)


def _rope_inv_freq_and_mscale(
    d_head: int,
    base: float = 10000.0,
    train_len: int = 1024,
    yarn_scale: float = 1.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, float]:
    """Standard RoPE inverse frequencies with optional training-free YaRN (Peng et al., ICLR 2024)."""
    half = d_head // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / float(d_head))
    )
    if yarn_scale <= 1.0:
        return inv_freq, 1.0
    rotations = (float(train_len) * inv_freq) / (2.0 * math.pi)
    ramp = ((rotations - beta_slow) / max(beta_fast - beta_slow, 1e-6)).clamp(0.0, 1.0)
    inv_freq_yarn = (1.0 - ramp) * (inv_freq / float(yarn_scale)) + ramp * inv_freq
    mscale = 0.1 * math.log(float(yarn_scale)) + 1.0
    return inv_freq_yarn, mscale


def _apply_rotary_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    offset: int,
    base: float,
    train_len: int,
    yarn_scale: float,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings (and YaRN mscale if yarn_scale > 1) to q, k: [B, H, L, dh]."""
    L = q.size(2)
    dh = q.size(-1)
    if dh % 2:
        raise ValueError(f"RoPE requires even d_head, got {dh}")
    inv_freq, mscale = _rope_inv_freq_and_mscale(
        dh,
        base=base,
        train_len=train_len,
        yarn_scale=yarn_scale,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        device=q.device,
    )
    pos = torch.arange(offset, offset + L, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, dh/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [L, dh]
    cos = (emb.cos() * mscale).to(q.dtype).view(1, 1, L, dh)
    sin = (emb.sin() * mscale).to(q.dtype).view(1, 1, L, dh)
    half = dh // 2
    q_rot = torch.cat([-q[..., half:], q[..., :half]], dim=-1)
    k_rot = torch.cat([-k[..., half:], k[..., :half]], dim=-1)
    return q * cos + q_rot * sin, k * cos + k_rot * sin


class GatedAttnBlock(nn.Module):
    """Softmax attention (full MHA KV cache), QK-norm, NoPE or RoPE/YaRN, optional output gate and Log-N scaling."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_output_gate: bool = True,
        ffn_hidden: Optional[int] = None,
        use_logn_attn: bool = False,
        logn_ref_len: int = 256,
        use_rope: bool = False,
        rope_base: float = 10000.0,
        rope_train_len: int = 1024,
        yarn_scale: float = 1.0,
        yarn_beta_fast: float = 32.0,
        yarn_beta_slow: float = 1.0,
    ):
        super().__init__()
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by positive n_heads ({n_heads})")
        if logn_ref_len <= 0:
            raise ValueError(f"logn_ref_len must be positive, got {logn_ref_len}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_output_gate = use_output_gate
        self.use_logn_attn = use_logn_attn
        self.fixed_logn = False
        self.logn_ref_log = math.log(float(logn_ref_len) + 1.0)
        self.use_rope = use_rope
        self.rope_base = float(rope_base)
        self.rope_train_len = int(rope_train_len)
        self.yarn_scale = float(yarn_scale)
        self.yarn_beta_fast = float(yarn_beta_fast)
        self.yarn_beta_slow = float(yarn_beta_slow)
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        if use_logn_attn:
            # Per-head learnable affine Log-N linear scaling coefficient (0.5 = first-order Taylor approx to sqrt-log)
            self.logn_alpha = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5))
        if use_output_gate:
            self.g_out = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        hidden = ffn_hidden if ffn_hidden is not None else ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def _apply_logn(self, q: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        ratio = torch.log(pos + 1.0) / self.logn_ref_log
        if self.fixed_logn:
            return q * ratio.clamp_min(1.0).to(q.dtype)
        ratio = ratio - 1.0
        scale = (1.0 + self.logn_alpha.to(q.dtype) * ratio.to(q.dtype)).clamp(min=0.5, max=2.5)
        return q * scale

    def _qkv(self, h: torch.Tensor):
        B, L, D = h.shape
        q, k, v = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head).unbind(dim=2)
        return self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), v.transpose(1, 2)

    def _finish(self, x: torch.Tensor, h: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
        if self.use_output_gate:
            o = o * torch.sigmoid(self.g_out(h))
        x = x + self.out_proj(o)
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

    def forward_parallel(self, x: torch.Tensor):
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self._qkv(h)
        if self.use_rope:
            q, k = _apply_rotary_pair(
                q,
                k,
                offset=0,
                base=self.rope_base,
                train_len=self.rope_train_len,
                yarn_scale=self.yarn_scale,
                beta_fast=self.yarn_beta_fast,
                beta_slow=self.yarn_beta_slow,
            )
        if self.use_logn_attn or self.fixed_logn:
            pos_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            pos = torch.arange(1, L + 1, device=x.device, dtype=pos_dtype).view(1, 1, L, 1)
            q = self._apply_logn(q, pos)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).contiguous().view(B, L, D)
        return self._finish(x, h, o), (k, v)

    forward = forward_parallel

    def forward_step(self, x: torch.Tensor, kv_cache):
        B, _, D = x.shape  # x: [B, 1, D]
        h = self.norm1(x)
        q, k, v = self._qkv(h)
        if self.use_rope:
            pos_idx = 0 if kv_cache is None else int(kv_cache[0].size(2))
            q, k = _apply_rotary_pair(
                q,
                k,
                offset=pos_idx,
                base=self.rope_base,
                train_len=self.rope_train_len,
                yarn_scale=self.yarn_scale,
                beta_fast=self.yarn_beta_fast,
                beta_slow=self.yarn_beta_slow,
            )
        if kv_cache is not None:
            k = torch.cat([kv_cache[0].to(k.dtype), k], dim=2)
            v = torch.cat([kv_cache[1].to(v.dtype), v], dim=2)
        if self.use_logn_attn or self.fixed_logn:
            T = k.size(2)
            pos_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            pos = torch.tensor(float(T), device=x.device, dtype=pos_dtype).view(1, 1, 1, 1)
            q = self._apply_logn(q, pos)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        o = o.transpose(1, 2).contiguous().view(B, 1, D)
        return self._finish(x, h, o), (k, v)


class _HybridLM(BaseArchitecture):
    """Shared LM shell (tied embeddings, final RMSNorm) for the peer models."""

    def _init_shell(
        self,
        cfg: ArchConfig,
        blocks: list[nn.Module],
        block_types: list[str],
        use_v0_residual: bool = False,
    ) -> None:
        d = cfg.d_model
        self.d = d
        self._use_v0_residual = use_v0_residual
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(blocks)
        self.block_types = block_types
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        layers = [
            blk.init_state(batch_size, device) if bt == "rnn" else None
            for blk, bt in zip(self.blocks, self.block_types)
        ]
        return {"layers": layers, "pos": 0}

    def step(self, token: torch.Tensor, state: Any, feedback: Optional[torch.Tensor] = None):
        if state is None:
            state = self.init_state(token.size(0), token.device)
        x = self.tok_emb(token)
        new_layers = []
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "attn":
                x3, new_st = blk.forward_step(x.unsqueeze(1), st)
                x = x3.squeeze(1)
            elif self._use_v0_residual:
                x, new_st, v_raw = blk.forward_step(x, st, v0=v0, return_v_raw=True)
                if v0 is None:
                    v0 = v_raw
            else:
                x, new_st = blk.forward_step(x, st)
            new_layers.append(new_st)
        return (
            self.lm_head(self.norm_f(x)),
            {"layers": new_layers, "pos": state["pos"] + 1},
            {"compute_steps": 1.0},
        )

    def forward_sequence(
        self, tokens: torch.Tensor, state: Any = None, feedback: Optional[torch.Tensor] = None
    ):
        B, L = tokens.shape
        if not L:
            raise ValueError("Expected at least one token")
        if state is not None and state["pos"] > 0:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        if state is None:
            state = self.init_state(B, tokens.device)
        x = self.tok_emb(tokens)
        new_layers = []
        v0: Optional[torch.Tensor] = None
        for blk, bt, st in zip(self.blocks, self.block_types, state["layers"]):
            if bt == "attn":
                x, new_st = blk.forward_parallel(x)
            elif self._use_v0_residual:
                x, new_st, v_raw = blk.forward_parallel(x, st, v0=v0, return_v_raw=True)
                if v0 is None:
                    v0 = v_raw
            else:
                x, new_st = blk.forward_parallel(x, st)
            new_layers.append(new_st)
        return (
            self.lm_head(self.norm_f(x)),
            {"layers": new_layers, "pos": state["pos"] + L},
            {"compute_steps": 1.0},
        )

    def train_batch(self, tokens, targets, mask, optimizer, feedback=None) -> float:
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = self.forward_sequence(tokens, state=None)
        loss = masked_ce_loss(logits, targets, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
        return float(loss.detach().item())


class QwenGDNHybrid(_HybridLM):
    """Qwen3-Next-style 3:1 hybrid: 3x Gated DeltaNet + 1x gated softmax attention (NoPE).

    Supports opt-in AnchorKDA drop-in upgrades (`use_householder`, `use_gated_v0`,
    `use_logn_attn`, `logn_ref_len`) while keeping the default baseline 100% unchanged.
    """

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        d_k = int(cfg.extra.get("d_k", max(16, d // n_heads)))
        d_v = int(cfg.extra.get("d_v", max(16, d // n_heads)))
        chunk_size = int(cfg.extra.get("kda_chunk_size", cfg.extra.get("chunk_size", 16)))
        use_householder = bool(cfg.extra.get("use_householder", False))
        use_gated_v0 = bool(cfg.extra.get("use_gated_v0", False))
        use_logn_attn = bool(cfg.extra.get("use_logn_attn", False))
        logn_ref_len = int(cfg.extra.get("logn_ref_len", 256))
        is_anchor = use_householder or use_gated_v0 or use_logn_attn
        self.name = str(
            cfg.extra.get(
                "name", "AnchorGDN-Hybrid (3:1)" if is_anchor else "Qwen-GDN-Hybrid (3:1)"
            )
        )
        self.paradigm = (
            "AnchorGDN: Qwen3-Next 3:1 GDN + Token-Gated v_0 + Log-N Attn + Householder(0,2)"
            if is_anchor
            else "Qwen3-Next-style 3:1 Gated DeltaNet + Gated Attention (NoPE)"
        )
        attn_idx = _middle_hybrid_attn_indices(n_layers)
        blocks: list[nn.Module] = []
        types: list[str] = []
        seen_first_rnn = False
        for i in range(n_layers):
            if i in attn_idx:
                blocks.append(
                    GatedAttnBlock(
                        d,
                        n_heads,
                        use_output_gate=True,
                        use_logn_attn=use_logn_attn,
                        logn_ref_len=logn_ref_len,
                    )
                )
                types.append("attn")
            else:
                blk_v0 = use_gated_v0 and seen_first_rnn
                seen_first_rnn = True
                blocks.append(
                    QwenGDNBlock(
                        d,
                        n_heads=n_heads,
                        d_k=d_k,
                        d_v=d_v,
                        chunk_size=chunk_size,
                        use_householder=use_householder,
                        use_gated_v0=blk_v0,
                    )
                )
                types.append("rnn")
        self._init_shell(cfg, blocks, types, use_v0_residual=use_gated_v0)


class AnchorGDNHybrid(QwenGDNHybrid):
    """Qwen-GDN + AnchorKDA drop-in (Token-Gated v_0 + Log-N Attn + Householder beta in (0,2))."""

    def __init__(self, cfg: ArchConfig):
        extra = dict(cfg.extra)
        extra.setdefault("use_householder", True)
        extra.setdefault("use_gated_v0", True)
        extra.setdefault("use_logn_attn", True)
        extra.setdefault("logn_ref_len", 1024)
        super().__init__(
            ArchConfig(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                max_params=cfg.max_params,
                seed=cfg.seed,
                extra=extra,
            )
        )


def _tf_ffn_hidden_for_target(
    d: int, n_layers: int, n_heads: int, vocab: int, target_params: int
) -> int:
    """FFN width so an n-layer Transformer++ matches `target_params` (multiple of 8)."""
    if n_layers <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers}")
    emb = vocab * d
    per_layer_fixed = 4 * d * d + 2 * d + 2 * (d // max(1, n_heads))  # attn + norms
    per_layer_budget = (target_params - emb - d) / n_layers - per_layer_fixed
    hidden = int(round(per_layer_budget / (3 * d) / 8.0)) * 8
    return max(8, hidden)


class TransformerPP(_HybridLM):
    """Llama-style Transformer++ (RMSNorm, SwiGLU, QK-norm, NoPE or RoPE/YaRN), param-matched FFN width."""

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 4))
        n_heads = int(cfg.extra.get("n_heads", 4))
        target = int(cfg.extra.get("tf_target_params", 0))
        hidden = int(cfg.extra.get("tf_ffn_hidden", 0))
        use_rope = bool(cfg.extra.get("use_rope", False))
        rope_base = float(cfg.extra.get("rope_base", 10000.0))
        rope_train_len = int(cfg.extra.get("rope_train_len", 1024))
        yarn_scale = float(cfg.extra.get("yarn_scale", 1.0))
        if hidden <= 0:
            hidden = (
                _tf_ffn_hidden_for_target(d, n_layers, n_heads, cfg.vocab_size, target)
                if target > 0
                else ((int(d * 8 / 3) + 7) // 8) * 8
            )
        self.ffn_hidden = hidden
        self.use_rope = use_rope
        self.rope_train_len = rope_train_len
        default_name = "Transformer++ (RoPE)" if use_rope else "Transformer++ (NoPE)"
        self.name = str(cfg.extra.get("name", default_name))
        self.paradigm = (
            "Llama-style Transformer++ (RoPE/YaRN + QK-norm), param-matched"
            if use_rope
            else "Llama-style Transformer++ (NoPE + QK-norm), param-matched"
        )
        blocks = [
            GatedAttnBlock(
                d,
                n_heads,
                use_output_gate=False,
                ffn_hidden=hidden,
                use_rope=use_rope,
                rope_base=rope_base,
                rope_train_len=rope_train_len,
                yarn_scale=yarn_scale,
            )
            for _ in range(n_layers)
        ]
        self._init_shell(cfg, blocks, ["attn"] * n_layers)

    def set_yarn_scale(self, scale: float) -> None:
        """Set training-free YaRN length scaling factor `s = L / L_train` (>= 1.0) on all RoPE blocks."""
        s = max(1.0, float(scale))
        for blk in self.blocks:
            blk.yarn_scale = s
