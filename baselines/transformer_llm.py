"""Locked Baseline 1: Modern Decoder-Only Transformer LLM (RoPE + RMSNorm + SwiGLU + KV-Cache).

A strong, realistic mini-LLM baseline (~340K params), NOT a strawman.
Uses parallel causal self-attention during training and standard KV-caching during step().
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


def _apply_rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to x: [B, H, L, Dh] at positions `pos`: [L]."""
    Dh = x.size(-1)
    half = Dh // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    angles = pos.to(x.dtype).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [L, half]
    cos = angles.cos().unsqueeze(0).unsqueeze(0)  # [1, 1, L, half]
    sin = angles.sin().unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = int(d_model * 8 / 3)
        hidden = ((hidden + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward_parallel(self, x: torch.Tensor, pos_offset: int = 0) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos = torch.arange(pos_offset, pos_offset + L, device=x.device)
        q = _apply_rope(q, pos)
        k = _apply_rope(k, pos)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (k, v)

    def forward_step(
        self,
        x: torch.Tensor,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]],
        pos_idx: int,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # x: [B, 1, D]
        B, _, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, 1, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos = torch.tensor([pos_idx], device=x.device)
        q = _apply_rope(q, pos)
        k = _apply_rope(k, pos)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        # Standard scaled dot-product attention against full growing KV cache
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, 1, D)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (k, v)


class TransformerLLMBaseline(BaseArchitecture):
    name = "Transformer-LLM (RoPE+SwiGLU)"
    paradigm = "Baseline: Autoregressive LLM"

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model  # 96
        n_layers = 3
        n_heads = 4
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, n_heads) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        return {"kvs": [None] * len(self.blocks), "pos": 0}

    def step(
        self,
        token: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is None:
            state = self.init_state(token.size(0), token.device)
        x = self.tok_emb(token).unsqueeze(1)
        new_kvs = []
        pos = state["pos"]
        for blk, kv in zip(self.blocks, state["kvs"]):
            x, new_kv = blk.forward_step(x, kv, pos)
            new_kvs.append(new_kv)
        logits = self.lm_head(self.norm_f(x.squeeze(1)))
        return logits, {"kvs": new_kvs, "pos": pos + 1}, {"compute_steps": 1.0}

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is not None and state["pos"] > 0:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        x = self.tok_emb(tokens)
        new_kvs = []
        for blk in self.blocks:
            x, kv = blk.forward_parallel(x, pos_offset=0)
            new_kvs.append(kv)
        logits = self.lm_head(self.norm_f(x))
        return logits, {"kvs": new_kvs, "pos": tokens.size(1)}, {"compute_steps": 1.0}


def create_model(cfg: ArchConfig) -> BaseArchitecture:
    return TransformerLLMBaseline(cfg)
