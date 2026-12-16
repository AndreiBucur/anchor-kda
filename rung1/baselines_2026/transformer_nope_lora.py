"""Strong 2026 Baseline A: NoPE + QK-Norm + SwiGLU Transformer with Fast LoRA-CL.

Zero redundant forward passes in training; supports scaling to 300K / 1M / 3.5M params
and arbitrary vocab sizes (128 up to 4K-32K BPE) for Rung 1 Tests 2, 3, 4, and 5.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.protocol import ArchConfig, BaseArchitecture, detach_state, masked_ce_loss


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class NoPEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward_parallel(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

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
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, _, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, 1, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, 1, D)
        x = x + self.proj(out)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, (k, v)


class TransformerNoPELoRA(BaseArchitecture):
    name = "Transformer-2026 (NoPE+QKNorm+Conv+LoRA-CL)"
    paradigm = "Strong 2026 Baseline: Length-Extrapolating Transformer + LoRA"

    def __init__(self, cfg: ArchConfig):
        super().__init__(cfg)
        d = cfg.d_model
        n_layers = int(cfg.extra.get("n_layers", 3))
        n_heads = int(cfg.extra.get("n_heads", 4))
        self.d = d
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.conv_w = nn.Parameter(torch.randn(d, 3) * 0.05)
        self.conv_b = nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList([NoPEBlock(d, n_heads) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # Fair 2026 LoRA-isolated continual learning head (MLP-LoRA + token-context novelty gate)
        self.lora_rank = int(cfg.extra.get("lora_rank", 24))
        self.lora_in = nn.Parameter(torch.randn(d, self.lora_rank) * 0.05, requires_grad=False)
        self.lora_b1 = nn.Parameter(torch.zeros(self.lora_rank), requires_grad=False)
        self.lora_out = nn.Parameter(torch.zeros(self.lora_rank, cfg.vocab_size), requires_grad=False)
        self.register_buffer("base_proto_bank", torch.zeros(128, d))
        self.register_buffer("base_proto_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("lora_proto_bank", torch.zeros(128, d))
        self.register_buffer("lora_proto_count", torch.zeros((), dtype=torch.long))
        self._lora_active = False

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        return {
            "kvs": [None] * len(self.blocks),
            "conv_buf": torch.zeros(batch_size, self.d, 2, device=device),
            "pos": 0,
        }

    def _apply_lora_if_active(self, h_norm: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self._lora_active:
            return logits
        n_l = int(self.lora_proto_count.item())
        if n_l == 0:
            return logits
        h_unit = F.normalize(h_norm, dim=-1)
        sim_new = torch.matmul(h_unit, self.lora_proto_bank[:n_l].t()).max(dim=-1, keepdim=True).values
        n_b = int(self.base_proto_count.item())
        if n_b > 0:
            sim_old = torch.matmul(h_unit, self.base_proto_bank[:n_b].t()).max(dim=-1, keepdim=True).values
            gate = torch.sigmoid((sim_new - sim_old - 0.02) * 30.0)
        else:
            gate = torch.sigmoid((sim_new - 0.80) * 30.0)
        delta = torch.matmul(F.silu(torch.matmul(h_norm, self.lora_in) + self.lora_b1), self.lora_out)
        return logits + gate * delta

    def _forward_hidden(self, tokens: torch.Tensor) -> tuple[torch.Tensor, list, torch.Tensor]:
        e = self.tok_emb(tokens)
        e_pad = F.pad(e, (0, 0, 2, 0))  # [B, L+2, D]
        c_out = (
            e_pad[:, :-2] * self.conv_w[:, 0]
            + e_pad[:, 1:-1] * self.conv_w[:, 1]
            + e_pad[:, 2:] * self.conv_w[:, 2]
            + self.conv_b
        )
        x = e + F.silu(c_out)
        new_kvs = []
        for blk in self.blocks:
            x, kv = blk.forward_parallel(x)
            new_kvs.append(kv)
        return self.norm_f(x), new_kvs, e_pad[:, -2:, :].transpose(1, 2).contiguous()

    def step(
        self,
        token: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is None:
            state = self.init_state(token.size(0), token.device)
        e = self.tok_emb(token)
        win = torch.cat([state["conv_buf"], e.unsqueeze(-1)], dim=-1)  # [B, D, 3]
        c_out = (win * self.conv_w.unsqueeze(0)).sum(dim=-1) + self.conv_b
        x = (e + F.silu(c_out)).unsqueeze(1)
        new_kvs = []
        for blk, kv in zip(self.blocks, state["kvs"]):
            x, new_kv = blk.forward_step(x, kv)
            new_kvs.append(new_kv)
        h_norm = self.norm_f(x.squeeze(1))
        logits = self._apply_lora_if_active(h_norm, self.lm_head(h_norm))
        return logits, {"kvs": new_kvs, "conv_buf": win[:, :, 1:], "pos": state["pos"] + 1}, {"compute_steps": 1.0}

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        if state is not None and state["pos"] > 0:
            return super().forward_sequence(tokens, state=state, feedback=feedback)
        h_norm, new_kvs, conv_buf = self._forward_hidden(tokens)
        logits = self._apply_lora_if_active(h_norm, self.lm_head(h_norm))
        return logits, {"kvs": new_kvs, "conv_buf": conv_buf, "pos": tokens.size(1)}, {"compute_steps": 1.0}

    def train_batch(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        feedback: Optional[torch.Tensor] = None,
    ) -> float:
        """Single forward pass (zero redundant compute!) + lightweight base prototype capture."""
        optimizer.zero_grad(set_to_none=True)
        h_norm, _, _ = self._forward_hidden(tokens)
        logits = self.lm_head(h_norm)
        loss = masked_ce_loss(logits, targets, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            m = mask > 0.5
            if bool(m.any()):
                h_n = F.normalize(h_norm.detach()[m], dim=-1)
                n_b = int(self.base_proto_count.item())
                for v in h_n[:2]:
                    if n_b < 128:
                        self.base_proto_bank[n_b] = v
                        n_b += 1
                    else:
                        idx = int(torch.matmul(self.base_proto_bank, v).argmax().item())
                        self.base_proto_bank[idx] = F.normalize(0.9 * self.base_proto_bank[idx] + 0.1 * v, dim=-1)
                self.base_proto_count.fill_(n_b)
        return float(loss.detach().item())

    def online_update(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        state: Any = None,
        lr: float = 1e-2,
        steps: int = 1,
    ) -> Any:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            h_norm, _, _ = self._forward_hidden(tokens)
            h_norm = h_norm.detach()
            base_logits = self.lm_head(h_norm).detach()
            m = mask > 0.5
            if bool(m.any()):
                h_new = F.normalize(h_norm[m], dim=-1)
                n_l = int(self.lora_proto_count.item())
                for v in h_new:
                    if n_l < 128:
                        self.lora_proto_bank[n_l] = v
                        n_l += 1
                    else:
                        idx = int(torch.matmul(self.lora_proto_bank, v).argmax().item())
                        self.lora_proto_bank[idx] = F.normalize(0.8 * self.lora_proto_bank[idx] + 0.2 * v, dim=-1)
                self.lora_proto_count.fill_(n_l)

        for p in (self.lora_in, self.lora_b1, self.lora_out):
            p.requires_grad_(True)
        opt = torch.optim.Adam([self.lora_in, self.lora_b1, self.lora_out], lr=max(lr, 4e-2))
        for _ in range(max(steps, 6)):
            opt.zero_grad(set_to_none=True)
            delta = torch.matmul(F.silu(torch.matmul(h_norm, self.lora_in) + self.lora_b1), self.lora_out)
            loss = masked_ce_loss(base_logits + delta, targets, mask)
            loss.backward()
            opt.step()
        for p in (self.lora_in, self.lora_b1, self.lora_out):
            p.requires_grad_(False)
        self._lora_active = True
        self.train(was_training)
        return detach_state(state)


def create_model(cfg: ArchConfig) -> BaseArchitecture:
    return TransformerNoPELoRA(cfg)
