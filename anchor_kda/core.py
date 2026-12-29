"""Model configuration, shared normalization and loss."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 50304


@dataclass
class ArchConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 96
    max_params: int = 500_000
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)


class BaseArchitecture(nn.Module):
    """Shared stateful language model interface."""

    name: str = "unnamed"
    paradigm: str = "unknown"

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model

    def init_state(self, batch_size: int, device: torch.device) -> Any:
        """Return initial internal state (memory, fast weights, KV cache, etc.)."""
        return None

    def forward(
        self, tokens: torch.Tensor, state: Any = None, feedback: torch.Tensor | None = None
    ):
        return self.forward_sequence(tokens, state=state, feedback=feedback)

    def forward_sequence(
        self, tokens: torch.Tensor, state: Any = None, feedback: torch.Tensor | None = None
    ):
        """Continue a populated cache causally. Subclasses parallelize the initial prefix."""
        batch, length = tokens.shape
        if not length:
            raise ValueError("Expected at least one token")
        if state is None:
            state = self.init_state(batch, tokens.device)
        outputs = []
        steps = 0.0
        aux = []
        for t, token in enumerate(tokens.unbind(1)):
            fb = None if feedback is None else feedback[:, t]
            logits, state, info = self.step(token, state, feedback=fb)
            outputs.append(logits)
            steps += (info or {}).get("compute_steps", 1.0)
            if info and info.get("aux_loss") is not None:
                aux.append(info["aux_loss"])
        summary = {"compute_steps": steps / length}
        if aux:
            summary["aux_loss"] = sum(aux) / length
        return torch.stack(outputs, dim=1), state, summary

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def masked_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy computed strictly over positions where mask > 0."""
    B, L, V = logits.shape
    flat_logits = logits.reshape(B * L, V)
    flat_targets = targets.reshape(B * L)
    flat_mask = mask.reshape(B * L).float()
    per_tok = F.cross_entropy(flat_logits, flat_targets, reduction="none")
    denom = flat_mask.sum().clamp_min(1.0)
    return (per_tok * flat_mask).sum() / denom


def inverse_rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Accumulate half inputs in FP32 so finite activations above 256 can be squared."""
    work = x.float() if x.dtype == torch.float16 else x
    return work.square().mean(dim=-1, keepdim=True).add(eps).rsqrt()


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return (x * inverse_rms(x, eps)).to(x.dtype) * weight


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


def _middle_hybrid_attn_indices(n_layers: int) -> set[int]:
    """Place attention at index 2 of each four-layer block in paper models."""
    if n_layers <= 2:
        return {0}
    if n_layers <= 5:
        return {n_layers // 2}
    return set(range(2, n_layers - 1, 4))
