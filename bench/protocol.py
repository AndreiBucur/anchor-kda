"""Universal paradigm-agnostic model contract for NewArchitectureOfAI.

Designed so that Transformers, JEPAs, Fast-Weight/Titans/HOPE models,
Continuous Thought Machines, Differentiable State Machines, and Local-Learning
Active-Inference engines all compete on a completely level playing field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.vocab import VOCAB_SIZE


@dataclass
class ArchConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 96
    max_params: int = 500_000
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)


class BaseArchitecture(nn.Module):
    """Base interface every baseline and paradigm island must implement."""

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

    def step(
        self,
        token: torch.Tensor,
        state: Any,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        """Process a single causal step.

        Args:
            token: LongTensor [B]
            state: Architecture-specific persistent state
            feedback: Optional LongTensor [B] carrying supervision/reward token
                from the previous action (0/PAD when absent).

        Returns:
            logits: FloatTensor [B, vocab_size]
            new_state: Updated state for t+1
            info: Optional dict with keys like 'aux_loss' (Tensor) or 'compute_steps' (float)
        """
        raise NotImplementedError

    def forward_sequence(
        self,
        tokens: torch.Tensor,
        state: Any = None,
        feedback: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        """Process a sequence [B, L] strictly causally.

        Default loops `step()` over t=0..L-1. Parallel models (e.g. Transformers)
        may override for faster training, but MUST remain causally equivalent to `step()`.
        """
        B, L = tokens.shape
        device = tokens.device
        if state is None:
            state = self.init_state(B, device)

        logits_list = []
        aux_total: Optional[torch.Tensor] = None
        compute_total = 0.0

        for t in range(L):
            fb_t = feedback[:, t] if feedback is not None else None
            logits_t, state, info = self.step(tokens[:, t], state, feedback=fb_t)
            logits_list.append(logits_t)
            if info:
                if "aux_loss" in info and info["aux_loss"] is not None:
                    aux_total = info["aux_loss"] if aux_total is None else aux_total + info["aux_loss"]
                compute_total += float(info.get("compute_steps", 1.0))
            else:
                compute_total += 1.0

        logits = torch.stack(logits_list, dim=1)
        out_info: dict[str, Any] = {"compute_steps": compute_total / max(L, 1)}
        if aux_total is not None:
            out_info["aux_loss"] = aux_total / max(L, 1)
        return logits, state, out_info

    def get_optimizer(self) -> torch.optim.Optimizer:
        """Default optimizer for offline training phases (overrideable by islands)."""
        return torch.optim.AdamW(self.parameters(), lr=3e-3, weight_decay=1e-2)

    def train_batch(
        self,
        tokens: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        feedback: Optional[torch.Tensor] = None,
    ) -> float:
        """Standard supervised/auxiliary training step.

        Non-backprop / local-learning / JEPA / predictive-coding islands may override
        this to use custom local or self-supervised learning rules.
        """
        optimizer.zero_grad(set_to_none=True)
        logits, _, info = self.forward_sequence(tokens, state=None, feedback=feedback)
        loss = masked_ce_loss(logits, targets, mask)
        if info and info.get("aux_loss") is not None:
            loss = loss + info["aux_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        optimizer.step()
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
        """Online test-time / continual adaptation hook.

        Default performs naive SGD on model parameters (revealing catastrophic
        forgetting in static architectures). Architectures with fast-weights,
        episodic memory, or nested plasticity should override this to adapt
        online WITHOUT destroying slow long-term knowledge.
        """
        was_training = self.training
        self.train()
        opt = torch.optim.SGD(self.parameters(), lr=lr)
        new_state = state
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            logits, new_state, info = self.forward_sequence(tokens, state=state)
            loss = masked_ce_loss(logits, targets, mask)
            if info and info.get("aux_loss") is not None:
                loss = loss + 0.1 * info["aux_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()
        self.train(was_training)
        return detach_state(new_state)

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


def detach_state(state: Any) -> Any:
    """Recursively detach tensors inside arbitrary state structures."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, tuple):
        return tuple(detach_state(x) for x in state)
    if isinstance(state, list):
        return [detach_state(x) for x in state]
    if isinstance(state, dict):
        return {k: detach_state(v) for k, v in state.items()}
    return state
