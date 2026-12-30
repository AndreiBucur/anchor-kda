"""Muon for hidden projections, AdamW for other weights."""

from __future__ import annotations

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration for orthogonalizing 2D gradient momentum.

    Adapted from Keller Jordan's Muon (https://kellerjordan.github.io/posts/muon/, MIT).
    Runs in float32 across devices for numerical stability and casts back to G.dtype.
    """
    if G.ndim != 2:
        raise ValueError("Muon requires a matrix gradient")
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    # Spectral norm upper bound normalization
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(G.dtype)


class MuonAdamW:
    """Hybrid Muon (2D hidden block weights) + AdamW (embeddings, lm_head, 1D params, convs, scalar gates)."""

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 2.0e-2,
        adam_lr: float = 3.5e-3,
        momentum: float = 0.95,
        weight_decay: float = 1e-2,
        ns_steps: int = 5,
    ):
        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        seen: set[int] = set()

        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            # Apply Muon ONLY to 2D hidden linear matrices inside blocks (exclude emb, lm_head, conv_w, gates_proj, ab_proj)
            is_excluded = (
                "emb" in name
                or "lm_head" in name
                or "conv" in name
                or "gates_proj" in name
                or "ab_proj" in name
                or "lora" in name
                or p.ndim != 2
                or min(p.shape) < 16
            )
            if is_excluded:
                adam_params.append(p)
            else:
                muon_params.append(p)

        self.muon_params = muon_params
        self.muon_lr = muon_lr
        self.base_muon_lr = muon_lr
        self.base_adam_lr = adam_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.bufs = [torch.zeros_like(p) for p in muon_params]
        self.adam = torch.optim.AdamW(
            adam_params, lr=adam_lr, weight_decay=weight_decay, betas=(0.9, 0.95)
        )

    def set_lr_scale(self, scale: float) -> None:
        self.muon_lr = self.base_muon_lr * scale
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_adam_lr * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.adam.step()
        for p, buf in zip(self.muon_params, self.bufs):
            if p.grad is None:
                continue
            g = p.grad
            buf.mul_(self.momentum).add_(g)
            # Nesterov momentum
            g_nesterov = g.add(buf, alpha=self.momentum)
            orth = zeropower_via_newtonschulz5(g_nesterov, steps=self.ns_steps)
            # Aspect-ratio RMS scaling (standard Muon scaling across rectangular matrices)
            rms_scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            if self.weight_decay > 0:
                p.mul_(1.0 - self.muon_lr * self.weight_decay)
            p.add_(orth, alpha=-self.muon_lr * rms_scale)

    def state_dict(self) -> dict:
        import copy

        adam_sd = copy.deepcopy(self.adam.state_dict())
        return {
            "adam": adam_sd,
            "muon_bufs": [b.detach().cpu().clone() for b in self.bufs],
            "muon_lr": float(self.muon_lr),
            "base_muon_lr": float(self.base_muon_lr),
            "base_adam_lr": float(self.base_adam_lr),
        }

    def load_state_dict(self, state: dict) -> None:
        self.adam.load_state_dict(state["adam"])
        saved_bufs = state["muon_bufs"]
        if len(saved_bufs) != len(self.bufs):
            raise ValueError(f"Muon buffer count mismatch: {len(saved_bufs)} != {len(self.bufs)}")
        for dst, src in zip(self.bufs, saved_bufs):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        self.muon_lr = float(state.get("muon_lr", self.muon_lr))
        self.base_muon_lr = float(state.get("base_muon_lr", self.base_muon_lr))
        self.base_adam_lr = float(state.get("base_adam_lr", self.base_adam_lr))
