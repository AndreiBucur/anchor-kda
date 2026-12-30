"""Activation-gradient interventions for Table 2."""

import torch

_STEER_MODES = ("direction", "strength", "per_token", "per_head")
_ALL_MODES = ("on", "off", *_STEER_MODES)


def gradient_split(raw, mode, stats=None):
    """Retain the forward value and rescale the first KDA value activation's gradient."""
    if mode not in _STEER_MODES:
        raise ValueError(mode)
    if not raw.requires_grad:
        return raw
    reused = raw.clone()
    state = {}

    def capture(g):
        state["direct"] = g.detach()

    def steer(g):
        work_dtype = torch.float64 if g.dtype == torch.float64 else torch.float32
        direct = state.pop("direct", None)
        if direct is None:
            raise RuntimeError(
                "Direct v0 gradient was not captured; verify downstream v0 recipients exist"
            )
        total = g.to(work_dtype)
        ordinary = total - direct.to(work_dtype)
        normal_norm, total_norm = ordinary.norm(), total.norm()
        if mode == "direction":
            changed = (total / total_norm.clamp_min(1e-20)) * normal_norm
        elif mode in ("per_token", "per_head"):
            # [batch, head, token, channel]. Match the ordinary norm for each group.
            dims = (1, 3) if mode == "per_token" else (2, 3)
            target = ordinary.norm(p=2, dim=dims, keepdim=True)
            denom = total.norm(p=2, dim=dims, keepdim=True).clamp_min(1e-20)
            changed = (total / denom) * target
        else:
            changed = (ordinary / normal_norm.clamp_min(1e-20)) * total_norm
        if stats is not None:
            stats.append((normal_norm.item(), total_norm.item(), changed.norm().item()))
        return changed.to(g.dtype)

    reused.register_hook(capture)
    raw.register_hook(steer)
    return reused


def switch(model, mode, stats=None):
    if mode not in _ALL_MODES:
        raise ValueError(mode)
    if not hasattr(model, "detach_v0"):
        raise TypeError("Gradient switches require a KDA model supporting detach_v0")
    first = next((b for b, t in zip(model.blocks, model.block_types) if t == "kda"), None)
    if first is None:
        raise TypeError("Gradient switches require a KDA model with at least one KDA block")
    if hasattr(first, "_before_switch"):
        first.forward_parallel = first._before_switch
        del first._before_switch
    if mode in _STEER_MODES:
        recipients = [
            b
            for b, t in zip(model.blocks, model.block_types)
            if t == "kda" and b is not first and getattr(b, "use_gated_v0", False)
        ]
        if not recipients:
            raise ValueError("Gradient steering requires at least one downstream v0 recipient")
        model.detach_v0 = False
        original = first.forward_parallel
        first._before_switch = original

        def routed(*args, **kwargs):
            x, state, raw = original(*args, **kwargs)
            return x, state, gradient_split(raw, mode, stats)

        first.forward_parallel = routed
    else:
        model.detach_v0 = mode == "off"
