"""Activation-gradient interventions for Table 2."""


def gradient_split(raw, mode, stats=None):
    """Retain the forward value and rescale the first KDA value activation's gradient."""
    if not raw.requires_grad:
        return raw
    reused = raw.clone()
    state = {}

    def capture(g):
        state["direct"] = g.detach()

    def steer(g):
        total = g.float()
        ordinary = total - state.pop("direct").float()
        normal_norm, total_norm = ordinary.norm(), total.norm()
        if mode == "direction":
            changed = total * (normal_norm / total_norm.clamp_min(1e-20))
        elif mode in ("per_token", "per_head"):
            # [batch, head, token, channel]. Match the ordinary norm for each group.
            dims = (1, 3) if mode == "per_token" else (0, 2, 3)
            target = ordinary.norm(p=2, dim=dims, keepdim=True)
            changed = total * (target / total.norm(p=2, dim=dims, keepdim=True).clamp_min(1e-20))
        elif mode == "strength":
            changed = ordinary * (total_norm / normal_norm.clamp_min(1e-20))
        else:
            raise ValueError(mode)
        if stats is not None:
            stats.append((normal_norm.item(), total_norm.item(), changed.norm().item()))
        return changed.to(g.dtype)

    reused.register_hook(capture)
    raw.register_hook(steer)
    return reused


def switch(model, mode, stats=None):
    if mode not in ("on", "off", "direction", "strength", "per_token", "per_head"):
        raise ValueError(mode)
    model.detach_v0 = mode == "off"
    first = next(b for b, t in zip(model.blocks, model.block_types) if t == "kda")
    if hasattr(first, "_before_switch"):
        first.forward_parallel = first._before_switch
        del first._before_switch
    if mode in ("direction", "strength", "per_token", "per_head"):
        original = first.forward_parallel
        first._before_switch = original

        def routed(*args, **kwargs):
            x, state, raw = original(*args, **kwargs)
            return x, state, gradient_split(raw, mode, stats)

        first.forward_parallel = routed
