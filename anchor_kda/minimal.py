"""Equation 1 in isolation. Run with python -m anchor_kda.minimal."""

import torch


def reuse(raw, source, gate_logits, *, detached=False):
    """Values have shape [batch, time, heads, channels], logits omit channels."""
    copy = source.detach() if detached else source
    return raw + gate_logits.tanh().unsqueeze(-1) * copy


def example(detached):
    source = torch.tensor([[[[2.0, 1.0]]]], requires_grad=True)
    raw = torch.tensor([[[[3.0, 4.0]]]])
    # A nonzero gate makes the path visible. Paper training starts at zero.
    gate = torch.tensor([[[-0.5]]]).atanh().requires_grad_()
    value = reuse(raw, source, gate, detached=detached)
    # A unit derivative represents the ordinary path back to the source.
    loss = source.sum() + value.sum()
    return value.detach(), *torch.autograd.grad(loss, (source, gate))


if __name__ == "__main__":
    signed, detached = example(False), example(True)
    for name, (value, source, gate) in zip(("Signed", "Detached"), (signed, detached)):
        print(
            name,
            "value",
            value.flatten().tolist(),
            "source gradient",
            source.flatten().tolist(),
            "gate gradient",
            gate.item(),
        )
    torch.testing.assert_close(signed[0], detached[0])
    torch.testing.assert_close(signed[2], detached[2])
    torch.testing.assert_close(signed[1] - detached[1], torch.full_like(signed[1], -0.5))
