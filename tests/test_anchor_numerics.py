"""Numerical regressions with analytic or token-by-token references."""

import math

import pytest
import torch

from anchor_kda import create_anchor_gdn, create_anchor_kda
from anchor_kda.core import RMSNorm
from anchor_kda.decode import FastKDADecoder, _rms_norm
from anchor_kda.ops import fast_chunkwise_deltanet


def test_fp16_rmsnorm_large_finite_activation():
    norm = RMSNorm(768).half()
    x = torch.ones(1, 768, dtype=torch.float16)
    x[0, 0] = 309
    ref = (x.double() / (x.double().square().mean() + norm.eps).sqrt()).half()
    for out in (norm(x), _rms_norm(x, norm.weight, norm.eps)):
        torch.testing.assert_close(out, ref)


def test_deltanet_repeated_keys_and_gradients():
    # Scalar recurrence s_t = alpha * (1-beta) * s_{t-1} + beta.
    ones = torch.ones(1, 1, 64, 1)
    alpha = torch.full((1, 1, 64), 0.99, requires_grad=True)
    beta = torch.full_like(alpha, 0.46, requires_grad=True)
    initial = torch.zeros(1, 1, 1, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, end = fast_chunkwise_deltanet(ones, ones, ones, alpha, beta, initial, chunk_size=64)
    state = torch.zeros(1, 1, dtype=torch.float64)
    states = []
    for a, b in zip(alpha.double().unbind(-1), beta.double().unbind(-1)):
        state = a * (1 - b) * state + b
        states.append(state)
    ref = torch.stack(states, dim=2).unsqueeze(-1)
    torch.testing.assert_close(out, ref.float(), atol=2e-6, rtol=0)
    torch.testing.assert_close(end, ref[:, :, -1:].float(), atol=2e-6, rtol=0)
    actual = torch.autograd.grad(out.sum() + end.sum(), (alpha, beta))
    expected = torch.autograd.grad(ref.sum() + state.sum(), (alpha, beta))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


_SMALL = {"d_model": 64, "n_layers": 4, "d_k": 16, "d_v": 16, "vocab_size": 128}


@torch.no_grad()
def test_gdn_prefill_repeated_tokens_matches_recurrence():
    model = create_anchor_gdn("20m", seed=42, chunk_size=64, overrides=_SMALL).eval()
    tokens = torch.full((1, 64), 24)
    logits, _, _ = model(tokens)
    state = None
    outputs = []
    for tok in tokens.T:
        y, state, _ = model.step(tok, state)
        outputs.append(y)
    torch.testing.assert_close(logits, torch.stack(outputs, dim=1), atol=3e-5, rtol=1e-5)


@pytest.mark.parametrize("learned", [False, True])
@torch.no_grad()
def test_fixed_logn_override_matches_decode_and_preserves_checkpoint(learned):
    overrides = {**_SMALL, "use_logn_mla": learned, "use_householder": False}
    args = {"logn_ref_len": 4, "overrides": overrides}
    native = create_anchor_kda("20m", **args).eval()
    fixed = create_anchor_kda("20m", fixed_logn=True, **args).eval()
    fixed.load_state_dict(native.state_dict(), strict=True)
    mla = fixed.blocks[fixed.block_types.index("mla")]
    pos = torch.tensor([1, 4, 5, 1024]).view(1, 1, 4, 1).float()
    expected = torch.tensor([1, 1, math.log(6) / math.log(5), math.log(1025) / math.log(5)])
    torch.testing.assert_close(mla._apply_logn(torch.ones_like(pos), pos).flatten(), expected)
    tokens = torch.arange(16).unsqueeze(0)
    ref = fixed(tokens)[0]
    if not learned:
        orig = native(tokens)[0]
        torch.testing.assert_close(orig[:, :4], ref[:, :4])
        assert (orig[:, 4:] - ref[:, 4:]).abs().max() > 1e-5
    _, prefill, _ = fixed(tokens[:, :4])
    for absorb in (True, False):
        decoder = FastKDADecoder(fixed, max_seq_len=16, absorb_mla=absorb)
        cache = decoder.init_state_from_prefill(prefill)
        logits = torch.stack([decoder.step(tok, cache)[0] for tok in tokens[:, 4:].T], 1)
        torch.testing.assert_close(ref[:, 4:], logits, rtol=1e-5, atol=3e-5)
    logits = []
    for tok in tokens[:, 4:].T:
        y, prefill, _ = fixed.step(tok, prefill)
        logits.append(y)
    torch.testing.assert_close(ref[:, 4:], torch.stack(logits, 1), rtol=1e-5, atol=3e-5)


def test_matched_gradient_controls_against_chain_rule(monkeypatch):
    """Compare the actual training switches with independent activation gradients."""
    from anchor_kda import layers as nexus7_kda
    from experiments.gradient_controls import switch

    kernel = nexus7_kda.fast_chunkwise_kda
    mixed = []

    def record(q, k, v, *args, **kwargs):
        v.retain_grad()
        mixed.append(v)
        return kernel(q, k, v, *args, **kwargs)

    monkeypatch.setattr(nexus7_kda, "fast_chunkwise_kda", record)
    tokens = torch.arange(24).reshape(2, 12)
    outputs = {}
    gradients = {}
    for mode in ("on", "off", "direction", "strength"):
        model = create_anchor_kda(
            "20m", overrides={**_SMALL, "use_logn_mla": False, "use_householder": False}
        )
        gates = [block.gates_proj_v0 for block in model.blocks if hasattr(block, "gates_proj_v0")]
        assert len(gates) == 2
        # Opposite nonzero signed gates avoid a vacuous identity at initialization.
        for projection, bias in zip(gates, (0.25, -0.5), strict=True):
            torch.nn.init.constant_(projection.bias, bias)
        switch(model, mode)
        mixed.clear()
        logits = model(tokens)[0]
        outputs[mode] = logits.detach()
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), (tokens + 1).flatten()).backward()
        assert all(gate.weight.grad.norm() > 0 for gate in gates)
        gradients[mode] = mixed[0].grad
        if mode == "on":
            direct = sum(
                projection.bias.detach().tanh()[None, :, None, None] * value.grad
                for projection, value in zip(gates, mixed[1:], strict=True)
            )
        else:
            torch.testing.assert_close(outputs[mode], outputs["on"], rtol=0, atol=0)
    full, ordinary = gradients["on"], gradients["off"]
    assert full.norm() > 0 and ordinary.norm() > 0 and direct.norm() > 0
    torch.testing.assert_close(full - ordinary, direct, atol=2e-7, rtol=1e-5)
    torch.testing.assert_close(gradients["direction"], full * (ordinary.norm() / full.norm()))
    torch.testing.assert_close(gradients["strength"], ordinary * (full.norm() / ordinary.norm()))
