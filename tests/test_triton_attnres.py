"""Strict numerical & float64 gradcheck tests for fused BlockAttnRes kernels."""

import pytest
import torch

from rung15.anchor_kda2 import BlockAttnResMixer
from rung15.triton_attnres import _FusedAttnResPyTorchFn, fused_block_attnres


@pytest.mark.parametrize("C", [2, 3, 5, 8])
@pytest.mark.parametrize("eps", [1e-6, 1e-2])
def test_fused_attnres_pytorch_fp64_gradcheck(C: int, eps: float):
    """Exact analytic backward must pass strict float64 finite-difference gradcheck."""
    torch.manual_seed(100 + C)
    B, L, D = 2, 3, 8
    q_eff = torch.randn(D, dtype=torch.float64, requires_grad=True)
    cands = tuple(torch.randn(B, L, D, dtype=torch.float64, requires_grad=True) for _ in range(C))
    assert torch.autograd.gradcheck(
        lambda q, *cs: _FusedAttnResPyTorchFn.apply(q, eps, *cs),
        (q_eff, *cands),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("C", [2, 4, 7])
def test_fused_attnres_matches_eager_mixer_fwd_and_bwd(C: int):
    """Fused algorithm must match BlockAttnResMixer bit-for-bit within fp32 precision."""
    torch.manual_seed(42 + C)
    B, L, D = 2, 16, 64
    mixer = BlockAttnResMixer(D)
    with torch.no_grad():
        mixer.query.normal_(0.0, 0.4)
        mixer.key_norm.weight.uniform_(0.5, 1.5)

    cands_ref = [torch.randn(B, L, D, requires_grad=True) for _ in range(C)]
    cands_fus = [c.detach().clone().requires_grad_(True) for c in cands_ref]

    out_ref = mixer(cands_ref[:-1], cands_ref[-1])
    q_ref = mixer.query.detach().clone().requires_grad_(True)
    g_ref = mixer.key_norm.weight.detach().clone().requires_grad_(True)
    out_fus = fused_block_attnres(q_ref * g_ref, cands_fus, force_pytorch=True)

    torch.testing.assert_close(out_fus, out_ref, atol=1e-5, rtol=1e-5)

    grad_y = torch.randn_like(out_ref)
    out_ref.backward(grad_y)
    out_fus.backward(grad_y)

    torch.testing.assert_close(q_ref.grad, mixer.query.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_ref.grad, mixer.key_norm.weight.grad, atol=1e-5, rtol=1e-5)
    for cr, cf in zip(cands_ref, cands_fus):
        torch.testing.assert_close(cf.grad, cr.grad, atol=1e-5, rtol=1e-5)


def test_fused_attnres_2d_decode_shape():
    """Verify [B, D] single-step decode tensors match eager mixer forward & backward."""
    torch.manual_seed(99)
    B, D = 4, 32
    mixer = BlockAttnResMixer(D)
    with torch.no_grad():
        mixer.query.normal_(0.0, 0.3)
    cands_ref = [torch.randn(B, D, requires_grad=True) for _ in range(5)]
    cands_fus = [c.detach().clone().requires_grad_(True) for c in cands_ref]
    out_ref = mixer(cands_ref[:-1], cands_ref[-1])
    q_ref = mixer.query.detach().clone().requires_grad_(True)
    out_fus = fused_block_attnres(q_ref * mixer.key_norm.weight.detach(), cands_fus, force_pytorch=True)
    torch.testing.assert_close(out_fus, out_ref, atol=1e-5, rtol=1e-5)
    g = torch.randn_like(out_ref)
    out_ref.backward(g)
    out_fus.backward(g)
    torch.testing.assert_close(q_ref.grad, mixer.query.grad, atol=1e-5, rtol=1e-5)


def test_fused_attnres_mixed_fp32_bf16_candidates():
    """Simulate autocast where tok_emb (cand 0) is fp32 and partials (cands 1..) are bf16."""
    torch.manual_seed(7)
    B, L, D = 2, 8, 32
    q_eff = torch.randn(D, dtype=torch.float32, requires_grad=True)
    c0 = torch.randn(B, L, D, dtype=torch.float32, requires_grad=True)
    c1 = torch.randn(B, L, D, dtype=torch.bfloat16, requires_grad=True)
    c2 = torch.randn(B, L, D, dtype=torch.bfloat16, requires_grad=True)
    out = fused_block_attnres(q_eff, [c0, c1, c2], force_pytorch=True)
    assert out.isfinite().all()
    out.float().sum().backward()
    assert c0.grad.dtype == torch.float32 and c1.grad.dtype == torch.bfloat16 and c2.grad.dtype == torch.bfloat16
    assert q_eff.grad.isfinite().all() and c0.grad.isfinite().all() and c1.grad.isfinite().all()


def test_fused_attnres_1d_input_and_empty_batch():
    """Verify 1D [D] inputs (no batch dim) and N==0 empty batches produce exact gradients."""
    torch.manual_seed(11)
    D = 16
    mixer = BlockAttnResMixer(D)
    with torch.no_grad():
        mixer.query.normal_(0.0, 0.3)
    c_ref = [torch.randn(D, requires_grad=True) for _ in range(3)]
    c_fus = [c.detach().clone().requires_grad_(True) for c in c_ref]
    out_ref = mixer(c_ref[:-1], c_ref[-1])
    q_ref = mixer.query.detach().clone().requires_grad_(True)
    out_fus = fused_block_attnres(q_ref * mixer.key_norm.weight.detach(), c_fus, force_pytorch=True)
    torch.testing.assert_close(out_fus, out_ref, atol=1e-5, rtol=1e-5)
    g = torch.randn_like(out_ref)
    out_ref.backward(g)
    out_fus.backward(g)
    torch.testing.assert_close(q_ref.grad, mixer.query.grad, atol=1e-5, rtol=1e-5)

    # Empty batch (N == 0) must not crash in forward or backward
    q_e = torch.randn(D, requires_grad=True)
    c_e = [torch.empty((0, 4, D), requires_grad=True) for _ in range(3)]
    out_e = fused_block_attnres(q_e, c_e, force_pytorch=True)
    assert out_e.shape == (0, 4, D)
    out_e.sum().backward()
    assert torch.equal(q_e.grad, torch.zeros_like(q_e))

    # Eager BlockAttnResMixer must handle mixed fp32 + bf16 candidates cleanly outside autocast
    m_mix = BlockAttnResMixer(D)
    with torch.no_grad():
        m_mix.query.normal_(0.0, 0.2)
    b0 = torch.randn(2, 4, D, dtype=torch.float32, requires_grad=True)
    b1 = torch.randn(2, 4, D, dtype=torch.bfloat16, requires_grad=True)
    y_mix = m_mix([b0], b1)
    assert y_mix.dtype == torch.float32 and y_mix.isfinite().all()
    y_mix.sum().backward()
    assert b0.grad.dtype == torch.float32 and b1.grad.dtype == torch.bfloat16

    # Large-magnitude fp16 backward must not overflow grad_w -> NaN in BlockAttnResMixer
    m_fp16 = BlockAttnResMixer(D)  # fp32 master params (standard AMP) with fp16 activations
    with torch.no_grad():
        m_fp16.query.fill_(0.1)
    a16 = torch.full((2, 4, D), 200.0, dtype=torch.float16, requires_grad=True)
    b16 = torch.full((2, 4, D), -150.0, dtype=torch.float16, requires_grad=True)
    y16 = m_fp16([a16], b16)
    y16.backward(torch.full_like(y16, 500.0))
    assert a16.grad.isfinite().all() and b16.grad.isfinite().all() and m_fp16.query.grad.isfinite().all()
    # Even with pure .half() params, activations stay finite and query.grad has zero NaNs
    m_half = BlockAttnResMixer(D).half()
    with torch.no_grad():
        m_half.query.fill_(0.1)
    a16b = torch.full((2, 4, D), 200.0, dtype=torch.float16, requires_grad=True)
    b16b = torch.full((2, 4, D), -150.0, dtype=torch.float16, requires_grad=True)
    y16b = m_half([a16b], b16b)
    y16b.backward(torch.full_like(y16b, 500.0))
    assert a16b.grad.isfinite().all() and b16b.grad.isfinite().all() and (not m_half.query.grad.isnan().any())
