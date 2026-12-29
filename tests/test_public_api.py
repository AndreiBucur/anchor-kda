"""Public PyTorch calls exercised against both the checkout and the installed wheel."""

import pytest
import torch

from anchor_kda import (
    AnchorGDN,
    AnchorKDA,
    ArchConfig,
    GatedAttnBlock,
    KimiKDAHybrid,
    LogNMLABlock,
    NEXUS7KDABlock,
    QwenGDNBlock,
    QwenGDNHybrid,
    kda,
    ops,
)


def small_model(cls):
    return cls(
        ArchConfig(
            vocab_size=128,
            d_model=64,
            extra={"n_layers": 4, "n_heads": 2, "d_k": 32, "d_v": 32, "chunk_size": 8},
        )
    )


@pytest.mark.parametrize("cls", [AnchorKDA, AnchorGDN])
def test_inference_before_backward(cls, monkeypatch):
    # Force cold caches even if another test already trained with this chunk size.
    monkeypatch.setattr(kda, "_KDA_MASK_CACHE", {})
    monkeypatch.setattr(ops, "_MASK_CACHE", {})
    model = small_model(cls).eval()
    tokens = torch.arange(17)[None, :]
    with torch.inference_mode():
        expected = model(tokens)[0]
    logits = model.train()(tokens)[0]
    torch.testing.assert_close(logits, expected)
    logits.square().mean().backward()
    grad = model.tok_emb.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize(
    "cls", [LogNMLABlock, GatedAttnBlock, NEXUS7KDABlock, QwenGDNBlock]
)
def test_block_call(cls):
    block = cls(d_model=64, n_heads=2)
    x = torch.randn(2, 9, 64, requires_grad=True)
    state = (block.init_state(2, x.device),) if hasattr(block, "init_state") else ()
    expected = block.forward_parallel(x, *state)
    result = block(x)
    torch.testing.assert_close(result, expected)
    if state:
        torch.testing.assert_close(block(x, state=state[0]), expected)
    result[0].sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("cls", [AnchorKDA, AnchorGDN, KimiKDAHybrid, QwenGDNHybrid])
def test_empty_sequence(cls):
    model = small_model(cls)
    empty = torch.empty(1, 0, dtype=torch.long)
    with pytest.raises(ValueError, match="Expected at least one token"):
        model(empty)
    _, state, _ = model(torch.zeros(1, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="Expected at least one token"):
        model.forward_sequence(empty, state=state)


def test_optimized_preflight_rejects_missing_gradient():
    """Simulate a broken CUDA kernel on CPU, with Python assertions disabled."""
    import subprocess
    import sys

    probe = """
from unittest.mock import patch
import torch
from anchor_kda import cuda

def disconnected_query(q, k, v, alpha, beta, state):
    return v, state

status = {"fla_chunk_kda_active": True, "fla_chunk_gdr_active": False}
with patch.object(cuda, "get_triton_status", return_value=status), \\
     patch.object(cuda, "try_fla_chunk_kda", disconnected_query):
    cuda.run_triton_selftest(torch.device("cpu"))
"""
    result = subprocess.run(
        [sys.executable, "-O", "-c", probe], check=False, text=True, capture_output=True
    )
    assert result.returncode != 0
    assert "Missing or non-finite gradient for KDA query" in result.stderr, (
        result.stderr
    )
