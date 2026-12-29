"""Exact numerical parity and state accounting tests for `anchor_kda.decode`."""

from __future__ import annotations

import pytest
import torch

from anchor_kda.core import ArchConfig
from anchor_kda.decode import FastKDADecoder
from anchor_kda.kda import KimiKDAHybrid
from anchor_kda.layers import NEXUS7KDA


def _build_models(seed: int = 7) -> list[tuple[str, torch.nn.Module]]:
    torch.manual_seed(seed)
    cfg_kimi = ArchConfig(
        vocab_size=256,
        d_model=64,
        max_params=5_000_000,
        seed=seed,
        extra={"n_layers": 8, "n_heads": 4, "d_k": 16, "d_v": 16, "kda_chunk_size": 16},
    )
    kimi = KimiKDAHybrid(cfg_kimi).eval()

    torch.manual_seed(seed + 1)
    cfg_anchor = ArchConfig(
        vocab_size=256,
        d_model=64,
        max_params=5_000_000,
        seed=seed + 1,
        extra={
            "n_layers": 8,
            "n_heads": 4,
            "d_k": 16,
            "d_v": 16,
            "kda_chunk_size": 16,
            "use_gated_v0": True,
            "use_logn_mla": True,
            "logn_ref_len": 32,
            "use_householder": True,
            "use_novelty": False,
        },
    )
    anchor = NEXUS7KDA(cfg_anchor).eval()
    # Give v_0 gates non-zero weights so the v_0 residual path is actively exercised
    with torch.no_grad():
        for blk in anchor.blocks:
            if hasattr(blk, "gates_proj_v0"):
                blk.gates_proj_v0.weight.normal_(0.0, 0.2)
                blk.gates_proj_v0.bias.normal_(0.0, 0.2)
            if hasattr(blk, "logn_alpha"):
                blk.logn_alpha.normal_(0.5, 0.3)
    return [("kimi_kda", kimi), ("anchor_kda", anchor)]


@pytest.mark.parametrize("absorb_mla", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_fast_decode_exact_parity(absorb_mla: bool, batch_size: int) -> None:
    torch.manual_seed(123)
    prompt = torch.randint(0, 256, (batch_size, 24))
    gen_tokens = torch.randint(0, 256, (batch_size, 16))

    for name, model in _build_models():
        with torch.no_grad():
            _, prefill_st, _ = model.forward_sequence(prompt)
            decoder = FastKDADecoder(model, max_seq_len=64, absorb_mla=absorb_mla)
            fast_st = decoder.init_state_from_prefill(prefill_st)

            ref_st = prefill_st
            max_err = 0.0
            for t in range(gen_tokens.size(1)):
                tok = gen_tokens[:, t]
                ref_logits, ref_st, _ = model.step(tok, ref_st)
                fast_logits, fast_st = decoder.step(tok, fast_st)
                err = float((ref_logits - fast_logits).abs().max().item())
                max_err = max(max_err, err)
                assert torch.equal(ref_logits.argmax(dim=-1), fast_logits.argmax(dim=-1)), (
                    f"{name} absorb={absorb_mla} step={t}: argmax mismatch (max_err={err:.2e})"
                )
            assert max_err < 1e-4, f"{name} absorb={absorb_mla}: max_err={max_err:.2e} >= 1e-4"


def test_fast_decode_state_bytes_accounting() -> None:
    prompt = torch.randint(0, 256, (1, 20))
    for _, model in _build_models():
        with torch.no_grad():
            _, prefill_st, _ = model.forward_sequence(prompt)
            dec_zero = FastKDADecoder(model, max_seq_len=64, absorb_mla=False)
            st_zero = dec_zero.init_state_from_prefill(prefill_st)
            dec_abs = FastKDADecoder(model, max_seq_len=64, absorb_mla=True)
            st_abs = dec_abs.init_state_from_prefill(prefill_st)

            from experiments.checkpoint import _estimate_state_bytes

            assert dec_zero.active_state_bytes(st_zero) == _estimate_state_bytes(prefill_st)
            n_mla = sum(1 for bt in model.block_types if bt == "mla")
            # Each MLA layer adds H * T * 4 bytes for fp32 k_inv_rms scalars
            expected_extra = n_mla * 4 * 20 * 4
            assert (
                dec_abs.active_state_bytes(st_abs) - dec_zero.active_state_bytes(st_zero)
                == expected_extra
            )


@pytest.mark.parametrize("absorb_mla", [False, True])
def test_fast_decode_batched_from_empty_state(absorb_mla: bool) -> None:
    torch.manual_seed(99)
    batch_size = 3
    gen_tokens = torch.randint(0, 256, (batch_size, 10))
    for name, model in _build_models(seed=11):
        with torch.no_grad():
            decoder = FastKDADecoder(model, max_seq_len=32, absorb_mla=absorb_mla)
            fast_st = decoder.init_state(batch_size)
            ref_st = model.init_state(batch_size, torch.device("cpu"))
            # Also verify direct conversion of model.init_state(B, device) works for B > 1
            fast_st_conv = decoder.init_state_from_prefill(
                model.init_state(batch_size, torch.device("cpu"))
            )
            for t in range(gen_tokens.size(1)):
                tok = gen_tokens[:, t]
                ref_logits, ref_st, _ = model.step(tok, ref_st)
                fast_logits, fast_st = decoder.step(tok, fast_st)
                conv_logits, fast_st_conv = decoder.step(tok, fast_st_conv)
                assert float((ref_logits - fast_logits).abs().max().item()) < 1e-4, (
                    f"{name} init_state mismatch"
                )
                assert float((ref_logits - conv_logits).abs().max().item()) < 1e-4, (
                    f"{name} conv mismatch"
                )


def test_anchor_public_api_and_type_guards() -> None:
    from anchor_kda import create_anchor_gdn, create_anchor_kda

    with pytest.raises(ValueError, match="Unknown scale"):
        create_anchor_kda("999m")

    small_kda = create_anchor_kda(
        "20m",
        seed=42,
        chunk_size=16,
        overrides={
            "vocab_size": 128,
            "d_model": 64,
            "n_layers": 4,
            "n_heads": 4,
            "d_k": 16,
            "d_v": 16,
        },
    ).eval()
    small_gdn = create_anchor_gdn(
        "20m",
        seed=42,
        chunk_size=16,
        overrides={
            "vocab_size": 128,
            "d_model": 64,
            "n_layers": 4,
            "n_heads": 4,
            "d_k": 16,
            "d_v": 16,
        },
    ).eval()
    assert small_kda.vocab_size == 128 and small_kda.d_model == 64
    assert small_gdn.vocab_size == 128 and small_gdn.d_model == 64

    ids = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        out_fwd, _, _ = small_kda(ids)
        out_seq, _, _ = small_kda.forward_sequence(ids)
        assert torch.equal(out_fwd, out_seq)
        g_fwd, _, _ = small_gdn(ids)
        g_seq, _, _ = small_gdn.forward_sequence(ids)
        assert torch.equal(g_fwd, g_seq)

    with pytest.raises(TypeError, match="FastKDADecoder supports"):
        FastKDADecoder(small_gdn)  # type: ignore[arg-type]
