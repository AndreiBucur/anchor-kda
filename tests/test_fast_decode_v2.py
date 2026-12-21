"""Exact parity, zero-KV-overhead, PP-SWLA, and FP16 numerical tests for FastAnchorKDA2Decoder."""

import pytest
import torch

from rung15.anchor_kda2 import create_anchor_kda2
from rung15.fast_decode_v2 import FastAnchorKDA2Decoder


@pytest.mark.parametrize("arm", ["A0_kimi_base", "A2_block_attnres", "A4_dual_anchor", "A5_anchorkda2_ssr", "A6_fast_dual_ssr"])
@pytest.mark.parametrize("absorb_mla", [False, True])
@pytest.mark.parametrize("pp_swla", [None, 32])
@pytest.mark.parametrize("batch_size", [1, 2])
@torch.no_grad()
def test_fast_anchor_kda2_decoder_matches_eager_and_parallel_prefill(arm, absorb_mla, pp_swla, batch_size):
    """FastAnchorKDA2Decoder must match eager AnchorKDA2.step & parallel prefill across resets and Fixed Log-N."""
    model = create_anchor_kda2(arm, "dryrun", seed=17, logn_ref_len=32).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("gates_proj_v0", "gates_proj_c0", "query")):
                p.normal_(0.0, 0.3)
    model.set_inference_controls(fixed_logn=True, pp_swla_window=pp_swla, clear_pp_swla=(pp_swla is None))

    tokens = torch.randint(0, 256, (batch_size, 76))
    prefill_len = 50  # Mid-cycle relative to W=32 (half_w=16) so both S_a and S_b are active!
    lg_par, _, _ = model.forward_sequence(tokens)
    _, st_pre, _ = model.forward_sequence(tokens[:, :prefill_len])

    dec = FastAnchorKDA2Decoder(model, max_seq_len=96, absorb_mla=absorb_mla, inv_rms_chunk_size=16)
    fast_st = dec.init_state_from_prefill(st_pre, max_seq_len=96)

    eager_st = st_pre
    fast_outs = []
    eager_outs = []
    for t in range(prefill_len, tokens.size(1)):
        yf, fast_st = dec.step(tokens[:, t], fast_st)
        ye, eager_st, _ = model.step(tokens[:, t], eager_st)
        fast_outs.append(yf)
        eager_outs.append(ye)

    yf_all = torch.stack(fast_outs, dim=1)
    ye_all = torch.stack(eager_outs, dim=1)
    torch.testing.assert_close(yf_all, ye_all, atol=3e-5, rtol=1e-4)
    torch.testing.assert_close(yf_all, lg_par[:, prefill_len:], atol=4e-5, rtol=1e-4)


@torch.no_grad()
def test_fast_anchor_kda2_zero_kv_overhead_and_dynamic_buffer_growth():
    """v0 -> c_kv adds 0 MLA cache bytes; dynamic buffer growth preserves exact outputs."""
    m_base = create_anchor_kda2("A0_kimi_base", "dryrun", seed=42).eval()
    m_dual = create_anchor_kda2("A4_dual_anchor", "dryrun", seed=42).eval()
    m_base.set_inference_controls(fixed_logn=True, clear_pp_swla=True)
    m_dual.set_inference_controls(fixed_logn=True, clear_pp_swla=True)

    d_base = FastAnchorKDA2Decoder(m_base, max_seq_len=8, absorb_mla=True)
    d_dual = FastAnchorKDA2Decoder(m_dual, max_seq_len=8, absorb_mla=True)
    sb = d_base.init_state(batch_size=2, max_seq_len=8)
    sd = d_dual.init_state(batch_size=2, max_seq_len=8)

    tokens = torch.randint(0, 256, (2, 20))
    # Decode past initial capacity (8 -> 16 -> 32)
    for t in range(20):
        _, sb = d_base.step(tokens[:, t], sb)
        yd, sd = d_dual.step(tokens[:, t], sd)
    assert d_dual.active_state_bytes(sd) == d_base.active_state_bytes(sb)
    # Verify exact match after dynamic growth vs parallel forward
    lg_dual = m_dual.forward_sequence(tokens)[0]
    torch.testing.assert_close(yd, lg_dual[:, -1], atol=3e-5, rtol=1e-4)


@torch.no_grad()
def test_fast_anchor_kda2_fp16_large_activation_stability():
    """FP16 decode must remain finite and nonzero even under large-scale embeddings (>300)."""
    model = create_anchor_kda2("A5_anchorkda2_ssr", "dryrun", seed=7).eval().half()
    with torch.no_grad():
        model.tok_emb.weight[0, 0] = 309.0
        for name, p in model.named_parameters():
            if any(k in name for k in ("gates_proj_v0", "gates_proj_c0", "query")):
                p.fill_(0.15)
    model.set_inference_controls(fixed_logn=True, pp_swla_window=32)
    dec = FastAnchorKDA2Decoder(model, max_seq_len=64, absorb_mla=True)
    st = dec.init_state(batch_size=1, max_seq_len=64)
    for t in range(40):
        tok = torch.tensor([0 if t % 5 == 0 else (t % 32)], dtype=torch.long)
        y, st = dec.step(tok, st)
        assert torch.isfinite(y).all(), f"Non-finite FP16 logits at step {t}"
        assert y.abs().max().item() > 0.0, f"All-zero FP16 logits at step {t}"


@torch.no_grad()
def test_fast_anchor_kda2_live_controls_fp16_overflow_and_fp64_parity():
    """Cover live fixed_logn toggling, FP16 absorbed MLA & L2 norm overflow, PP-SWLA guards, n_c0_groups=1, and fp64."""
    # 1. Live fixed_logn toggle AFTER decoder construction
    m = create_anchor_kda2("A4_dual_anchor", "dryrun", seed=5, logn_ref_len=8).eval()
    m.set_inference_controls(fixed_logn=False, clear_pp_swla=True)
    dec = FastAnchorKDA2Decoder(m, max_seq_len=32, absorb_mla=True)
    m.set_inference_controls(fixed_logn=True)
    tokens = torch.randint(0, 256, (1, 24))
    sf = dec.init_state(batch_size=1, max_seq_len=32)
    se = None
    for t in range(24):
        yf, sf = dec.step(tokens[:, t], sf)
        ye, se, _ = m.step(tokens[:, t], se)
    torch.testing.assert_close(yf, ye, atol=3e-5, rtol=1e-4)

    # 2. FP16 absorbed MLA large-norm stability (norm_kv=1500, q_norm=10, k_norm=10) on B=1 and B=2
    m_ov = create_anchor_kda2("A0_kimi_base", "dryrun", seed=9).eval().half()
    with torch.no_grad():
        for bt, blk in zip(m_ov.block_types, m_ov.blocks):
            if bt == "mla":
                blk.norm_kv.weight.fill_(1500.0)
                blk.q_norm.weight.fill_(10.0)
                blk.k_norm.weight.fill_(10.0)
                blk.w_uv.weight.mul_(1e-3)
    for bsz in (1, 2):
        d_abs = FastAnchorKDA2Decoder(m_ov, max_seq_len=16, absorb_mla=True)
        st = d_abs.init_state(batch_size=bsz, max_seq_len=16)
        tok = torch.randint(0, 256, (bsz, 8))
        for t in range(8):
            y, st = d_abs.step(tok[:, t], st)
            assert torch.isfinite(y).all(), f"FP16 absorbed MLA overflow at B={bsz}, t={t}"

    # 3. FP16 d_k=64 large-vector F.normalize must not silently zero q/k (S_a.norm() > 0)
    m_kda = create_anchor_kda2("A1_signed_v0", "dryrun", seed=3, overrides={"d_k": 64, "d_v": 64}).eval().half()
    with torch.no_grad():
        m_kda.blocks[0].conv_b.fill_(9000.0)
    d_kda = FastAnchorKDA2Decoder(m_kda, max_seq_len=16, absorb_mla=True)
    st_k = d_kda.init_state(batch_size=1, max_seq_len=16)
    d_kda.step(torch.tensor([1]), st_k)
    assert st_k["layers"][0]["S_a"].norm().item() > 0.0

    # 4. PP-SWLA mid-cycle activation rejected, clear_pp_swla frees S_b bytes, W=2 exact parity
    m_pp = create_anchor_kda2("A5_anchorkda2_ssr", "dryrun", seed=11).eval()
    m_pp.set_inference_controls(fixed_logn=False, clear_pp_swla=True)
    _, st_nopp, _ = m_pp.forward_sequence(torch.randint(0, 256, (1, 10)))
    m_pp.set_inference_controls(pp_swla_window=8)
    d_pp = FastAnchorKDA2Decoder(m_pp, max_seq_len=32, absorb_mla=True)
    sf_bad = d_pp.init_state_from_prefill(st_nopp, max_seq_len=32)
    with pytest.raises(ValueError, match="mid-cycle"):
        d_pp.step(torch.tensor([1]), sf_bad)

    m_pp.set_inference_controls(pp_swla_window=2)
    sf_w2 = d_pp.init_state(batch_size=1, max_seq_len=16)
    bytes_with_pp = d_pp.active_state_bytes(sf_w2)
    se_w2 = None
    tok_w2 = torch.randint(0, 256, (1, 9))
    for t in range(9):
        yf, sf_w2 = d_pp.step(tok_w2[:, t], sf_w2)
        ye, se_w2, _ = m_pp.step(tok_w2[:, t], se_w2)
        torch.testing.assert_close(yf, ye, atol=3e-5, rtol=1e-4)
    m_pp.set_inference_controls(clear_pp_swla=True)
    d_pp.step(torch.tensor([2]), sf_w2)
    assert d_pp.active_state_bytes(sf_w2) < bytes_with_pp + 1024  # S_b freed!
    assert sf_w2["layers"][0]["S_b"] is None

    # 5. n_c0_groups == 1 (d_kv_latent not divisible by n_heads) & float64 < 1e-12 parity
    m64 = create_anchor_kda2(
        "A5_anchorkda2_ssr", "dryrun", seed=13, overrides={"d_kv_latent": 30}
    ).eval().double()
    with torch.no_grad():
        for name, p in m64.named_parameters():
            if any(k in name for k in ("gates_proj_v0", "gates_proj_c0", "query")):
                p.normal_(0.0, 0.25)
    d64 = FastAnchorKDA2Decoder(m64, max_seq_len=16, absorb_mla=True)
    sf64 = d64.init_state(batch_size=1, max_seq_len=16)
    se64 = None
    t64 = torch.randint(0, 256, (1, 10))
    for t in range(10):
        yf64, sf64 = d64.step(t64[:, t], sf64)
        ye64, se64, _ = m64.step(t64[:, t], se64)
    assert (yf64 - ye64).abs().max().item() < 1e-12
