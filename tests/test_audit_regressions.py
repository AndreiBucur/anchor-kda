"""Targeted regression tests for numerical, runtime, verifier and CLI edge cases."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from anchor_kda import (
    AnchorKDA,
    ArchConfig,
    FastKDADecoder,
    GatedAttnBlock,
    KimiKDAHybrid,
    LogNMLABlock,
    NEXUS7KDABlock,
    QwenGDNBlock,
    QwenGDNHybrid,
    create_anchor_gdn,
    create_anchor_kda,
    create_model,
)
from anchor_kda.core import l2_normalize, masked_ce_loss
from anchor_kda.cuda import run_triton_selftest, try_fla_chunk_kda
from anchor_kda.kda import KimiKDABlock, MLABlock
from anchor_kda.ops import fast_causal_conv4, fast_chunkwise_deltanet
from anchor_kda.peers import AnchorGDNHybrid, TransformerPP
from experiments.checkpoint import _select_eval_starts
from experiments.data import _fallback_key
from experiments.evaluate import contexts
from experiments.gold_eval import _sample_s3_batch, build_niah_cases
from experiments.gradient_controls import gradient_split, switch
from experiments.optimizer import MuonAdamW
from experiments.training import compare_control, matched_model

ROOT = Path(__file__).resolve().parents[1]


def test_l2_normalize_fp16_tiny_norm_backward_is_finite():
    x = torch.full((2, 4, 8), 1e-4, dtype=torch.float16, requires_grad=True)
    y = l2_normalize(x)
    assert y.dtype == torch.float16
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert torch.isfinite(x.grad).all()

    z = torch.zeros((2, 4, 8), dtype=torch.float16, requires_grad=True)
    yz = l2_normalize(z)
    yz.sum().backward()
    assert torch.isfinite(yz).all() and torch.isfinite(z.grad).all()


def test_masked_ce_loss_handles_infinite_logits_on_masked_positions():
    logits = torch.zeros(1, 3, 5, requires_grad=True)
    with torch.no_grad():
        logits[0, 0, :] = float("inf")
    targets = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[0.0, 1.0, 1.0]])
    loss = masked_ce_loss(logits, targets, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad[0, 0], torch.zeros(5))


def test_fast_decode_fp16_absorbed_no_overflow():
    cfg = ArchConfig(
        vocab_size=64,
        d_model=32,
        extra={
            "n_layers": 4,
            "n_heads": 2,
            "d_k": 16,
            "d_v": 16,
            "d_kv_latent": 16,
            "d_q_latent": 16,
            "kda_chunk_size": 8,
            "use_logn_mla": False,
            "use_householder": False,
        },
    )
    model = AnchorKDA(cfg).eval().half()
    with torch.no_grad():
        for blk in model.blocks:
            if isinstance(blk, LogNMLABlock):
                blk.w_dkv.weight.mul_(40.0)
                blk.w_uk.weight.mul_(200.0)
                blk.k_norm.weight.fill_(50.0)
                blk.q_norm.weight.fill_(50.0)
    decoder = FastKDADecoder(model, max_seq_len=32, absorb_mla=True)
    tokens = torch.arange(8)[None, :]
    with torch.no_grad():
        _, state, _ = model(tokens)
        cache = decoder.init_state_from_prefill(state)
        logits, _ = decoder.step(torch.tensor([9]), cache)
    assert torch.isfinite(logits).all()

    # Verify AnchorGDN FP64 prefill-vs-step parity too
    gdn = create_anchor_gdn(
        "20m",
        seed=42,
        chunk_size=8,
        overrides={"vocab_size": 64, "d_model": 32, "n_layers": 4, "n_heads": 2, "d_k": 16, "d_v": 16},
    ).eval().double()
    with torch.no_grad():
        t = torch.arange(10)[None, :]
        full_g = gdn(t)[0]
        _, st_g, _ = gdn(t[:, :6])
        step_g, _, _ = gdn(t[:, 6:], state=st_g)
    torch.testing.assert_close(step_g, full_g[:, 6:], atol=1e-12, rtol=1e-12)


def test_fast_decode_single_mla_layer_batch_gt_1_and_guards():
    cfg = ArchConfig(
        vocab_size=64,
        d_model=32,
        extra={
            "n_layers": 1,
            "n_heads": 2,
            "d_k": 16,
            "d_v": 16,
            "d_kv_latent": 16,
            "d_q_latent": 16,
            "block_types": ["mla"],
            "use_logn_mla": False,
        },
    )
    model = KimiKDAHybrid(cfg).eval()
    decoder = FastKDADecoder(model, max_seq_len=16, absorb_mla=True)
    state = decoder.init_state(batch_size=3)
    assert state["layers"][0]["c_buf"].shape[0] == 3
    logits, _ = decoder.step(torch.tensor([1, 2, 3]), state)
    assert logits.shape == (3, 64)

    with pytest.raises(ValueError, match="1D"):
        decoder.step(torch.tensor([[1, 2, 3]]), state)

    dec_no_absorb = FastKDADecoder(model, max_seq_len=16, absorb_mla=False)
    assert dec_no_absorb.blocks[0].w_uk_gamma is None
    assert dec_no_absorb.blocks[0].w_uv_heads_t is None


def test_fast_decode_fp64_parity():
    cfg = ArchConfig(
        vocab_size=64,
        d_model=32,
        extra={
            "n_layers": 4,
            "n_heads": 2,
            "d_k": 16,
            "d_v": 16,
            "d_kv_latent": 16,
            "d_q_latent": 16,
            "kda_chunk_size": 8,
            "use_logn_mla": True,
            "use_householder": False,
        },
    )
    model = AnchorKDA(cfg).eval().double()
    decoder = FastKDADecoder(model, max_seq_len=32, absorb_mla=True)
    tokens = torch.arange(12)[None, :]
    nxt = torch.tensor([13])
    with torch.no_grad():
        _, st, _ = model(tokens)
        cache = decoder.init_state_from_prefill(st)
        got, _ = decoder.step(nxt, cache)
        ref = model(torch.cat([tokens, nxt[:, None]], dim=1))[0][:, -1]
    torch.testing.assert_close(got, ref, atol=1e-12, rtol=1e-12)


def test_config_validation_and_overrides():
    with pytest.raises(ValueError, match="logn_ref_len"):
        create_anchor_kda("20m", seed=42, overrides={"n_layers": 4, "d_model": 32, "n_heads": 2, "d_k": 16, "d_v": 16, "logn_ref_len": 0})
    with pytest.raises(ValueError, match="logn_ref_len"):
        LogNMLABlock(32, 2, 16, logn_ref_len=-8)
    with pytest.raises(ValueError, match="divisible"):
        MLABlock(32, 3, 16)
    with pytest.raises(ValueError, match="divisible"):
        LogNMLABlock(32, 3, 16)
    with pytest.raises(ValueError, match="divisible"):
        GatedAttnBlock(32, 3, 16)
    with pytest.raises(ValueError, match="chunk_size"):
        QwenGDNBlock(32, 2, 16, 16, chunk_size=0)
    with pytest.raises(ValueError, match="logn_ref_len"):
        GatedAttnBlock(32, 2, 16, logn_ref_len=0)

    m = create_anchor_kda(
        "20m",
        seed=42,
        overrides={"vocab_size": 64, "d_model": 32, "n_layers": 4, "n_heads": 2, "d_k": 16, "d_v": 16, "chunk_size": 16},
    )
    assert all(b.chunk_size == 16 for b in m.blocks if hasattr(b, "chunk_size"))

    gdn = create_anchor_gdn(
        "20m",
        seed=42,
        chunk_size=16,
        fixed_logn=True,
        overrides={"vocab_size": 64, "d_model": 32, "n_layers": 4, "n_heads": 2, "d_k": 16, "d_v": 16},
    )
    assert gdn.blocks[0].chunk_size == 16
    attn_blks = [b for b in gdn.blocks if isinstance(b, GatedAttnBlock)]
    assert attn_blks and all(b.fixed_logn for b in attn_blks)
    assert math.isclose(
        AnchorGDNHybrid(ArchConfig(vocab_size=64, d_model=32, extra={"n_layers": 4, "n_heads": 2, "d_k": 16, "d_v": 16})).blocks[2].logn_ref_log,
        math.log(1025.0),
    )
    qgdn = QwenGDNHybrid(ArchConfig(vocab_size=64, d_model=32, extra={"n_layers": 4, "n_heads": 2, "d_k": 16, "d_v": 16, "chunk_size": 16}))
    assert qgdn.blocks[0].chunk_size == 16


def test_half_tanh_propagates_nan_and_keeps_right_derivative():
    blk = NEXUS7KDABlock(32, 2, 16, 16, use_gated_v0=True, gate_kind="half_tanh")
    x = torch.zeros(1, 4, 32, requires_grad=True)
    v0 = torch.ones(1, 2, 4, 16)
    g = blk.value_gate(x)
    g.sum().backward()
    assert torch.allclose(blk.gates_proj_v0.bias.grad, torch.full_like(blk.gates_proj_v0.bias, 4.0))

    x_nan = torch.full((1, 4, 32), float("nan"))
    assert torch.isnan(blk.value_gate(x_nan)).all()


def test_empty_sequence_guards():
    x0 = torch.zeros(1, 0, 32)
    w = torch.zeros(32, 1, 4)
    b = torch.zeros(32)
    buf = torch.zeros(1, 32, 3)
    y0, new_buf = fast_causal_conv4(x0, buf, w, b)
    assert y0.shape == (1, 0, 32) and torch.equal(new_buf, buf)

    with pytest.raises(ValueError, match="at least one token|L > 0"):
        fast_chunkwise_deltanet(
            torch.zeros(1, 2, 0, 8),
            torch.zeros(1, 2, 0, 8),
            torch.zeros(1, 2, 0, 8),
            torch.zeros(1, 2, 0),
            torch.zeros(1, 2, 0),
            torch.zeros(1, 2, 8, 8),
        )
    for blk in (
        KimiKDABlock(32, 2, 16, 16),
        NEXUS7KDABlock(32, 2, 16, 16),
        QwenGDNBlock(32, 2, 16, 16),
    ):
        with pytest.raises(ValueError, match="at least one token|L > 0"):
            blk.forward_parallel(x0, blk.init_state(1, x0.device))
    for blk in (
        MLABlock(32, 2, 16),
        LogNMLABlock(32, 2, 16),
        GatedAttnBlock(32, 2, 16),
    ):
        out0, _ = blk.forward_parallel(x0)
        assert out0.shape == (1, 0, 32)


def test_rope_transformer_prefill_vs_step_and_yarn():
    cfg = ArchConfig(vocab_size=64, d_model=32, extra={"n_layers": 2, "n_heads": 2, "d_k": 16, "use_rope": True})
    model = TransformerPP(cfg).eval()
    tokens = torch.arange(12)[None, :]
    for scale in (1.0, 2.0):
        model.set_yarn_scale(scale)
        with torch.no_grad():
            full = model(tokens)[0]
            _, state, _ = model(tokens[:, :7])
            step_out, state, _ = model(tokens[:, 7:], state=state)
        torch.testing.assert_close(step_out, full[:, 7:], atol=1e-5, rtol=1e-5)


def test_cuda_selftest_catches_broken_fla_and_try_fla_reraises_oom(monkeypatch):
    import contextlib
    import anchor_kda.cuda as cuda_mod

    # Simulate the CUDA dispatch branch on CPU to test OOM propagation cleanly
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def oom_kernel(*args, **kwargs):
        raise torch.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(cuda_mod, "HAS_FLA_KDA", True)
    monkeypatch.setattr(cuda_mod, "_FLA_CHUNK_KDA", oom_kernel)
    monkeypatch.setattr(cuda_mod.torch.cuda, "device", lambda _d: contextlib.nullcontext())
    q = torch.randn(1, 2, 8, 4).as_subclass(_FakeCudaTensor)
    with pytest.raises(torch.OutOfMemoryError):
        try_fla_chunk_kda(q, q, q, q.sigmoid(), q[..., 0].sigmoid(), torch.zeros(1, 2, 4, 4))

    # Broken kernel returning wrong scale must fail selftest even when all 6 grads are nonzero
    def scaled_kernel(q, k, v, a, b, s):
        out = (
            q * 0.1
            + k * 0.1
            + v * 5.0
            + a * 0.1
            + b.unsqueeze(-1) * 0.1
            + s.mean(dim=-2, keepdim=True) * 0.1
        )
        return out, s + v.mean(dim=-2, keepdim=True) * 0.05

    monkeypatch.setattr(
        cuda_mod,
        "get_triton_status",
        lambda _dev=None: {
            "fla_chunk_kda_active": True,
            "fla_chunk_gdr_active": False,
            "fla_conv1d_active": False,
        },
    )
    monkeypatch.setattr(cuda_mod, "try_fla_chunk_kda", scaled_kernel)
    with pytest.raises(RuntimeError, match="Parity check failed"):
        run_triton_selftest(torch.device("cpu"))


def test_gradient_controls_edge_cases():
    cfg = ArchConfig(vocab_size=64, d_model=32, extra={"n_layers": 4, "n_heads": 2, "d_k": 16, "d_v": 16, "kda_chunk_size": 8, "use_logn_mla": False, "use_householder": False})
    model = AnchorKDA(cfg).double()
    with pytest.raises(ValueError, match="invalid"):
        switch(model, "invalid")

    switch(model, "direction")
    x = torch.arange(8)[None, :]
    model(x)[0].sum().backward()
    assert model.blocks[0].qkv_proj.weight.grad.dtype == torch.float64
    assert torch.isfinite(model.blocks[0].qkv_proj.weight.grad).all()

    # Missing direct consumer raises clean RuntimeError (not KeyError)
    raw = torch.randn(1, 2, 4, 4, requires_grad=True)
    _ = gradient_split(raw, "direction")
    with pytest.raises(RuntimeError, match="Direct v0 gradient"):
        raw.sum().backward()

    # AnchorGDN raises clean TypeError (not StopIteration)
    gdn = create_anchor_gdn("20m", seed=42, overrides={"vocab_size": 64, "d_model": 32, "n_layers": 4, "n_heads": 2, "d_k": 16, "d_v": 16})
    with pytest.raises(TypeError, match="KDA"):
        switch(gdn, "direction")


def test_optimizer_and_training_guards():
    model = create_anchor_kda("20m", seed=42, overrides={"vocab_size": 64, "d_model": 32, "n_layers": 4, "n_heads": 2, "d_k": 16, "d_v": 16})
    opt = MuonAdamW(model)
    x = torch.arange(8)[None, :]
    model(x)[0].sum().backward()
    opt.step()
    sd = opt.state_dict()
    opt2 = MuonAdamW(model)
    opt2.load_state_dict(sd)
    assert opt2.state_dict().keys() == sd.keys()

    with pytest.raises(ValueError, match="Unknown matched variant"):
        matched_model("typo_variant", 42, {"vocab_size": 64, "d_model": 32, "n_layers": 4, "n_heads": 2, "d_k": 16, "d_v": 16}, False)

    base = {"seed": 42, "variant": "signed", "initial_rule": "full", "step": 10, "batch_sha256": "a", "shared_sha256": "b", "inputs": {}, "lr_scale": 1.0, "branch": None}
    diff_variant = dict(base, variant="detached")
    with pytest.raises(ValueError, match="variant"):
        compare_control(base, diff_variant, first=True)
    assert _select_eval_starts(1000, 100, 0) == []
    assert _fallback_key("hello world") == _fallback_key("hello world")
    with pytest.raises(ValueError, match="4097"):
        contexts(np.zeros((4, 100), dtype=np.uint16))
    with pytest.raises(ValueError, match="vocab_size"):
        build_niah_cases(22, seq_len=32, n_cases=2)
    with pytest.raises(ValueError, match="vocab_size"):
        _sample_s3_batch(4, 16, 10, np.random.default_rng(0))

    # forward_step FP32 recurrence must not be silently downcast under bf16 autocast
    blk_kda = NEXUS7KDABlock(32, 2, 16, 16, use_gated_v0=False).eval().bfloat16()
    x_step = torch.randn(1, 32, dtype=torch.bfloat16)
    st0 = blk_kda.init_state(1, torch.device("cpu"))
    with torch.no_grad():
        out_no_amp, st_no_amp, _ = blk_kda.forward_step(x_step, st0)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_amp, st_amp, _ = blk_kda.forward_step(x_step, st0)
    torch.testing.assert_close(out_amp, out_no_amp, atol=0.0, rtol=0.0)
    torch.testing.assert_close(st_amp[0], st_no_amp[0], atol=0.0, rtol=0.0)


def test_exact_overlap_c_preconditions_and_bool_width():
    from paper.verification.exact_overlap import _scanner, match_offsets

    arr = np.arange(16, dtype=np.uint16)
    with pytest.raises(ValueError, match="positive integer"):
        match_offsets(arr, [arr], width=True)
    scan = _scanner()
    out = np.full(16, -1, dtype=np.int32)
    assert scan(arr.ctypes.data, 16, arr.ctypes.data, 16, 0, out.ctypes.data) == 1
    assert scan(arr.ctypes.data, 16, arr.ctypes.data, 0, 4, out.ctypes.data) == 0


def test_level1_eval_rejects_forged_metadata_sha(tmp_path):
    from scripts.review import stage

    work = tmp_path / "work"
    work.mkdir()
    stage(work)
    mech = json.loads((work / "paper/v0_mechanism_200m.json").read_text())
    expected = mech["arms"]["baseline"]["seeds"]["42"]["sha256"]
    fake_dir = tmp_path / "ckpts"
    fake_dir.mkdir()
    torch.save({"source_decompressed_sha256": expected, "variant": "base", "seed": 42, "model": {}}, fake_dir / "B01_weights.pt")
    code = (
        "from pathlib import Path; import torch; from paper.level1_eval import load_200m_arm; "
        f"load_200m_arm('B01', 'base', 42, 'continuation200', 'resume.pt.zst', ckpts_200m_dir=Path({str(fake_dir)!r}), device=torch.device('cpu'))"
    )
    env = dict(os.environ, PYTHONPATH=str(work) + os.pathsep + str(ROOT))
    res = subprocess.run([sys.executable, "-c", code], cwd=work, env=env, capture_output=True, text=True, check=False)
    assert res.returncode != 0 and "SHA-256 mismatch" in res.stderr, res.stderr


def test_clean_long_eval_rejects_invalid_modes(tmp_path):
    from scripts.review import stage

    work = tmp_path / "work"
    work.mkdir()
    stage(work)
    code = (
        "import numpy as np, torch; "
        "from anchor_kda import create_anchor_kda; "
        "from paper.clean_long_eval import eval_clean_single_doc; "
        "m = create_anchor_kda('20m', seed=42, overrides={'vocab_size':64,'d_model':32,'n_layers':4,'n_heads':2,'d_k':16,'d_v':16}).eval(); "
        "pool = np.zeros((2, 17), dtype=np.uint16); "
        "eval_clean_single_doc(m, pool, pool, torch.device('cpu'), None, eval_lens=(16,), target_len=4, logn_mode='bogus', use_gpt2_bytes=False)"
    )
    env = dict(os.environ, PYTHONPATH=str(work) + os.pathsep + str(ROOT))
    res = subprocess.run([sys.executable, "-c", code], cwd=work, env=env, capture_output=True, text=True, check=False)
    assert res.returncode != 0 and "logn_mode" in res.stderr, res.stderr

    code2 = code.replace("logn_mode='bogus'", "yarn_mode='bogus'")
    res2 = subprocess.run([sys.executable, "-c", code2], cwd=work, env=env, capture_output=True, text=True, check=False)
    assert res2.returncode != 0 and "yarn_mode" in res2.stderr, res2.stderr


@pytest.mark.parametrize(
    "script",
    [
        "scripts/diagrams.py",
        "scripts/build_paper.py",
        "scripts/quickstart.py",
        "paper/verification/package_review.py",
    ],
)
def test_cli_help_is_safe_and_side_effect_free(script):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    res = subprocess.run([sys.executable, str(ROOT / script), "--help"], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert "usage:" in res.stdout.lower()


def test_diagrams_pdf_is_byte_deterministic(tmp_path):
    import scripts.diagrams as diag

    orig_out = diag.OUT
    try:
        d1, d2 = tmp_path / "run1", tmp_path / "run2"
        d1.mkdir()
        d2.mkdir()
        diag.OUT = d1
        diag.draw_all()
        diag.OUT = d2
        diag.draw_all()
        for name in ("mechanism.pdf", "direction.pdf", "mechanism.png", "direction.png"):
            assert (d1 / name).read_bytes() == (d2 / name).read_bytes(), f"{name} is not deterministic"
    finally:
        diag.OUT = orig_out
