"""Lightweight CPU unit tests (<15 MB RAM) for `paper/swla_niah.py` and `paper/v0_mechanism_200m.py`."""

from __future__ import annotations

import pytest
import torch

from anchor_kda import AnchorKDA, KimiKDAHybrid
from anchor_kda.core import ArchConfig
from paper.swla_niah import forward_swla_mla
from paper.v0_mechanism_200m import analyze_model_on_windows, effective_rank, mean_pairwise_token_cosine


def _tiny_cfg(seed: int = 23) -> ArchConfig:
    return ArchConfig(
        vocab_size=128,
        d_model=64,
        max_params=10_000_000,
        seed=seed,
        extra={
            "n_layers": 4,
            "n_heads": 2,
            "d_k": 32,
            "d_v": 32,
            "kda_chunk_size": 16,
            "logn_ref_len": 32,
        },
    )


@pytest.mark.parametrize("cls", [KimiKDAHybrid, AnchorKDA])
def test_swla_exact_identity_in_range_and_strict_causality(cls):
    torch.manual_seed(5)
    model = cls(_tiny_cfg()).eval()
    with torch.no_grad():
        for blk in model.blocks:
            if hasattr(blk, "gates_proj_v0"):
                blk.gates_proj_v0.weight.normal_(std=0.15)
                blk.gates_proj_v0.bias.uniform_(-0.2, 0.2)

    # 1. Exact identity when L <= window_size
    x_short = torch.randint(0, 128, (1, 32))
    y_ref, _, _ = model.forward_sequence(x_short, state=None)
    y_swla_short = forward_swla_mla(model, x_short, use_swla=True, window_size=32, stride=8, logn_mode="native")
    torch.testing.assert_close(y_ref, y_swla_short, atol=1e-5, rtol=1e-5)

    # 2. Strict causality when L > window_size (both native and fixed Log-N)
    x_long = torch.randint(0, 128, (1, 80))
    x_mut = x_long.clone()
    cut = 53
    x_mut[:, cut:] = (x_mut[:, cut:] + 3) % 128
    for logn_mode in ("native", "ssmax_1.0"):
        y_a = forward_swla_mla(model, x_long, use_swla=True, window_size=32, stride=8, logn_mode=logn_mode, logn_ref_len=32)
        y_b = forward_swla_mla(model, x_mut, use_swla=True, window_size=32, stride=8, logn_mode=logn_mode, logn_ref_len=32)
        torch.testing.assert_close(y_a[:, :cut], y_b[:, :cut], atol=1e-5, rtol=0.0)
        assert not torch.equal(y_a[:, cut:], y_b[:, cut:])


def test_v0_mechanism_metrics_and_cross_term_identity():
    # Effective rank of orthogonal basis equals dimension; rank-1 collapses to 1
    eye = torch.eye(8).unsqueeze(0)  # [1, 8, 8]
    assert effective_rank(eye) > 6.5
    rank1 = torch.ones(1, 16, 8)
    assert effective_rank(rank1) == pytest.approx(1.0, abs=1e-4)
    assert mean_pairwise_token_cosine(rank1) == pytest.approx(1.0, abs=1e-5)

    torch.manual_seed(9)
    base = KimiKDAHybrid(_tiny_cfg()).eval()
    anchor = AnchorKDA(_tiny_cfg()).eval()
    with torch.no_grad():
        for blk in anchor.blocks:
            if hasattr(blk, "gates_proj_v0"):
                blk.gates_proj_v0.weight.normal_(std=0.2)
                blk.gates_proj_v0.bias.fill_(-0.4)

    windows = torch.randint(0, 128, (2, 32))
    s_base, bank = analyze_model_on_windows(base, windows, torch.device("cpu"))
    s_anc, _ = analyze_model_on_windows(anchor, windows, torch.device("cpu"), baseline_v0_bank=bank)

    assert s_base["v0_cos_vs_baseline"] == pytest.approx(1.0, abs=1e-6)
    assert s_base["deeper_mean"]["energy_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert s_anc["deeper_mean"]["gate_neg_frac"] > 0.5
    assert -1.0 <= s_anc["deeper_mean"]["gate_rawcos_corr"] <= 1.0
    assert s_anc["v0_eff_rank"] >= 1.0


def test_mechanism_windows_bind_exact_mask_to_holdout(tmp_path, monkeypatch):
    import hashlib
    import json

    import numpy as np
    import pytest
    from paper import v0_mechanism_200m as mech

    monkeypatch.setattr(mech, "PAPER", tmp_path)
    digests = {}
    for domain in ("code", "eng"):
        path = tmp_path / f"{domain}.npz"
        np.savez(path, packed=np.arange(3 * 1025).reshape(3, 1025))
        digests[domain] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "meta": {"hold200_sha256": digests},
        "hold200_full_window_clean": {"code_hit_indices": [0], "eng_hit_indices": [1]},
    }
    (tmp_path / "overlap_audit_exact.json").write_text(json.dumps(report))
    windows, code, eng = mech.load_clean_hold200_windows(tmp_path, 2)
    assert code == [1, 2] and eng == [0, 2]
    assert windows.shape == (4, 1024)
    assert windows[:, 0].tolist() == [1025, 2050, 0, 2050]
    with pytest.raises(ValueError, match="window count"):
        mech.load_clean_hold200_windows(tmp_path, 3)
    (tmp_path / "eng.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        mech.load_clean_hold200_windows(tmp_path, 1)


def test_swla_respects_fixed_and_rejects_novelty():
    cfg = _tiny_cfg()
    cfg.extra.update(use_logn_mla=False)
    m = AnchorKDA(cfg).eval()
    for b in m.blocks:
        if hasattr(b, "fixed_logn"):
            b.fixed_logn = True
    x = torch.arange(64)[None,:]
    torch.testing.assert_close(forward_swla_mla(m,x), m(x)[0])
    cfg.extra.update(use_novelty=True)
    with pytest.raises(ValueError,match="novelty"):
        forward_swla_mla(AnchorKDA(cfg),x)
