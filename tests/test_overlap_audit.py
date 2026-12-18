"""Unit and archive-integrity tests for `paper/overlap_audit.py`."""

from __future__ import annotations

import numpy as np

from paper.overlap_audit import _cluster_block_bootstrap, _stride_offsets, summarize_route_manifest, verify


def test_stride_offsets_cover_full_tail():
    offs_full = _stride_offsets(1025, width=129, stride=64)
    assert offs_full[0] == 0
    assert offs_full[-1] == 1025 - 129
    assert all(b - a <= 64 for a, b in zip(offs_full, offs_full[1:]))

    offs_tail = _stride_offsets(513, width=129, stride=64)
    assert offs_tail[0] == 0
    assert offs_tail[-1] == 513 - 129


def test_cluster_block_bootstrap_matches_exact_clean_diff():
    rng = np.random.default_rng(7)
    a_code = rng.normal(0.8, 0.05, size=32)
    b_code = a_code + 0.02
    a_eng = rng.normal(1.2, 0.05, size=32)
    b_eng = a_eng + 0.01
    clean_code = [i for i in range(32) if i % 5 != 0]
    clean_eng = [i for i in range(32) if i != 3]
    res = _cluster_block_bootstrap(a_code, a_eng, b_code, b_eng, clean_code, clean_eng, block_size=8, n_draws=200)
    assert abs(res["code_diff"] - (-0.02)) < 1e-6
    assert abs(res["eng_diff"] - (-0.01)) < 1e-6
    assert abs(res["diff"] - (-0.015)) < 1e-6
    assert res["ci95_lo"] <= res["diff"] <= res["ci95_hi"]


def test_route_manifest_summary_counts():
    fake = {
        "train_sha256": "abc",
        "train_length": 1000,
        "manifest": {
            "clip_code": {"ids": ["c0", "c1"]},
            "clip_eng": {"ids": ["e0", "e1"]},
            "screen_code": {"ids": ["sc0", "sc1", "sc2", "sc3"]},
            "screen_eng": {"ids": ["se0", "se1"]},
            "confirm_code": {"ids": ["cc0", "cc1", "cc2", "cc3"]},
            "confirm_eng": {"ids": ["ce0", "ce1", "ce2", "ce3"]},
        },
        "matches": [1, 6, 13],
    }
    out = summarize_route_manifest(fake)
    assert out["panels"]["screen_code"]["hits"] == 1
    assert out["panels"]["screen_eng"]["hits"] == 0
    assert out["panels"]["confirm_code"]["hits"] == 1
    assert out["panels"]["confirm_eng"]["hits"] == 1
    assert out["python_total"] == {"n": 8, "hits": 2, "pct": 25.0}


def test_committed_overlap_audit_verifies():
    report = verify()
    assert report["route_panels"]["python_total"]["hits"] == 16
    assert report["route_panels"]["python_total"]["n"] == 144
    assert report["route_panels"]["panels"]["confirm_eng"]["hits"] == 1
    assert report["hold200_target_clean"]["arms_3seed"]["signed"]["delta_vs_baseline"] < -0.015
    assert report["hold200_full_window_clean"]["arms_3seed"]["signed"]["delta_vs_baseline"] < -0.015
    assert report["tier_a_16k_target_clean"]["code"]["n_clean"] == 7
    assert report["tier_a_16k_target_clean"]["eng"]["n_clean"] == 10
