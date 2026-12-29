"""Unit and archive-integrity tests for `paper/overlap_audit.py`."""

from __future__ import annotations

import json

import numpy as np
import pytest

from paper.exact_overlap import match_offsets
from paper.overlap_audit import (
    LEGACY_PATH,
    _cluster_block_bootstrap,
    _scan_panels,
    summarize_route_manifest,
    verify,
)


@pytest.mark.parametrize("width", (1, 5, 129))
def test_exact_offsets_match_brute_force(width):
    rng = np.random.default_rng(216)
    train = rng.integers(0, 65536, 2000, dtype=np.uint16)
    query = rng.integers(0, 65536, 16385, dtype=np.uint16)
    train[601:730] = train[:129]
    query[:129] = train[:129]
    query[319:448] = train[:129]
    query[15889:16018] = train[931:1060]
    query[-129:] = train[-129:]
    rows = [query, query.copy(), train[:width - 1], train[:width], train[::2]]
    oracle = {}
    for i in range(len(train) - width + 1):
        oracle.setdefault(train[i:i + width].tobytes(), i)
    for row, offsets in zip(rows, match_offsets(train, rows, width), strict=True):
        expected = [oracle.get(row[i:i + width].tobytes(), -1) for i in range(len(row) - width + 1)]
        np.testing.assert_array_equal(offsets, expected)


def test_scanner_skips_query_boundaries_and_rejects_wraparound():
    train = np.arange(129, dtype=np.uint16)
    left = np.r_[train, train[:20]]
    right = np.r_[train[20:], train]
    first, second = match_offsets(train, [left, right])
    assert np.flatnonzero(first >= 0).tolist() == [0]
    assert np.flatnonzero(second >= 0).tolist() == [109]
    with pytest.raises(ValueError):
        match_offsets(train, [train.astype(int) + 65536])


def test_only_matches_entirely_inside_final_labels_are_target_hits():
    # The preceding context token was incorrectly included in the old target slice.
    train = np.arange(100, 229, dtype=np.uint16)
    panels = {}
    for length in (1025, 16385):
        target = length - 512
        rows = np.zeros((6, length), dtype=np.uint16)
        for i, start in enumerate([0, target - 1, target, target + 9, length - 129]):
            rows[i, start:start + 129] = train
        rows[-1, -128:] = train[:128]
        panels[str(length)] = rows
    result = _scan_panels(train, panels)
    for name in panels:
        assert result[name] == {"target_hits": [2, 3, 4], "full_hits": [0, 1, 2, 3, 4]}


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


def test_exact_and_legacy_reports_are_distinct():
    report = verify()
    legacy = verify(LEGACY_PATH)
    assert report["meta"]["stride_tokens"] == 1
    assert legacy["meta"]["stride_tokens"] == 64
    assert report["hold200_target_clean"]["n_code_clean"] == 169
    assert report["hold200_full_window_clean"]["n_eng_clean"] == 251
    assert report["tier_a_16k_target_clean"]["code"]["n_clean"] == 6
    assert legacy["tier_a_16k_target_clean"]["code"]["n_clean"] == 7


def test_report_rejects_same_count_corrupted_mask(tmp_path):
    report = verify()
    hits = report["hold200_target_clean"]["code_hit_indices"]
    hits[0] = next(i for i in range(256) if i not in hits)
    hits.sort()
    path = tmp_path / "altered.json"
    path.write_text(json.dumps(report))
    with pytest.raises(AssertionError):
        verify(path)
