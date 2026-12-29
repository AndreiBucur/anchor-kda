"""Unit tests for paper/level1_eval.py statistical helpers and NIAH vector capture."""

import math
import torch

from anchor_kda import create_anchor_kda
from paper.level1_eval import (
    clopper_pearson_ci95,
    eval_niah_with_vectors,
    exact_mcnemar_from_hits,
    paired_doc_bootstrap,
)


def test_clopper_pearson_zero_and_full_hits():
    lo0, hi0 = clopper_pearson_ci95(0, 90)
    assert lo0 == 0.0 and 0.03 < hi0 < 0.05  # Exact 1 - 0.025^(1/90) ~= 0.0402
    lo1, hi1 = clopper_pearson_ci95(90, 90)
    assert hi1 == 1.0 and 0.95 < lo1 < 0.97


def test_exact_mcnemar_from_hits():
    # 11 vs 5 hits with 6 a_only and 0 b_only => p = 2 * 0.5^6 = 1/32 = 0.03125
    a = [1] * 11 + [0] * 79
    b = [1] * 5 + [0] * 85
    res = exact_mcnemar_from_hits(a, b)
    assert res["a_only_wins"] == 6 and res["b_only_wins"] == 0
    assert math.isclose(res["mcnemar_p"], 0.03125, rel_tol=1e-12)
    assert res["diff_pp"] == round(100 * 6 / 90, 4)


def test_paired_doc_bootstrap_deterministic():
    a = [0.50, 0.55, 0.60, 0.52, 0.58]
    b = [0.60, 0.65, 0.70, 0.62, 0.68]
    r1 = paired_doc_bootstrap(a, b, n_resamples=2000, seed=123)
    r2 = paired_doc_bootstrap(a, b, n_resamples=2000, seed=123)
    assert r1 == r2
    assert r1["a_minus_b"] == -0.1
    assert r1["paired_doc_ci95"] == [-0.1, -0.1]
    assert r1["a_wins_docs"] == 5 and r1["b_wins_docs"] == 0


@torch.no_grad()
def test_eval_niah_with_vectors_tiny_cpu():
    model = create_anchor_kda(
        "20m",
        seed=42,
        chunk_size=16,
        overrides={
            "vocab_size": 256,
            "d_model": 32,
            "n_layers": 4,
            "n_heads": 2,
            "d_k": 16,
            "d_v": 16,
            "use_logn_mla": False,
            "use_householder": False,
        },
    ).eval()
    res = eval_niah_with_vectors(
        model,
        256,
        torch.device("cpu"),
        None,
        eval_lens=(128,),
        n_cases=6,
        use_swla=True,
        window_size=64,
        stride=32,
        logn_mode="ssmax_1.0",
    )
    row = res["128"]
    assert row["n_cases"] == 6
    assert len(row["item_hits"]) == 6
    assert len(row["item_nlls"]) == 6
    assert sum(row["item_hits"]) == row["hits"]
    assert row["clopper_pearson_ci95"] == clopper_pearson_ci95(row["hits"], 6)
