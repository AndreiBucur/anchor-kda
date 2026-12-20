"""Numerical and structural checks for the prediction-change study."""

import json

import numpy as np
import pytest
import torch

from paper.archive_probes.choice_probe import GROUPS, statistics
from paper.archive_probes.choice_results import criterion, derive, summarize
from paper.archive_probes.route_probe import HERE


def test_partition_and_confidence():
    # One example in each group, in the order used in the protocol.
    y = torch.zeros((1, 5), dtype=torch.long)
    z1 = torch.nn.functional.one_hot(torch.tensor([[0, 0, 1, 1, 1]]), 3).double() * 2
    z0 = torch.nn.functional.one_hot(torch.tensor([[0, 2, 0, 1, 2]]), 3).double() * 3
    r = statistics(z1, (z0 + z1) / 2, z0, y, torch.tensor([7]))
    assert all(r[k] == [0.2] for k in GROUPS)
    assert r["flip"] == [0.6]
    assert r["same_after"][0] > r["same_before"][0]
    assert r["half"] == r["mid"]
    assert (
        abs(sum(r[g + "_loss"][0] for g in GROUPS) - r["cut"][0] + r["intact"][0])
        < 1e-12
    )


def test_overlap_identity_independent_of_label():
    gen = torch.Generator().manual_seed(246)
    a, h, b = [
        torch.randn((2, 128, 11), dtype=torch.float64, generator=gen) for _ in range(3)
    ]
    sizes = torch.tensor([210, 180])
    overlap = (a.softmax(-1) * b.softmax(-1)).sqrt().sum(-1)
    exact = (-overlap.log2()).sum(1) / sizes
    for target in [1, 8]:
        y = torch.full((2, 128), target)
        v = statistics(a, h, b, y, sizes)
        r = derive({k: np.asarray(x) for k, x in v.items()})
        np.testing.assert_allclose(r["convex"], exact.numpy(), atol=1e-12)
        np.testing.assert_allclose(r["bend"], r["convex"] + r["path"], atol=1e-12)
        r["lost"][0] += 1 / 128
        with pytest.raises(AssertionError):
            derive(r)


def test_matching_probabilities_have_zero_convex_term():
    torch.manual_seed(55)
    a = torch.randn(1, 128, 17, dtype=torch.float64)
    y = torch.randint(0, 17, (1, 128))
    r = statistics(a, a + 10, a - 11, y, torch.tensor([128]))
    for k in ("mid", "cut", "half"):
        assert abs(r[k][0] - r["intact"][0]) < 1e-12
    assert r["flip"] == [0]


def test_two_pair_criterion():
    result = {"mean": {"lo": 0.1}, "42": {"avg": 0.25}, "137": {"avg": -0.001}}
    assert not criterion(result)
    result["137"]["avg"] = 0.1
    assert criterion(result)
    result["mean"]["lo"] = 0
    assert not criterion(result)


@pytest.mark.parametrize("screen", [True, False])
def test_archived_choice_results(screen):
    new = summarize(screen)
    saved = json.loads(
        (
            HERE / ("choice_time_summary.json" if screen else "choice_summary.json")
        ).read_text()
    )
    assert new["passes"] == saved["passes"]
    for age in ("40", "200", "growth") if screen else ("200",):
        for k in ("accuracy_cost", "convex", "path", "loss_cost", "flip"):
            for name in ("full", "blocked", "excess"):
                for stat in ("lo", "avg", "hi"):
                    assert (
                        abs(
                            new[age][name][k]["mean"][stat]
                            - saved[age][name][k]["mean"][stat]
                        )
                        < 1e-10
                    )
