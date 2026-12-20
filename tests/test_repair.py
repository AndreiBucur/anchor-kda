"""Tests for targeted repair without dependence on trained checkpoints."""

import copy
import json

import pytest
import torch

from paper.archive_probes.depth_probe import cut
from paper.archive_probes.repair_probe import METHODS, SITE, adapt, divergence, score
from paper.archive_probes.repair_results import decision, summarize
from paper.archive_probes.reuse_probe import HERE, make, predict
from paper.archive_probes.steer_probe import recipients

X = torch.arange(258).view(2, 129) % 256


def teacher():
    m, _ = make("signed", 3163)
    with torch.no_grad():
        for j, b in enumerate(recipients(m)[1:], 1):
            b.gates_proj_v0.bias.fill_(0.4 * j)
    return m.requires_grad_(False).eval()


@pytest.mark.parametrize("site", SITE)
@pytest.mark.parametrize("method", METHODS)
def test_repair_is_local_and_no_target_leak(site, method):
    t = teacher()
    m = copy.deepcopy(t)
    trainable = adapt(m, site, method)
    assert sum(p.numel() for p in trainable) == (388 if method == "gate" else 2304)
    torch.testing.assert_close(predict(m, X), predict(t, X), rtol=0, atol=0)
    with cut(recipients(m), (3 - SITE[site],)):
        z = predict(m, X)
        loss = divergence(z, predict(t, X).softmax(-1)).mean()
        loss.backward()
        assert all(p.grad is not None and p.grad.norm() > 0 for p in trainable)
        assert all(p.grad is None for p in t.parameters())
        with torch.no_grad():
            for p in trainable:
                p.add_(p.grad.sign(), alpha=-0.001)
            y = predict(m, X)
            assert not torch.equal(z, y)
            mutated = X.clone()
            mutated[:, 65:] = 7
            assert torch.equal(y[:, :65], predict(m, mutated)[:, :65])
    ref = score(t, t, X)
    after = score(t, m, X, site)
    assert ref[site] == after[site] and ref["both"] == after["both"]
    assert ref["intact"] != after["intact"]


def test_kl_is_forward_and_normalized():
    p = torch.tensor([[[0.1, 0.9]]], dtype=torch.float64)
    q = torch.tensor([[[0.5, 0.5]]], dtype=torch.float64)
    torch.testing.assert_close(divergence(q.log(), p), (p * (p / q).log()).sum(-1))
    assert not torch.allclose(divergence(q.log(), p), divergence(p.log(), q))
    assert divergence(p.log(), p).abs().max() < 1e-12


def test_matching_teacher_alone_does_not_pass():
    metrics = {
        k: {"both": {"lo": 0.002, "hi": 0.004}}
        for k in ("intact_cost", "saving", "residual", "kl_saving", "over_labels")
    }
    assert decision(metrics)["partial"] and not decision(metrics)["replacement"]
    metrics["saving"]["both"]["lo"] = -0.001
    assert decision(metrics)["closer"] and not decision(metrics)["partial"]
    metrics["saving"]["both"]["lo"] = 0.001
    metrics["intact_cost"]["both"]["hi"] = 0.011
    assert not decision(metrics)["partial"]


@pytest.mark.skipif(
    not (HERE.resolve().parents[1] / "rung2_gpu/runs/pilot40/data/train.bin").is_file(),
    reason="requires local training cache under rung2_gpu/runs/",
)
@pytest.mark.parametrize("repeat", [False, True])
def test_archived_repair(repeat):
    saved = json.loads(
        (
            HERE / ("repair_new_summary.json" if repeat else "repair_summary.json")
        ).read_text()
    )
    actual = summarize(repeat)
    for site in SITE:
        for method in METHODS:
            a, b = actual[site][method], saved[site][method]
            assert a["decisions"] == b["decisions"]
            for key in (
                "saving",
                "intact_cost",
                "residual",
                "kl_saving",
                "over_labels",
            ):
                for stat in ("lo", "avg", "hi"):
                    assert abs(a[key]["both"][stat] - b[key]["both"][stat]) < 1e-10


def test_specificity_excludes_general_gain_and_artificial_reversal():
    import numpy as np

    from paper.archive_probes.repair_results import specific

    saving = np.full((8, 2), 0.004)
    assert not specific(saving, saving)["passes"]
    assert specific(saving, saving / 2)["passes"]
    assert not specific(saving, -4 * saving)["passes"]
    assert not specific(-saving, -2 * saving)["passes"]


@pytest.mark.parametrize("site", SITE)
def test_intact_control_training_has_both_inputs(site):
    from unittest.mock import patch

    from torch.nn.functional import cross_entropy

    from paper.archive_probes.repair_probe import fit

    t = teacher()
    with patch("paper.archive_probes.repair_probe.STEPS_REPAIR", 1):
        m, a = fit(t, [X], [None], site, "labels", intact=True)
        other, b = fit(t, [X], [None], site, "labels")
    assert a[0] == cross_entropy(predict(t, X).flatten(0, 1), X[:, 1:].flatten()).item()
    assert a[0] != b[0]
    assert not torch.equal(predict(m, X), predict(other, X))


@pytest.mark.parametrize("repeat", [False, True])
def test_archived_practice(repeat):
    from paper.archive_probes.repair_practice import summarize as practice

    prefix = "repair_new" if repeat else "repair"
    saved = json.loads((HERE / (prefix + "_practice.json")).read_text())
    actual = practice(repeat)
    for site in SITE:
        for metric in actual[site]:
            for stat in ("lo", "hi", "avg"):
                assert actual[site][metric]["both"][stat] == pytest.approx(
                    saved[site][metric]["both"][stat], abs=1e-10
                )
