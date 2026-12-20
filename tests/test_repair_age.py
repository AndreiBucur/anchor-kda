"""Checks of time pairing, evaluation and the later-training decision rules."""

import json

import numpy as np
import pytest
import torch

from paper.archive_probes.repair_age import END, OTHER, SAVED, evaluate, rate, reference, stream
from paper.archive_probes.repair_age_results import SUMMARY, decisions, summarize
from paper.archive_probes.repair_probe import FRESH, adapt, score
from paper.archive_probes.reuse_probe import STEPS, draw, make


def test_continuation_keeps_original_batches_and_floor():
    pool = np.arange(4096, dtype=np.uint8)
    x = stream(pool, FRESH[0])
    assert x.shape == (END, 2, 129)
    assert torch.equal(x[:STEPS], draw(pool, FRESH[0]))
    assert not torch.equal(x[STEPS : STEPS * 2], x[:STEPS])
    assert all(rate(t) == 0.25 for t in range(STEPS, END + 1))


@pytest.mark.parametrize("site", OTHER)
def test_age_evaluation_matches_original_protocol(site):
    model, _ = make("signed", FRESH[0])
    model.eval().requires_grad_(False)
    dev = torch.arange(16 * 129).reshape(16, 129) % 256
    ref = reference(model, dev)
    assert evaluate(model, dev, ref) == score(model, model, dev)
    import copy

    changed = copy.deepcopy(model)
    (matrix,) = adapt(changed, site, "matrix")
    with torch.no_grad():
        matrix.add_(0.005)
    actual = evaluate(changed, dev, ref, site)
    expected = score(model, changed, dev, site)
    assert set(actual) == {"intact", OTHER[site]}
    for mode in actual:
        assert actual[mode] == expected[mode]


def test_specific_benefit_requires_both_bounds_and_utility():
    v = {
        k: {"both": {"lo": 0.001, "hi": 0.003}}
        for k in (
            "matrix",
            "matrix_kl",
            "matrix_cost",
            "matrix_residual",
            "practice",
            "interaction",
            "labels",
            "label_cost",
        )
    }
    assert decisions(v) == {
        "specific": True,
        "useful": True,
        "partial": True,
        "full": False,
    }
    v["interaction"]["both"]["lo"] = 0
    assert not decisions(v)["specific"]
    v["interaction"]["both"]["lo"] = 0.002
    v["label_cost"]["both"]["hi"] = 0.010
    assert decisions(v)["specific"] and not decisions(v)["useful"]


@pytest.mark.skipif(
    not (SUMMARY.resolve().parents[2] / "rung2_gpu/runs/pilot40/data/train.bin").is_file(),
    reason="requires local training cache under rung2_gpu/runs/",
)
def test_archived_age_estimates_and_within_start_pairing():
    expected = json.loads(SUMMARY.read_text())
    actual = summarize()
    assert (
        expected["shrinks"] == actual["shrinks"]
        and expected["reversal"] == actual["reversal"]
    )
    for step in ("240", "960", "change"):
        for key, r in actual[step]["average"].items():
            for d in ("code", "eng", "both"):
                a = np.array(r[d]["seeds"])
                b = np.array([expected[step][site][key][d]["seeds"] for site in OTHER])
                np.testing.assert_allclose(a, b.mean(0), atol=1e-12)
                assert r[d]["avg"] == pytest.approx(
                    expected[step]["average"][key][d]["avg"], abs=1e-10
                )
                if step == "change":
                    np.testing.assert_allclose(
                        a,
                        np.subtract(
                            expected["240"]["average"][key][d]["seeds"],
                            expected["960"]["average"][key][d]["seeds"],
                        ),
                        atol=1e-12,
                    )


def test_archived_checkpoint_roundtrip():
    from paper.archive_probes.repair_age import load_checkpoint, metrics
    from paper.archive_probes.repair_probe import config
    from paper.archive_probes.reuse_probe import HERE, predict

    if not (SAVED / f"{FRESH[0]}_960.pt").exists():
        pytest.skip("Optional checkpoint cache not present")
    panel = config(True)[2]()[1]
    dev = torch.tensor(panel["code"][:8], dtype=torch.long)
    with torch.no_grad():
        for i, seed in enumerate(FRESH):
            for step, prefix, n in [(STEPS, "repair_new", 2), (END, "repair_age", 4)]:
                model = load_checkpoint(seed, step)
                assert not model.training and not any(
                    p.requires_grad for p in model.parameters()
                )
                data = json.loads((HERE / f"{prefix}_{i % n}.json").read_text())
                expected = data["runs"][str(seed)]["teacher"]["scores"]["intact"][
                    "loss"
                ][:8]
                logits = predict(model, dev)
                np.testing.assert_allclose(
                    metrics(logits, dev, logits)["loss"], expected, atol=1e-6
                )
