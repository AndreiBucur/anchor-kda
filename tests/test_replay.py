"""Checks of past-only slicing, scoring, paired effects and study conclusions."""

import json

import numpy as np
import pytest
import torch

from paper.archive_probes.repair_age import metrics
from paper.archive_probes.replay_probe import block, score
from paper.archive_probes.replay_results import SUMMARY, decide, effects, summarize
from paper.archive_probes.reuse_probe import make, predict


def test_replay_preserves_order_and_never_uses_future_batches():
    x = torch.arange(960 * 2 * 129).reshape(960, 2, 129)
    for step in (240, 960):
        for end in (64, 240, step):
            b = block(x, step, end)
            assert b.shape == (64, 2, 129)
            assert torch.equal(b[0], x[end - 64]) and torch.equal(b[-1], x[end - 1])
            assert torch.equal(
                b.flatten(0, 1), x.flatten(0, 1)[2 * (end - 64) : 2 * end]
            )
    with pytest.raises(ValueError):
        block(x, 240, 960)
    with pytest.raises(ValueError):
        block(x[:239], 240, 240)


def test_scoring_flattened_examples_matches_original():
    model, _ = make("signed", 4327)
    model.requires_grad_(False).eval()
    x = torch.arange(240 * 2 * 129).reshape(240, 2, 129) % 256
    b = block(x, 240, 240).flatten(0, 1)
    actual = score(model, b, "intact")
    assert len(actual) == 128
    for j in (0, 120):
        dev = b[j : j + 8]
        z = predict(model, dev)
        assert actual[j : j + 8] == metrics(z, dev, z)["loss"]


def test_general_improvement_is_not_specific():
    early = effects((4, 3), (3.8, 2.9), (3.9, 2.8))
    late = effects((4, 3), (3.6, 2.7), (3.7, 2.6))
    assert late["saving"] > early["saving"]
    assert late["interaction"] == pytest.approx(early["interaction"])
    assert late["practice"] == pytest.approx(early["practice"])
    assert late["residual"] == pytest.approx(0.6)
    assert late["restored"] == pytest.approx(-0.1)


@pytest.mark.skipif(
    not (SUMMARY.resolve().parents[2] / "rung2_gpu/runs/pilot40/data/train.bin").is_file(),
    reason="requires local training cache under rung2_gpu/runs/",
)
def test_archived_replay():
    out = summarize()
    saved = json.loads(SUMMARY.read_text())
    assert out["decisions"] == decide(saved) == saved["decisions"]
    old = json.loads((SUMMARY.parent / "repair_age_summary.json").read_text())
    for step in ("240", "960"):
        for key, prior_key in [
            ("saving", "labels"),
            ("ordinary", "ordinary"),
            ("practice", "practice"),
            ("residual", "label_residual"),
            ("cost", "label_cost"),
        ]:
            np.testing.assert_allclose(
                out[step + "_64"]["average"][key]["both"]["seeds"],
                old[step]["average"][prior_key]["both"]["seeds"],
                atol=1e-12,
            )
    for key in ("recent", "earlier", "fixed", "fade"):
        for metric, r in out[key]["average"].items():
            for d in ("code", "eng", "both"):
                np.testing.assert_allclose(
                    r[d]["seeds"], saved[key]["average"][metric][d]["seeds"], atol=1e-12
                )

    def vector(source, metric):
        return np.array(out[source]["average"][metric]["both"]["seeds"])

    np.testing.assert_allclose(
        vector("recent", "saving"), -vector("recent", "residual"), atol=1e-12
    )
    np.testing.assert_allclose(
        vector("fade", "saving"),
        vector("earlier", "saving") - vector("fixed", "saving"),
        atol=1e-12,
    )


def test_first_scoring_pass_allows_subsequent_adaptation():
    from unittest.mock import patch

    import rung15.sota_2026_models as kda
    from paper.archive_probes.repair_probe import fit
    from paper.archive_probes.replay_probe import verify_off

    teacher, _ = make("signed", 4327)
    teacher.requires_grad_(False).eval()
    x = torch.arange(2 * 129).reshape(2, 129) % 256
    with (
        patch.object(kda, "_KDA_MASK_CACHE", {}),
        patch("paper.archive_probes.repair_probe.STEPS_REPAIR", 1),
    ):
        score(teacher, x, "intact")
        adapted, history = fit(teacher, [x], [None], "early", "labels")
        assert len(history) == 1
        verify_off(adapted, teacher, "early", x)


def test_text_control_excludes_diagonal_and_omitted_models():
    from paper.archive_probes.replay_content import comparison

    # Asymmetric scores reveal both row-only and column-only omission errors.
    scores = [[2, 6, 9], [4, 2, 7], [3, 5, 1]]
    rows = {
        str(i): {
            "240": {
                "blocks": {
                    "64": {
                        str(j): {"loss": [x], "matches": int(i == j)}
                        for j, x in enumerate(row)
                    }
                }
            }
        }
        for i, row in enumerate(scores)
    }
    assert comparison(rows, 240, 64, [0, 1]) == {
        "own": 2,
        "peer": 5,
        "advantage": 3,
        "matches": 0,
        "total": 2,
    }
    assert comparison(rows, 240, 64, [1, 2])["advantage"] == 4.5


def test_archived_text_control():
    from paper.archive_probes.replay_content import summarize as content

    actual = content()
    saved = json.loads((SUMMARY.parent / "replay_content_summary.json").read_text())
    for k, r in actual.items():
        assert r["advantage"] == pytest.approx(saved[k]["advantage"], abs=1e-12)
        np.testing.assert_allclose(
            r["without_one"], saved[k]["without_one"], atol=1e-12
        )
