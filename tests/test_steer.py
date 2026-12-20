"""Mechanism and audit tests for selectively steering a reused value."""

import json

import pytest
import torch

from paper.archive_probes.depth_probe import cut
from paper.archive_probes.reuse_probe import HERE, make, predict
from paper.archive_probes.steer_probe import (
    ARMS,
    COST,
    SEEDS,
    gate_energy,
    objective,
    recipients,
    route,
)

X = torch.arange(258).view(2, 129) % 256


def opened():
    m, _ = make("signed", SEEDS[0])
    with torch.no_grad():
        for i, b in enumerate(recipients(m)[1:], 1):
            b.gates_proj_v0.bias.fill_(0.23 * i)
    return m


def test_forward_identity_and_gradient_additivity():
    m = opened()
    grads = {}
    ref = predict(m, X).detach()
    for arm in ARMS:
        m.zero_grad(set_to_none=True)
        with route(m, arm):
            z = predict(m, X)
            torch.testing.assert_close(z, ref, rtol=0, atol=0)
            z.square().mean().backward()
        grads[arm] = m.blocks[0].qkv_proj.weight.grad.clone()
        assert all(b.gates_proj_v0.weight.grad.norm() > 0 for b in recipients(m)[1:])
    for name in ("return_early", "return_late"):
        assert not torch.equal(grads[name], grads["neither"])
    torch.testing.assert_close(
        grads["return_early"] + grads["return_late"],
        grads["full"] + grads["neither"],
        atol=2e-7,
        rtol=1e-4,
    )
    for name in COST:
        assert torch.equal(grads[name], grads["full"])


def test_selective_stop_matches_native_detach():
    a = opened()
    b = opened()
    b.detach_v0 = True
    with route(a, "neither"):
        predict(a, X).square().mean().backward()
    predict(b, X).square().mean().backward()
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        if p.grad is not None or q.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


def test_penalty_targets_opposite_recipient():
    m = opened()
    for name, i in [("favor_early", 2), ("favor_late", 1)]:
        total, nll, g = objective(m, X, name)
        expected = 0.1 * torch.tanh(torch.tensor(0.23 * i)).square()
        torch.testing.assert_close(total - nll, expected, rtol=1e-5, atol=5e-7)
        assert g[i].requires_grad
        grad = torch.autograd.grad(total - nll, recipients(m)[i].gates_proj_v0.bias)[0]
        assert torch.all(grad > 0)


def test_removing_each_input_is_distinct_and_causal():
    m = opened()
    outputs = []
    with torch.no_grad():
        for ids in [(), (1,), (2,), (1, 2)]:
            with cut(recipients(m), ids), gate_energy(m) as g:
                a = predict(m, X)
            assert all(v.item() > 0 for v in g.values())
            assert all(not torch.equal(z, a) for z in outputs)
            outputs.append(a)
            other = X.clone()
            other[:, 64:] = 0
            with cut(recipients(m), ids):
                assert torch.equal(a[:, :64], predict(m, other)[:, :64])
        assert torch.equal(outputs[0], predict(m, X))


@pytest.mark.skipif(
    not (HERE.resolve().parents[1] / "rung2_gpu/runs/pilot40/data/train.bin").is_file(),
    reason="requires local training cache under rung2_gpu/runs/",
)
@pytest.mark.parametrize("repeat", [False, True])
def test_recorded_decisions(repeat):
    from paper.archive_probes.steer_results import summarize

    r = summarize(repeat)
    saved = json.loads(
        (
            HERE / ("steer_repeat_summary.json" if repeat else "steer_summary.json")
        ).read_text()
    )
    for method in ("favor",) if repeat else ("return", "favor"):
        assert r[method]["decisions"] == saved[method]["decisions"]
        for k in ("early_shift", "late_shift", "early_preference", "late_preference"):
            for s in ("avg", "lo", "hi"):
                assert (
                    abs(r[method][k]["both"][s] - saved[method][k]["both"][s]) < 1e-10
                )


def test_suppression_is_distinct_from_redistribution():
    import numpy as np

    from paper.archive_probes.steer_results import compare

    def fake(e, l, both, intact):
        def repeat(x):
            return np.full((8, 2), x)

        data = {
            "intact": repeat(intact),
            "intact_accuracy": repeat(0.5),
            "both": repeat(intact + both),
            "both_penalty": repeat(both),
        }
        for name, value in (("early", e), ("late", l)):
            for metric in ("penalty", "accuracy_drop", "flips", "gate"):
                data[name + "_" + metric] = repeat(value)
        return data

    full = fake(0.01, 0.02, 0.03, 3.55)
    early = fake(0.01, 0, 0.01, 3.55)
    late = fake(0, 0.02, 0.02, 3.55)
    flags = compare(early, late, full)["decisions"]
    assert flags["joint_reversal"]
    assert not flags["joint_transfer"]
    assert flags["early_robust"]
    poor = fake(0.04, 0, 0.01, 3.575)
    flags = compare(poor, late, full)["decisions"]
    assert flags["preference"] and flags["shift"]
    assert not flags["joint"] and not flags["early_robust"]


def test_restricted_control_subtracts_shared_improvement():
    import numpy as np

    from paper.archive_probes.steer_results import restricted_control

    def fake(loss):
        return {name: np.full((8, 2), loss) for name in ("early", "late", "both")}

    v = {"full": fake(3.0), "favor_early": fake(2.0), "favor_late": fake(2.0)}
    v["favor_late"]["early"][2:] -= 0.25
    v["favor_early"]["late"][:2] -= 0.25
    result = restricted_control(v)
    assert result["early"]["adaptation"]
    assert not result["early"]["selective_adaptation"]
    assert result["late"]["selective_adaptation"]
