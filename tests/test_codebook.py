"""Mechanism checks separate from the training comparisons."""

import torch

from paper.archive_probes.codebook_probe import factory, table_for
from paper.archive_probes.local_probe import simplify
from paper.archive_probes.reuse_probe import intervene, make, predict

X = torch.arange(258).view(2, 129) % 256


def open_gates(m):
    with torch.no_grad():
        for i in (1, 3):
            m.blocks[i].gates_proj_v0.bias.fill_(1)
    return m


def test_frozen_table_matches_the_current_copy_and_stays_fixed():
    initial, _ = make("signed", 2039)
    live = open_gates(simplify(initial, "current"))
    fixed = open_gates(factory("frozen", 2039)[0])
    table = fixed.copy_table.clone()
    assert table.shape == (256, 4, 24)
    assert torch.unique(table.flatten(1), dim=0).shape[0] == 256
    assert not table.requires_grad and "copy_table" in dict(fixed.named_buffers())
    with torch.no_grad():
        torch.testing.assert_close(
            predict(fixed, X), predict(live, X), rtol=1e-5, atol=1e-6
        )
        fixed.blocks[0].conv_b.add_(0.1)
        assert not torch.equal(table_for(fixed), table)
        assert torch.equal(fixed.copy_table, table)


def test_constant_has_matched_energy_and_only_changes_the_copy():
    a, b = [open_gates(factory(k, 2039)[0]) for k in ("frozen", "shared")]
    assert b.copy_table.shape == (1, 4, 24)
    torch.testing.assert_close(
        a.copy_table.square().sum(-1).mean(0), b.copy_table[0].square().sum(-1)
    )
    with torch.no_grad():
        assert not torch.equal(predict(a, X), predict(b, X))
        with intervene(a.blocks[0], 0), intervene(b.blocks[0], 0):
            assert torch.equal(predict(a, X), predict(b, X))
        altered = X.clone()
        altered[:, 72:] = 0
        assert torch.equal(predict(a, X)[:, :72], predict(a, altered)[:, :72])


def test_blocking_changes_gradient_only():
    live = open_gates(simplify(make("signed", 2039)[0], "current"))
    blocked = open_gates(factory("blocked", 2039)[0])
    a, b = predict(live, X), predict(blocked, X)
    assert torch.equal(a, b)
    for z in (a, b):
        z.square().mean().backward()
    g = [m.blocks[0].qkv_proj.weight.grad for m in (live, blocked)]
    assert not torch.equal(*g) and g[1].norm() > 0
    assert torch.equal(
        live.blocks[3].gates_proj_v0.weight.grad,
        blocked.blocks[3].gates_proj_v0.weight.grad,
    )


def test_saved_comparisons():
    import json

    from paper.archive_probes.codebook_results import summarize
    from paper.archive_probes.reuse_probe import HERE

    for second, filename in enumerate(("codebook_summary.json", "codebook_check.json")):
        recorded = json.loads((HERE / filename).read_text())
        result = summarize(bool(second))
        assert list(result.pop("seeds")) == recorded.pop("seeds")
        for arm in ("blocked", "current"):
            assert result[arm]["passes"] == recorded[arm]["passes"]
            for key in ("cost", "penalty", "benefit"):
                for stat in ("lo", "avg", "hi"):
                    assert (
                        abs(
                            result[arm][key]["both"][stat]
                            - recorded[arm][key]["both"][stat]
                        )
                        < 1e-10
                    )
