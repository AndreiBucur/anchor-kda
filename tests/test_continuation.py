import numpy as np
import pytest
import torch

from experiments.evaluate import contexts, labels
from experiments.gradient_controls import gradient_split, switch
from experiments.training import PRESETS, MemmapTokenStream, matched_model, train


@pytest.mark.parametrize("mode", ["direction", "strength"])
def test_split(mode):
    raw = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    ordinary = torch.tensor([2.0, -3.0, 1.0])
    direct = torch.tensor([4.0, 1.0, -2.0])
    shortcut = gradient_split(raw, mode)
    ((raw * ordinary).sum() + (shortcut * direct).sum()).backward()
    total = ordinary + direct
    want = (
        total * ordinary.norm() / total.norm()
        if mode == "direction"
        else ordinary * total.norm() / ordinary.norm()
    )
    torch.testing.assert_close(raw.grad, want)


def test_controlled_gradients():
    x = torch.arange(32)[None, :]
    grads = {}
    for mode in ("off", "on", "direction", "strength"):
        m = matched_model("detached", 42, PRESETS["dryrun"], True)[0]
        for b in m.blocks:
            if hasattr(b, "gates_proj_v0"):
                with torch.no_grad():
                    b.gates_proj_v0.bias.fill_(0.25)
        stats = []
        switch(m, mode, stats)
        out = m.forward_sequence(x)[0]
        if mode == "off":
            reference = out.detach()
        torch.testing.assert_close(out, reference, atol=0, rtol=0)
        out.square().sum().backward()
        grads[mode] = m.blocks[0].qkv_proj.weight.grad
        if mode in ("direction", "strength"):
            assert len(stats) == 1
            a, b, c = stats[0]
            assert c == pytest.approx(a if mode == "direction" else b)
    assert not torch.equal(grads["on"], grads["off"])


def test_donors_and_labels():
    docs = np.repeat(np.arange(4)[:, None] + 1, 4097, axis=1)
    docs[:, 3072:] = 10
    docs[:, -512] = docs[:, 0]
    docs[:, -511] = docs[:, 0]
    order, group = contexts(docs)
    for i, seq in enumerate(group["real"]):
        assert seq[0] == order[i] + 1
        assert len({seq[0], group["donor1"][i, 0], group["donor2"][i, 0]}) == 3
        assert all(np.array_equal(a[i, -1025:], seq[-1025:]) for a in group.values())
    mask = labels(group, 99)
    assert mask[:, 0].all() and not mask[:, 1:].any()


def test_branch_preserves_source(tmp_path):
    import os

    stream = MemmapTokenStream(None, 4096)
    train("B02", tmp_path, stream, 4096, True, stop=1)
    branch = tmp_path / "probe"
    (branch / "B02").mkdir(parents=True)
    os.link(tmp_path / "B02/resume.pt", branch / "B02/resume.pt")
    train("B02", tmp_path, stream, 4096, True, stop=4, resume=True, snapshots=(3,))
    train("B02", branch, stream, 4096, True, stop=4, resume=True, branch="off")
    for p, s in [
        (branch / "B02/resume.pt", 1),
        (tmp_path / "B02/resume.pt", 4),
        (tmp_path / "B02/snapshot3.pt", 3),
    ]:
        assert torch.load(p, weights_only=True)["step"] == s


def test_nonnegative_gates_open_without_changing_initial_output():
    h = torch.randn(1, 8, 128)
    for name in ("signed", "half_tanh", "rectified"):
        m, _, _ = matched_model(name, 42, PRESETS["dryrun"], True)
        b = next(b for b in m.blocks if getattr(b, "use_gated_v0", False))
        v = b.value_gate(h)
        assert v.abs().max().item() == 0
        v.sum().backward()
        assert torch.all(b.gates_proj_v0.bias.grad == 8)
        with torch.no_grad():
            b.gates_proj_v0.bias.fill_(-0.5)
            if name == "signed":
                assert torch.all(b.value_gate(h) < 0)
            else:
                assert torch.all(b.value_gate(h) == 0)


def test_repeated_switches_remove_hooks():
    model = matched_model("detached", 42, PRESETS["dryrun"], True)[0]
    stats = []
    for mode in ("direction", "off", "strength", "on", "direction", "direction"):
        stats.clear()
        switch(model, mode, stats)
        model(torch.arange(32)[None, :])[0].sum().backward()
        assert len(stats) == int(mode in ("direction", "strength"))


@pytest.mark.parametrize("mode,dims", [("per_token", (1, 3)), ("per_head", (2, 3))])
def test_group_norms(mode, dims):
    x = torch.zeros(8, 3, 7, 5, requires_grad=True)
    u, d = torch.randn_like(x), torch.randn_like(x)
    d[0] *= 10  # A larger shortcut in one example must not rescale its neighbors.
    (x * u + gradient_split(x, mode) * d).sum().backward()
    torch.testing.assert_close(x.grad.norm(p=2, dim=dims), u.norm(p=2, dim=dims))
    unit = torch.nn.functional.normalize
    torch.testing.assert_close(unit(x.grad, dim=dims), unit(u + d, dim=dims))


def test_external_resume_preserves_saved_digest_and_checks_batch(tmp_path):
    stream = MemmapTokenStream(None, 4096)
    train("D03", tmp_path, stream, 4096, True, stop=1, snapshots=(1,))
    path = tmp_path / "D03/snapshot1.pt"
    ck = torch.load(path, weights_only=True)
    assert (tmp_path / "D03/resume.pt").exists()
    ck["shared_sha256"] = "b" * 64
    torch.save(ck, path)
    out = tmp_path / "restart"
    out.mkdir()
    with pytest.warns(RuntimeWarning, match="initialization"):
        train("D03", out, stream, 4096, True, resume=True, checkpoint=path)
    assert torch.load(out / "D03/resume.pt", weights_only=True)["shared_sha256"] == "b" * 64
    ck["batch_sha256"] = "a" * 64
    torch.save(ck, path)
    out = tmp_path / "invalid"
    out.mkdir()
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match="stream mismatch"):
        train("D03", out, stream, 4096, True, resume=True, checkpoint=path)
    assert not (out / "D03").exists()


def test_parent_and_branch_match(tmp_path):
    import json
    from experiments.training import compare_control

    stream = MemmapTokenStream(None, 4096)
    train("D01", tmp_path, stream, 4096, True, stop=4, snapshots=(1,))
    rows = (tmp_path / "D01/progress.jsonl").read_text().splitlines()
    control = {r["step"]: r for r in map(json.loads, rows)}
    root = tmp_path / "switched"
    root.mkdir()
    train(
        "D01",
        root,
        stream,
        4096,
        True,
        stop=4,
        resume=True,
        branch="direction",
        control=control,
        checkpoint=tmp_path / "D01/snapshot1.pt",
        expected_step=1,
    )
    assert not (root / "D01/resume.pt").exists()
    for change in (dict(loss=1000), dict(batch_sha256="bad")):
        with pytest.raises(ValueError):
            compare_control(control[2] | change, control[2], first=True)


def test_custom_data_opt_in(tmp_path):
    from experiments.train import verify_inputs

    for folder in ("data", "hold200"):
        (tmp_path / folder).mkdir()
    for file in ("data/train.bin", "hold200/code.npz", "hold200/eng.npz"):
        (tmp_path / file).write_bytes(file.encode())
    ref = {"train_bin_sha256": "wrong"}
    with pytest.raises(ValueError, match="differ"):
        verify_inputs(tmp_path, ref, False)
    with pytest.warns(RuntimeWarning):
        actual = verify_inputs(tmp_path, ref, True)
    assert actual["paper_data_match"] is False
    assert verify_inputs(tmp_path, actual, False)["paper_data_match"] is True


def test_all_matched_arms_and_steps():
    from experiments.training import plan, RECIPE

    arms = plan()
    assert len(arms) == 18 and set(a[2] for a in arms.values()) == {200}
    assert arms["C03"] == ("convex", 2026, 200)
    assert arms["T03"] == ("half_tanh", 2026, 200)
    assert {2441, 4882, *RECIPE["thorough"]} <= set(RECIPE["evaluation_steps"])


def test_weight_only_restart_rejected_before_stream_or_output(tmp_path, monkeypatch):
    stream = MemmapTokenStream(None, 4096)
    train("B02", tmp_path, stream, 4096, True, stop=2)
    root = tmp_path / "restart"
    root.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(stream, "sample_batch", lambda *_: pytest.fail("Replayed training data"))
        with pytest.raises(ValueError, match="full training checkpoint"):
            path = tmp_path / "B02/step1.pt"
            train("B02", root, stream, 4096, True, resume=True, checkpoint=path)
    assert not (root / "B02").exists()
    resume = tmp_path / "B02/resume.pt"
    train("B02", root, stream, 4096, True, resume=True, checkpoint=resume)
    assert (root / "B02/resume.pt").is_file()
