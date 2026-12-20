import pytest
import torch
from torch.nn import functional as F

from paper.archive_probes.transfer_probe import Probe


@pytest.mark.parametrize("family", ["transformer", "gdn"])
def test_baseline_matches_original_blocks(family):
    torch.manual_seed(42)
    model = Probe(family, "base")
    ids = torch.randint(0, 256, (2, 32))
    x = model.emb(ids)
    if family == "transformer":
        x = x + model.pos[:32]
    for b in model.blocks:
        args = (b.init_state(2, x.device),) if family == "gdn" else ()
        x, _ = b.forward_parallel(x, *args)
    torch.testing.assert_close(model(ids), F.linear(model.norm(x), model.emb.weight))


@pytest.mark.parametrize("family", ["transformer", "gdn"])
def test_training_only_route(family):
    torch.manual_seed(8)
    base = Probe(family, "base")
    routed = Probe(family, "backward")
    routed.load_state_dict(base.state_dict(), strict=True)
    ids = torch.randint(0, 256, (2, 32))
    a, b = base(ids), routed(ids)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    for result in (a,b):
        result.square().mean().backward()
    def weight(block):
        return (block.qkv if family == "transformer" else block.qkv_proj).weight.grad
    assert not torch.equal(weight(base.blocks[0]), weight(routed.blocks[0]))
    torch.testing.assert_close(weight(base.blocks[-1]),weight(routed.blocks[-1]),rtol=0,atol=0)
    with torch.no_grad():
        torch.testing.assert_close(routed.eval()(ids),a,rtol=0,atol=0)


@pytest.mark.parametrize("family", ["transformer","gdn"])
def test_causality_and_same_forward_switches(family):
    torch.manual_seed(7)
    model = Probe(family,"signed")
    for gate in model.gates:
        torch.nn.init.normal_(gate.weight, std=.1)
    ids = torch.randint(0,256,(1,32))
    other = ids.clone()
    other[:,16:] = (other[:,16:]+31)%256
    reference = model(ids)
    for mode in ("detached","restore","strength","direction"):
        model.mode = mode
        logits = model(ids)
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        torch.testing.assert_close(logits[:,:16], model(other)[:,:16])


@pytest.mark.parametrize("muon", [False, True])
def test_unmodified_fork_reproduces_continuation(monkeypatch, muon):
    """Check that the branch point preserves optimizer history including Muon buffers."""
    from paper.archive_probes import transfer_probe as probe
    monkeypatch.setattr(probe, "FORK", 2)
    torch.manual_seed(19)
    batches = torch.randint(0, 256, (5, 2, 33))
    dev = {"code": batches[0], "eng": batches[1]}
    args = ("transformer", "detached", 42, batches, dev)
    original, snapshot = probe.train(*args, steps=5, muon=muon)
    branch, _ = probe.train(*args, steps=5, muon=muon, source=snapshot)
    assert original["fork_loss"] == branch["initial_loss"]
    assert original["checkpoints"]["5"] == branch["checkpoints"]["5"]


def test_paired_score_sign_and_scope():
    from paper.archive_probes.transfer_results import contrast, SEEDS
    runs = {f"gdn_{s}": {"base": {"final": 4.0}, "signed": {"final": x}}
            for s, x in zip(SEEDS, (3.5, 4.0, 4.25), strict=True)}
    assert contrast({"runs": runs}, "gdn", "signed", "base") == [0.5, 0.0, -0.25]
