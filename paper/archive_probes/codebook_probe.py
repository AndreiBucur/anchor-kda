"""Disentangle direct feedback, evolving features and a fixed byte code."""

import json
import sys

import torch
from torch.nn.functional import silu

from paper.archive_probes.local_probe import condition, simplify
from paper.archive_probes.reuse_probe import HERE, digest, make

PLAN = HERE / "CODEBOOK_DESIGN.md"
ARMS = ("frozen", "shared", "blocked")


@torch.no_grad()
def table_for(model, shared=False):
    first = model.blocks[0]
    value = first.qkv_proj(first.norm1(model.tok_emb.weight))[:, -first.v_total :]
    value = silu(
        value * first.conv_w[-first.v_total :, 3] + first.conv_b[-first.v_total :]
    )
    table = value.view(len(value), first.n_heads, first.d_v)
    if shared:
        length = table.square().sum(-1).mean(0).sqrt()
        center = table.mean(0)
        assert torch.all(center.norm(dim=-1) > 0)
        table = center * (length / center.norm(dim=-1))[:, None]
        table = table[None]
    return table.contiguous()


def factory(arm, seed):
    if arm not in ARMS:
        raise ValueError(arm)
    model, sha = make("signed", seed)
    if arm == "blocked":
        model.detach_v0 = True
        return simplify(model, "current"), sha
    model.register_buffer("copy_table", table_for(model, arm == "shared"))
    first = model.blocks[0]
    forward = model.forward_sequence
    original = first.forward_parallel
    pending = []

    def sequence(tokens, state=None, feedback=None):
        assert state is None and not pending
        pending.append(tokens)
        try:
            return forward(tokens, state=state, feedback=feedback)
        finally:
            pending.clear()

    def changed(*args, **kw):
        hidden, state, source = original(*args, **kw)
        (tokens,) = pending
        table = model.copy_table
        fixed = (
            table[tokens] if arm == "frozen" else table.expand(*tokens.shape, -1, -1)
        )
        fixed = fixed.transpose(1, 2)
        assert fixed.shape == source.shape and not fixed.requires_grad
        return hidden, state, fixed

    model.forward_sequence = sequence
    first.forward_parallel = changed
    return model, sha


def arms_for(second):
    if not second:
        return ARMS
    result = json.loads((HERE / "codebook_summary.json").read_text())
    if result["frozen"]["passes"]:
        return ARMS[:2]
    return ("blocked",) if result["blocked"]["passes"] else ()


def run(worker, second=False):
    import numpy as np

    from paper.archive_probes.reuse_probe import BATCH, CFG, STEPS, draw, fit, predict

    current, source, seeds, _, _, load = condition(second)
    arms = arms_for(second)
    assert worker in (0, 1) and arms
    torch.set_num_threads(3)
    path = HERE / f"codebook{int(second)}_{worker}.json"
    ctrl = HERE / f"{source}_{worker}.json"
    local = HERE / f"{current}_{worker}.json"
    prior = json.loads(ctrl.read_text())
    pool, dev = load()
    sig = {
        "torch": str(torch.__version__),
        "cfg": CFG,
        "train": digest(pool),
        "data": {d: digest(v) for d, v in dev.items()},
        "worker": worker,
        "steps": STEPS,
        "batch": BATCH,
    }
    assert all(prior[k] == v for k, v in sig.items())
    sig.update(
        plan=digest(PLAN.read_bytes()),
        reference=digest(ctrl.read_bytes()),
        current=digest(local.read_bytes()),
        arms=list(arms),
    )
    out = json.loads(path.read_text()) if path.exists() else dict(**sig, runs={})
    assert all(out[k] == v for k, v in sig.items())
    xdev = torch.tensor(np.concatenate([dev["code"], dev["eng"]]), dtype=torch.long)
    for seed in seeds[worker::2]:
        group = out["runs"].setdefault(str(seed), {})
        x = draw(pool, seed)
        model, sha = make("base", seed)
        control = prior["runs"][str(seed)]["signed"]
        assert sha == control["init"] and digest(x.numpy()) == control["batches"]
        with torch.no_grad():
            reference = (sha, predict(model, x[0]))
        for arm in arms:
            if arm in group:
                continue
            row = fit(
                seed,
                "signed",
                x,
                xdev,
                reference,
                model_factory=lambda name, s, arm=arm: factory(arm, s),
            )
            assert row["train"][0][0] == control["train"][0][0]
            group[arm] = row
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, allow_nan=False) + "\n")
            tmp.replace(path)
            print(seed, arm, round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), "--second" in sys.argv)
