"""Form a current-token-only copy, independently restrict where it is read."""

import json
import sys

import numpy as np
import torch
from torch.nn.functional import silu

from paper.archive_probes.reuse_probe import (
    BATCH,
    CFG,
    HERE,
    SEEDS,
    STEPS,
    digest,
    draw,
    fit,
    inputs,
    make,
    predict,
)

PLAN = HERE / "LOCAL_DESIGN.md"
ARMS = ("current", "late", "current_late")


def simplify(model, kind):
    if kind not in ARMS:
        raise ValueError(kind)
    if "late" in kind:
        earlier = model.blocks[1]
        assert earlier.use_gated_v0 and model.blocks[3].use_gated_v0
        earlier.use_gated_v0 = False
        del earlier.gates_proj_v0
    if "current" in kind:
        first = model.blocks[0]
        original = first.forward_parallel

        # The copy shares the exact pre-convolution projection tensor and its
        # autograd graph with the ordinary block. No second projection or table.
        def forward(*args, **kwargs):
            captures = []
            hook = first.qkv_proj.register_forward_hook(
                lambda m, x, z: captures.append(z)
            )
            try:
                hidden, state, raw = original(*args, **kwargs)
            finally:
                hook.remove()
            (z,) = captures
            d = first.v_total
            cur = silu(z[..., -d:] * first.conv_w[-d:, 3] + first.conv_b[-d:])
            source = cur.view(*z.shape[:2], first.n_heads, first.d_v).transpose(1, 2)
            assert source.shape == raw.shape
            return hidden, state, source

        first.forward_parallel = forward
    return model


def condition(second):
    if second:
        from paper.archive_probes.steady_probe import SEEDS as fresh
        from paper.archive_probes.steady_probe import setup

        return (
            "current",
            "steady",
            fresh,
            ("current",),
            HERE / "CURRENT_CHECK.md",
            setup,
        )
    return ("local", "reuse", SEEDS, ARMS, PLAN, inputs)


def run(worker, second=False):
    name, source, seeds, arms, plan, load = condition(second)
    assert worker in (0, 1)
    torch.set_num_threads(3)
    path = HERE / f"{name}_{worker}.json"
    ctrl = HERE / f"{source}_{worker}.json"
    prior = json.loads(ctrl.read_text())
    pool, dev = load()
    sig = {
        "torch": str(torch.__version__),
        "plan": digest(plan.read_bytes()),
        "cfg": CFG,
        "train": digest(pool),
        "data": {d: digest(v) for d, v in dev.items()},
        "worker": worker,
        "steps": STEPS,
        "batch": BATCH,
    }
    assert all(prior[k] == v for k, v in sig.items() if k != "plan")
    sig["reference"] = digest(ctrl.read_bytes())
    out = json.loads(path.read_text()) if path.exists() else dict(**sig, runs={})
    assert all(out[k] == v for k, v in sig.items())
    xdev = torch.tensor(np.concatenate([dev["code"], dev["eng"]]), dtype=torch.long)
    for seed in seeds[worker::2]:
        group = out["runs"].setdefault(str(seed), {})
        x = draw(pool, seed)
        m, sha = make("base", seed)
        control = prior["runs"][str(seed)]["signed"]
        assert sha == control["init"] and digest(x.numpy()) == control["batches"]
        with torch.no_grad():
            reference = (sha, predict(m, x[0]))
        for arm in arms:
            if arm in group:
                continue

            def factory(name, start, arm=arm):
                model, init = make(name, start)
                return simplify(model, arm), init

            row = fit(seed, "signed", x, xdev, reference, model_factory=factory)
            assert row["train"][0][0] == control["train"][0][0]
            group[arm] = row
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, allow_nan=False) + "\n")
            tmp.replace(path)
            print(seed, arm, round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), "--second" in sys.argv)
