"""Train matched models with selective source gradients or gate regularization."""

import json
import math
import sys
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from paper.archive_probes.depth_probe import cut
from paper.archive_probes.reuse_probe import (
    BATCH,
    CFG,
    HERE,
    STEPS,
    digest,
    draw,
    inputs,
    make,
    predict,
)
from rung15.test_muon_ablation import MuonAdamW

PLAN = HERE / "STEER_DESIGN.md"
SEEDS = (3163, 3229, 3301, 3373, 3449, 3517, 3581, 3659)
ARMS = ("full", "neither", "return_early", "return_late", "favor_early", "favor_late")
BLOCKS = {
    "full": (),
    "neither": (1, 2),
    "return_early": (2,),
    "return_late": (1,),
    "favor_early": (),
    "favor_late": (),
}
COST = {"favor_early": 2, "favor_late": 1}
CUTS = {"intact": (), "early": (1,), "late": (2,), "both": (1, 2)}


def recipients(model):
    assert model.block_types == ["kda", "kda", "mla", "kda"] and not model.detach_v0
    return [model.blocks[i] for i in (0, 1, 3)]


def detach_source(fn):
    def forward(*args, **kw):
        kw["v0"] = kw["v0"].detach()
        return fn(*args, **kw)

    return forward


@contextmanager
def route(model, arm):
    blocks = recipients(model)
    with ExitStack() as stack:
        for i in BLOCKS[arm]:
            b = blocks[i]
            stack.enter_context(
                patch.object(b, "forward_parallel", detach_source(b.forward_parallel))
            )
        yield


@contextmanager
def gate_energy(model):
    captured = {}

    def track(i, fn):
        def gate(h):
            out = fn(h)
            assert i not in captured
            captured[i] = out.square().mean()
            return out

        return gate

    with ExitStack() as stack:
        for i, b in enumerate(recipients(model)[1:], 1):
            stack.enter_context(patch.object(b, "value_gate", track(i, b.value_gate)))
        yield captured
        assert set(captured) == {1, 2}


def objective(model, b, arm):
    with gate_energy(model) as g:
        z = predict(model, b)
        nll = cross_entropy(
            z.flatten(0, 1), b[:, 1:].reshape(-1), reduction="none"
        ).mean()
    total = nll + 0.1 * g[COST[arm]] if arm in COST else nll
    return total, nll, g


@torch.inference_mode()
def evaluate(model, dev):
    model.eval()
    out = {k: {"loss": [], "accuracy": [], "flips": [], "gate": []} for k in CUTS}
    for b in dev.split(8):
        for name, ids in CUTS.items():
            with cut(recipients(model), ids), gate_energy(model) as g:
                z = predict(model, b)
            logits = z.flatten(0, 1)
            nll = cross_entropy(logits, b[:, 1:].reshape(-1), reduction="none")
            score = nll.view(len(b), -1).double().mean(1) / math.log(2)
            assert torch.isfinite(score).all()
            choices = z.argmax(-1)
            if name == "intact":
                ref = choices
            row = out[name]
            row["loss"].extend(score.tolist())
            row["accuracy"].extend((choices == b[:, 1:]).double().mean(1).tolist())
            row["flips"].extend((choices != ref).double().mean(1).tolist())
            row["gate"].append([g[i].item() for i in (1, 2)])
    return out


def train(arm, seed, x, dev, sha, first):
    start = time.monotonic()
    model, init = make("signed", seed)
    assert init == sha
    opt = MuonAdamW(model, muon_lr=0.015, adam_lr=0.002)
    history = []
    with route(model, arm):
        with torch.no_grad():
            assert torch.equal(first, predict(model, x[0]))
        for step, b in enumerate(x, 1):
            opt.set_lr_scale(
                min(1.0, step / 32)
                * (0.25 + 0.375 * (1 + math.cos(math.pi * step / STEPS)))
            )
            opt.zero_grad(set_to_none=True)
            total, nll, g = objective(model, b, arm)
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            history.append([nll.item(), norm.item(), g[1].item(), g[2].item()])
    scores = evaluate(model, dev)
    return {
        "init": init,
        "batches": digest(x.numpy()),
        "params": sum(p.numel() for p in model.parameters()),
        "train": history,
        "scores": scores,
        "seconds": time.monotonic() - start,
    }


def study(repeat):
    if repeat:
        from paper.archive_probes.steady_probe import setup

        return (
            "steer_repeat",
            HERE / "STEER_REPEAT.md",
            (3733, 3803, 3877, 3947, 4019, 4091, 4159, 4231),
            ("full", "favor_early", "favor_late"),
            setup,
            1,
        )
    return ("steer", PLAN, SEEDS, ARMS, inputs, 3)


def run(worker, repeat=False):
    assert worker in (0, 1)
    prefix, plan, seeds, arms, load, threads = study(repeat)
    torch.set_num_threads(threads)
    path = HERE / f"{prefix}_{worker}.json"
    pool, panel = load()
    dev = torch.tensor(np.concatenate([panel["code"], panel["eng"]]), dtype=torch.long)
    sig = {
        "worker": worker,
        "plan": digest(plan.read_bytes()),
        "torch": str(torch.__version__),
        "cfg": CFG,
        "steps": STEPS,
        "batch": BATCH,
        "pool": digest(pool),
        "data": {k: digest(x) for k, x in panel.items()},
    }
    result = json.loads(path.read_text()) if path.exists() else dict(**sig, runs={})
    assert all(result[k] == v for k, v in sig.items())
    for seed in seeds[worker::2]:
        group = result["runs"].setdefault(str(seed), {})
        x = draw(pool, seed)
        m, sha = make("signed", seed)
        with torch.no_grad():
            first = predict(m, x[0])
        for arm in arms:
            if arm in group:
                continue
            row = train(arm, seed, x, dev, sha, first)
            group[arm] = row
            assert row["train"][0] == group["full"]["train"][0]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
            tmp.replace(path)
            print(seed, arm, round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), "--repeat" in sys.argv)
