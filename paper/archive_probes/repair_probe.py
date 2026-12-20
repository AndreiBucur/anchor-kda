"""Fit isolated gate and per-head value repairs to frozen small hybrids."""

import copy
import json
import math
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import cross_entropy, kl_div

from paper.archive_probes.depth_probe import cut
from paper.archive_probes.reuse_probe import BATCH, CFG, HERE, STEPS, digest, draw, make, predict
from paper.archive_probes.steer_probe import CUTS, recipients, study, train

PLAN = HERE / "REPAIR_DESIGN.md"
FRESH = (4327, 4391, 4481, 4549, 4621, 4703, 4783, 4861)
SITE = {"early": 1, "late": 2}
METHODS = ("gate", "matrix", "labels")
STEPS_REPAIR = 64


def config(repeat):
    _, _, seeds, _, load, threads = study(repeat)
    return (
        "repair_new" if repeat else "repair",
        FRESH if repeat else seeds,
        load,
        threads,
    )


def adapt(model, site, method):
    model.requires_grad_(False)
    block = recipients(model)[SITE[site]]
    if method == "gate":
        block.gates_proj_v0.requires_grad_(True)
    elif method in ("matrix", "labels"):
        block.repair = torch.nn.Parameter(
            torch.zeros(block.n_heads, block.d_v, block.d_v)
        )
        original = block.forward_parallel

        def forward(*args, **kwargs):
            v = kwargs["v0"]
            kwargs["v0"] = v + torch.matmul(v, block.repair)
            return original(*args, **kwargs)

        block.forward_parallel = forward
    else:
        raise ValueError(method)
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == (388 if method == "gate" else 2304)
    return params


def divergence(z, teacher):
    return kl_div(z.log_softmax(-1), teacher, reduction="none").sum(-1)


@torch.no_grad()
def targets(model, x):
    return [predict(model, b).softmax(-1) for b in x[:STEPS_REPAIR]]


def fit(teacher, x, soft, site, method, *, intact=False):
    model = copy.deepcopy(teacher)
    params = adapt(model, site, method)
    opt = torch.optim.AdamW(params, lr=0.003, weight_decay=0.0)
    losses = []
    cuts = () if intact else (3 - SITE[site],)
    with cut(recipients(model), cuts):
        with torch.no_grad(), cut(recipients(teacher), cuts):
            assert torch.equal(predict(teacher, x[0]), predict(model, x[0]))
        for b, p in zip(x[:STEPS_REPAIR], soft, strict=True):
            opt.zero_grad(set_to_none=True)
            z = predict(model, b)
            loss = (
                cross_entropy(z.flatten(0, 1), b[:, 1:].flatten())
                if method == "labels"
                else divergence(z, p).mean()
            )
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            losses.append(loss.item())
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, teacher.get_parameter(name))
    return model, losses


@torch.inference_mode()
def score(teacher, model, dev, site=None):
    out = {k: {"loss": [], "accuracy": [], "flips": [], "kl": []} for k in CUTS}
    for b in dev.split(8):
        original = predict(teacher, b)
        probs = original.double().softmax(-1)
        choice = original.argmax(-1)
        for k, ids in CUTS.items():
            with cut(recipients(model), ids):
                z = predict(model, b)
            if site and SITE[site] in ids:
                with cut(recipients(teacher), ids):
                    assert torch.equal(z, predict(teacher, b))
            y = b[:, 1:]
            nll = cross_entropy(
                z.flatten(0, 1), y.reshape(-1), reduction="none"
            ).reshape_as(y)
            best = z.argmax(-1)
            row = out[k]
            row["loss"].extend((nll.double().mean(1) / math.log(2)).tolist())
            row["accuracy"].extend((best == y).double().mean(1).tolist())
            row["flips"].extend((best != choice).double().mean(1).tolist())
            row["kl"].extend(
                (divergence(z.double(), probs).mean(1) / math.log(2)).tolist()
            )
    return out


def teacher_fit(seed, x, dev):
    import paper.archive_probes.steer_probe as base

    model, sha = make("signed", seed)
    with torch.no_grad():
        first = predict(model, x[0])
    # Capture the trained instance without changing the historical function.
    with patch.object(base, "make", return_value=(model, sha)):
        row = train("full", seed, x, dev, sha, first)
    model.requires_grad_(False).eval()
    return model, row


def run(worker, repeat):
    assert worker in (0, 1)
    name, seeds, load, threads = config(repeat)
    torch.set_num_threads(threads)
    path = HERE / f"{name}_{worker}.json"
    pool, panel = load()
    dev = torch.tensor(np.concatenate([panel["code"], panel["eng"]]), dtype=torch.long)
    ctrl = HERE / f"steer_{worker}.json"
    prior = json.loads(ctrl.read_text())
    sig = {
        "torch": str(torch.__version__),
        "worker": worker,
        "plan": digest(PLAN.read_bytes()),
        "cfg": CFG,
        "pool": digest(pool),
        "data": {k: digest(x) for k, x in panel.items()},
        "threads": threads,
        "batch": BATCH,
        "steps": STEPS,
        "repair_steps": STEPS_REPAIR,
        "control": None if repeat else digest(ctrl.read_bytes()),
    }
    out = json.loads(path.read_text()) if path.exists() else dict(**sig, runs={})
    assert all(out[k] == v for k, v in sig.items())
    for seed in seeds[worker::2]:
        if str(seed) in out["runs"]:
            continue
        x = draw(pool, seed)
        teacher, ref = teacher_fit(seed, x, dev)
        if not repeat:
            old = prior["runs"][str(seed)]["full"]
            assert all(
                ref[k] == old[k]
                for k in ("init", "batches", "train", "scores", "params")
            )
        print(seed, "teacher", round(ref["seconds"], 1), flush=True)
        soft = targets(teacher, x)
        t = time.monotonic()
        baseline = score(teacher, teacher, dev)
        for key in CUTS:
            assert all(
                baseline[key][s] == ref["scores"][key][s] for s in ("loss", "accuracy")
            )
        ref["scores"] = baseline
        ref["seconds"] += time.monotonic() - t
        group = {"teacher": ref}
        for site in SITE:
            for method in METHODS:
                t = time.monotonic()
                model, history = fit(teacher, x, soft, site, method)
                row = {
                    "scores": score(teacher, model, dev, site),
                    "train": history,
                    "params": sum(p.numel() for p in model.parameters()),
                    "seconds": time.monotonic() - t,
                }
                group[f"{site}_{method}"] = row
                print(seed, site, method, round(row["seconds"], 1), flush=True)
                del model
        out["runs"][str(seed)] = group
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, allow_nan=False) + "\n")
        tmp.replace(path)


if __name__ == "__main__":
    run(int(sys.argv[1]), "--repeat" in sys.argv)
