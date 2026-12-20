"""Measure label adaptation on different past slices of the same training stream."""

import json
import math
import sys
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from paper.archive_probes.depth_probe import cut
from paper.archive_probes.repair_age import END, OTHER, load_checkpoint, stream
from paper.archive_probes.repair_probe import FRESH, STEPS_REPAIR, config, fit
from paper.archive_probes.reuse_probe import HERE, STEPS, digest, predict
from paper.archive_probes.steer_probe import CUTS, recipients

PLAN = HERE / "REPLAY_DESIGN.md"
BLOCKS = {STEPS: (64, STEPS), END: (64, STEPS, END)}
ARMS = ("labels", "ordinary")


def block(x, step, end):
    if end not in BLOCKS[step] or end > step or len(x) < step:
        raise ValueError("Invalid replay interval")
    return x[end - STEPS_REPAIR : end]


def originals(i):
    # The first block at 240 and 960 was evaluated in two different archives.
    return [
        HERE / f"{name}.json"
        for name in (
            f"repair_age_{i}",
            f"repair_new_{i % 2}",
            f"repair_new_intact_{i % 2}",
        )
    ]


@torch.no_grad()
def score(model, x, mode):
    losses = []
    with cut(recipients(model), CUTS[mode]):
        for batch in x.split(8):
            z = predict(model, batch)
            y = batch[:, 1:]
            nll = cross_entropy(
                z.flatten(0, 1), y.reshape(-1), reduction="none"
            ).reshape_as(y)
            losses.extend((nll.double().mean(1) / math.log(2)).tolist())
    assert len(losses) == len(x) and np.isfinite(losses).all()
    return losses


@torch.no_grad()
def verify_off(model, teacher, site, x):
    for mode in (site, "both"):
        with cut(recipients(model), CUTS[mode]), cut(recipients(teacher), CUTS[mode]):
            assert torch.equal(predict(model, x), predict(teacher, x))


def worker(i):
    assert i in range(4)
    torch.set_num_threads(1)
    pool, panel = config(True)[2]()
    dev = torch.tensor(np.concatenate([panel["code"], panel["eng"]]), dtype=torch.long)
    sources = originals(i)
    late, early, _ = [json.loads(p.read_text()) for p in sources]
    sig = {
        "worker": i,
        "torch": str(torch.__version__),
        "plan": digest(PLAN.read_bytes()),
        "sources": {p.name: digest(p.read_bytes()) for p in sources},
        "pool": digest(pool),
        "data": {k: digest(x) for k, x in panel.items()},
    }
    for key in ("torch", "pool", "data"):
        assert sig[key] == late[key] == early[key]
    path = HERE / f"replay_{i}.json"
    out = json.loads(path.read_text()) if path.exists() else {**sig, "runs": {}}
    assert all(out[k] == v for k, v in sig.items())
    for seed in FRESH[i::4]:
        x = stream(pool, seed)
        t = late["runs"][str(seed)]["teacher"]
        assert (
            digest(x.numpy()) == t["batches"]
            and digest(x[:64].numpy()) == t["repair_batches"]
        )
        group = out["runs"].setdefault(str(seed), {})
        for step in (END, STEPS):
            if str(step) in group:
                continue
            teacher = load_checkpoint(seed, step)
            ref = (late if step == END else early)["runs"][str(seed)]["teacher"]
            assert digest(x[:step].numpy()) == ref["batches"]
            for mode in ("intact", "early", "late"):
                assert score(teacher, dev, mode) == ref["scores"][mode]["loss"]
            print(seed, step, "verified", flush=True)
            data = {}
            for end in BLOCKS[step]:
                b = block(x, step, end)
                record = {
                    "batch_sha": digest(b.numpy()),
                    "before": {
                        m: score(teacher, b.flatten(0, 1), m)
                        for m in ("intact", "early", "late")
                    },
                }
                data[str(end)] = record
                if end == 64:
                    continue
                for site, other in OTHER.items():
                    for arm in ARMS:
                        start = time.monotonic()
                        adapted, hist = fit(
                            teacher,
                            b,
                            [None] * STEPS_REPAIR,
                            site,
                            "labels",
                            intact=arm == "ordinary",
                        )
                        verify_off(adapted, teacher, site, dev[:8])
                        scores = {
                            mode: score(adapted, dev, mode)
                            for mode in (other, "intact")
                        }
                        elapsed = time.monotonic() - start
                        record[site + "_" + arm] = {
                            "train": hist,
                            "scores": scores,
                            "seconds": elapsed,
                        }
                        print(seed, step, end, site, arm, round(elapsed, 1), flush=True)
            group[str(step)] = data
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, allow_nan=False) + "\n")
            tmp.replace(path)


if __name__ == "__main__":
    worker(int(sys.argv[1]))
