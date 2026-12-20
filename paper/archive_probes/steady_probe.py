"""Fresh starts for the fixed 0.75 hypothesis, using the earlier clipping panel."""

import json
import sys

import numpy as np
import torch

from paper.archive_probes.reuse_probe import BATCH, CFG, HERE, STEPS, digest, draw, fit, make, predict
from paper.archive_probes.route_data import panel
from paper.archive_probes.transfer_probe import data

PLAN = HERE / "STEADY_DESIGN.md"
SEEDS = (2609, 2683, 2741, 2819, 2887, 2963, 3011, 3083)
ARMS = ("base", "signed", "steady")


def setup():
    pool = data()[0]
    dev = panel("clip")
    train = pool.tobytes()
    windows = {x.tobytes() for rows in dev.values() for x in rows}
    assert len(windows) == 512 and not any(w in train for w in windows)
    return pool, dev


def run(worker):
    assert worker in (0, 1)
    torch.set_num_threads(3)
    path = HERE / f"steady_{worker}.json"
    pool, dev = setup()
    sig = {
        "torch": str(torch.__version__),
        "plan": digest(PLAN.read_bytes()),
        "cfg": CFG,
        "train": digest(pool),
        "data": {d: digest(v) for d, v in dev.items()},
        "worker": worker,
        "steps": STEPS,
        "batch": BATCH,
    }
    out = json.loads(path.read_text()) if path.exists() else dict(**sig, runs={})
    assert all(out[k] == v for k, v in sig.items())
    xdev = torch.tensor(np.concatenate([dev["code"], dev["eng"]]), dtype=torch.long)
    for seed in SEEDS[worker::2]:
        group = out["runs"].setdefault(str(seed), {})
        x = draw(pool, seed)
        m, sha = make("base", seed)
        with torch.no_grad():
            reference = (sha, predict(m, x[0]))
        for arm in ARMS:
            if arm in group:
                continue
            row = fit(seed, arm, x, xdev, reference)
            group[arm] = row
            assert row["train"][0][0] == group["base"]["train"][0][0]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, allow_nan=False) + "\n")
            tmp.replace(path)
            print(seed, arm, round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
