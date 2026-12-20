"""Matched label adaptation with both inputs present, on exact teacher replays."""

import json
import sys
import time

import numpy as np
import torch

from paper.archive_probes.repair_probe import SITE, STEPS_REPAIR, config, fit, score, teacher_fit
from paper.archive_probes.repair_results import OTHER
from paper.archive_probes.reuse_probe import HERE, digest, draw
from paper.archive_probes.steer_probe import CUTS
from paper.archive_probes.steer_results import by_start

PLAN = HERE / "REPAIR_PRACTICE.md"


def run(worker, repeat):
    assert worker in (0, 1)
    name, seeds, load, threads = config(repeat)
    torch.set_num_threads(threads)
    path = HERE / f"{name}_intact_{worker}.json"
    pool, panel = load()
    dev = torch.tensor(np.concatenate([panel["code"], panel["eng"]]), dtype=torch.long)
    source = HERE / f"{name}_{worker}.json"
    src = json.loads(source.read_text())
    assert set(src["runs"]) == set(map(str, seeds[worker::2]))
    assert src["pool"] == digest(pool) and src["data"] == {
        k: digest(x) for k, x in panel.items()
    }
    sig = {
        "control": digest(source.read_bytes()),
        "plan": digest(PLAN.read_bytes()),
        "threads": threads,
        "torch": str(torch.__version__),
    }
    out = json.loads(path.read_text()) if path.exists() else dict(**sig, runs={})
    assert all(out[k] == v for k, v in sig.items())
    for seed in seeds[worker::2]:
        if str(seed) in out["runs"]:
            continue
        x = draw(pool, seed)
        teacher, ref = teacher_fit(seed, x, dev)
        old = src["runs"][str(seed)]["teacher"]
        assert all(ref[k] == old[k] for k in ("init", "batches", "train", "params"))
        for mode in CUTS:
            assert all(
                ref["scores"][mode][k] == old["scores"][mode][k]
                for k in ("loss", "accuracy")
            )
        group = {"teacher_seconds": ref["seconds"]}
        print(seed, "exact teacher replay", ref["seconds"], flush=True)
        for site in SITE:
            t = time.monotonic()
            model, hist = fit(
                teacher, x, [None] * STEPS_REPAIR, site, "labels", intact=True
            )
            group[site] = {
                "train": hist,
                "scores": score(teacher, model, dev, site),
                "seconds": time.monotonic() - t,
            }
            print(seed, site, group[site]["seconds"], flush=True)
        out["runs"][str(seed)] = group
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, allow_nan=False) + "\n")
        tmp.replace(path)


def summarize(repeat):
    prefix, seeds, _, threads = config(repeat)
    base, control = {}, {}
    for i in range(2):
        source = HERE / f"{prefix}_{i}.json"
        data = json.loads((HERE / f"{prefix}_intact_{i}.json").read_text())
        ref = json.loads(source.read_text())
        assert data["plan"] == digest(PLAN.read_bytes()) and data["control"] == digest(
            source.read_bytes()
        )
        assert data["torch"] == ref["torch"] and data["threads"] == threads
        assert set(data["runs"]) == set(ref["runs"]) == set(map(str, seeds[i::2]))
        base.update(ref["runs"])
        control.update(data["runs"])
    report = {"seeds": list(seeds)}
    for site, cut in OTHER.items():
        for seed in map(str, seeds):
            r = control[seed][site]
            assert len(r["train"]) == STEPS_REPAIR and np.isfinite(r["train"]).all()
            for mode in (site, "both"):
                assert r["scores"][mode] == base[seed]["teacher"]["scores"][mode]
        values = {}
        for mode, label in [(cut, "missing"), ("intact", "restored")]:

            def losses(data, key, mode=mode):
                rows = np.array(
                    [data[str(s)][key]["scores"][mode]["loss"] for s in seeds]
                )
                assert rows.shape == (8, 512) and np.isfinite(rows).all()
                return rows.reshape(8, 2, 256).mean(2)

            intact = losses(control, site)
            values[label] = intact - losses(base, site + "_labels")
            values["ordinary_" + label] = losses(base, "teacher") - intact
        values["interaction"] = values["missing"] - values["restored"]
        report[site] = {k: by_start(v) for k, v in values.items()}
    return report


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(int(sys.argv[1]), "--repeat" in sys.argv)
    else:
        for repeat in (False, True):
            name = config(repeat)[0]
            (HERE / f"{name}_practice.json").write_text(
                json.dumps(summarize(repeat), indent=2, allow_nan=False) + "\n"
            )
