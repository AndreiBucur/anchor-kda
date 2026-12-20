"""Audit the local source and destination factorial."""

import json

import numpy as np

from paper.archive_probes.local_probe import ARMS, condition
from paper.archive_probes.reuse_data import N
from paper.archive_probes.reuse_probe import HERE, STEPS, digest
from paper.archive_probes.reuse_results import array, by_seed


def summarize(second=False):
    prefix, source, seeds, variants, plan, _ = condition(second)
    rows = {}
    for i in range(2):
        control = HERE / f"{source}_{i}.json"
        before = json.loads(control.read_text())
        after = json.loads((HERE / f"{prefix}_{i}.json").read_text())
        assert after["reference"] == digest(control.read_bytes())
        assert after["plan"] == digest(plan.read_bytes())
        assert all(
            before[k] == after[k]
            for k in ("torch", "worker", "train", "data", "cfg", "batch", "steps")
        )
        assert set(after["runs"]) == set(before["runs"]) == set(map(str, seeds[i::2]))
        for seed, arms in after["runs"].items():
            assert set(arms) == set(variants)
            ref = before["runs"][seed]["signed"]
            for name, q in arms.items():
                assert q["params"] == (520216 if "late" in name else 520604)
                assert all(q[k] == ref[k] for k in ("init", "batches", "mask"))
                assert q["train"][0][0] == ref["train"][0][0]
                assert (
                    np.shape(q["train"]) == (STEPS, 2) and np.isfinite(q["train"]).all()
                )
                assert set(q["scores"]) == set(ref["scores"])
            rows[int(seed)] = dict(arms, signed=ref, base=before["runs"][seed]["base"])

    def values(a, s="1.0"):
        return np.stack(
            [array(rows[seed][a]["scores"][s], N).mean(1) for seed in seeds]
        )

    full = values("signed")
    base = values("base")
    out = {}
    for arm in ("signed", *variants):
        v = values(arm)
        cost = by_seed(v - full)
        benefit = by_seed(base - v)
        out[arm] = {
            "intact": by_seed(v),
            "half": by_seed(values(arm, "0.5")),
            "cut": by_seed(values(arm, "0.0")),
            "penalty": by_seed(values(arm, "0.0") - v),
            "cost": cost,
            "benefit": benefit,
            "passes": cost["both"]["hi"] < 0.010 and benefit["both"]["lo"] > 0,
            "beats_full": cost["both"]["hi"] < 0,
        }
    if second:
        return out
    out["interaction"] = by_seed(
        values("current_late") - values("late") - values("current") + full
    )
    out["source_main"] = by_seed(
        (values("current_late") - values("late") + values("current") - full) / 2
    )
    out["late_main"] = by_seed(
        (values("current_late") - values("current") + values("late") - full) / 2
    )
    return out


if __name__ == "__main__":
    result = summarize()
    (HERE / "local_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (HERE / "current_summary.json").write_text(
        json.dumps(summarize(True), indent=2, allow_nan=False) + "\n"
    )
    for a in ARMS:
        q = result[a]
        print(a, q["cost"]["both"], q["benefit"]["both"], q["passes"])
