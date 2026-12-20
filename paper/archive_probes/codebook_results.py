"""Audit controls and estimate contrasts using training starts as units."""

import json
import sys

import numpy as np

from paper.archive_probes.codebook_probe import PLAN, arms_for
from paper.archive_probes.local_probe import condition
from paper.archive_probes.reuse_data import N
from paper.archive_probes.reuse_probe import HERE, STEPS, digest
from paper.archive_probes.reuse_results import array, by_seed


def summarize(second=False):
    current, source, seeds, _, _, _ = condition(second)
    rows = {}
    arms = arms_for(second)
    for i in range(2):
        paths = [
            HERE / f"{name}_{i}.json"
            for name in (source, current, f"codebook{int(second)}")
        ]
        ctrl, local, study = [json.loads(p.read_text()) for p in paths]
        assert study["plan"] == digest(PLAN.read_bytes())
        assert study["arms"] == list(arms)
        assert study["current"] == digest(paths[1].read_bytes())
        assert study["reference"] == local["reference"] == digest(paths[0].read_bytes())
        assert all(
            study[k] == local[k] == ctrl[k]
            for k in ("torch", "worker", "steps", "batch", "cfg", "train", "data")
        )
        assert set(study["runs"]) == set(map(str, seeds[i::2]))
        for seed, group in study["runs"].items():
            assert set(group) == set(arms)
            base = ctrl["runs"][seed]["base"]
            cur = local["runs"][seed]["current"]
            for row in [cur, *group.values()]:
                assert row["params"] == 520604
                assert all(row[k] == base[k] for k in ("batches", "init"))
                assert row["mask"] == cur["mask"]
                assert row["train"][0][0] == base["train"][0][0]
                assert (
                    np.shape(row["train"]) == (STEPS, 2)
                    and np.isfinite(row["train"]).all()
                )
                assert set(row["scores"]) == {"0.0", "0.5", "1.0"}
            rows[int(seed)] = dict(group, base=base, current=cur)

    def values(arm, scale="1.0"):
        return np.stack(
            [array(rows[s][arm]["scores"][scale], N).mean(1) for s in seeds]
        )

    out = {"seeds": seeds}
    for arm in (*arms, "current"):
        v = values(arm)
        cost = by_seed(v - values("current"))
        benefit = by_seed(values("base") - v)
        out[arm] = {
            "intact": by_seed(v),
            "half": by_seed(values(arm, "0.5")),
            "cut": by_seed(values(arm, "0.0")),
            "penalty": by_seed(values(arm, "0.0") - v),
            "cost": cost,
            "benefit": benefit,
            "passes": cost["both"]["hi"] < 0.010 and benefit["both"]["lo"] > 0,
        }
    for label, a, b in (
        ("identity", "shared", "frozen"),
        ("evolution", "frozen", "blocked"),
        ("feedback", "blocked", "current"),
    ):
        if a in out and b in out:
            out[label] = by_seed(values(a) - values(b))
    if "blocked" in out:
        cut_gap = values("current", "0.0") - values("blocked", "0.0")
        for name in ("current", "blocked"):
            second_difference = (
                values(name, "0.0") + values(name) - 2 * values(name, "0.5")
            )
            out[name]["curvature"] = by_seed(second_difference)
        half_gap = values("current", "0.5") - values("blocked", "0.5")
        out["half_excess"] = by_seed(half_gap + values("blocked") - values("current"))
        out["cut_gap"] = by_seed(cut_gap)
        out["excess"] = by_seed(cut_gap + values("blocked") - values("current"))
    return out


if __name__ == "__main__":
    second = "--second" in sys.argv
    out = summarize(second)
    path = HERE / ("codebook_check.json" if second else "codebook_summary.json")
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for k, v in out.items():
        if k == "seeds":
            continue
        if "both" in v:
            print(k, v["both"])
        else:
            print(k, v["passes"], v["benefit"]["both"], v["cost"]["both"])
