"""Audit top-one transitions and decompose curvature, keeping training pairs fixed."""

import json
import sys

import numpy as np

from paper.archive_probes.choice_probe import GROUPS, PATH, PLAN
from paper.archive_probes.route_probe import DETACHED, HERE, SIGNED, digest, expected
from paper.archive_probes.route_results import paired


def derive(v):
    assert all(np.isfinite(x).all() for x in v.values())
    np.testing.assert_allclose(sum(v[g] for g in GROUPS), 1)
    np.testing.assert_allclose(v["acc1"], v["retained"] + v["lost"])
    np.testing.assert_allclose(v["acc0"], v["retained"] + v["gained"])
    np.testing.assert_allclose(v["flip"], v["lost"] + v["gained"] + v["changed_wrong"])
    for k in ("same_before", "same_after"):
        assert (v[k] >= 0).all() and (v[k] <= v["same_wrong"]).all()
    assert all(
        ((v[k] * 128) % 1 == 0).all()
        for k in (*GROUPS, "acc1", "acch", "acc0", "flip", "half_flip")
    )
    d = dict(v)
    d["accuracy_cost"] = v["acc1"] - v["acc0"]
    d["half_accuracy_cost"] = v["acc1"] - v["acch"]
    d["loss_cost"] = v["cut"] - v["intact"]
    d["half_cost"] = v["half"] - v["intact"]
    d["flipped_loss"] = v["lost_loss"] + v["gained_loss"] + v["changed_wrong_loss"]
    d["stable_loss"] = v["retained_loss"] + v["same_wrong_loss"]
    np.testing.assert_allclose(
        d["loss_cost"], d["flipped_loss"] + d["stable_loss"], atol=1e-10
    )
    d["convex"] = (v["cut"] + v["intact"]) / 2 - v["mid"]
    d["path"] = v["mid"] - v["half"]
    d["bend"] = d["loss_cost"] / 2 - d["half_cost"]
    np.testing.assert_allclose(d["bend"], d["path"] + d["convex"], atol=1e-10)
    assert (d["convex"] >= -1e-5).all()
    return d


def load(screen):
    source, plan, name, n, start = (
        (HERE / "choice_time.json", HERE / "CHOICE_TIME.md", "screen", 48, 0)
        if screen
        else (PATH, PLAN, "confirm", 96, 96)
    )
    old = HERE / f"route_{name}.json"
    manifest = json.loads((HERE / "route_manifest.json").read_text())
    keep = ~np.isin(np.arange(start, start + 2 * n).reshape(2, n), manifest["matches"])
    assert keep.sum() == (91 if screen else 180)
    saved = json.loads(source.read_text())
    assert len(saved["bytes"]) == 2 * n and min(saved["bytes"]) > 0
    assert saved["plan"] == digest(plan.read_bytes()) and saved["reference"] == digest(
        old.read_bytes()
    )
    ref = json.loads(old.read_text())
    for d in ("code", "eng"):
        assert ref["data"][d] == manifest["manifest"][name + "_" + d]["sha256"]
    out = {}
    for age in (40, 200) if screen else (200,):
        out[age] = {}
        for label, tags in (("full", SIGNED), ("blocked", DETACHED)):
            group = []
            for tag in tags:
                key = f"{age}_{tag}"
                new = saved["runs"][key if screen else tag]
                prev = ref["runs"][key]
                assert new["sha"] == prev["sha"] == expected(age, tag)
                mate = ref["runs"][f"{age}_{SIGNED[tags.index(tag)]}"]
                assert all(
                    new[k] == mate[k]
                    for k in ("seed", "tokens", "batch_sha256", "shared_sha256", "step")
                )
                r = {k: np.asarray(v).reshape(2, n) for k, v in new["scores"].items()}
                for k, s in (("intact", "1.0"), ("cut", "0.0"), ("half", "0.5")):
                    np.testing.assert_allclose(
                        r[k],
                        [prev["scores"][s][d] for d in ("code", "eng")],
                        atol=1e-6,
                        rtol=0,
                    )
                group.append(derive(r))
            out[age][label] = {k: np.stack([r[k] for r in group]) for k in group[0]}
    return out, keep


def criterion(q):
    return q["mean"]["lo"] > 0 and all(q[k]["avg"] > 0 for k in ("42", "137"))


def summarize(screen):
    raw, keep = load(screen)

    def report(d):
        return {k: paired(x, keep) for k, x in d.items()}

    out = {"windows": keep.sum(1).tolist()}
    for age, arms in raw.items():
        a, b = arms["full"], arms["blocked"]
        arms["excess"] = {k: a[k] - b[k] for k in a}
        r = {label: report(v) for label, v in arms.items()}
        for name in ("full", "blocked"):
            q = r[name]
            r[name]["confidence"] = {
                k: q["same_" + k]["mean"]["avg"] / q["same_wrong"]["mean"]["avg"]
                for k in ("before", "after")
            }
        out[str(age)] = r
    if screen:
        out["growth"] = {
            name: report({k: x - raw[40][name][k] for k, x in group.items()})
            for name, group in raw[200].items()
        }
    test = out["growth" if screen else "200"]["excess"]["accuracy_cost"]
    out["passes"] = criterion(test)
    return out


if __name__ == "__main__":
    for screen in [False] if "--confirm" in sys.argv else [False, True]:
        out = summarize(screen)
        dest = "choice_time_summary" if screen else "choice_summary"
        (HERE / f"{dest}.json").write_text(
            json.dumps(out, indent=2, allow_nan=False) + "\n"
        )
        print(dest, out["passes"], out["windows"])
        for age in ("40", "200", "growth") if screen else ("200",):
            print(age, out[age]["excess"]["accuracy_cost"])
