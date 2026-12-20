"""Audit the two new studies and calculate the predeclared paired contrasts."""

import json

import numpy as np

from paper.archive_probes import depth_probe as depth
from paper.archive_probes.reuse_data import N, exclusions
from paper.archive_probes.reuse_probe import (
    ARMS,
    BATCH,
    CFG,
    HERE,
    PLAN,
    SEEDS,
    STEPS,
    digest,
    draw,
    inputs,
    make,
    scales,
    schedule,
)
from paper.archive_probes.route_probe import DETACHED, SIGNED, expected
from paper.archive_probes.route_results import array, paired
from paper.archive_probes.timing_results import estimate

DOMAINS = ("code", "eng")


def by_seed(x):
    assert x.shape == (len(SEEDS), 2)
    return {
        k: estimate(v.tolist()) for k, v in zip(("both", *DOMAINS), (x.mean(1), *x.T))
    }


def compare(v):
    ref, full, blocked, missing, masked, steady = [
        v[k]
        for k in ("base", "signed", "detached", "missing", "blocked_missing", "steady")
    ]

    def intact(x):
        return x["1.0"]

    def cut(x):
        return x["0.0"]

    def cost(x):
        return cut(x) - intact(x)

    a = intact(missing) - intact(full)
    b = cut(full) - cut(missing)
    results = {
        "excess": cost(full) - cost(blocked),
        "full_benefit": intact(blocked) - intact(full),
        "full_cut_benefit": cut(blocked) - cut(full),
        "full_over_base": intact(ref) - intact(full),
        "missing_intact_cost": a,
        "missing_cut_benefit": b,
        "missing_half_benefit": full["0.5"] - missing["0.5"],
        "missing_over_base": intact(ref) - intact(missing),
        "missing_cut_over_base": intact(ref) - cut(missing),
        "missing_over_steady_intact": intact(steady) - intact(missing),
        "missing_over_steady_matched": steady["0.75"] - intact(missing),
        "missing_over_steady_cut": cut(steady) - cut(missing),
        "missing_reduction": cost(full) - cost(missing),
        "blocked_reduction": cost(blocked) - cost(masked),
        "blocked_missing_intact_cost": intact(masked) - intact(blocked),
        "blocked_missing_cut_benefit": cut(blocked) - cut(masked),
        "interaction": cost(full) - cost(missing) - cost(blocked) + cost(masked),
        "missing_mixture_gain": (b - a) / 2,
        "missing_mixture_over_base": intact(ref) - (intact(missing) + cut(missing)) / 2,
    }
    out = {k: by_seed(x) for k, x in results.items()}
    for arm, scores in v.items():
        out[arm] = {s: by_seed(x) for s, x in scores.items()}
        if arm != "base":
            out[arm]["penalty"] = by_seed(cost(scores))

    def both(key):
        return out[key]["both"]

    out["decisions"] = {
        "transfer": both("excess")["lo"] > 0,
        "resilience": both("missing_cut_benefit")["lo"] > 0
        and both("missing_intact_cost")["hi"] < 0.010,
        "intact_upgrade": both("missing_intact_cost")["hi"] < 0
        and both("missing_over_base")["lo"] > 0,
    }
    # Descriptive crossing if the two predictors exchange rank in [0,1].
    out["break_even"] = (
        float(a.mean() / (a.mean() + b.mean())) if a.mean() * b.mean() > 0 else None
    )
    return out


def training(rebuild=False):
    if rebuild:
        pool, panels = inputs()
    rows = {}
    ids = set()
    for d in DOMAINS:
        m = json.loads((HERE / f"reuse_{d}.json").read_text())
        assert len(set(m["ids"])) == N and not exclusions(d)[1].intersection(m["ids"])
        ids.update(m["ids"])
    assert len(ids) == 2 * N
    for worker in range(2):
        data = json.loads((HERE / f"reuse_{worker}.json").read_text())
        assert data["plan"] == digest(PLAN.read_bytes()) and data["cfg"] == CFG
        assert data["worker"] == worker and (data["steps"], data["batch"]) == (
            STEPS,
            BATCH,
        )
        assert set(data["runs"]) == set(map(str, SEEDS[worker::2]))
        assert data["data"] == {
            d: json.loads((HERE / f"reuse_{d}.json").read_text())["sha256"]
            for d in DOMAINS
        }
        if rebuild:
            assert data["train"] == digest(pool) and data["data"] == {
                d: digest(x) for d, x in panels.items()
            }
        if worker == 0:
            signature = (data["torch"], data["train"])
        assert signature == (data["torch"], data["train"])
        rows.update(data["runs"])
    for key in ("init", "batches"):
        assert len({a["base"][key] for a in rows.values()}) == len(SEEDS)
    v = {a: {str(s): [] for s in scales(a)} for a in ARMS}
    for seed in SEEDS:
        group = rows[str(seed)]
        assert set(group) == set(ARMS)
        base = group["base"]
        if rebuild:
            assert base["init"] == make("base", seed)[1]
            assert base["batches"] == digest(draw(pool, seed).numpy())
        for a, row in group.items():
            assert row["params"] == (519828 if a == "base" else 520604)
            assert all(row[k] == base[k] for k in ("init", "batches"))
            assert row["train"][0][0] == base["train"][0][0]
            assert row["mask"] == digest(schedule(a, seed).numpy())
            assert (
                np.shape(row["train"]) == (STEPS, 2) and np.isfinite(row["train"]).all()
            )
            assert set(row["scores"]) == set(v[a])
            for s, x in row["scores"].items():
                v[a][s].append(array(x, N).mean(1))
    return compare(
        {a: {s: np.stack(x) for s, x in rows.items()} for a, rows in v.items()}
    )


def interaction(cost, a, b):
    return cost["all"] - cost[a] - cost[b]


def depth_results():
    new = json.loads(depth.PATH.read_text())
    old_path = HERE / "route_confirm.json"
    old = json.loads(old_path.read_text())
    assert new["reference"] == digest(old_path.read_bytes())
    assert new["plan"] == digest(depth.PLAN.read_bytes())
    assert set(new["runs"]) == set(SIGNED + DETACHED)
    hits = json.loads((HERE / "route_manifest.json").read_text())["matches"]
    keep = ~np.isin(np.arange(96, 288).reshape(2, 96), hits)
    assert keep.sum(1).tolist() == [85, 95]
    vals = {}
    for tag in SIGNED + DETACHED:
        ref = old["runs"]["200_" + tag]
        row = new["runs"][tag]
        assert row["sha"] == ref["sha"] == expected(200, tag)
        assert set(row["scores"]) == set(depth.CUTS)
        intact = array(ref["scores"]["1.0"], 96)
        costs = {
            k: array(x, 96) - intact
            for k, x in dict(row["scores"], all=ref["scores"]["0.0"]).items()
        }
        costs["depth_interaction"] = interaction(costs, "early", "late")
        costs["parity_interaction"] = interaction(costs, "odd", "even")
        vals[tag] = costs
    result = {}
    for name, mask in (("filtered", keep), ("original", None)):
        out = result[name] = {}
        for key in vals[SIGNED[0]]:
            f, b = (
                np.stack([vals[t][key] for t in tags]) for tags in (SIGNED, DETACHED)
            )
            out[key] = {
                "full": paired(f, mask),
                "blocked": paired(b, mask),
                "excess": paired(f - b, mask),
            }
        for a, b, i in (
            ("early", "late", "depth_interaction"),
            ("odd", "even", "parity_interaction"),
        ):
            for seed in ("42", "137", "mean"):

                def gap(k, results=out, index=seed):
                    return results[k]["excess"][index]["avg"]

                assert abs(gap("all") - gap(a) - gap(b) - gap(i)) < 1e-10
    q = result["filtered"]["depth_interaction"]["excess"]
    result["supported"] = q["mean"]["lo"] > 0 and all(
        q[k]["avg"] > 0 for k in ("42", "137")
    )
    return result


def taps_results():
    from paper.archive_probes import taps_probe as taps

    new = json.loads(taps.PATH.read_text())
    path = HERE / "route_screen.json"
    old = json.loads(path.read_text())
    assert new["plan"] == digest(taps.PLAN.read_bytes()) and new["reference"] == digest(
        path.read_bytes()
    )
    assert set(new["runs"]) == set(SIGNED + DETACHED)
    hits = json.loads((HERE / "route_manifest.json").read_text())["matches"]
    clean = ~np.isin(np.arange(96).reshape(2, 48), hits)
    assert clean.sum(1).tolist() == [43, 48]
    results = {}
    vals = {}
    energy = {}
    for tag in SIGNED + DETACHED:
        ref = old["runs"]["200_" + tag]
        row = new["runs"][tag]
        assert row["sha"] == ref["sha"] == expected(200, tag)
        assert set(row["scores"]) == set(row["energy"]) == set(taps.MODES)
        baseline = array(ref["scores"]["1.0"], 48)
        costs = {
            k: array(x, 48) - baseline
            for k, x in dict(row["scores"], cut=ref["scores"]["0.0"]).items()
        }
        costs["gap"] = costs["past"] - costs["current"]
        costs["short_gap"] = costs["short_past"] - costs["short_current"]
        vals[tag] = costs
        energy[tag] = {}
        for k, r in row["energy"].items():
            e = np.array(r).reshape(2, 48, 2)
            assert np.isfinite(e).all() and (e[..., 1] > 0).all()
            energy[tag][k] = e[..., 0] / e[..., 1]
        np.testing.assert_allclose(
            energy[tag]["short_current"],
            energy[tag]["short_past"],
            rtol=2e-5,
            atol=2e-6,
        )
    for name, mask in (("filtered", clean), ("original", None)):
        out = results[name] = {}
        for k in vals[SIGNED[0]]:
            f, b = (np.stack([vals[t][k] for t in tags]) for tags in (SIGNED, DETACHED))
            out[k] = {
                "full": paired(f, mask),
                "blocked": paired(b, mask),
                "excess": paired(f - b, mask),
            }
            if k in taps.MODES:
                for a, tags in (("full", SIGNED), ("blocked", DETACHED)):
                    values = np.stack([energy[t][k] for t in tags])
                    out[k][a + "_energy"] = float(
                        np.mean(
                            [
                                values[:, i, mask[i]].mean()
                                if mask is not None
                                else values[:, i].mean()
                                for i in range(2)
                            ]
                        )
                    )
    return results


if __name__ == "__main__":
    import sys

    result = {
        "training": training("--rebuild" in sys.argv),
        "depth": depth_results(),
        "taps": taps_results(),
    }
    (HERE / "reuse_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
