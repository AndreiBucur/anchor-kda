"""Audit fitted runs and test paired effects of the intended site."""

import json
import sys

import numpy as np

from paper.archive_probes.reuse_probe import BATCH, CFG, HERE, STEPS, digest, draw, make
from paper.archive_probes.steer_probe import ARMS, CUTS, SEEDS, study
from paper.archive_probes.timing_results import estimate

SITES = ("early", "late")
METHODS = ("return", "favor")


def audit(repeat=False):
    prefix, plan, seeds, arms, loader, _ = study(repeat)
    pool, dev = loader()
    rows = {}
    versions = set()
    for i in range(2):
        data = json.loads((HERE / f"{prefix}_{i}.json").read_text())
        versions.add(data["torch"])
        assert (data["cfg"], data["worker"], data["steps"], data["batch"]) == (
            CFG,
            i,
            STEPS,
            BATCH,
        )
        assert data["plan"] == digest(plan.read_bytes())
        assert data["pool"] == digest(pool) and data["data"] == {
            k: digest(x) for k, x in dev.items()
        }
        assert set(data["runs"]) == set(map(str, seeds[i::2]))
        for s, group in data["runs"].items():
            seed = int(s)
            assert set(group) == set(arms)
            _, sha = make("signed", seed)
            batches = digest(draw(pool, seed).numpy())
            for row in group.values():
                assert (row["init"], row["batches"], row["params"]) == (
                    sha,
                    batches,
                    520604,
                )
                history = np.asarray(row["train"])
                assert history.shape == (STEPS, 4) and np.isfinite(history).all()
                assert row["train"][0] == group["full"]["train"][0]
                assert history[0, 2:].sum() == 0 and np.all(
                    (history[:, 2:] >= 0) & (history[:, 2:] <= 1)
                )
                assert set(row["scores"]) == set(CUTS)
                for k, r in row["scores"].items():
                    assert set(r) == {"loss", "flips", "accuracy", "gate"}
                    for m, values in r.items():
                        x = np.asarray(values)
                        assert x.shape == ((64, 2) if m == "gate" else (512,))
                        assert np.isfinite(x).all() and (x >= 0).all()
                        if m != "loss":
                            assert (x <= 1).all()
                        if m in ("accuracy", "flips"):
                            assert (x * 128 % 1 == 0).all()
                    delta = np.abs(
                        np.subtract(r["accuracy"], row["scores"]["intact"]["accuracy"])
                    )
                    assert (delta <= r["flips"]).all()
                    if k == "intact":
                        assert not any(r["flips"])
            rows[seed] = group
    assert len(versions) == 1
    for key in ("init", "batches"):
        assert len({g["full"][key] for g in rows.values()}) == 8
    return rows


def by_start(x):
    assert x.shape in ((len(SEEDS), 2), (len(SEEDS) - 2, 2))
    return {
        d: estimate(a.tolist())
        for d, a in zip(("both", "code", "eng"), (x.mean(1), *x.T), strict=True)
    }


def measures(rows, arm, seeds=SEEDS):
    def score(mode, key="loss"):
        return (
            np.array([rows[s][arm]["scores"][mode][key] for s in seeds])
            .reshape(len(SEEDS), 2, 256)
            .mean(2)
        )

    v = {k: score(k) for k in CUTS}
    gates = (
        np.array([rows[s][arm]["scores"]["intact"]["gate"] for s in seeds])
        .reshape(len(SEEDS), 2, 32, 2)
        .mean(2)
    )
    for i, site in enumerate(SITES):
        v[site + "_gate"] = gates[:, :, i]
    for k in CUTS:
        v[k + "_accuracy"] = score(k, "accuracy")
        if k != "intact":
            v[k + "_penalty"] = v[k] - v["intact"]
            v[k + "_flips"] = score(k, "flips")
            v[k + "_accuracy_drop"] = v["intact_accuracy"] - v[k + "_accuracy"]
    return v


def passes(row):
    return row["both"]["lo"] > 0


def compare(first, last, ref):
    contrasts = {}
    for metric in ("penalty", "accuracy_drop", "flips", "gate"):
        e, l = ("early_" + metric, "late_" + metric)
        prefix = "" if metric == "penalty" else metric + "_"
        changes = {
            "early_shift": first[e] - last[e],
            "late_shift": last[l] - first[l],
            "early_preference": first[e] - first[l],
            "late_preference": last[l] - last[e],
            "early_increase": first[e] - ref[e],
            "late_decrease": ref[l] - first[l],
            "late_increase": last[l] - ref[l],
            "early_decrease": ref[e] - last[e],
        }
        changes["average_shift"] = (changes["early_shift"] + changes["late_shift"]) / 2
        contrasts.update({prefix + k: by_start(v) for k, v in changes.items()})
    for site, model in zip(SITES, (first, last), strict=True):
        contrasts[site + "_cost"] = by_start(model["intact"] - ref["intact"])
        contrasts[site + "_cut_saving"] = by_start(ref["both"] - model["both"])
        contrasts[site + "_penalty_reduction"] = by_start(
            ref["both_penalty"] - model["both_penalty"]
        )
        contrasts[site + "_accuracy_gain"] = by_start(
            model["intact_accuracy"] - ref["intact_accuracy"]
        )
    tests = {
        s: all(passes(contrasts[k + "_" + s]) for k in SITES)
        for s in ("shift", "preference")
    }
    tests["transfer"] = all(
        passes(contrasts[k + "_" + m]) for k in SITES for m in ("increase", "decrease")
    )
    worst = max(contrasts[k + "_cost"]["both"]["hi"] for k in SITES)
    tests["quality"] = worst < 0.010
    tests["strict"] = worst < 0.005
    tests["joint"] = tests["shift"] and tests["quality"]
    tests["joint_reversal"] = tests["joint"] and tests["preference"]
    tests["joint_transfer"] = tests["joint"] and tests["transfer"]
    for k in SITES:
        tests[k + "_robust"] = (
            passes(contrasts[k + "_cut_saving"])
            and passes(contrasts[k + "_penalty_reduction"])
            and contrasts[k + "_cost"]["both"]["hi"] < 0.010
        )
    return dict(contrasts, decisions=tests)


def restricted_control(v, repeat=False):
    _, plan, seeds, *_ = study(repeat)
    start = 0 if repeat else 2
    ref = v["full"]
    out = {
        "seeds": list(seeds[start:]),
        "design": digest((plan if repeat else HERE / "STEER_CONTROL.md").read_bytes()),
    }
    for site, other in (("early", "late"), ("late", "early")):
        trained = v["favor_" + site]
        saved = ref[other] - trained[other]
        general = ref["both"] - trained["both"]
        values = {
            "matched_saving": saved,
            "general_saving": general,
            "selective": saved - general,
        }
        r = {k: by_start(x[start:]) for k, x in values.items()}
        r["adaptation"] = passes(r["matched_saving"])
        r["selective_adaptation"] = r["adaptation"] and passes(r["selective"])
        out[site] = r
    return out


def summarize(repeat=False):
    _, _, seeds, arms, _, _ = study(repeat)
    rows = audit(repeat)
    v = {a: measures(rows, a, seeds) for a in arms}
    out = {
        "seeds": list(seeds),
        "arms": {a: {k: by_start(x) for k, x in q.items()} for a, q in v.items()},
    }
    for method in ("favor",) if repeat else METHODS:
        out[method] = compare(v[method + "_early"], v[method + "_late"], v["full"])
    out["restricted"] = restricted_control(v, repeat)
    if repeat:
        return out
    out["factorial"] = {}
    for k in (
        "intact",
        "early_penalty",
        "late_penalty",
        "both_penalty",
        "both",
        "intact_accuracy",
    ):
        f, b, e, l = [v[a][k] for a in ARMS[:4]]
        out["factorial"][k] = {
            "early_return": by_start((f - l + e - b) / 2),
            "late_return": by_start((f - e + l - b) / 2),
            "interaction": by_start(f + b - e - l),
            "full_minus_neither": by_start(f - b),
        }
    return out


if __name__ == "__main__":
    repeat = "--repeat" in sys.argv
    result = summarize(repeat)
    (
        HERE / ("steer_repeat_summary.json" if repeat else "steer_summary.json")
    ).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for m in ("favor",) if repeat else METHODS:
        print(m, result[m]["decisions"])
        for k in ("early_shift", "late_shift", "early_cost", "late_cost"):
            print(k, result[m][k]["both"])
