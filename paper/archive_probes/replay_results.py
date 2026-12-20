"""Pair replay blocks within a model, averaging sites before comparing starts."""

import json
from statistics import mean

import numpy as np

from paper.archive_probes.repair_age import OTHER, stream
from paper.archive_probes.repair_age_results import audit as previous
from paper.archive_probes.repair_age_results import interval
from paper.archive_probes.repair_probe import FRESH, STEPS_REPAIR, config
from paper.archive_probes.replay_probe import ARMS, BLOCKS, PLAN, block, originals
from paper.archive_probes.reuse_probe import HERE, digest
from paper.archive_probes.steer_results import by_start
from paper.archive_probes.timing_results import estimate

SUMMARY = HERE / "replay_summary.json"
EFFECTS = {
    "saving": "Repair saving under damage",
    "ordinary": "Ordinary saving under damage",
    "practice": "Practice advantage under damage",
    "restored": "Practice advantage after restoration",
    "interaction": "Difference of advantages",
    "residual": "Gap to intact teacher",
    "cost": "Cost after restoration",
    "ordinary_cost": "Ordinary cost when intact",
}
CONTRASTS = {
    "recent": ("960_960", "960_64"),
    "earlier": ("240_240", "240_64"),
    "fixed": ("960_240", "960_64"),
    "fade": ("earlier", "fixed"),
}
TITLES = {
    "240_64": "Step 240, batches 1–64",
    "240_240": "Step 240, batches 177–240",
    "960_64": "Step 960, batches 1–64",
    "960_240": "Step 960, batches 177–240",
    "960_960": "Step 960, batches 897–960",
    "recent": "Primary comparison, latest minus first at 960",
    "earlier": "Batches 177–240 minus first at 240",
    "fixed": "Batches 177–240 minus first at 960",
    "fade": "Same-text comparison, earlier contrast minus later contrast",
}


def audit():
    pool, panel = config(True)[2]()
    rows = {}
    for i in range(4):
        data = json.loads((HERE / f"replay_{i}.json").read_text())
        assert data["worker"] == i and data["plan"] == digest(PLAN.read_bytes())
        assert data["sources"] == {p.name: digest(p.read_bytes()) for p in originals(i)}
        assert data["pool"] == digest(pool) and data["data"] == {
            k: digest(x) for k, x in panel.items()
        }
        assert set(data["runs"]) == set(map(str, FRESH[i::4]))
        for seed, group in data["runs"].items():
            x = stream(pool, int(seed))
            assert set(group) == set(map(str, BLOCKS))
            for step, ends in BLOCKS.items():
                assert set(group[str(step)]) == set(map(str, ends))
                for end in ends:
                    r = group[str(step)][str(end)]
                    b = block(x, step, end)
                    assert r["batch_sha"] == digest(b.numpy())
                    for m in ("intact", "early", "late"):
                        a = np.asarray(r["before"][m])
                        assert (
                            a.shape == (len(b) * b.shape[1],)
                            and np.isfinite(a).all()
                            and (a >= 0).all()
                        )
                    arms = (
                        {s + "_" + arm for s in OTHER for arm in ARMS}
                        if end != 64
                        else set()
                    )
                    assert set(r) == arms | {"before", "batch_sha"}
                    for arm in arms:
                        fit = r[arm]
                        assert (
                            len(fit["train"]) == STEPS_REPAIR
                            and np.isfinite(fit["train"]).all()
                        )
                        assert set(fit["scores"]) == {
                            "intact",
                            OTHER[arm.split("_")[0]],
                        }
                        for scores in fit["scores"].values():
                            a = np.asarray(scores)
                            assert (
                                a.shape == (512,)
                                and np.isfinite(a).all()
                                and (a >= 0).all()
                            )
            rows[int(seed)] = group
    return rows


def effects(teacher, repair, ordinary):
    base, full = teacher
    damaged, intact = repair
    standard, restored = ordinary
    return {
        "saving": base - damaged,
        "ordinary": base - standard,
        "practice": standard - damaged,
        "restored": restored - intact,
        "interaction": (standard - damaged) - (restored - intact),
        "residual": damaged - full,
        "cost": intact - full,
        "ordinary_cost": restored - full,
    }


def combine(raw, old, step, end, site):
    cut = OTHER[site]

    def losses(arm, mode):
        def read(seed):
            if arm == "teacher" or end == 64:
                return old[step][seed][arm]["scores"][mode]["loss"]
            return raw[seed][str(step)][str(end)][arm]["scores"][mode]

        return np.asarray([read(s) for s in FRESH]).reshape(8, 2, 256).mean(2)

    return effects(
        *[
            [losses(k, mode) for mode in (cut, "intact")]
            for k in ("teacher", site + "_labels", site + "_ordinary")
        ]
    )


def decide(q):
    def passes(group, keys):
        return all(q[group]["average"][k]["both"]["lo"] > 0 for k in keys)

    out = {
        "better": passes("recent", ["saving"]),
        "worse": q["recent"]["average"]["saving"]["both"]["hi"] < 0,
        "specific": passes("recent", ["saving", "practice", "interaction"]),
        "negligible": q["960_960"]["average"]["residual"]["both"]["hi"] < 0.001,
    }
    for group in TITLES:
        if group not in CONTRASTS:
            out[group] = (
                passes(group, ["practice", "interaction", "saving"])
                and q[group]["average"]["cost"]["both"]["hi"] < 0.010
            )
    return out


def summarize():
    raw = audit()
    old = previous()
    vals = {}
    before = {}
    for step, ends in BLOCKS.items():
        for end in ends:
            key = f"{step}_{end}"
            data = {s: combine(raw, old, step, end, s) for s in OTHER}
            data["average"] = {
                k: (data["early"][k] + data["late"][k]) / 2 for k in EFFECTS
            }
            vals[key] = data
            b = {
                m: np.asarray(
                    [mean(raw[s][str(step)][str(end)]["before"][m]) for s in FRESH]
                )
                for m in ("intact", "early", "late")
            }
            before[key] = {
                "intact": b["intact"],
                "damaged": (b["early"] + b["late"]) / 2,
            }
    for key, (a, b) in CONTRASTS.items():
        vals[key] = {
            s: {k: vals[a][s][k] - vals[b][s][k] for k in EFFECTS} for s in vals[a]
        }
        before[key] = {m: before[a][m] - before[b][m] for m in before[a]}
    out = {
        key: {s: {k: by_start(v) for k, v in z.items()} for s, z in d.items()}
        for key, d in vals.items()
    }
    out["before"] = {
        key: {m: estimate(v.tolist()) for m, v in d.items()}
        for key, d in before.items()
    }
    out["seeds"] = list(FRESH)
    out["decisions"] = decide(out)
    return out


def tables(out):
    lines = [
        "# Replay comparisons",
        "",
        "[Protocol](REPLAY_DESIGN.md) · [Results](REPLAY_RESULTS.md) · [Per-start estimates](replay_summary.json)",
        "",
        "Effects in bits per target byte. Each training start contributes one observation. The primary analysis averages sites and domains within a start. The intervals are unadjusted paired 95% Student intervals over eight starts. Positive savings favor adaptation. Positive costs and gaps mean higher loss. For contrasts, subtract the second quantity from the first, before taking intervals.",
        "",
        "## Frozen loss on the examples used for adaptation",
        "",
        "These examples were already seen by the teacher. The following in-sample averages include all targets before adaptation and use the exact sampled mixture. Held-out scores are reported separately below.",
        "",
        "| Comparison | Intact | Under damage |",
        "|---|---:|---:|",
    ]
    for key, title in TITLES.items():
        lines.append(
            "| "
            + title
            + " | "
            + " | ".join(interval(out["before"][key][k]) for k in ("intact", "damaged"))
            + " |"
        )
    for key, title in TITLES.items():
        lines += [
            "",
            "## " + title,
            "",
            "| Held-out quantity | Mean and interval | Early site remains | Late site remains | Positive | Seven-start range |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k, name in EFFECTS.items():
            r = out[key]["average"][k]["both"]
            xs = r["seeds"]
            loo = [mean(xs[:j] + xs[j + 1 :]) for j in range(len(xs))]
            lines.append(
                "| "
                + name
                + " | "
                + " | ".join(
                    interval(out[key][s][k]["both"])
                    for s in ("average", "early", "late")
                )
                + f" | {r['wins']}/8 | {min(loo):+.6f} to {max(loo):+.6f} |"
            )
        lines += ["", "| Quantity | Python | English |", "|---|---:|---:|"]
        for k, name in EFFECTS.items():
            lines.append(
                "| "
                + name
                + " | "
                + " | ".join(
                    interval(out[key]["average"][k][d]) for d in ("code", "eng")
                )
                + " |"
            )
        lines += [
            "",
            "| Start | Saving | Ordinary | Practice | Restored advantage | Interaction | Residual gap |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for j, s in enumerate(FRESH):
            lines.append(
                f"| {s} | "
                + " | ".join(
                    f"{out[key]['average'][k]['both']['seeds'][j]:+.6f}"
                    for k in (
                        "saving",
                        "ordinary",
                        "practice",
                        "restored",
                        "interaction",
                        "residual",
                    )
                )
                + " |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    data = summarize()
    SUMMARY.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (HERE / "REPLAY_TABLES.md").write_text(tables(data))
    for k in TITLES:
        print(
            k,
            *(
                n + " " + interval(data[k]["average"][n]["both"])
                for n in ("saving", "ordinary", "practice", "interaction", "residual")
            ),
        )
    print(data["decisions"])
