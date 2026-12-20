"""Audit step-matched teachers, then pair ages and sites within each start."""

import json
from statistics import mean

import numpy as np

from paper.archive_probes.repair_age import END, METHODS, OTHER, PLAN, SAVED, stream
from paper.archive_probes.repair_probe import FRESH, STEPS_REPAIR, config
from paper.archive_probes.reuse_probe import CFG, HERE, STEPS, digest
from paper.archive_probes.steer_results import by_start

SUMMARY = HERE / "repair_age_summary.json"
NAMES = {
    "teacher": "Intact teacher loss",
    "damage": "Deletion cost before adaptation",
    "ordinary": "Ordinary saving under damage",
    "ordinary_intact": "Ordinary saving when intact",
    "labels": "Label saving under damage",
    "matrix": "Imitation saving under damage",
    "label_lead": "Labels over imitation",
    "practice": "Practice advantage under damage",
    "restored": "Practice advantage when intact",
    "interaction": "Difference of practice advantages",
    "label_cost": "Label cost after restoration",
    "label_residual": "Label gap to intact teacher",
    "matrix_cost": "Imitation cost after restoration",
    "matrix_residual": "Imitation gap to intact teacher",
    "matrix_kl": "Divergence reduction by imitation",
    "label_kl": "Divergence reduction by labels",
}


def audit():
    pool, panel = config(True)[2]()
    rows = {STEPS: {}, END: {}}
    for i in range(4):
        source = HERE / f"repair_new_{i % 2}.json"
        old = json.loads(source.read_text())
        ordinary = json.loads((HERE / f"repair_new_intact_{i % 2}.json").read_text())
        raw = json.loads((HERE / f"repair_age_{i}.json").read_text())
        assert raw["worker"] == i and raw["steps"] == END and raw["cfg"] == CFG
        assert raw["plan"] == digest(PLAN.read_bytes())
        assert raw["pool"] == digest(pool) and raw["data"] == {
            k: digest(x) for k, x in panel.items()
        }
        assert raw["control"] == ordinary["control"] == digest(source.read_bytes())
        assert raw["torch"] == old["torch"] == ordinary["torch"]
        assert set(raw["runs"]) == set(map(str, FRESH[i::4]))
        for seed, group in raw["runs"].items():
            earlier = old["runs"][seed]
            for site in OTHER:
                earlier[site + "_ordinary"] = ordinary["runs"][seed][site]
            t = group["teacher"]
            assert (
                len(t["train"]) == END
                and t["train"][:STEPS] == earlier["teacher"]["train"]
            )
            assert t["init"] == earlier["teacher"]["init"]
            x = stream(pool, int(seed))
            assert t["batches"] == digest(x.numpy()) and t["repair_batches"] == digest(
                x[:STEPS_REPAIR].numpy()
            )
            assert set(t["files"]) == {str(STEPS), str(END)}
            for step, sha in t["files"].items():
                file = SAVED / f"{seed}_{step}.pt"
                if file.exists():
                    assert digest(file.read_bytes()) == sha
            assert set(group) == {"teacher"} | {
                s + "_" + m for s in OTHER for m in METHODS
            }
            for key, entry in group.items():
                assert np.isfinite(entry["train"]).all()
                if key != "teacher":
                    assert len(entry["train"]) == STEPS_REPAIR
                    assert set(entry["scores"]) == {"intact", OTHER[key.split("_")[0]]}
                for score in entry["scores"].values():
                    assert set(score) == {"loss", "flips", "accuracy", "kl"}
                    for k, v in score.items():
                        a = np.asarray(v)
                        assert (
                            a.shape == (512,)
                            and np.isfinite(a).all()
                            and (a >= -1e-12).all()
                        )
                        if k in ("accuracy", "flips"):
                            assert (a <= 1).all() and (a * 128 % 1 == 0).all()
            assert max(t["scores"]["intact"]["flips"]) == 0
            rows[STEPS][int(seed)] = earlier
            rows[END][int(seed)] = group
    return rows


def effects(rows, site):
    cut = OTHER[site]

    def get(m, mode=cut, k="loss"):
        arm = "teacher" if m == "teacher" else site + "_" + m
        return (
            np.asarray([rows[s][arm]["scores"][mode][k] for s in FRESH])
            .reshape(8, 2, 256)
            .mean(2)
        )

    full = get("teacher", "intact")
    damaged = get("teacher")
    ordinary, labels, matrix = map(get, ("ordinary", "labels", "matrix"))
    practice = ordinary - labels
    restored = get("ordinary", "intact") - get("labels", "intact")
    return {
        "teacher": full,
        "damage": damaged - full,
        "ordinary": damaged - ordinary,
        "ordinary_intact": full - get("ordinary", "intact"),
        "labels": damaged - labels,
        "matrix": damaged - matrix,
        "label_lead": matrix - labels,
        "practice": practice,
        "restored": restored,
        "interaction": practice - restored,
        "label_cost": get("labels", "intact") - full,
        "label_residual": labels - full,
        "matrix_cost": get("matrix", "intact") - full,
        "matrix_residual": matrix - full,
        "matrix_kl": get("teacher", cut, "kl") - get("matrix", cut, "kl"),
        "label_kl": get("teacher", cut, "kl") - get("labels", cut, "kl"),
    }


def decisions(v):
    partial = (
        v["matrix"]["both"]["lo"] > 0
        and v["matrix_kl"]["both"]["lo"] > 0
        and v["matrix_cost"]["both"]["hi"] < 0.010
    )
    specific = v["practice"]["both"]["lo"] > 0 and v["interaction"]["both"]["lo"] > 0
    return {
        "specific": specific,
        "useful": specific
        and v["labels"]["both"]["lo"] > 0
        and v["label_cost"]["both"]["hi"] < 0.010,
        "partial": partial,
        "full": partial and v["matrix_residual"]["both"]["hi"] < 0.001,
    }


def summarize():
    rows = audit()
    vals = {}
    for step in (STEPS, END):
        z = {site: effects(rows[step], site) for site in OTHER}
        z["average"] = {k: (z["early"][k] + z["late"][k]) / 2 for k in NAMES}
        vals[str(step)] = z
    vals["change"] = {
        s: {k: vals[str(STEPS)][s][k] - vals[str(END)][s][k] for k in NAMES} for s in z
    }
    out = {"seeds": list(FRESH)}
    for step, data in vals.items():
        out[step] = {
            s: {k: by_start(v) for k, v in group.items()} for s, group in data.items()
        }
        if step != "change":
            out[step]["decisions"] = decisions(out[step]["average"])
    change = out["change"]["average"]
    out["shrinks"] = all(change[k]["both"]["lo"] > 0 for k in ("teacher", "ordinary"))
    out["reversal"] = (
        out[str(STEPS)]["average"]["label_lead"]["both"]["lo"] > 0
        and out[str(END)]["average"]["label_lead"]["both"]["hi"] < 0
    )
    return out


def interval(r):
    return f"{r['avg']:+.6f} [{r['lo']:+.6f}, {r['hi']:+.6f}]"


def tables(out):
    lines = [
        "# Training time and repair estimates",
        "",
        "[Design](REPAIR_AGE_DESIGN.md) · [Interpretation](REPAIR_AGE_RESULTS.md) · [Estimates](repair_age_summary.json)",
        "",
        "Loss and divergence in bits per target byte. Each cell reports the mean and paired 95% Student interval across eight starts. Change always subtracts step 960 from step 240 within start. Positive savings mean lower loss. Positive costs mean greater loss. Early and late denote the remaining site. The first table averages both sites within each start. All intervals are unadjusted.",
    ]
    for s, title in (
        ("average", "Both sites within start"),
        ("early", "Early site remains"),
        ("late", "Late site remains"),
    ):
        lines += [
            "",
            f"## {title}",
            "",
            "| Quantity | 240 | 960 | 240 minus 960 |",
            "|---|---:|---:|---:|",
        ]
        for k, name in NAMES.items():
            lines.append(
                "| "
                + name
                + " | "
                + " | ".join(
                    interval(out[step][s][k]["both"])
                    for step in ("240", "960", "change")
                )
                + " |"
            )
    for step in ("240", "960", "change"):
        lines += [
            "",
            f"## Sensitivity, {step}",
            "",
            "Each range omits one start at a time. Domain columns use all eight starts. Positive counts refer to the displayed contrast.",
            "",
            "| Quantity | Python | English | Positive | Seven-start range |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, name in NAMES.items():
            r = out[step]["average"][k]
            xs = r["both"]["seeds"]
            loo = [mean(xs[:i] + xs[i + 1 :]) for i in range(8)]
            lines.append(
                f"| {name} | {interval(r['code'])} | {interval(r['eng'])} | {r['both']['wins']}/8 | {min(loo):+.6f} to {max(loo):+.6f} |"
            )
        lines += [
            "",
            "| Start | Teacher | Ordinary | Labels | Imitation | Practice | Interaction |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for i, seed in enumerate(FRESH):
            lines.append(
                f"| {seed} | "
                + " | ".join(
                    f"{out[step]['average'][k]['both']['seeds'][i]:+.6f}"
                    for k in (
                        "teacher",
                        "ordinary",
                        "labels",
                        "matrix",
                        "practice",
                        "interaction",
                    )
                )
                + " |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    out = summarize()
    SUMMARY.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    (HERE / "REPAIR_AGE_TABLES.md").write_text(tables(out))
    for k in NAMES:
        print(
            k,
            *(
                interval(out[step]["average"][k]["both"])
                for step in ("240", "960", "change")
            ),
        )
    print(
        "shrinks", out["shrinks"], "reversal", out["reversal"], out["960"]["decisions"]
    )
