"""Generate paired effect and per-start tables for the repair studies."""

import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).parent
NAMES = {
    "matrix": "Matrix, teacher",
    "gate": "Gate, teacher",
    "labels": "Matrix, labels",
}


def band(v, scale=1):
    return f"{scale * v['avg']:+.6f} [{scale * v['lo']:+.6f}, {scale * v['hi']:+.6f}]"


def tables():
    lines = [
        "# Frozen model repair estimates",
        "",
        "[Study](REPAIR_RESULTS.md) · [Design](REPAIR_DESIGN.md)",
        "",
        "Each site is the recipient still available. Early means that the late input was removed, and conversely. Each start contributes an equal-weight average of Python and English. Loss and forward KL divergence use bits per target byte. Rates use percentage points. All intervals are paired two-sided 95% Student intervals over eight starts. No multiplicity adjustment.",
        "",
    ]

    def row(*args):
        lines.append("| " + " | ".join(map(str, args)) + " |")

    for label, prefix in (
        ("Replayed starts", "repair"),
        ("Fresh starts", "repair_new"),
    ):
        data = json.loads((HERE / (prefix + "_summary.json")).read_text())
        lines.extend(
            [
                f"## {label}",
                "",
                f"[Estimates]({prefix}_summary.json) · [Worker 0]({prefix}_0.json) · [Worker 1]({prefix}_1.json)",
                "",
                f"Intact teacher loss {data['intact']['both']['avg']:.6f}. Both copies removed {data['both_cut']['both']['avg']:.6f}. All repairs give the same both-cut logits as the original model.",
                "",
                "| Site | Training | Loss at matched access | Loss saved | Remaining cost vs intact teacher | Restored cost |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for site in ("early", "late"):
            q = data[site]
            row(
                site.title(),
                "No repair",
                f"{q['unrepaired']['both']['avg']:.6f}",
                "–",
                band(q["original_gap"]["both"]),
                "–",
            )
            for method, title in NAMES.items():
                r = q[method]
                row(
                    site.title(),
                    title,
                    f"{r['matched_loss']['both']['avg']:.6f}",
                    *[
                        band(r[k]["both"])
                        for k in ("saving", "residual", "intact_cost")
                    ],
                )
        lines.extend(
            [
                "",
                "The restored cost is measured after returning the other copy, without undoing the repair. To check for partial repair, require a positive lower bound for loss saved and divergence reduction, and an upper restored-cost bound below 0.010. Full replacement adds a residual cost bound below 0.001.",
                "",
                "| Site | Method | Closer | Better loss | Within 0.010 | Within 0.005 | Partial | Replacement | Beats labels |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for site in ("early", "late"):
            for method, title in NAMES.items():
                d = data[site][method]["decisions"]
                row(
                    site.title(),
                    title,
                    *[
                        (
                            "–"
                            if k == "beats_labels" and method == "labels"
                            else ("Yes" if d[k] else "No")
                        )
                        for k in (
                            "closer",
                            "better_loss",
                            "quality",
                            "strict",
                            "partial",
                            "replacement",
                            "beats_labels",
                        )
                    ],
                )
        lines.extend(
            [
                "",
                "### How closely did the model match the intact teacher?",
                "",
                "| Site | Method | Forward KL before | Forward KL after | Reduction, paired interval | Higher agreement (pp) | Accuracy gain (pp) |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for site in ("early", "late"):
            for method, title in NAMES.items():
                q = data[site]
                r = q[method]
                row(
                    site.title(),
                    title,
                    f"{q['original_kl']['both']['avg']:.6f}",
                    f"{r['kl']['both']['avg']:.6f}",
                    band(r["kl_saving"]["both"]),
                    band(r["agreement_gain"]["both"], 100),
                    band(r["accuracy_gain"]["both"], 100),
                )
        lines.extend(
            [
                "",
                "### Direct method comparisons",
                "",
                "Positive values favor the teacher-trained matrix. The gate penalty comparator was trained from scratch in the earlier study and only exists for the replayed starts.",
                "",
                "| Site | Against labels | Labels wins | Against gate | Against earlier suppression |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for site in ("early", "late"):
            r = data[site]["matrix"]
            row(
                site.title(),
                band(r["over_labels"]["both"]),
                f"{sum(x < 0 for x in r['over_labels']['both']['seeds'])}/8",
                *[
                    band(r[k]["both"]) if k in r else "–"
                    for k in ("over_gate", "over_penalty")
                ],
            )
        lines.extend(
            [
                "",
                "### Domain and start sensitivity",
                "",
                "The last column reports the range of seven-start means obtained by dropping one start at a time. This exploratory range is separate from the confidence interval.",
                "",
                "| Site | Method | Python loss saving | English loss saving | Wins | Median | Seven-start range |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for site in ("early", "late"):
            for method, title in NAMES.items():
                v = data[site][method]["saving"]
                xs = v["both"]["seeds"]
                loo = [mean(xs[:j] + xs[j + 1 :]) for j in range(len(xs))]
                row(
                    site.title(),
                    title,
                    band(v["code"]),
                    band(v["eng"]),
                    f"{v['both']['wins']}/8",
                    f"{median(xs):+.6f}",
                    f"{min(loo):+.6f} to {max(loo):+.6f}",
                )
        for site in ("early", "late"):
            lines.extend(
                [
                    "",
                    f"### {site.title()} remaining, per-start effects",
                    "",
                    "| Start | Matrix saving | Gate saving | Labels saving | Matrix KL reduction | Matrix residual | Matrix restored cost |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for i, seed in enumerate(data["seeds"]):
                v = [data[site][m]["saving"]["both"]["seeds"][i] for m in NAMES]
                v.extend(
                    data[site]["matrix"][k]["both"]["seeds"][i]
                    for k in ("kl_saving", "residual", "intact_cost")
                )
                row(seed, *[f"{x:+.6f}" for x in v])
        sub = data["specificity"]
        lines.extend(
            [
                "",
                "### Is the gain specific to the missing input?",
                "",
                f"Secondary check on starts {', '.join(map(str, sub['seeds']))}. Positive savings mean better prediction. Extra saving subtracts the gain after restoration. These intervals use the listed starts only.",
                "",
                "| Site | Method | Damaged saving | Restored saving | Extra saving | Pass |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for site in ("early", "late"):
            for method, title in NAMES.items():
                q = sub[site][method]
                row(
                    site.title(),
                    title,
                    *[band(q[k]["both"]) for k in ("saving", "restored", "extra")],
                    "Yes" if q["passes"] else "No",
                )
        lines += [
            "",
            "Difference in extra saving for the matrix, teacher minus labels.",
            "",
        ]
        for site in ("early", "late"):
            lines.append(
                f"- {site.title()} remaining, {band(sub[site]['teacher_minus_labels']['both'])}"
            )
        comparison = json.loads((HERE / f"{prefix}_practice.json").read_text())
        assert data["seeds"] == comparison["seeds"]
        lines += [
            "",
            "### Training with both inputs present",
            "",
            f"[Exploratory design](REPAIR_PRACTICE.md) · [Estimates]({prefix}_practice.json) · [Control 0]({prefix}_intact_0.json) · [Control 1]({prefix}_intact_1.json)",
            "",
            "Ordinary saving compares the intact-trained adapter with no update. Practice advantage compares training with the other input missing to ordinary adaptation. Interaction subtracts the advantage after restoration from the advantage with the other input missing. The final column is the range of means after omitting one start at a time.",
            "",
            "| Site | Contrast | Paired mean and interval | Python | English | Positive | Seven-start range |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for site in ("early", "late"):
            for key, title in (
                ("ordinary_missing", "Ordinary saving under damage"),
                ("ordinary_restored", "Ordinary saving when intact"),
                ("missing", "Practice advantage under damage"),
                ("restored", "Practice advantage when intact"),
                ("interaction", "Interaction"),
            ):
                z = comparison[site][key]
                xs = z["both"]["seeds"]
                loo = [mean(xs[:j] + xs[j + 1 :]) for j in range(len(xs))]
                row(
                    site.title(),
                    title,
                    band(z["both"]),
                    band(z["code"]),
                    band(z["eng"]),
                    f"{z['both']['wins']}/8",
                    f"{min(loo):+.6f} to {max(loo):+.6f}",
                )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    (HERE / "REPAIR_TABLES.md").write_text(tables())
