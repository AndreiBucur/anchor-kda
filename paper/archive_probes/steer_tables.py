"""Generate paired steering tables without re-running the models."""

import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).parent
NAMES = {
    "full": "Full",
    "neither": "Neither",
    "return_early": "Return early",
    "return_late": "Return late",
    "favor_early": "Favor early",
    "favor_late": "Favor late",
}


def band(q, scale=1):
    return f"{scale * q['avg']:+.6f} [{scale * q['lo']:+.6f}, {scale * q['hi']:+.6f}]"


def tables(result, repeat=False):
    lines = [
        "# Which layer depends on the shortcut?",
        "",
        "[Interpretation](STEER_RESULTS.md) · [Primary design](STEER_DESIGN.md) · [Matched-access control](STEER_CONTROL.md)",
        "",
        "Methods are named for the layer intended to keep receiving feedback or for the site left unpenalized. The early and late recipients are blocks two and four. All eight starts use the same evaluation panel. Unadjusted intervals use paired differences across starts. Positive removal costs indicate worse loss after cutting the named copy.",
        "",
        "## Absolute held-out results",
        "",
        "| Training | Intact | Early cut | Late cut | Both cut | Early cost | Late cost | Both cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def row(label, vals):
        lines.append("| " + str(label) + " | " + " | ".join(vals) + " |")

    for a, label in NAMES.items():
        if a not in result["arms"]:
            continue
        v = result["arms"][a]
        row(
            label,
            [
                f"{v[k]['both']['avg']:.6f}"
                for k in (
                    "intact",
                    "early",
                    "late",
                    "both",
                    "early_penalty",
                    "late_penalty",
                    "both_penalty",
                )
            ],
        )
    lines.extend(
        [
            "",
            "Intact and cut losses in bits per target byte, averaged over 256 Python and 256 English windows per start. Top-one accuracy and choice changes below are in percent of target bytes. Gate columns show mean squared signed gate output with the model intact.",
            "",
            "| Training | Intact accuracy | Early cut | Late cut | Both cut | Early flips | Late flips | Both flips | Early gate | Late gate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a, label in NAMES.items():
        if a not in result["arms"]:
            continue
        v = result["arms"][a]
        row(
            label,
            [
                f"{100 * v[k]['both']['avg']:.4f}"
                for k in (
                    "intact_accuracy",
                    "early_accuracy",
                    "late_accuracy",
                    "both_accuracy",
                    "early_flips",
                    "late_flips",
                    "both_flips",
                )
            ]
            + [f"{v[k]['both']['avg']:.6f}" for k in ("early_gate", "late_gate")],
        )
    for method, title in (
        ("return", "Stop the return gradient at the other recipient"),
        ("favor", "Penalize the other gate"),
    ):
        if method not in result:
            continue
        v = result[method]
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "Shift is the increase in that site’s removal cost when the assignment favors it. Preference is its cost minus the other site’s cost within that assignment. Increase and decrease compare with full feedback. A decrease is positive when the site is less vulnerable under the opposite assignment. Intact cost is candidate minus full. Savings compare full minus candidate after removing both copies.",
                "",
                "| Difference | Python | English | Both, paired 95% interval | Positive |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for k in (
            "early_shift",
            "late_shift",
            "average_shift",
            "early_preference",
            "late_preference",
            "early_cost",
            "late_cost",
            "early_increase",
            "early_decrease",
            "late_increase",
            "late_decrease",
            "early_cut_saving",
            "late_cut_saving",
            "early_penalty_reduction",
            "late_penalty_reduction",
            "early_accuracy_gain",
            "late_accuracy_gain",
            "accuracy_drop_early_shift",
            "accuracy_drop_late_shift",
            "flips_early_shift",
            "flips_late_shift",
            "gate_early_shift",
            "gate_late_shift",
        ):
            q = v[k]
            unit = 100 if "accuracy" in k or "flips" in k else 1
            name = k.replace("_", " ") + (" (pp)" if unit == 100 else "")
            row(
                name,
                [f"{q[d]['avg'] * unit:+.6f}" for d in ("code", "eng")]
                + [band(q["both"], unit), f"{q['both']['wins']}/8"],
            )
        lines.extend(
            [
                "",
                "### Variation by training start",
                "",
                "| Seed | Early shift | Late shift | Early intact cost | Late intact cost | Early cut saving | Late cut saving |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for i, s in enumerate(result["seeds"]):
            row(
                s,
                [
                    f"{v[k]['both']['seeds'][i]:+.6f}"
                    for k in (
                        "early_shift",
                        "late_shift",
                        "early_cost",
                        "late_cost",
                        "early_cut_saving",
                        "late_cut_saving",
                    )
                ],
            )
        lines.extend(
            [
                "",
                "### How sensitive are the averages to one start?",
                "",
                "Exploratory check in bits per byte. Remove each start once and recompute the mean on the other seven. The range describes the resulting estimates. It is not a confidence interval. The paired decisions use all eight starts.",
                "",
                "| Quantity | Median | Smallest seven-start mean | Largest seven-start mean |",
                "|---|---:|---:|---:|",
            ]
        )
        for k in (
            "early_shift",
            "late_shift",
            "early_preference",
            "late_preference",
            "early_cost",
            "late_cost",
            "early_cut_saving",
            "late_cut_saving",
        ):
            vs = v[k]["both"]["seeds"]
            means = [mean(vs[:j] + vs[j + 1 :]) for j in range(len(vs))]
            row(
                k.replace("_", " "),
                [f"{a:+.6f}" for a in (median(vs), min(means), max(means))],
            )
    if not repeat:
        lines.extend(
            [
                "",
                "## How the two feedback paths interact",
                "",
                "Effects of restoring a gradient to the source from one recipient, averaged over the other path’s two settings. Interaction is full plus neither minus the two single-return arms. Positive values mean higher loss or higher removal cost. For intact accuracy they mean a larger percentage correct.",
                "",
                "| Quantity | Early return | Late return | Interaction | Full minus neither |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for k, data in result["factorial"].items():
            row(
                k.replace("_", " "),
                [
                    band(data[key]["both"], 100 if "accuracy" in k else 1)
                    for key in (
                        "early_return",
                        "late_return",
                        "interaction",
                        "full_minus_neither",
                    )
                ],
            )
    lines.extend(
        [
            "",
            "## Same site available in both models",
            "",
            "Secondary check on the six starts after the first two. Both models lose access to the discouraged site. Savings compare full feedback with the penalty-trained model. The selective contrast subtracts the saving with both inputs removed.",
            "",
            "| Retained site | Matched saving | Both removed saving | Selective difference |",
            "|---|---:|---:|---:|",
        ]
    )
    for site in ("early", "late"):
        row(
            site,
            [
                band(result["restricted"][site][key]["both"])
                for key in ("matched_saving", "general_saving", "selective")
            ],
        )
    lines.extend(
        [
            "",
            "[Machine-readable results](steer_summary.json) · [Worker 0](steer_0.json) · [Worker 1](steer_1.json)",
            "",
        ]
    )
    txt = "\n".join(lines)
    if repeat:
        txt = (
            txt.replace(
                "Secondary check on the six starts after the first two.",
                "Follow-up on all eight additional starts.",
            )
            .replace("](steer_", "](steer_repeat_")
            .replace(
                "# Which layer depends on the shortcut?",
                "# Follow-up on the second panel",
            )
            .replace(
                "[Primary design](STEER_DESIGN.md)",
                "[Follow-up design](STEER_REPEAT.md)",
            )
        )
    return txt


if __name__ == "__main__":
    (HERE / "STEER_TABLES.md").write_text(
        tables(json.loads((HERE / "steer_summary.json").read_text()))
        + "\n"
        + tables(json.loads((HERE / "steer_repeat_summary.json").read_text()), True)
    )
