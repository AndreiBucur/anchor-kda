"""Generate supplementary tables from the checked document aggregates."""

import json

from paper.archive_probes.choice_probe import GROUPS
from paper.archive_probes.route_probe import HERE


def interval(x, scale=1):
    return f"{x['avg'] * scale:+.5f} [{x['lo'] * scale:+.5f}, {x['hi'] * scale:+.5f}]"


def tables():
    confirm = json.loads((HERE / "choice_summary.json").read_text())
    screen = json.loads((HERE / "choice_time_summary.json").read_text())
    lines = [
        "# Shortcut deletion and the next predicted token",
        "",
        "[Results](CHOICE_RESULTS.md) · [Design](CHOICE_DESIGN.md) · [Training-time contrast](CHOICE_TIME.md)",
        "",
        "All rates use percentages. Differences of rates use percentage points. Loss and its components use bits per decoded target byte. Each document has 128 targets. The uncertainty intervals resample documents within each domain, keeping the two training pairs fixed. All reported intervals are unadjusted.",
        "",
    ]
    for title, d, age in (
        ("Confirmation", confirm, "200"),
        ("Screen", screen, "40"),
        ("Screen", screen, "200"),
        ("Screen, paired change", screen, "growth"),
    ):
        r = d[age]
        lines += [
            f"## {title} · {age + 'M training tokens' if age != 'growth' else '200M minus 40M'}",
            "",
            f"Python windows {d['windows'][0]}, English windows {d['windows'][1]}. Excess means full minus blocked.",
            "",
            "| Quantity | Full, 95% interval | Blocked, 95% interval | Excess, 95% interval |",
            "|---|---:|---:|---:|",
        ]
        for k, name in (
            ("acc1", "Intact top one"),
            ("acch", "Half-strength top one"),
            ("acc0", "Removed top one"),
            ("accuracy_cost", "Accuracy loss"),
            ("half_accuracy_cost", "Accuracy loss at half"),
            ("flip", "Changed choice"),
            ("half_flip", "Changed choice at half"),
            ("loss_cost", "Loss increase"),
            ("half_cost", "Loss increase at half"),
            ("flipped_loss", "Changed choice contribution"),
            ("stable_loss", "Unchanged choice contribution"),
            ("bend", "Curvature"),
            ("convex", "Log-loss term"),
            ("path", "Path term"),
        ):
            scale = (
                100
                if k
                in (
                    "acc1",
                    "acch",
                    "acc0",
                    "accuracy_cost",
                    "half_accuracy_cost",
                    "flip",
                    "half_flip",
                )
                else 1
            )
            lines.append(
                f"| {name} | "
                + " | ".join(
                    interval(r[a][k]["mean"], scale)
                    for a in ("full", "blocked", "excess")
                )
                + " |"
            )
        lines += [
            "",
            "### Extra accuracy loss from deletion by pair and domain",
            "",
            "| Pair | Python | English | Average, 95% interval |",
            "|---|---:|---:|---:|",
        ]
        for seed in ("42", "137", "mean"):
            u = r["excess"]["accuracy_cost"][seed]
            lines.append(
                f"| {seed} | {u['code'] * 100:+.4f} | {u['eng'] * 100:+.4f} | {interval(u, 100)} |"
            )
        if age != "growth":
            lines += [
                "",
                "### Transition shares and loss contributions",
                "",
                "| Transition | Full share | Blocked share | Full loss | Blocked loss | Excess loss |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for k in GROUPS:
                xs = [100 * r[a][k]["mean"]["avg"] for a in ("full", "blocked")]
                xs.extend(
                    r[a][k + "_loss"]["mean"]["avg"]
                    for a in ("full", "blocked", "excess")
                )
                lines.append(
                    "| "
                    + k.replace("_", " ")
                    + " | "
                    + " | ".join(f"{z:+.5f}" for z in xs)
                    + " |"
                )
            lines += [
                "",
                "On positions with the same incorrect prediction before and after deletion, mean top probability changed as follows. The subset is specific to each model.",
                "",
            ]
            for name in ("full", "blocked"):
                c = r[name]["confidence"]
                lines.append(
                    f"- {name.title()} feedback went from {c['before'] * 100:.3f}% to {c['after'] * 100:.3f}%."
                )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    (HERE / "CHOICE_TABLES.md").write_text(tables())
