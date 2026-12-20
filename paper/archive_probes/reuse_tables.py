"""Generate Markdown tables from the audited follow-up JSON."""

import json

from paper.archive_probes.reuse_probe import ARMS, HERE, SEEDS, scales


def interval(q):
    return f"{q['avg']:+.6f} [{q['lo']:+.6f}, {q['hi']:+.6f}]"


def render(data):
    v = data["training"]
    out = [
        "# Supplementary results for the shared-value studies",
        "",
        "Losses are bits per target byte. Values in brackets are 95% intervals. For the small training experiment each observation is a seed. For the 68M tests the intervals are paired document bootstraps conditional on the trained checkpoints. See the [protocols and interpretation](REUSE_RESULTS.md).",
        "",
        "## Small hybrid training",
        "",
        "| Training rule | Inference scale | Python | English | Mean |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in ARMS:
        for s in scales(a):
            k = str(s)
            q = v[a][k]
            out.append(
                f"| {a} | {'absent' if a == 'base' else k} | {q['code']['avg']:.6f} | {q['eng']['avg']:.6f} | {q['both']['avg']:.6f} |"
            )
    out += [
        "",
        "### Paired contrasts",
        "",
        "Positive benefits favor the named intervention. A positive cost indicates harm. Excess is the deletion penalty under full feedback minus the penalty under blocking. Interaction compares how much missing-source training reduces the deletion penalty under full versus blocked feedback.",
        "",
        "| Contrast | Python | English | Both [95% interval] | Positive seeds |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, q in v.items():
        if isinstance(q, dict) and "both" in q:
            out.append(
                f"| {key.replace('_', ' ')} | {q['code']['avg']:+.6f} | {q['eng']['avg']:+.6f} | {interval(q['both'])} | {q['both']['wins']}/8 |"
            )
    out += [
        "",
        "### Seed-level outcomes",
        "",
        "| Seed | Extra deletion cost | Full vs blocked benefit | Full vs base benefit | Intact cost of masking | Benefit when removed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i, seed in enumerate(SEEDS):
        nums = [
            v[k]["both"]["seeds"][i]
            for k in (
                "excess",
                "full_benefit",
                "full_over_base",
                "missing_intact_cost",
                "missing_cut_benefit",
            )
        ]
        out.append(f"| {seed} | " + " | ".join(f"{n:+.6f}" for n in nums) + " |")
    for study, title in (
        ("depth", "Recipient groups"),
        ("taps", "Current and preceding tokens"),
    ):
        out += ["", f"## {title}", ""]
        for subset in ("filtered", "original"):
            out += [
                "### " + subset.capitalize() + " panel",
                "",
                "Full and blocked columns report changes from intact or contrasts of those changes. The remaining columns report full minus blocked. Each seed averages both domains equally. Each domain averages both seeds equally.",
                "",
                "| Edit | Full | Blocked | Seed 42 | Seed 137 | Python | English | Difference [95% interval] |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for k, q in data[study][subset].items():
                e = q["excess"]
                vals = [
                    q["full"]["mean"]["avg"],
                    q["blocked"]["mean"]["avg"],
                    e["42"]["avg"],
                    e["137"]["avg"],
                    e["mean"]["code"],
                    e["mean"]["eng"],
                ]
                out.append(
                    "| "
                    + k.replace("_", " ")
                    + " | "
                    + " | ".join(f"{x:+.6f}" for x in vals)
                    + " | "
                    + interval(e["mean"])
                    + " |"
                )
            out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    from paper.archive_probes.steady_probe import SEEDS as FRESH

    print(render(json.loads((HERE / "reuse_summary.json").read_text())))
    v = json.loads((HERE / "steady_summary.json").read_text())
    print("## Constant multiplier confirmation on eight further starts")
    print(
        "\nThe attenuated model uses 0.75 in training and ordinary prediction. The full model uses 1. The cut saving is full loss minus attenuated loss after deletion. A positive ordinary cost means that attenuation harmed intact prediction."
    )
    print(
        "\n| Contrast | Python | English | Both [95% interval] | Positive seeds |\n|---|---:|---:|---:|---:|"
    )
    for key, q in v.items():
        if isinstance(q, dict) and "both" in q:
            print(
                f"| {key.replace('_', ' ')} | {q['code']['avg']:+.6f} | {q['eng']['avg']:+.6f} | {interval(q['both'])} | {q['both']['wins']}/8 |"
            )
    print(
        "\n| Seed | Original | Full intact | Weaker intact | Full cut | Weaker cut |\n|---|---:|---:|---:|---:|---:|"
    )
    for i, seed in enumerate(FRESH):
        nums = [
            v[a][k]["both"]["seeds"][i]
            for a, k in (
                ("base", "1.0"),
                ("signed", "1.0"),
                ("steady", "0.75"),
                ("signed", "0.0"),
                ("steady", "0.0"),
            )
        ]
        print(f"| {seed} | " + " | ".join(f"{n:.6f}" for n in nums) + " |")
    u = json.loads((HERE / "local_summary.json").read_text())
    print("\n## Training the simplified source and changing its destinations")
    print(
        "\nThese exploratory comparisons reuse the first eight starts. Positive cost is worse than full training. Positive benefit is better than the ungated original. The last three rows measure changes in intact loss.\n"
    )
    print(
        "| Contrast | Python | English | Both [95% interval] | Positive starts |\n|---|---:|---:|---:|---:|"
    )
    for a, q in u.items():
        fields = (
            [
                (a + " " + k, q[k])
                for k in ("intact", "cut", "penalty", "cost", "benefit")
            ]
            if "intact" in q
            else [(a, q)]
        )
        for label, r in fields:
            print(
                f"| {label.replace('_', ' ')} | {r['code']['avg']:+.6f} | {r['eng']['avg']:+.6f} | {interval(r['both'])} | {r['both']['wins']}/8 |"
            )
    print(
        "\n| Seed | Four positions, both | Current only, both | Four positions, final | Current only, final |\n|---|---:|---:|---:|---:|"
    )
    for i, seed in enumerate(SEEDS):
        nums = [
            u[a]["intact"]["both"]["seeds"][i]
            for a in ("signed", "current", "late", "current_late")
        ]
        print(f"| {seed} | " + " | ".join(f"{n:.6f}" for n in nums) + " |")
    checked = json.loads((HERE / "current_summary.json").read_text())["current"]
    print(
        "\n## Second panel with current-token reuse\n\n| Contrast | Python | English | Both [95% interval] | Positive starts |\n|---|---:|---:|---:|---:|"
    )
    for label in ("intact", "cut", "penalty", "cost", "benefit"):
        r = checked[label]
        print(
            f"| {label} | {r['code']['avg']:+.6f} | {r['eng']['avg']:+.6f} | {interval(r['both'])} | {r['both']['wins']}/8 |"
        )
    print(
        "\n| Seed | Intact | Penalty | Cost vs full | Benefit vs original |\n|---|---:|---:|---:|---:|"
    )
    for i, seed in enumerate(FRESH):
        print(
            f"| {seed} | "
            + " | ".join(
                f"{checked[k]['both']['seeds'][i]:.6f}"
                for k in ("intact", "penalty", "cost", "benefit")
            )
            + " |"
        )
