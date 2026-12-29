"""Paired comparisons for the two fixed inference rules on identical targets."""
import argparse
import json
from pathlib import Path

from paper.tier_a_causal_suite import _paired_bootstrap_ci


def compare(data):
    out = {}
    for pair, models in data["a1_a3"]["pairs"].items():
        controls = data["a2_a4_a5"]["models"]["anchor_" + pair]["slope_controls"]
        for domain in ("code", "eng"):
            fixed = models["a3_inference_time_scaling_on_kimi"][domain]["ssmax_1.0"]
            a = controls[domain]["16384"]
            row = {}
            for left, right, key in [
                (a["ssmax_1.0"], fixed["16384"], "common_fixed_anchor_minus_kimi"),
                (a["extrap_one"], a["ssmax_1.0"], "extrap_only_minus_fixed"),
                (a["neg_one"], a["random_one"], "negative_minus_random"),
                (a["extrap_one"], fixed["16384"], "extrap_only_minus_fixed_kimi"),
            ]:
                if not (left["target_bytes"] == right["target_bytes"]):
                    raise ValueError('Check failed: left["target_bytes"] == right["target_bytes"]')
                row[key] = _paired_bootstrap_ci(left["per_span_bpb"], right["per_span_bpb"])
            out[f"{pair}_{domain}"] = row
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare without rewriting the report")
    args = parser.parse_args()
    here = Path(__file__).parent
    controls = compare(json.loads((here / "tier_a_results.json").read_text()))
    report = here / "paired_controls.json"
    if args.verify:
        if controls != json.loads(report.read_text()):
            raise SystemExit("Paired controls differ from the committed report")
    else:
        report.write_text(json.dumps(controls, indent=2) + "\n")
    for group, metrics in controls.items():
        for key, row in metrics.items():
            print(group, key, row["mean_diff"], row["ci95_lo"], row["ci95_hi"])
