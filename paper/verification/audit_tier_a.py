"""Recompute paired quantities from the raw arrays before promoting a new Tier A run."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def verify(data):
    count = 0

    def walk(obj):
        nonlocal count
        if not isinstance(obj, dict):
            return
        if "exact_bpb" in obj:
            nll = np.array(obj["per_span_nll"])
            bpb = np.array(obj["per_span_bpb"])
            if not (nll.shape == bpb.shape == (10,)):
                raise ValueError('Check failed: nll.shape == bpb.shape == (10,)')
            if not (np.isfinite(nll).all() and np.isfinite(bpb).all()):
                raise ValueError('Check failed: np.isfinite(nll).all() and np.isfinite(bpb).all()')
            np.testing.assert_allclose(nll * 512 / np.log(2) / obj["target_bytes"], bpb, rtol=1e-10)
            if not (abs(float(bpb.mean()) - obj["exact_bpb"]) < 5.01e-6):
                raise ValueError('Check failed: abs(float(bpb.mean()) - obj["exact_bpb"]) < 5.01e-6')
            count += 1
        for v in obj.values():
            walk(v)

    walk(data)
    for name in ("68m_s137", "164m_s42"):
        pair = data["a1_a3"]["pairs"][name]
        model = data["a2_a4_a5"]["models"]["anchor_" + name]
        if not (model["sha256"] == pair["anchor_sha256"]):
            raise ValueError('Check failed: model["sha256"] == pair["anchor_sha256"]')
        slopes = model["slope_controls"]
        for layer, neg in slopes["negative_heads"].items():
            rand = slopes["random_heads"][layer]
            if not (len(rand) == len(neg) and not set(neg).intersection(rand)):
                raise ValueError('Check failed: len(rand) == len(neg) and not set(neg).intersection(rand)')
        for domain in ("code", "eng"):
            anchor = pair["anchor_a1"][domain]
            kimi = pair["kimi_a1"][domain]
            fixed = pair["a3_inference_time_scaling_on_kimi"][domain]["ssmax_1.0"]
            if not (fixed["1024"]["per_span_bpb"] == kimi["1024"]["per_span_bpb"]):
                raise ValueError('Check failed: fixed["1024"]["per_span_bpb"] == kimi["1024"]["per_span_bpb"]')
            one = slopes[domain]["1024"]
            if not (one["normal"]["per_span_bpb"] == one["extrap_one"]["per_span_bpb"]):
                raise ValueError('Check failed: one["normal"]["per_span_bpb"] == one["extrap_one"]["per_span_bpb"]')
            for L in ("1024", "16384"):
                if not (slopes[domain][L]["normal"]["per_span_bpb"] == anchor[L]["per_span_bpb"]):
                    raise ValueError('Check failed: slopes[domain][L]["normal"]["per_span_bpb"] == anchor[L]["per_span_bpb"]')
                for key, row in slopes[domain][L].items():
                    if key == "normal":
                        continue
                    delta = np.subtract(row["per_span_bpb"], anchor[L]["per_span_bpb"])
                    if not (abs(delta.mean() - row["delta_vs_full_bpb"]["mean_diff"]) < 5.01e-6):
                        raise ValueError('Check failed: abs(delta.mean() - row["delta_vs_full_bpb"]["mean_diff"]) < 5.01e-6')
            for L in ("4096", "8192", "16384"):
                def change(d):
                    return np.subtract(d[L]["per_span_bpb"], d["1024"]["per_span_bpb"])
                diff = change(anchor) - change(kimi)
                if not (abs(diff.mean() - pair["a1_paired"][domain][L]["did_D_L"]["mean_diff"]) < 5.01e-6):
                    raise ValueError('Check failed: abs(diff.mean() - pair["a1_paired"][domain][L]["did_D_L"]["mean_diff"]) < 5.01e-6')

        result = data["a6_lambada"]["pairs"][name]
        for role in ("anchor", "kimi"):
            item = result[role]
            if not (result[role + "_sha256"] == pair[role + "_sha256"]):
                raise ValueError('Check failed: result[role + "_sha256"] == pair[role + "_sha256"]')
            if not (len(item["item_hits"]) == len(item["item_nll"]) == 5153):
                raise ValueError('Check failed: len(item["item_hits"]) == len(item["item_nll"]) == 5153')
            if not (sum(item["item_hits"]) == item["hits"]):
                raise ValueError('Check failed: sum(item["item_hits"]) == item["hits"]')
            if not (abs(math.exp(np.mean(item["item_nll"])) - item["word_ppl"]) < .000501):
                raise ValueError('Check failed: abs(math.exp(np.mean(item["item_nll"])) - item["word_ppl"]) < .000501')
        diffs = np.subtract(result["anchor"]["item_hits"], result["kimi"]["item_hits"])
        a, b = int((diffs == 1).sum()), int((diffs == -1).sum())
        p = result["paired_acc_diff"]
        if not ((a, b) == (p["a_only_wins"], p["b_only_wins"])):
            raise ValueError('Check failed: (a, b) == (p["a_only_wins"], p["b_only_wins"])')
        if not (math.isclose(binomtest(a, a+b).pvalue, p["mcnemar_p"], rel_tol=1e-10)):
            raise ValueError('Check failed: math.isclose(binomtest(a, a+b).pvalue, p["mcnemar_p"], rel_tol=1e-10)')
    for model in data["a2_a4_a5"]["models"].values():
        for row in model["a5_v0_geometry"].values():
            if not (abs(row["energy_ratio"] - 1 - row["cross_term"] - row["injection_energy"]) < .0002):
                raise ValueError('Check failed: abs(row["energy_ratio"] - 1 - row["cross_term"] - row["injection_energy"]) < .0002')
        for domain in model["a2_interventions"].values():
            for length in ("1024", "8192"):
                arms = domain[length]
                if not ({"delay1_v0", "delay8_v0", "delay32_v0", "donor_v0", "past32_v0"} <= arms.keys()):
                    raise ValueError('Check failed: {"delay1_v0", "delay8_v0", "delay32_v0", "donor_v0", "past32_v0"} <= arms.keys()')
                for key, arm in arms.items():
                    if key != "full":
                        d = np.subtract(arm["per_span_bpb"], arms["full"]["per_span_bpb"])
                        stats = arm["delta_vs_full_bpb"]
                        if not (abs(d.mean() - stats["mean_diff"]) < 5.01e-6):
                            raise ValueError('Check failed: abs(d.mean() - arm["delta_vs_full_bpb"]["mean_diff"]) < 5.01e-6')
                        if "t_stat" in stats and float(d.std(ddof=1)) > 0:
                            expected_t = float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d))))
                            if abs(expected_t - stats["t_stat"]) > 0.05:
                                raise ValueError(f"Check failed: t_stat mismatch for {key}: {expected_t} vs {stats['t_stat']}")
        a4 = model.get("a4_attention_entropy")
        if a4 is not None:
            checked_a4 = 0
            for cond in ("full", "disable_logn"):
                for layer_rec in a4[cond].values():
                    for pos_rec in layer_rec.values():
                        if not isinstance(pos_rec, dict) or "mean_entropy" not in pos_rec or "per_span" not in pos_rec:
                            raise ValueError("Missing mean_entropy or per_span in a4_attention_entropy")
                        me = pos_rec["mean_entropy"]
                        if not (math.isfinite(me) and me >= 0.0):
                            raise ValueError(f"Invalid mean_entropy: {me}")
                        head_vals = [
                            float(x)
                            for span in pos_rec["per_span"]
                            for x in span["entropy_per_head"]
                        ]
                        if not head_vals or not all(math.isfinite(x) and x >= 0.0 for x in head_vals):
                            raise ValueError("Invalid entropy_per_head value in a4_attention_entropy")
                        if abs(me - float(np.mean(head_vals))) >= 5.01e-5:
                            raise ValueError(
                                f"a4 mean_entropy mismatch: {me} vs {float(np.mean(head_vals))}"
                            )
                        checked_a4 += 1
            if checked_a4 == 0:
                raise ValueError("Expected non-empty a4_attention_entropy records")
    print(f"Verified {count} span arrays, intervention deltas, in-range invariants and all four LAMBADA item vectors.")


if __name__ == "__main__":
    default_results = Path(__file__).with_name("tier_a_results.json")
    if not default_results.exists():
        alt = Path(__file__).resolve().parents[1] / "results" / "tier_a_results.json"
        if alt.exists():
            default_results = alt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=default_results)
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    source = Path(__file__).with_name("tier_a_causal_suite.py")
    if not (hashlib.sha256(source.read_bytes()).hexdigest() == data[source.name + "_sha256"]):
        raise ValueError("Frozen Tier A source sha256 mismatch")
    verify(data)
