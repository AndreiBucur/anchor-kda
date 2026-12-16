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
            assert nll.shape == bpb.shape == (10,)
            assert np.isfinite(nll).all() and np.isfinite(bpb).all()
            np.testing.assert_allclose(nll * 512 / np.log(2) / obj["target_bytes"], bpb, rtol=1e-10)
            assert abs(float(bpb.mean()) - obj["exact_bpb"]) < 5.01e-6
            count += 1
        for v in obj.values():
            walk(v)

    walk(data)
    for name in ("68m_s137", "164m_s42"):
        pair = data["a1_a3"]["pairs"][name]
        model = data["a2_a4_a5"]["models"]["anchor_" + name]
        assert model["sha256"] == pair["anchor_sha256"]
        slopes = model["slope_controls"]
        for layer, neg in slopes["negative_heads"].items():
            rand = slopes["random_heads"][layer]
            assert len(rand) == len(neg) and not set(neg).intersection(rand)
        for domain in ("code", "eng"):
            anchor = pair["anchor_a1"][domain]
            kimi = pair["kimi_a1"][domain]
            fixed = pair["a3_inference_time_scaling_on_kimi"][domain]["ssmax_1.0"]
            assert fixed["1024"]["per_span_bpb"] == kimi["1024"]["per_span_bpb"]
            one = slopes[domain]["1024"]
            assert one["normal"]["per_span_bpb"] == one["extrap_one"]["per_span_bpb"]
            for L in ("1024", "16384"):
                assert slopes[domain][L]["normal"]["per_span_bpb"] == anchor[L]["per_span_bpb"]
                for key, row in slopes[domain][L].items():
                    if key == "normal":
                        continue
                    delta = np.subtract(row["per_span_bpb"], anchor[L]["per_span_bpb"])
                    assert abs(delta.mean() - row["delta_vs_full_bpb"]["mean_diff"]) < 5.01e-6
            for L in ("4096", "8192", "16384"):
                def change(d):
                    return np.subtract(d[L]["per_span_bpb"], d["1024"]["per_span_bpb"])
                diff = change(anchor) - change(kimi)
                assert abs(diff.mean() - pair["a1_paired"][domain][L]["did_D_L"]["mean_diff"]) < 5.01e-6

        result = data["a6_lambada"]["pairs"][name]
        for role in ("anchor", "kimi"):
            item = result[role]
            assert result[role + "_sha256"] == pair[role + "_sha256"]
            assert len(item["item_hits"]) == len(item["item_nll"]) == 5153
            assert sum(item["item_hits"]) == item["hits"]
            assert abs(math.exp(np.mean(item["item_nll"])) - item["word_ppl"]) < .000501
        diffs = np.subtract(result["anchor"]["item_hits"], result["kimi"]["item_hits"])
        a, b = int((diffs == 1).sum()), int((diffs == -1).sum())
        p = result["paired_acc_diff"]
        assert (a, b) == (p["a_only_wins"], p["b_only_wins"])
        assert math.isclose(binomtest(a, a+b).pvalue, p["mcnemar_p"], rel_tol=1e-10)
    for model in data["a2_a4_a5"]["models"].values():
        for row in model["a5_v0_geometry"].values():
            assert abs(row["energy_ratio"] - 1 - row["cross_term"] - row["injection_energy"]) < .0002
        for domain in model["a2_interventions"].values():
            for length in ("1024", "8192"):
                arms = domain[length]
                assert {"delay1_v0", "delay8_v0", "delay32_v0", "donor_v0", "past32_v0"} <= arms.keys()
                for key, arm in arms.items():
                    if key != "full":
                        d = np.subtract(arm["per_span_bpb"], arms["full"]["per_span_bpb"])
                        assert abs(d.mean() - arm["delta_vs_full_bpb"]["mean_diff"]) < 5.01e-6
    print(f"Verified {count} span arrays, intervention deltas, in-range invariants and all four LAMBADA item vectors.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, nargs="?", default=Path(__file__).with_name("tier_a_results.json"))
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    source = Path(__file__).with_name("tier_a_causal_suite.py")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == data[source.name + "_sha256"]
    verify(data)
