"""Recompute headline statistics from public JSON. Run from repository root."""

import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binomtest


def read(name):
    return json.loads(Path(name + ".json").read_text())


def exact(wins, losses):
    return binomtest(wins, wins + losses).pvalue if wins + losses else 1.0


def quality():
    rows = {}
    for stem in ("stage3_chinchilla", "stage4_scaling", "stage5_qwen_anchor"):
        stage = read("rung2_gpu/" + stem + "_results")
        for model in stage["models"]:
            for dom, lengths in [
                ("code", [1024, 4096, 8192, 16384]),
                ("eng", [1024, 4096, 8192]),
            ]:
                factor = math.log(2) * stage["dataset"]["bytes_per_tok_" + dom]
                for length in lengths:
                    cell = model["gold_eval"][dom + "_bpb"][str(length)]
                    assert cell["n_seqs"] * length == cell["eval_tokens"] == 262144
                    assert abs(cell["val_bpb"] - cell["val_nll"] / factor) < 1e-5
            assert model["tag"] not in rows
            rows[model["tag"]] = model
    out = {}
    for base, alt in [
        ("a1_20m_kimi", "a2_20m_nexus7"),
        ("kimi_kda_s42", "nexus7_s42"),
        ("kimi_kda_s137", "nexus7_s137"),
        ("c1_150m_kimi", "c2_150m_nexus7"),
        ("b1_68m_adamw_kimi", "b2_68m_adamw_nexus7"),
        ("qwen_gdn_80m", "anchor_gdn_80m"),
    ]:
        b, a = rows[base], rows[alt]
        assert a["curve"][-1]["tokens"] == b["curve"][-1]["tokens"]
        delta = {
            d + "_" + length: round(
                val["val_bpb"] - b["gold_eval"][d][length]["val_bpb"], 6
            )
            for d in ("code_bpb", "eng_bpb")
            for length, val in a["gold_eval"][d].items()
        }
        out[alt] = {
            "reference": base,
            "delta_bpb": delta,
            "wins": sum(x < 0 for x in delta.values()),
            "extra_params": a["params"] - b["params"],
            "train_only_usd": [b["train_gpu_usd"], a["train_gpu_usd"]],
            "speed_change_pct": round(
                100 * (a["train_tok_per_s"] / b["train_tok_per_s"] - 1), 3
            ),
        }
        if alt in ("nexus7_s42", "nexus7_s137"):
            target = b["curve"][-1]
            short = min(a["curve"], key=lambda x: abs(x["tokens"] - 900_000_000))
            out[alt]["900M_vs_1B"] = {
                k: round(short[k] - target[k], 6)
                for k in ("gpu_usd", "code_bpb_1x", "eng_bpb_1x")
            }
    return out


def ood():
    zs = read("paper/zeroshot_eval")["pairs"]
    lamb = read("paper/tier_a_results")["a6_lambada"]["pairs"]
    result, family = {}, {}
    for scale, pair in zs.items():
        p = lamb[scale]
        for role in ("anchor", "kimi"):
            assert p[role + "_sha256"] == pair[role]["sha256"]
            assert len(p[role]["item_hits"]) == len(p[role]["item_nll"]) == 5153
            assert abs(math.exp(mean(p[role]["item_nll"])) - p[role]["word_ppl"]) < 0.01
        a, b = [np.array(p[r]["item_hits"]) for r in ("anchor", "kimi")]
        assert set(a) == set(b) == {0, 1}
        diff = a - b
        prob = exact(int(sum(diff == 1)), int(sum(diff == -1)))
        assert math.isclose(prob, p["paired_acc_diff"]["mcnemar_p"])
        result[scale] = {"lambada_net_hits": int(diff.sum()), "p": prob}
        a, b = pair["anchor"], pair["kimi"]
        result[scale]["wiki_corpus_delta"] = round(
            a["wikitext103"]["exact_bpb"] - b["wikitext103"]["exact_bpb"], 6
        )
        result[scale]["wiki_mean_chunk_delta"] = pair["paired_anchor_minus_kimi"][
            "wikitext103_bpb"
        ]["mean_diff"]
        for task in ("piqa", "arc_easy", "winogrande", "hellaswag_std"):
            for metric in ("acc", "acc_norm"):
                if metric not in a[task]:
                    continue
                key = task + "_" + metric
                n = a[task]["n"]
                hits = round(a[task][metric] * n) - round(b[task][metric] * n)
                result[scale][key + "_net_hits"] = hits
                stats = pair["paired_anchor_minus_kimi"].get(key)
                if stats is None:
                    assert key == "hellaswag_std_acc"
                    continue
                w, l = stats["anchor_only_wins"], stats["kimi_only_wins"]
                assert w - l == hits and w + l <= n
                assert math.isclose(exact(w, l), stats["mcnemar_p"])
                if metric == "acc_norm" or task == "winogrande":
                    family[scale + "_" + key] = exact(w, l)
    high = 0.0
    result["exploratory_Holm_8_primary_MC"] = holm = {}
    for i, (name, p) in enumerate(sorted(family.items(), key=lambda x: x[1])):
        high = max(high, min(1.0, p * (len(family) - i)))
        holm[name] = high
    return result


if __name__ == "__main__":
    print(json.dumps({"paired_training": quality(), "zero_shot": ood()}, indent=2))
