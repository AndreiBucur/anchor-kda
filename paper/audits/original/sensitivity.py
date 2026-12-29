"""Re-aggregate existing per-row BPB, pairing models on identical filtered rows."""

import numpy as np


def paired(a, b):
    diff = a - b
    rng = np.random.default_rng(20261218)
    draws = diff[rng.integers(0, len(diff), size=(100000, len(diff)))].mean(axis=1)
    return {
        "n": len(diff),
        "a": round(float(a.mean()), 7),
        "b": round(float(b.mean()), 7),
        "a_minus_b": round(float(diff.mean()), 7),
        "a_wins": int((diff < 0).sum()),
        "paired_doc_ci95": np.quantile(draws, [0.025, 0.975]).round(7).tolist(),
    }


def summarize(panels, root, paper, read):
    out = {
        "bootstrap": "100000 paired document resamples, NumPy default_rng(20261218), conditional on these checkpoints"
    }
    phase = root / "phase2_colab"
    main = read(paper / "clean_single_doc_68m_164m.json")["models"]
    small = read(paper / "clean_single_doc_200m_base_signed.json")["models"]
    rope = read(phase / "rope_tf/complete.json")["clean_single_doc_16k"]["yarn_auto"]
    tier = read(paper / "tier_a_results.json")
    for dom in ("code", "eng"):
        panel = panels["single_" + dom]
        keep = np.delete(np.arange(panel["shape"][0]), panel["full_hits"])
        scores = out["single_" + dom] = {}

        def values(data, dom=dom):
            return np.array(data[dom]["by_len"]["16384"]["per_span_bpb"])

        for scale in ("68m_s137", "164m_s42"):
            a = values(main["anchor_" + scale]["ssmax_1.0"])
            k = values(main["kimi_" + scale]["ssmax_1.0"])
            scores[scale + "_fixed_original"] = paired(a, k)
            scores[scale + "_fixed_filtered"] = paired(a[keep], k[keep])
            if scale == "68m_s137":
                scores["anchor_vs_yarn_filtered"] = paired(a[keep], values(rope)[keep])
            drop = panels["tier_" + dom]["target_hits"]
            anch = tier["a2_a4_a5"]["models"]["anchor_" + scale]["slope_controls"][dom][
                "16384"
            ]["ssmax_1.0"]
            kimi = tier["a1_a3"]["pairs"][scale]["a3_inference_time_scaling_on_kimi"][
                dom
            ]["ssmax_1.0"]["16384"]
            delta = np.array(anch["per_span_bpb"]) - kimi["per_span_bpb"]
            out["tier_" + dom + "_" + scale + "_target_filtered_fixed_gap"] = round(
                float(np.delete(delta, drop).mean()), 7
            )
        base, signed = [
            np.mean(
                [
                    values(small[f"{arm}_s{seed}"]["ssmax_1.0"])
                    for seed in (42, 137, 2026)
                ],
                axis=0,
            )
            for arm in ("base", "signed")
        ]
        scores["200m_signed_vs_base_fixed_filtered"] = paired(signed[keep], base[keep])

    arms = {
        "base": "B01 B03 B05",
        "signed": "B02 B04 B06",
        "static": "B07 B08 B09",
        "detached": "D01 D02 D03",
        "half_tanh": "T01 T02 T03",
        "convex": "C01 C02 C03",
        "logn": "B13 B14 B15",
        "signed_logn": "B16 B17 B18",
    }
    for mode in ("full_hits", "target_hits"):
        scores = out["hold200_drop_" + mode] = {}
        for arm, tags in arms.items():
            per_seed = []
            for tag in tags.split():
                if tag[0] == "C" or tag in ["B13", "B14", "B15", "B16", "B17", "B18"]:
                    folder = phase
                else:
                    run = (
                        "option_b"
                        if tag in ["B05", "B06", "B09", "D03", "T01", "T02", "T03"]
                        else "continuation200"
                    )
                    folder = root / "runs" / run / "results"
                raw = read(folder / tag / "dev6103.json")["per_span_bpb"]
                per_seed.append(
                    float(
                        np.mean(
                            [
                                np.delete(
                                    raw[d]["packed"], panels["hold_" + d][mode]
                                ).mean()
                                for d in ("code", "eng")
                            ]
                        )
                    )
                )
            scores[arm] = {
                "seeds_42_137_2026": np.round(per_seed, 7).tolist(),
                "mean": round(float(np.mean(per_seed)), 7),
            }
    return out
