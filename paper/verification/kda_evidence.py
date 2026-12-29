"""Recompute the KDA decision table from the archived GPU runs. No training."""

import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
GPU = HERE.parent / "rung2_gpu"
HORIZONS = {"code_bpb": (1024, 4096, 8192, 16384), "eng_bpb": (1024, 4096, 8192)}


def read(path):
    return json.loads(path.read_text())


def models(stage):
    return {m["tag"]: m for m in read(GPU / (stage + "_results.json"))["models"]}


def loss(model, domain, length):
    item = model["gold_eval"][domain][str(length)]
    if not (item["status"] == "ok" and item["eval_tokens"] >= 262144):
        raise ValueError('Check failed: item["status"] == "ok" and item["eval_tokens"] >= 262144')
    return item["val_bpb"]


def evidence():
    s3 = models("stage3_chinchilla")
    s4 = models("stage4_scaling")
    pairs = [
        ("20M Muon", s4["a1_20m_kimi"], s4["a2_20m_nexus7"]),
        *[
            (f"68M Muon, seed {seed}", s3[f"kimi_kda_s{seed}"], s3[f"nexus7_s{seed}"])
            for seed in (42, 137)
        ],
        ("164M Muon", s4["c1_150m_kimi"], s4["c2_150m_nexus7"]),
        ("68M AdamW", s4["b1_68m_adamw_kimi"], s4["b2_68m_adamw_nexus7"]),
    ]
    rows = []
    for label, b, a in pairs:
        if not (b["arch"] == "kda" and a["arch"] == "nexus7_kda"):
            raise ValueError('Check failed: b["arch"] == "kda" and a["arch"] == "nexus7_kda"')
        if not (b["curve"][-1]["tokens"] == a["curve"][-1]["tokens"]):
            raise ValueError('Check failed: b["curve"][-1]["tokens"] == a["curve"][-1]["tokens"]')
        if not (b.get("seed") == a.get("seed")):
            raise ValueError('Check failed: b.get("seed") == a.get("seed")')
        if not (b.get("optimizer") == a.get("optimizer")):
            raise ValueError('Check failed: b.get("optimizer") == a.get("optimizer")')
        deltas = {
            f"{d}_{h}": loss(b, d, h) - loss(a, d, h)
            for d, hs in HORIZONS.items()
            for h in hs
        }
        rows.append(
            {
                "pair": label,
                "tokens": a["curve"][-1]["tokens"],
                "savings_bpb": deltas,
                "wins": sum(x > 0 for x in deltas.values()),
                "code16_reduction_pct": 100
                * deltas["code_bpb_16384"]
                / loss(b, "code_bpb", 16384),
                "train_speed_change_pct": 100
                * (a["train_tok_per_s"] / b["train_tok_per_s"] - 1),
            }
        )
    muon = pairs[1:3]

    def average(fn):
        return [
            mean(fn(m) for m in col) for col in zip(*[p[1:] for p in muon], strict=True)
        ]

    checks = {}
    for _, b, a in muon:
        # Fixed, observed checkpoints, no interpolation or extrapolation.
        (first,) = [r for r in a["curve"] if r["tokens"] == 899776512]
        last = b["curve"][-1]
        if not (last["tokens"] == 999981056 and last["gpu_usd"] == b["train_gpu_usd"]):
            raise ValueError('Check failed: last["tokens"] == 999981056 and last["gpu_usd"] == b["train_gpu_usd"]')
        checks[str(a["seed"])] = {
            "baseline": last,
            "anchor": first,
            "code_saving": last["code_bpb_1x"] - first["code_bpb_1x"],
            "english_saving": last["eng_bpb_1x"] - first["eng_bpb_1x"],
            "training_cost_reduction_pct": 100
            * (1 - first["gpu_usd"] / last["gpu_usd"]),
        }
    optb = read(HERE / "option_b_results.json")
    controlled_3seed = {
        arm: optb["main_200m_3seed"][arm]["mean_3seed"]
        for arm in ("baseline", "detached", "static", "half_tanh", "signed")
    }
    cuda_dec = read(HERE / "decode_bench_cuda.json")["pairs"]
    cuda_decode_16k_b16 = {
        scale: {
            role: {
                mode: cuda_dec[scale][role]["by_batch"]["16"]["16384"][mode]["median_tok_per_s"]
                for mode in ("eager", "fused_0byte", "fused_absorbed")
            }
            for role in ("kimi", "anchor")
        }
        for scale in ("68M (s137)", "164M (s42)")
    }
    targets = read(HERE / "tier_a_results.json")["a6_lambada"]
    lambada = {}
    for k, p in targets["pairs"].items():
        hits = [p[m]["item_hits"] for m in ("kimi", "anchor")]
        if not (all(len(h) == targets["n_items"] == 5153 for h in hits)):
            raise ValueError('Check failed: all(len(h) == targets["n_items"] == 5153 for h in hits)')
        lambada[k] = [sum(h) for h in hits]
    return {
        "pairs": rows,
        "mean_68m_baseline_then_anchor": {
            **{
                f"{d}_{h}": average(lambda m, d=d, h=h: loss(m, d, h))
                for d, hs in HORIZONS.items()
                for h in hs
            },
            **{
                k: average(lambda m, k=k: m[k])
                for k in ("train_tok_per_s", "train_gpu_usd", "peak_vram_gb")
            },
            **{
                k: average(
                    lambda m, k=k: m["gold_eval"]["inference_scaling"]["16384"][k]
                )
                for k in ("state_mb", "decode_tok_per_s")
            },
        },
        "curves_900m_vs_1b": checks,
        "controlled_200m_3seed": controlled_3seed,
        "cuda_decode_16k_b16": cuda_decode_16k_b16,
        "lambada_hits": lambada,
    }


if __name__ == "__main__":
    print(json.dumps(evidence(), indent=2, allow_nan=False))
