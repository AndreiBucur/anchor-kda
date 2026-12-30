"""Build and verify the 68M 1.0B-token Transformer++ (RoPE + YaRN) summary (`paper/rope_tf_1b.json`).

Compacts the archived Stage B evaluation bundle (`complete.json`) into a clean,
CI-verifiable JSON artifact covering:
  1. Stage 3 `gold_eval` (1K--16K Code, 1K--8K Eng, NIAH copy/overwrite, 16K KV state)
     under BOTH Native RoPE and Training-Free YaRN (`s = L / 1024`).
  2. Archived single-document 1K--16K spans + 16K foreign-prefix control
     (`19` Python + `20` English, 0 `<|endoftext|>`).
  3. External zero-shot suite (WikiText-103, PIQA, ARC-Easy, WinoGrande,
     custom-prompt HellaSwag 2K) + full 5,153-item LAMBADA-OpenAI + `hold200` 1K.

Usage:
    python3 -m paper.rope_tf_1b --rebuild --archive-dir /path/to/phase2_colab/rope_tf
    python3 -m paper.rope_tf_1b --verify
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"
OUT_PATH = PAPER / "rope_tf_1b.json"
DEFAULT_ROPE_ARCHIVE = Path(
    os.environ.get("ANCHOR_KDA_ROPE_DIR", str(REPO / "rung2_gpu/runs/phase2_colab/rope_tf"))
)


def _strip_per_seq(d: dict[str, Any]) -> dict[str, Any]:
    return {k: {kk: vv for kk, vv in v.items() if kk != "per_seq_bpb"} for k, v in d.items()}


def rebuild(archive_dir: Path = DEFAULT_ROPE_ARCHIVE) -> dict[str, Any]:
    raw = json.loads((archive_dir / "complete.json").read_text(encoding="utf-8"))
    gn = raw["gold_eval_native_rope"]
    gy = raw["gold_eval_yarn"]

    clean_16k = {}
    for mode in ("native_rope", "yarn_auto"):
        clean_16k[mode] = {}
        for dom in ("code", "eng"):
            r = raw["clean_single_doc_16k"][mode][dom]
            clean_16k[mode][dom] = {
                "n_docs": r["n_docs"],
                "target_len": r["target_len"],
                "by_len": {L: {"mean_bpb": r["by_len"][L]["mean_bpb"], "se_bpb": r["by_len"][L]["se_bpb"]} for L in ("1024", "4096", "8192", "16384")},
                "drift_1k_to_16k": round(r["by_len"]["16384"]["mean_bpb"] - r["by_len"]["1024"]["mean_bpb"], 6),
                "foreign_16k_bpb": r["foreign_control"]["foreign_mean_bpb"],
                "real_prefix_gain_bpb": r["foreign_control"]["real_prefix_gain_bpb"],
            }

    report = {
        "meta": {
            "arch": "transformer_rope",
            "params": raw["train_meta"]["params"],
            "ffn_hidden": raw["train_meta"]["ffn_hidden"],
            "seed": raw["train_meta"]["seed"],
            "tokens_trained": raw["train_meta"]["tokens_trained"],
            "n_steps": raw["train_meta"]["n_steps"],
            "data_sha256": raw["train_meta"]["data_sha256"],
            "ckpt_sha256": raw["ckpt_sha256"],
            "final_train_loss": raw["train_meta"]["final_train_loss"],
            "pool_meta": raw["clean_single_doc_16k"]["pool_meta"],
        },
        "gold_eval_native_rope": {
            "code_bpb": _strip_per_seq(gn["code_bpb"]),
            "eng_bpb": _strip_per_seq(gn["eng_bpb"]),
            "niah_copy": gn["niah_copy"],
            "niah_overwrite": gn["niah_overwrite"],
            "state_zero_shot": gn["state_zero_shot"],
            "inference_scaling": gn["inference_scaling"],
        },
        "gold_eval_yarn": {
            "code_bpb": _strip_per_seq(gy["code_bpb"]),
            "eng_bpb": _strip_per_seq(gy["eng_bpb"]),
            "niah_copy": gy["niah_copy"],
            "niah_overwrite": gy["niah_overwrite"],
        },
        "clean_single_doc_16k": clean_16k,
        "hold200": raw["hold200"],
        "zeroshot": raw["zeroshot"],
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {OUT_PATH}")
    return report


def verify(path: Path = OUT_PATH) -> dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))
    if not (d["meta"]["data_sha256"] == optb["meta"]["seed_signatures_step6103"]["42"]["data_sha256"]):
        raise ValueError('Check failed: d["meta"]["data_sha256"] == optb["meta"]["seed_signatures_step6103"]["42"]["data_sha256"]')
    if not (d["meta"]["params"] == 67_549_184):
        raise ValueError('Check failed: d["meta"]["params"] == 67_549_184')
    if not (d["meta"]["tokens_trained"] == 999_981_056):
        raise ValueError('Check failed: d["meta"]["tokens_trained"] == 999_981_056')
    if not (d["gold_eval_native_rope"]["code_bpb"]["1024"]["val_bpb"] == d["gold_eval_yarn"]["code_bpb"]["1024"]["val_bpb"]):
        raise ValueError('Check failed: d["gold_eval_native_rope"]["code_bpb"]["1024"]["val_bpb"] == d["gold_eval_yarn"]["code_bpb"]["1024"]["val_bpb"]')
    if not (d["gold_eval_yarn"]["code_bpb"]["16384"]["val_bpb"] < d["gold_eval_native_rope"]["code_bpb"]["16384"]["val_bpb"]):
        raise ValueError('Check failed: d["gold_eval_yarn"]["code_bpb"]["16384"]["val_bpb"] < d["gold_eval_native_rope"]["code_bpb"]["16384"]["val_bpb"]')
    if not (d["zeroshot"]["lambada_full"]["n_items"] == 5153):
        raise ValueError('Check failed: d["zeroshot"]["lambada_full"]["n_items"] == 5153')
    lam = d["zeroshot"]["lambada_full"]
    n_items = lam["n_items"]
    acc = lam["exact_acc"]
    hits = lam["hits"] if "hits" in lam else round(acc * n_items)
    if not (0 <= hits <= n_items and abs(acc - hits / n_items) <= 5.01e-5):
        raise ValueError("LAMBADA exact_acc disagrees with hits in rope_tf_1b")
    if not (lam["word_ppl"] > 1.0 and abs(math.log(lam["word_ppl"]) - lam["word_nll"]) <= 5.01e-5):
        raise ValueError("LAMBADA word_ppl disagrees with word_nll in rope_tf_1b")
    if "exact_acc_se" in lam:
        exp_se = math.sqrt(acc * (1.0 - acc) / n_items)
        if abs(lam["exact_acc_se"] - exp_se) > 5.01e-5:
            raise ValueError("LAMBADA exact_acc_se disagrees with binomial SE in rope_tf_1b")
    for mode in ("native_rope", "yarn_auto"):
        for dom in ("code", "eng"):
            sec = d["clean_single_doc_16k"][mode][dom]
            exp_drift = sec["by_len"]["16384"]["mean_bpb"] - sec["by_len"]["1024"]["mean_bpb"]
            if abs(sec["drift_1k_to_16k"] - exp_drift) >= 2e-6:
                raise ValueError(f"drift_1k_to_16k mismatch for {mode}.{dom}")
    print(f"[PASS] Verified {path}")
    return d


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--archive-dir", type=Path, default=DEFAULT_ROPE_ARCHIVE)
    args = p.parse_args()
    if args.rebuild:
        rebuild(args.archive_dir)
        verify()
    else:
        verify()


if __name__ == "__main__":
    main()
