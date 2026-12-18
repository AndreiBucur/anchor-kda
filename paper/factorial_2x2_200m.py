"""Build and verify the clean 2x2 matched-init factorial summary (`paper/factorial_2x2_200m.json`).

Combines the four cryptographically matched seed-42 200M-token 68M runs (identical
`shared_sha256`, `batch_sha256`, `data_sha256`, `lr_scale`, ZERO beta in (0,2), ZERO RNG shift):
  - `B01` (`base`):        no v0, no Log-N
  - `B13` (`logn`):        no v0, learned affine Log-N (`logn_ref_len=1024`)
  - `B02` (`signed`):      signed token-gated v0, no Log-N
  - `B16` (`signed_logn`): signed token-gated v0 + learned affine Log-N

Evaluates all four arms on:
  1. `hold200` 1K packed (full 256+256 and target-clean 174+254 zero-overlap subset) with
     paired cluster-block bootstrap 95% CIs.
  2. Verified 0%-overlap pure single-document 1K--16K spans (`19` Python + `20` English,
     0 `<|endoftext|>` boundaries) under BOTH native scaling and common fixed Log-N (`ssmax_1.0`),
     plus 16K foreign-prefix utilization controls.

Usage:
    python3 -m paper.factorial_2x2_200m --rebuild --archive-dir /path/to/phase2_colab
    python3 -m paper.factorial_2x2_200m --verify    # runs anywhere on committed JSON
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from paper.overlap_audit import _cluster_block_bootstrap

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"
OUT_PATH = PAPER / "factorial_2x2_200m.json"
DEFAULT_PHASE2_ARCHIVE = Path(
    os.environ.get("ANCHOR_KDA_PHASE2_DIR", str(REPO / "rung2_gpu/runs/phase2_colab"))
)


def _paired_span_boot(a: list[float], b: list[float], seed: int = 20261218, n_draws: int = 10000) -> dict[str, Any]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    rng = np.random.default_rng(seed)
    draws = diff[rng.integers(0, len(diff), size=(n_draws, len(diff)))].mean(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "mean_diff": round(float(diff.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "a_wins": int((diff < 0).sum()),
        "n": int(len(diff)),
    }


def rebuild(archive_dir: Path = DEFAULT_PHASE2_ARCHIVE) -> dict[str, Any]:
    optb = json.loads((PAPER / "option_b_results.json").read_text())
    ov = json.loads((PAPER / "overlap_audit.json").read_text())
    bs_c16 = json.loads((PAPER / "clean_single_doc_200m_base_signed.json").read_text())

    b01_dev = json.loads((REPO / "rung2_gpu/runs/continuation200/results/B01/dev6103.json").read_text())
    b02_dev = json.loads((REPO / "rung2_gpu/runs/continuation200/results/B02/dev6103.json").read_text())
    b13_comp = json.loads((archive_dir / "B13/complete.json").read_text())
    b16_comp = json.loads((archive_dir / "B16/complete.json").read_text())
    b13_dev = json.loads((archive_dir / "B13/dev6103.json").read_text())
    b16_dev = json.loads((archive_dir / "B16/dev6103.json").read_text())
    b13_c16 = json.loads((archive_dir / "B13/clean_single_doc_16k.json").read_text())
    b16_c16 = json.loads((archive_dir / "B16/clean_single_doc_16k.json").read_text())

    # Verify cryptographic 4-way signature parity with Table 10 (`option_b_results.json`) seed 42
    ref_sig = optb["meta"]["seed_signatures_step6103"]["42"]
    for tag, comp in (("B13", b13_comp), ("B16", b16_comp)):
        assert comp["sig_check"] == {
            "step": 6103,
            "seed": 42,
            "shared_sha256_match": True,
            "batch_sha256_match": True,
            "lr_scale_match": True,
            "data_sha256_match": True,
        }, f"Signature mismatch on {tag}: {comp['sig_check']}"

    tc_code = [i for i in range(256) if i not in set(ov["hold200_target_clean"]["code_hit_indices"])]
    tc_eng = [i for i in range(256) if i not in set(ov["hold200_target_clean"]["eng_hit_indices"])]
    all_idx = list(range(256))

    arms_dev = {
        "base": ("B01", b01_dev),
        "logn": ("B13", b13_dev),
        "signed": ("B02", b02_dev),
        "signed_logn": ("B16", b16_dev),
    }
    hold200: dict[str, Any] = {}
    for arm, (tag, dev) in arms_dev.items():
        c = np.asarray(dev["per_span_bpb"]["code"]["packed"], dtype=np.float64)
        e = np.asarray(dev["per_span_bpb"]["eng"]["packed"], dtype=np.float64)
        hold200[arm] = {
            "tag": tag,
            "full_code": float(c.mean()),
            "full_eng": float(e.mean()),
            "full_mean": float(0.5 * (c.mean() + e.mean())),
            "clean_code": float(c[tc_code].mean()),
            "clean_eng": float(e[tc_eng].mean()),
            "clean_mean": float(0.5 * (c[tc_code].mean() + e[tc_eng].mean())),
        }

    # Exact paired cluster-block bootstrap contrasts on hold200
    def _pair_hold(a_arm: str, b_arm: str, clean: bool) -> dict[str, Any]:
        ac = np.asarray(arms_dev[a_arm][1]["per_span_bpb"]["code"]["packed"], dtype=np.float64)
        ae = np.asarray(arms_dev[a_arm][1]["per_span_bpb"]["eng"]["packed"], dtype=np.float64)
        bc = np.asarray(arms_dev[b_arm][1]["per_span_bpb"]["code"]["packed"], dtype=np.float64)
        be = np.asarray(arms_dev[b_arm][1]["per_span_bpb"]["eng"]["packed"], dtype=np.float64)
        return _cluster_block_bootstrap(
            ac, ae, bc, be, tc_code if clean else all_idx, tc_eng if clean else all_idx
        )

    hold200_contrasts = {
        "full": {
            "logn_minus_base": _pair_hold("logn", "base", False),
            "signed_minus_base": _pair_hold("signed", "base", False),
            "signed_logn_minus_base": _pair_hold("signed_logn", "base", False),
            "signed_logn_minus_signed": _pair_hold("signed_logn", "signed", False),
            "signed_logn_minus_logn": _pair_hold("signed_logn", "logn", False),
        },
        "target_clean": {
            "logn_minus_base": _pair_hold("logn", "base", True),
            "signed_minus_base": _pair_hold("signed", "base", True),
            "signed_logn_minus_base": _pair_hold("signed_logn", "base", True),
            "signed_logn_minus_signed": _pair_hold("signed_logn", "signed", True),
            "signed_logn_minus_logn": _pair_hold("signed_logn", "logn", True),
        },
    }

    # Clean single-document 1K-16K table (0% overlap, 0 EOT)
    c16_src = {
        "base": bs_c16["models"]["base_s42"],
        "logn": b13_c16,
        "signed": bs_c16["models"]["signed_s42"],
        "signed_logn": b16_c16,
    }
    clean_16k: dict[str, Any] = {}
    for arm, src in c16_src.items():
        clean_16k[arm] = {}
        for mode in ("native", "ssmax_1.0"):
            clean_16k[arm][mode] = {}
            for dom in ("code", "eng"):
                r = src[mode][dom]
                clean_16k[arm][mode][dom] = {
                    "by_len": {L: r["by_len"][L]["mean_bpb"] for L in ("1024", "4096", "8192", "16384")},
                    "drift_1k_to_16k": round(r["by_len"]["16384"]["mean_bpb"] - r["by_len"]["1024"]["mean_bpb"], 6),
                    "foreign_16k_bpb": r["foreign_control"]["foreign_mean_bpb"],
                    "real_prefix_gain_bpb": r["foreign_control"]["real_prefix_gain_bpb"],
                }

    # Key paired 16K single-doc contrasts (exact per-span bootstrap)
    c16_contrasts: dict[str, Any] = {}
    for dom in ("code", "eng"):
        def _spans(arm: str, mode: str, L: str = "16384") -> list[float]:
            return c16_src[arm][mode][dom]["by_len"][L]["per_span_bpb"]

        c16_contrasts[dom] = {
            "base_fixed_minus_logn_native_16k": _paired_span_boot(_spans("base", "ssmax_1.0"), _spans("logn", "native")),
            "signed_fixed_minus_base_fixed_16k": _paired_span_boot(_spans("signed", "ssmax_1.0"), _spans("base", "ssmax_1.0")),
            "signed_fixed_minus_signed_logn_native_16k": _paired_span_boot(
                _spans("signed", "ssmax_1.0"), _spans("signed_logn", "native")
            ),
            "signed_fixed_minus_signed_logn_fixed_16k": _paired_span_boot(
                _spans("signed", "ssmax_1.0"), _spans("signed_logn", "ssmax_1.0")
            ),
            "signed_logn_native_minus_base_native_16k": _paired_span_boot(
                _spans("signed_logn", "native"), _spans("base", "native")
            ),
            "signed_native_minus_logn_native_16k": _paired_span_boot(
                _spans("signed", "native"), _spans("logn", "native")
            ),
        }

    # Check exact additivity on hold200
    d_logn = hold200["logn"]["full_mean"] - hold200["base"]["full_mean"]
    d_signed = hold200["signed"]["full_mean"] - hold200["base"]["full_mean"]
    d_both = hold200["signed_logn"]["full_mean"] - hold200["base"]["full_mean"]

    report = {
        "meta": {
            "seed": 42,
            "step": 6103,
            "tokens": 199983104,
            "signature_ref": ref_sig,
            "pool_meta": b16_c16["pool_meta"],
            "weights_sha256": {
                "B13": b13_comp["weights_sha256"],
                "B16": b16_comp["weights_sha256"],
            },
            "learned_logn_alpha": {
                "B13": b13_c16["learned_logn_alpha"],
                "B16": b16_c16["learned_logn_alpha"],
            },
        },
        "hold200": hold200,
        "hold200_additivity": {
            "delta_logn": round(d_logn, 6),
            "delta_signed": round(d_signed, 6),
            "delta_both": round(d_both, 6),
            "interaction_both_minus_sum": round(d_both - (d_logn + d_signed), 6),
            "v0_share_of_both_pct": round(100.0 * d_signed / d_both, 2),
            "logn_share_of_both_pct": round(100.0 * d_logn / d_both, 2),
        },
        "hold200_contrasts": hold200_contrasts,
        "clean_single_doc_16k": clean_16k,
        "clean_single_doc_16k_contrasts": c16_contrasts,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {OUT_PATH}")
    return report


def verify(path: Path = OUT_PATH) -> dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))
    assert d["meta"]["signature_ref"] == optb["meta"]["seed_signatures_step6103"]["42"]
    for arm in ("base", "logn", "signed", "signed_logn"):
        row = d["hold200"][arm]
        assert abs(row["full_mean"] - 0.5 * (row["full_code"] + row["full_eng"])) < 2e-6
        assert abs(row["clean_mean"] - 0.5 * (row["clean_code"] + row["clean_eng"])) < 2e-6
    add = d["hold200_additivity"]
    assert abs(add["interaction_both_minus_sum"]) < 1e-4
    print(f"[PASS] Verified {path}")
    return d


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--archive-dir", type=Path, default=DEFAULT_PHASE2_ARCHIVE)
    args = p.parse_args()
    if args.rebuild:
        rebuild(args.archive_dir)
        verify()
    else:
        verify()


if __name__ == "__main__":
    main()
