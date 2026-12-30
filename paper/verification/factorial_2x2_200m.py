"""Build and verify the archived 3-seed 2x2 matched-init factorial summary (`paper/factorial_2x2_200m.json`).

Combines all 12 cryptographically matched 200M-token 68M runs across 3 independent seeds
(`42, 137, 2026`; identical per-seed `shared_sha256`, `batch_sha256`, `data_sha256`,
`lr_scale`, ordinary beta in (0,1), matched shared tensors):
  - `base`:        `B01` (s42), `B03` (s137), `B05` (s2026) — no v0, no Log-N
  - `logn`:        `B13` (s42), `B14` (s137), `B15` (s2026) — no v0, learned affine Log-N
  - `signed`:      `B02` (s42), `B04` (s137), `B06` (s2026) — signed token-gated v0, no Log-N
  - `signed_logn`: `B16` (s42), `B17` (s137), `B18` (s2026) — signed token-gated v0 + learned Log-N

Evaluates all 12 checkpoints on:
  1. `hold200` 1K packed (full 256+256 and legacy stride-64 subset of 174+254) with
     paired cluster-block bootstrap 95% CIs.
  2. Original single-document 1K--16K spans (`19` Python + `20` English,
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

SEED_SPECS = [
    ("42", "B01", "continuation200", "B13", "B02", "continuation200", "B16"),
    ("137", "B03", "continuation200", "B14", "B04", "continuation200", "B17"),
    ("2026", "B05", "option_b", "B15", "B06", "option_b", "B18"),
]
ARMS = ("base", "logn", "signed", "signed_logn")


def _paired_span_boot(
    a: list[float] | np.ndarray, b: list[float] | np.ndarray, seed: int = 20261218, n_draws: int = 10000
) -> dict[str, Any]:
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

    tc_code = [i for i in range(256) if i not in set(ov["hold200_target_clean"]["code_hit_indices"])]
    tc_eng = [i for i in range(256) if i not in set(ov["hold200_target_clean"]["eng_hit_indices"])]
    all_idx = list(range(256))

    seeds_out: dict[str, Any] = {}
    sig_refs: dict[str, Any] = {}
    weights_sha: dict[str, str] = {}
    learned_alphas: dict[str, Any] = {}
    pool_meta = None

    # Accumulators for 3-seed doc-level paired bootstrap on clean_single_doc_16k
    per_seed_spans: dict[str, dict[str, dict[str, list[np.ndarray]]]] = {
        arm: {mode: {"code": [], "eng": []} for mode in ("native", "ssmax_1.0")} for arm in ARMS
    }

    for sd, tb, b_run, tl, ts, s_run, tsl in SEED_SPECS:
        sig_refs[sd] = optb["meta"]["seed_signatures_step6103"][sd]
        b_dev = json.loads((REPO / f"rung2_gpu/runs/{b_run}/results/{tb}/dev6103.json").read_text())
        s_dev = json.loads((REPO / f"rung2_gpu/runs/{s_run}/results/{ts}/dev6103.json").read_text())
        l_comp = json.loads((archive_dir / f"{tl}/complete.json").read_text())
        sl_comp = json.loads((archive_dir / f"{tsl}/complete.json").read_text())
        l_dev = json.loads((archive_dir / f"{tl}/dev6103.json").read_text())
        sl_dev = json.loads((archive_dir / f"{tsl}/dev6103.json").read_text())
        l_c16 = json.loads((archive_dir / f"{tl}/clean_single_doc_16k.json").read_text())
        sl_c16 = json.loads((archive_dir / f"{tsl}/clean_single_doc_16k.json").read_text())

        for tag, comp in ((tl, l_comp), (tsl, sl_comp)):
            if not (comp["sig_check"] == {
                "step": 6103,
                "seed": int(sd),
                "shared_sha256_match": True,
                "batch_sha256_match": True,
                "lr_scale_match": True,
                "data_sha256_match": True,
            }):
                raise ValueError(f"Signature mismatch on {tag}: {comp['sig_check']}")
            weights_sha[tag] = comp["weights_sha256"]

        learned_alphas[tl] = l_c16["learned_logn_alpha"]
        learned_alphas[tsl] = sl_c16["learned_logn_alpha"]
        if pool_meta is None:
            pool_meta = sl_c16["pool_meta"]
        else:
            if not (pool_meta["pool_sha256"] == sl_c16["pool_meta"]["pool_sha256"]):
                raise ValueError('Check failed: pool_meta["pool_sha256"] == sl_c16["pool_meta"]["pool_sha256"]')

        arms_dev = {"base": (tb, b_dev), "logn": (tl, l_dev), "signed": (ts, s_dev), "signed_logn": (tsl, sl_dev)}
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

        def _pair_hold(a_arm: str, b_arm: str, clean: bool) -> dict[str, Any]:
            ac = np.asarray(arms_dev[a_arm][1]["per_span_bpb"]["code"]["packed"], dtype=np.float64)
            ae = np.asarray(arms_dev[a_arm][1]["per_span_bpb"]["eng"]["packed"], dtype=np.float64)
            bc = np.asarray(arms_dev[b_arm][1]["per_span_bpb"]["code"]["packed"], dtype=np.float64)
            be = np.asarray(arms_dev[b_arm][1]["per_span_bpb"]["eng"]["packed"], dtype=np.float64)
            return _cluster_block_bootstrap(
                ac, ae, bc, be, tc_code if clean else all_idx, tc_eng if clean else all_idx
            )

        hold200_contrasts = {
            scope: {
                "logn_minus_base": _pair_hold("logn", "base", is_clean),
                "signed_minus_base": _pair_hold("signed", "base", is_clean),
                "signed_logn_minus_base": _pair_hold("signed_logn", "base", is_clean),
                "signed_logn_minus_signed": _pair_hold("signed_logn", "signed", is_clean),
                "signed_logn_minus_logn": _pair_hold("signed_logn", "logn", is_clean),
            }
            for scope, is_clean in (("full", False), ("target_clean", True))
        }

        d_logn = hold200["logn"]["full_mean"] - hold200["base"]["full_mean"]
        d_signed = hold200["signed"]["full_mean"] - hold200["base"]["full_mean"]
        d_both = hold200["signed_logn"]["full_mean"] - hold200["base"]["full_mean"]
        additivity = {
            "delta_logn": round(d_logn, 6),
            "delta_signed": round(d_signed, 6),
            "delta_both": round(d_both, 6),
            "interaction_both_minus_sum": round(d_both - (d_logn + d_signed), 6),
            "v0_share_of_both_pct": round(100.0 * d_signed / d_both, 2),
            "logn_share_of_both_pct": round(100.0 * d_logn / d_both, 2),
        }

        c16_src = {
            "base": bs_c16["models"][f"base_s{sd}"],
            "logn": l_c16,
            "signed": bs_c16["models"][f"signed_s{sd}"],
            "signed_logn": sl_c16,
        }
        clean_16k: dict[str, Any] = {}
        for arm, src in c16_src.items():
            clean_16k[arm] = {}
            for mode in ("native", "ssmax_1.0"):
                clean_16k[arm][mode] = {}
                for dom in ("code", "eng"):
                    r = src[mode][dom]
                    per_seed_spans[arm][mode][dom].append(
                        np.asarray(r["by_len"]["16384"]["per_span_bpb"], dtype=np.float64)
                    )
                    clean_16k[arm][mode][dom] = {
                        "by_len": {L: r["by_len"][L]["mean_bpb"] for L in ("1024", "4096", "8192", "16384")},
                        "drift_1k_to_16k": round(r["by_len"]["16384"]["mean_bpb"] - r["by_len"]["1024"]["mean_bpb"], 6),
                        "foreign_16k_bpb": r["foreign_control"]["foreign_mean_bpb"],
                        "real_prefix_gain_bpb": r["foreign_control"]["real_prefix_gain_bpb"],
                    }

        c16_contrasts: dict[str, Any] = {}
        for dom in ("code", "eng"):
            def _spans(arm: str, mode: str) -> list[float]:
                return c16_src[arm][mode][dom]["by_len"]["16384"]["per_span_bpb"]

            c16_contrasts[dom] = {
                "base_fixed_minus_logn_native_16k": _paired_span_boot(_spans("base", "ssmax_1.0"), _spans("logn", "native")),
                "signed_fixed_minus_base_fixed_16k": _paired_span_boot(_spans("signed", "ssmax_1.0"), _spans("base", "ssmax_1.0")),
                "signed_logn_fixed_minus_logn_fixed_16k": _paired_span_boot(
                    _spans("signed_logn", "ssmax_1.0"), _spans("logn", "ssmax_1.0")
                ),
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

        seeds_out[sd] = {
            "tags": {"base": tb, "logn": tl, "signed": ts, "signed_logn": tsl},
            "hold200": hold200,
            "hold200_additivity": additivity,
            "hold200_contrasts": hold200_contrasts,
            "clean_single_doc_16k": clean_16k,
            "clean_single_doc_16k_contrasts": c16_contrasts,
        }

    # Three-seed aggregate means
    mean_hold200: dict[str, Any] = {}
    for arm in ARMS:
        mean_hold200[arm] = {
            k: round(float(np.mean([seeds_out[sd]["hold200"][arm][k] for sd in ("42", "137", "2026")])), 6)
            for k in ("full_code", "full_eng", "full_mean", "clean_code", "clean_eng", "clean_mean")
        }
        mean_hold200[arm]["full_mean_seed_sd"] = round(
            float(np.std([seeds_out[sd]["hold200"][arm]["full_mean"] for sd in ("42", "137", "2026")], ddof=1)), 6
        )

    dm_logn = mean_hold200["logn"]["full_mean"] - mean_hold200["base"]["full_mean"]
    dm_signed = mean_hold200["signed"]["full_mean"] - mean_hold200["base"]["full_mean"]
    dm_both = mean_hold200["signed_logn"]["full_mean"] - mean_hold200["base"]["full_mean"]
    mean_add = {
        "delta_logn": round(dm_logn, 6),
        "delta_signed": round(dm_signed, 6),
        "delta_both": round(dm_both, 6),
        "interaction_both_minus_sum": round(dm_both - (dm_logn + dm_signed), 6),
        "v0_share_of_both_pct": round(100.0 * dm_signed / dm_both, 2),
        "logn_share_of_both_pct": round(100.0 * dm_logn / dm_both, 2),
    }

    mean_c16: dict[str, Any] = {}
    for arm in ARMS:
        mean_c16[arm] = {}
        for mode in ("native", "ssmax_1.0"):
            mean_c16[arm][mode] = {}
            for dom in ("code", "eng"):
                by_len = {
                    L: round(
                        float(
                            np.mean(
                                [seeds_out[sd]["clean_single_doc_16k"][arm][mode][dom]["by_len"][L] for sd in ("42", "137", "2026")]
                            )
                        ),
                        6,
                    )
                    for L in ("1024", "4096", "8192", "16384")
                }
                mean_c16[arm][mode][dom] = {
                    "by_len": by_len,
                    "drift_1k_to_16k": round(by_len["16384"] - by_len["1024"], 6),
                    "foreign_16k_bpb": round(
                        float(
                            np.mean(
                                [seeds_out[sd]["clean_single_doc_16k"][arm][mode][dom]["foreign_16k_bpb"] for sd in ("42", "137", "2026")]
                            )
                        ),
                        6,
                    ),
                    "real_prefix_gain_bpb": round(
                        float(
                            np.mean(
                                [seeds_out[sd]["clean_single_doc_16k"][arm][mode][dom]["real_prefix_gain_bpb"] for sd in ("42", "137", "2026")]
                            )
                        ),
                        6,
                    ),
                }

    # Seed-averaged doc-level paired bootstrap contrasts at 16K
    mean_c16_contrasts: dict[str, Any] = {}
    for dom in ("code", "eng"):
        def _mean_spans(arm: str, mode: str) -> np.ndarray:
            return np.mean(np.stack(per_seed_spans[arm][mode][dom], axis=0), axis=0)

        mean_c16_contrasts[dom] = {
            "base_fixed_minus_logn_native_16k": _paired_span_boot(_mean_spans("base", "ssmax_1.0"), _mean_spans("logn", "native")),
            "signed_fixed_minus_base_fixed_16k": _paired_span_boot(_mean_spans("signed", "ssmax_1.0"), _mean_spans("base", "ssmax_1.0")),
            "signed_logn_fixed_minus_logn_fixed_16k": _paired_span_boot(
                _mean_spans("signed_logn", "ssmax_1.0"), _mean_spans("logn", "ssmax_1.0")
            ),
            "signed_fixed_minus_signed_logn_native_16k": _paired_span_boot(
                _mean_spans("signed", "ssmax_1.0"), _mean_spans("signed_logn", "native")
            ),
            "signed_fixed_minus_signed_logn_fixed_16k": _paired_span_boot(
                _mean_spans("signed", "ssmax_1.0"), _mean_spans("signed_logn", "ssmax_1.0")
            ),
            "signed_logn_native_minus_base_native_16k": _paired_span_boot(
                _mean_spans("signed_logn", "native"), _mean_spans("base", "native")
            ),
            "signed_native_minus_logn_native_16k": _paired_span_boot(
                _mean_spans("signed", "native"), _mean_spans("logn", "native")
            ),
        }

    report = {
        "meta": {
            "seeds": ["42", "137", "2026"],
            "step": 6103,
            "tokens": 199983104,
            "signature_refs": sig_refs,
            "pool_meta": pool_meta,
            "weights_sha256": weights_sha,
            "learned_logn_alpha": learned_alphas,
        },
        "seeds": seeds_out,
        # Top-level primary summary = 3-seed mean
        "hold200": mean_hold200,
        "hold200_additivity": mean_add,
        "clean_single_doc_16k": mean_c16,
        "clean_single_doc_16k_contrasts": mean_c16_contrasts,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {OUT_PATH}")
    return report


def verify(path: Path = OUT_PATH) -> dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))
    if not (d["meta"]["seeds"] == ["42", "137", "2026"]):
        raise ValueError('Check failed: d["meta"]["seeds"] == ["42", "137", "2026"]')
    for sd in ("42", "137", "2026"):
        if not (d["meta"]["signature_refs"][sd] == optb["meta"]["seed_signatures_step6103"][sd]):
            raise ValueError('Check failed: d["meta"]["signature_refs"][sd] == optb["meta"]["seed_signatures_step6103"][sd]')
        s = d["seeds"][sd]
        for arm in ARMS:
            row = s["hold200"][arm]
            if not (abs(row["full_mean"] - 0.5 * (row["full_code"] + row["full_eng"])) < 2e-6):
                raise ValueError('Check failed: abs(row["full_mean"] - 0.5 * (row["full_code"] + row["full_eng"])) < 2e-6')
            if not (abs(row["clean_mean"] - 0.5 * (row["clean_code"] + row["clean_eng"])) < 2e-6):
                raise ValueError('Check failed: abs(row["clean_mean"] - 0.5 * (row["clean_code"] + row["clean_eng"])) < 2e-6')
        # Verify signed + fixed beats base + fixed on 3/3 seeds & both domains
        for dom in ("code", "eng"):
            if not (s["clean_single_doc_16k_contrasts"][dom]["signed_fixed_minus_base_fixed_16k"]["mean_diff"] < 0.0):
                raise ValueError('Check failed: s["clean_single_doc_16k_contrasts"][dom]["signed_fixed_minus_base_fixed_16k"]["mean_diff"] < 0.0')
    # Verify 3-seed means match seed averages
    for arm in ARMS:
        for k in ("full_code", "full_eng", "full_mean", "clean_code", "clean_eng", "clean_mean"):
            exp = float(np.mean([d["seeds"][sd]["hold200"][arm][k] for sd in ("42", "137", "2026")]))
            if abs(d["hold200"][arm][k] - exp) >= 2e-6:
                raise ValueError(f"hold200.{arm}.{k} mismatch: {d['hold200'][arm][k]} vs {exp}")
        for mode in ("native", "ssmax_1.0"):
            for dom in ("code", "eng"):
                for L in ("1024", "4096", "8192", "16384"):
                    exp_l = float(
                        np.mean(
                            [d["seeds"][sd]["clean_single_doc_16k"][arm][mode][dom]["by_len"][L] for sd in ("42", "137", "2026")]
                        )
                    )
                    if abs(d["clean_single_doc_16k"][arm][mode][dom]["by_len"][L] - exp_l) >= 2e-6:
                        raise ValueError(f"clean_single_doc_16k.{arm}.{mode}.{dom}.{L} mismatch")
                sec = d["clean_single_doc_16k"][arm][mode][dom]
                if abs(sec["drift_1k_to_16k"] - (sec["by_len"]["16384"] - sec["by_len"]["1024"])) >= 2e-6:
                    raise ValueError(f"drift_1k_to_16k mismatch for {arm}.{mode}.{dom}")
    add = d["hold200_additivity"]
    dm_logn = d["hold200"]["logn"]["full_mean"] - d["hold200"]["base"]["full_mean"]
    dm_signed = d["hold200"]["signed"]["full_mean"] - d["hold200"]["base"]["full_mean"]
    dm_both = d["hold200"]["signed_logn"]["full_mean"] - d["hold200"]["base"]["full_mean"]
    if abs(add["delta_logn"] - dm_logn) >= 2e-6 or abs(add["delta_signed"] - dm_signed) >= 2e-6:
        raise ValueError("hold200_additivity main effects mismatch")
    if abs(add["delta_both"] - dm_both) >= 2e-6:
        raise ValueError("hold200_additivity delta_both mismatch")
    if abs(add["interaction_both_minus_sum"] - (dm_both - (dm_logn + dm_signed))) >= 2e-6:
        raise ValueError("hold200_additivity interaction mismatch")
    if abs(add["interaction_both_minus_sum"]) >= 1e-3:
        raise ValueError('Check failed: abs(d["hold200_additivity"]["interaction_both_minus_sum"]) < 1e-3')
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
