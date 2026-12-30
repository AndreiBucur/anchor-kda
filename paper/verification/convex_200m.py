"""Build and verify the 3-seed matched-init RWKV-7 convex `[0,1]` lerp audit (`paper/convex_200m.json`).

Compares RWKV-7's exact convex value-residual interpolation `(1 - g) * v_raw + g * v0`
with `g = sigmoid(W h + b) in (0, 1)` (`C01, C02, C03`, seeds `42, 137, 2026`, 200M tokens)
head-to-head against cryptographically matched `option_b_results.json` arms (`baseline`,
`static`, `half_tanh`, `signed`), verifying identical `shared_sha256`, `batch_sha256`,
`lr_scale`, and `data_sha256` on all three seeds.

Usage:
    python3 -m paper.convex_200m --rebuild --archive-dir /path/to/phase2_colab
    python3 -m paper.convex_200m --verify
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
OUT_PATH = PAPER / "convex_200m.json"
DEFAULT_PHASE2_ARCHIVE = Path(
    os.environ.get("ANCHOR_KDA_PHASE2_DIR", str(REPO / "rung2_gpu/runs/phase2_colab"))
)

SEED_MAP = [
    ("42", "C01", "continuation200/results/B01", "continuation200/results/B02", "option_b/results/T01"),
    ("137", "C02", "continuation200/results/B03", "continuation200/results/B04", "option_b/results/T02"),
    ("2026", "C03", "option_b/results/B05", "option_b/results/B06", "option_b/results/T03"),
]


def _arr(dev: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(dev["per_span_bpb"]["code"]["packed"], dtype=np.float64),
        np.asarray(dev["per_span_bpb"]["eng"]["packed"], dtype=np.float64),
    )


def rebuild(archive_dir: Path = DEFAULT_PHASE2_ARCHIVE) -> dict[str, Any]:
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))
    ov = json.loads((PAPER / "overlap_audit.json").read_text(encoding="utf-8"))
    tc_code = [i for i in range(256) if i not in set(ov["hold200_target_clean"]["code_hit_indices"])]
    tc_eng = [i for i in range(256) if i not in set(ov["hold200_target_clean"]["eng_hit_indices"])]
    all_idx = list(range(256))

    seeds_out: dict[str, Any] = {}
    base_full_vals: list[float] = []
    signed_full_vals: list[float] = []
    base_clean_vals: list[float] = []
    signed_clean_vals: list[float] = []
    for sd, ctag, base_rel, sig_rel, ht_rel in SEED_MAP:
        comp = json.loads((archive_dir / f"{ctag}/complete.json").read_text(encoding="utf-8"))
        ref_sig = optb["meta"]["seed_signatures_step6103"][sd]
        if not (comp["sig_check"] == {
            "step": 6103,
            "seed": int(sd),
            "shared_sha256_match": True,
            "batch_sha256_match": True,
            "lr_scale_match": True,
            "data_sha256_match": True,
        }):
            raise ValueError(f"Signature mismatch on {ctag}: {comp['sig_check']}")
        if not (comp["shared_sha256"] == ref_sig["shared_sha256"]):
            raise ValueError('Check failed: comp["shared_sha256"] == ref_sig["shared_sha256"]')
        if not (comp["batch_sha256"] == ref_sig["batch_sha256"]):
            raise ValueError('Check failed: comp["batch_sha256"] == ref_sig["batch_sha256"]')
        if not (comp["data_sha256"] == ref_sig["data_sha256"]):
            raise ValueError('Check failed: comp["data_sha256"] == ref_sig["data_sha256"]')

        c_dev = json.loads((archive_dir / f"{ctag}/dev6103.json").read_text(encoding="utf-8"))
        b_dev = json.loads((REPO / f"rung2_gpu/runs/{base_rel}/dev6103.json").read_text(encoding="utf-8"))
        s_dev = json.loads((REPO / f"rung2_gpu/runs/{sig_rel}/dev6103.json").read_text(encoding="utf-8"))
        h_dev = json.loads((REPO / f"rung2_gpu/runs/{ht_rel}/dev6103.json").read_text(encoding="utf-8"))
        mech = json.loads((archive_dir / f"{ctag}/v0_mechanism.json").read_text(encoding="utf-8"))
        c16 = json.loads((archive_dir / f"{ctag}/clean_single_doc_16k.json").read_text(encoding="utf-8"))

        cc, ce = _arr(c_dev)
        bc, be = _arr(b_dev)
        sc, se = _arr(s_dev)
        hc, he = _arr(h_dev)
        base_full_vals.append(float(0.5 * (bc.mean() + be.mean())))
        signed_full_vals.append(float(0.5 * (sc.mean() + se.mean())))
        base_clean_vals.append(float(0.5 * (bc[tc_code].mean() + be[tc_eng].mean())))
        signed_clean_vals.append(float(0.5 * (sc[tc_code].mean() + se[tc_eng].mean())))

        clean_16k = {}
        for mode in ("native", "ssmax_1.0"):
            clean_16k[mode] = {}
            for dom in ("code", "eng"):
                r = c16[mode][dom]
                clean_16k[mode][dom] = {
                    "by_len": {L: r["by_len"][L]["mean_bpb"] for L in ("1024", "4096", "8192", "16384")},
                    "drift_1k_to_16k": round(r["by_len"]["16384"]["mean_bpb"] - r["by_len"]["1024"]["mean_bpb"], 6),
                    "foreign_16k_bpb": r["foreign_control"]["foreign_mean_bpb"],
                    "real_prefix_gain_bpb": r["foreign_control"]["real_prefix_gain_bpb"],
                }

        seeds_out[sd] = {
            "tag": ctag,
            "weights_sha256": comp["weights_sha256"],
            "signature_ref": ref_sig,
            "hold200": {
                "full_code": float(cc.mean()),
                "full_eng": float(ce.mean()),
                "full_mean": float(0.5 * (cc.mean() + ce.mean())),
                "clean_code": float(cc[tc_code].mean()),
                "clean_eng": float(ce[tc_eng].mean()),
                "clean_mean": float(0.5 * (cc[tc_code].mean() + ce[tc_eng].mean())),
            },
            "contrasts": {
                "full": {
                    "convex_minus_base": _cluster_block_bootstrap(cc, ce, bc, be, all_idx, all_idx),
                    "signed_minus_convex": _cluster_block_bootstrap(sc, se, cc, ce, all_idx, all_idx),
                    "half_tanh_minus_convex": _cluster_block_bootstrap(hc, he, cc, ce, all_idx, all_idx),
                },
                "target_clean": {
                    "convex_minus_base": _cluster_block_bootstrap(cc, ce, bc, be, tc_code, tc_eng),
                    "signed_minus_convex": _cluster_block_bootstrap(sc, se, cc, ce, tc_code, tc_eng),
                    "half_tanh_minus_convex": _cluster_block_bootstrap(hc, he, cc, ce, tc_code, tc_eng),
                },
            },
            "v0_mechanism": mech["summary"],
            "clean_single_doc_16k": clean_16k,
        }

    # 3-seed summary means
    def _m(vals: list[float]) -> float:
        return float(np.mean(vals))

    base_full_mean = _m(base_full_vals)
    signed_full_mean = _m(signed_full_vals)
    cvx_full_mean = _m([seeds_out[sd]["hold200"]["full_mean"] for sd in ("42", "137", "2026")])
    cvx_clean_mean = _m([seeds_out[sd]["hold200"]["clean_mean"] for sd in ("42", "137", "2026")])
    base_clean_mean = _m(base_clean_vals)
    signed_clean_mean = _m(signed_clean_vals)

    mech_keys = ("v0_rms", "v0_eff_rank", "v0_token_cos")
    deep_keys = ("raw_v0_cos", "mixed_v0_cos", "gate_mean", "gate_abs_mean", "gate_neg_frac", "cross_term", "energy_ratio", "gate_rawcos_corr")
    mech_mean = {k: round(_m([seeds_out[sd]["v0_mechanism"][k] for sd in ("42", "137", "2026")]), 6) for k in mech_keys}
    mech_mean["deeper_mean"] = {
        k: round(_m([seeds_out[sd]["v0_mechanism"]["deeper_mean"][k] for sd in ("42", "137", "2026")]), 6)
        for k in deep_keys
    }

    report = {
        "meta": {
            "variant": "convex",
            "formula": "v = (1 - g) * v_raw + g * v0, g = sigmoid(W h + b), init b = logit(0.05)",
            "step": 6103,
            "tokens": 199983104,
            "seeds": ["42", "137", "2026"],
        },
        "seeds": seeds_out,
        "three_seed_mean": {
            "full_code": _m([seeds_out[sd]["hold200"]["full_code"] for sd in ("42", "137", "2026")]),
            "full_eng": _m([seeds_out[sd]["hold200"]["full_eng"] for sd in ("42", "137", "2026")]),
            "full_mean": cvx_full_mean,
            "clean_code": _m([seeds_out[sd]["hold200"]["clean_code"] for sd in ("42", "137", "2026")]),
            "clean_eng": _m([seeds_out[sd]["hold200"]["clean_eng"] for sd in ("42", "137", "2026")]),
            "clean_mean": cvx_clean_mean,
            "full_delta_vs_base": round(cvx_full_mean - base_full_mean, 6),
            "full_share_of_signed_pct": round(100.0 * (base_full_mean - cvx_full_mean) / (base_full_mean - signed_full_mean), 2),
            "full_signed_minus_convex": round(signed_full_mean - cvx_full_mean, 6),
            "clean_delta_vs_base": round(cvx_clean_mean - base_clean_mean, 6),
            "clean_share_of_signed_pct": round(100.0 * (base_clean_mean - cvx_clean_mean) / (base_clean_mean - signed_clean_mean), 2),
            "clean_signed_minus_convex": round(signed_clean_mean - cvx_clean_mean, 6),
            "v0_mechanism": mech_mean,
            "clean_single_doc_16k_ssmax": {
                "code_16k": round(_m([seeds_out[sd]["clean_single_doc_16k"]["ssmax_1.0"]["code"]["by_len"]["16384"] for sd in ("42", "137", "2026")]), 6),
                "eng_16k": round(_m([seeds_out[sd]["clean_single_doc_16k"]["ssmax_1.0"]["eng"]["by_len"]["16384"] for sd in ("42", "137", "2026")]), 6),
            },
        },
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {OUT_PATH}")
    return report


def verify(path: Path = OUT_PATH) -> dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))
    for sd in ("42", "137", "2026"):
        row = d["seeds"][sd]
        if not (row["signature_ref"] == optb["meta"]["seed_signatures_step6103"][sd]):
            raise ValueError('Check failed: row["signature_ref"] == optb["meta"]["seed_signatures_step6103"][sd]')
        h = row["hold200"]
        if not (abs(h["full_mean"] - 0.5 * (h["full_code"] + h["full_eng"])) < 2e-6):
            raise ValueError('Check failed: abs(h["full_mean"] - 0.5 * (h["full_code"] + h["full_eng"])) < 2e-6')
        if not (abs(h["clean_mean"] - 0.5 * (h["clean_code"] + h["clean_eng"])) < 2e-6):
            raise ValueError('Check failed: abs(h["clean_mean"] - 0.5 * (h["clean_code"] + h["clean_eng"])) < 2e-6')
        # Signed tanh beats RWKV-7 convex on all 3 seeds (both full & target-clean, 95% CIs < 0)
        if not (row["contrasts"]["full"]["signed_minus_convex"]["ci95_hi"] < 0.0):
            raise ValueError('Check failed: row["contrasts"]["full"]["signed_minus_convex"]["ci95_hi"] < 0.0')
        if not (row["contrasts"]["target_clean"]["signed_minus_convex"]["ci95_hi"] < 0.0):
            raise ValueError('Check failed: row["contrasts"]["target_clean"]["signed_minus_convex"]["ci95_hi"] < 0.0')
        if not (row["v0_mechanism"]["deeper_mean"]["gate_rawcos_corr"] > 0.0):
            raise ValueError('Check failed: row["v0_mechanism"]["deeper_mean"]["gate_rawcos_corr"] > 0.0')
    m = d["three_seed_mean"]
    for k in ("full_code", "full_eng", "full_mean", "clean_code", "clean_eng", "clean_mean"):
        exp = float(np.mean([d["seeds"][sd]["hold200"][k] for sd in ("42", "137", "2026")]))
        if abs(m[k] - exp) >= 2e-6:
            raise ValueError(f"three_seed_mean.{k} mismatch: {m[k]} vs {exp}")
    base_full = optb["main_200m_3seed"]["baseline"]["mean_3seed"]
    signed_full = optb["main_200m_3seed"]["signed"]["mean_3seed"]
    if abs(m["full_delta_vs_base"] - (m["full_mean"] - base_full)) >= 2e-6:
        raise ValueError("three_seed_mean.full_delta_vs_base mismatch")
    if abs(m["full_signed_minus_convex"] - (signed_full - m["full_mean"])) >= 2e-6:
        raise ValueError("three_seed_mean.full_signed_minus_convex mismatch")
    exp_share = round(100.0 * (base_full - m["full_mean"]) / (base_full - signed_full), 2)
    if abs(m["full_share_of_signed_pct"] - exp_share) >= 0.02:
        raise ValueError("three_seed_mean.full_share_of_signed_pct mismatch")
    for dom, key in (("code", "code_16k"), ("eng", "eng_16k")):
        exp16 = float(
            np.mean(
                [d["seeds"][sd]["clean_single_doc_16k"]["ssmax_1.0"][dom]["by_len"]["16384"] for sd in ("42", "137", "2026")]
            )
        )
        if abs(m["clean_single_doc_16k_ssmax"][key] - exp16) >= 2e-6:
            raise ValueError(f"three_seed_mean.clean_single_doc_16k_ssmax.{key} mismatch")
    for k in ("v0_rms", "v0_eff_rank", "v0_token_cos"):
        exp = float(np.mean([d["seeds"][sd]["v0_mechanism"][k] for sd in ("42", "137", "2026")]))
        if abs(m["v0_mechanism"][k] - exp) >= 1e-5:
            raise ValueError(f"three_seed_mean.v0_mechanism.{k} mismatch")
    for dk in m["v0_mechanism"]["deeper_mean"]:
        exp = float(np.mean([d["seeds"][sd]["v0_mechanism"]["deeper_mean"][dk] for sd in ("42", "137", "2026")]))
        if abs(m["v0_mechanism"]["deeper_mean"][dk] - exp) >= 1e-5:
            raise ValueError(f"three_seed_mean.v0_mechanism.deeper_mean.{dk} mismatch")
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
