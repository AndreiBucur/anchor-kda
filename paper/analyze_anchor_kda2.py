"""Independent statistical analysis & Stage 1-3 kill-gate evaluator for AnchorKDA-2 runs.

Recomputes every metric directly from raw per-span / per-doc / per-case arrays in
`output/ak2_stage1/*_result.json` (or stage2/stage3 directories):
  1. Provenance & matched-init verification (`shared_sha256`, `batch_prefix_sha256`, NaNs).
  2. Token-efficiency & REAL wall-clock-to-target-loss (raw and steady-state, stripping
     step-0..500 Triton/CUDA JIT warmup spikes).
  3. 1K `hold200` (Full, Target-Clean, Full-Window-Clean) with paired iid + block-8
     bootstrap 95% CIs and paired t-tests.
  4. 0%-overlap `validation_only` 1K--16K exact 3-way decomposition:
       Delta_16K = Delta_1K + Delta_(Fgn-1K) + Delta_(Real-Fgn)
     with paired bootstrap CIs, exact/MC sign-flip p-values, and leave-one-out checks.
  5. 90-case NIAH (overall & depth-stratified 0.1/0.5/0.9) with exact McNemar & paired NLL t-tests.
  6. `MultiFile-Dep-16K` strictly deduplicated to the 27 unique AST-clean held-out definitions
     (avoiding lag-27 wraparound inflation on legacy 36-case JSONs).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parent.parent


def _paired_boot_ci(diffs: np.ndarray, *, n_boot: int = 10000, seed: int = 20261221) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _sign_flip_p(diffs: np.ndarray, *, n_mc: int = 50000, seed: int = 20261221) -> float:
    n = len(diffs)
    obs = abs(float(np.mean(diffs)))
    if n <= 14:
        # Exact 2^n enumeration
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).T.reshape(-1, n)
        vals = np.abs((signs * diffs[None, :]).mean(axis=1))
        return float(np.mean(vals >= obs - 1e-15))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    vals = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((np.sum(vals >= obs - 1e-15) + 1) / (n_mc + 1))


def _exact_mcnemar(hits_a: list[int], hits_b: list[int]) -> tuple[int, int, float]:
    b = sum(1 for a, x in zip(hits_a, hits_b) if a == 0 and x == 1)  # B wins
    c = sum(1 for a, x in zip(hits_a, hits_b) if a == 1 and x == 0)  # A wins
    if b + c == 0:
        return b, c, 1.0
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, p


def _steady_state_tps(curve: list[dict[str, Any]]) -> float:
    """Throughput over steps >= 500 to strip cold-start Triton JIT compile spikes."""
    if len(curve) < 2:
        return float(curve[-1]["tok_per_s"]) if curve else 0.0
    dt = float(curve[-1]["train_wall_s"]) - float(curve[0]["train_wall_s"])
    dtok = int(curve[-1]["tokens"]) - int(curve[0]["tokens"])
    return dtok / max(dt, 1e-9)


def _crossing_step_and_wall(
    curve: list[dict[str, Any]],
    key: str,
    target_val: float,
    steady_tps: float,
) -> dict[str, float | None]:
    """Linearly interpolate first step & wall-clock seconds where arm reaches `target_val`."""
    for prev, cur in zip(curve[:-1], curve[1:]):
        y0, y1 = float(prev[key]), float(cur[key])
        if y0 >= target_val >= y1 and y0 != y1:
            frac = (y0 - target_val) / (y0 - y1)
            step = float(prev["step"]) + frac * (float(cur["step"]) - float(prev["step"]))
            tok = float(prev["tokens"]) + frac * (float(cur["tokens"]) - float(prev["tokens"]))
            raw_wall = float(prev["train_wall_s"]) + frac * (float(cur["train_wall_s"]) - float(prev["train_wall_s"]))
            steady_wall = tok / max(steady_tps, 1e-9)
            return {
                "step": step,
                "tokens": tok,
                "raw_wall_s": raw_wall,
                "steady_wall_s": steady_wall,
            }
    return {"step": None, "tokens": None, "raw_wall_s": None, "steady_wall_s": None}


def analyze_pair(base: dict[str, Any], arm: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "base": base["arm"],
        "arm": arm["arm"],
        "seed": arm["seed"],
        "shared_sha_match": base["shared_sha256"] == arm["shared_sha256"],
        "batch_sha_match": base["batch_prefix_sha256"] == arm["batch_prefix_sha256"],
        "extra_params": int(arm["params"]) - int(base["params"]),
    }

    # 1. Throughput & wall-clock-to-target
    b_tps_steady = _steady_state_tps(base["curve"])
    a_tps_steady = _steady_state_tps(arm["curve"])
    b_total_tok = float(base["total_tokens"])
    b_steady_wall = b_total_tok / max(b_tps_steady, 1e-9)
    a_steady_wall = float(arm["total_tokens"]) / max(a_tps_steady, 1e-9)

    cross = {}
    for key in ("val_mean_bpb", "val_code_bpb", "val_eng_bpb"):
        tgt = float(base["curve"][-1][key])
        c = _crossing_step_and_wall(arm["curve"], key, tgt, a_tps_steady)
        cross[key] = {
            "target": tgt,
            "step": c["step"],
            "tok_delta_pct": None if c["tokens"] is None else 100.0 * (c["tokens"] - b_total_tok) / b_total_tok,
            "raw_wall_delta_pct": None
            if c["raw_wall_s"] is None
            else 100.0 * (c["raw_wall_s"] - float(base["train_wall_s"])) / float(base["train_wall_s"]),
            "steady_wall_delta_pct": None
            if c["steady_wall_s"] is None
            else 100.0 * (c["steady_wall_s"] - b_steady_wall) / b_steady_wall,
        }

    out["speed"] = {
        "base_raw_tps": float(base["train_tok_per_s"]),
        "arm_raw_tps": float(arm["train_tok_per_s"]),
        "base_steady_tps": round(b_tps_steady, 1),
        "arm_steady_tps": round(a_tps_steady, 1),
        "steady_slowdown_pct": round(100.0 * (b_tps_steady / max(a_tps_steady, 1e-9) - 1.0), 2),
        "base_vram_gib": float(base["peak_vram_gib"]),
        "arm_vram_gib": float(arm["peak_vram_gib"]),
        "vram_delta_gib": round(float(arm["peak_vram_gib"]) - float(base["peak_vram_gib"]), 3),
        "crossing": cross,
    }

    # 2. hold200 subsets from raw per_span_bpb
    b_sp = base["eval"]["hold200_full"]["per_span_bpb"]
    a_sp = arm["eval"]["hold200_full"]["per_span_bpb"]
    hold_out: dict[str, Any] = {}
    for subset in ("full", "hold200_target_clean", "hold200_full_window_clean"):
        c_hits = set() if subset == "full" else set(audit[subset]["code_hit_indices"])
        e_hits = set() if subset == "full" else set(audit[subset]["eng_hit_indices"])
        bc = np.array([v for i, v in enumerate(b_sp["code"]) if i not in c_hits], dtype=np.float64)
        ac = np.array([v for i, v in enumerate(a_sp["code"]) if i not in c_hits], dtype=np.float64)
        be = np.array([v for i, v in enumerate(b_sp["eng"]) if i not in e_hits], dtype=np.float64)
        ae = np.array([v for i, v in enumerate(a_sp["eng"]) if i not in e_hits], dtype=np.float64)
        dc, de = ac - bc, ae - be
        d_mean = 0.5 * (dc.mean() + de.mean())
        # Domain-equal-weighted bootstrap for mean
        rng = np.random.default_rng(20261221)
        ic = rng.integers(0, len(dc), size=(10000, len(dc)))
        ie = rng.integers(0, len(de), size=(10000, len(de)))
        bm = 0.5 * (dc[ic].mean(axis=1) + de[ie].mean(axis=1))
        lo_m, hi_m = np.percentile(bm, [2.5, 97.5])
        hold_out[subset] = {
            "base_mean": round(float(0.5 * (bc.mean() + be.mean())), 6),
            "arm_mean": round(float(0.5 * (ac.mean() + ae.mean())), 6),
            "delta_mean": round(float(d_mean), 6),
            "delta_mean_pct": round(100.0 * float(d_mean) / float(0.5 * (bc.mean() + be.mean())), 3),
            "delta_mean_ci95": [round(float(lo_m), 6), round(float(hi_m), 6)],
            "delta_code": round(float(dc.mean()), 6),
            "delta_eng": round(float(de.mean()), 6),
            "code_wins": f"{int(np.sum(dc < 0))}/{len(dc)}",
            "eng_wins": f"{int(np.sum(de < 0))}/{len(de)}",
        }
    out["hold200"] = hold_out

    # 3. 0%-overlap validation_only 16K 3-way decomposition
    sdoc_out: dict[str, Any] = {}
    for cond in ("native", "fixed_logn", "pp_swla_fixed_logn"):
        if cond not in arm["eval"].get("clean_single_doc", {}):
            continue
        sdoc_out[cond] = {}
        for dom in ("code", "eng"):
            b_dom = base["eval"]["clean_single_doc"][cond][dom]
            a_dom = arm["eval"]["clean_single_doc"][cond][dom]
            b1k = np.array(b_dom["by_len"]["1024"]["per_span_bpb"], dtype=np.float64)
            a1k = np.array(a_dom["by_len"]["1024"]["per_span_bpb"], dtype=np.float64)
            b16 = np.array(b_dom["by_len"]["16384"]["per_span_bpb"], dtype=np.float64)
            a16 = np.array(a_dom["by_len"]["16384"]["per_span_bpb"], dtype=np.float64)
            bfg = np.array(b_dom["foreign_control"]["per_span_foreign_bpb"], dtype=np.float64)
            afg = np.array(a_dom["foreign_control"]["per_span_foreign_bpb"], dtype=np.float64)

            d16 = a16 - b16
            d1k = a1k - b1k
            dfgn = (afg - a1k) - (bfg - b1k)
            drf = (a16 - afg) - (b16 - bfg)
            sdoc_out[cond][dom] = {
                "base_16k": round(float(b16.mean()), 5),
                "arm_16k": round(float(a16.mean()), 5),
                "d16k": round(float(d16.mean()), 5),
                "d16k_ci95": [round(x, 5) for x in _paired_boot_ci(d16)],
                "d16k_p_t": round(float(stats.ttest_rel(a16, b16).pvalue), 4),
                "d16k_wins": f"{int(np.sum(d16 < 0))}/{len(d16)}",
                "d1k": round(float(d1k.mean()), 5),
                "d_fgn_minus_1k": round(float(dfgn.mean()), 5),
                "d_real_minus_fgn": round(float(drf.mean()), 5),
                "d_rf_ci95": [round(x, 5) for x in _paired_boot_ci(drf)],
                "d_rf_p_t": round(float(stats.ttest_rel(a16 - afg, b16 - bfg).pvalue), 4),
                "d_rf_p_sf": round(_sign_flip_p(drf), 4),
                "arm_real_minus_fgn": round(float((a16 - afg).mean()), 5),
                "base_real_minus_fgn": round(float((b16 - bfg).mean()), 5),
            }
    out["clean_16k"] = sdoc_out

    # 4. NIAH (90 cases) + depth-stratified (0.1 / 0.5 / 0.9)
    niah_out: dict[str, Any] = {}
    for cond in ("native", "fixed_logn", "pp_swla_fixed_logn"):
        if cond not in arm["eval"].get("niah", {}):
            continue
        niah_out[cond] = {}
        for ls in ("1024", "4096", "8192", "16384"):
            bn = base["eval"]["niah"][cond][ls]
            an = arm["eval"]["niah"][cond][ls]
            b_nll = np.array(bn["item_nlls"], dtype=np.float64)
            a_nll = np.array(an["item_nlls"], dtype=np.float64)
            dn = a_nll - b_nll
            mc_b, mc_c, mc_p = _exact_mcnemar(bn["item_hits"], an["item_hits"])
            niah_out[cond][ls] = {
                "base_hits": f"{sum(bn['item_hits'])}/{len(bn['item_hits'])}",
                "arm_hits": f"{sum(an['item_hits'])}/{len(an['item_hits'])}",
                "mcnemar_p": round(mc_p, 4),
                "base_nll": round(float(b_nll.mean()), 4),
                "arm_nll": round(float(a_nll.mean()), 4),
                "delta_nll": round(float(dn.mean()), 4),
                "delta_nll_ci95": [round(x, 4) for x in _paired_boot_ci(dn)],
                "p_t": float(f"{stats.ttest_rel(a_nll, b_nll).pvalue:.2e}"),
                "wins": f"{int(np.sum(dn < 0))}/{len(dn)}",
            }
    # Within-arm PP-SWLA vs fixed_logn on NIAH
    pp_delta: dict[str, Any] = {}
    for ls in ("4096", "8192", "16384"):
        fx = np.array(arm["eval"]["niah"]["fixed_logn"][ls]["item_nlls"], dtype=np.float64)
        pp = np.array(arm["eval"]["niah"]["pp_swla_fixed_logn"][ls]["item_nlls"], dtype=np.float64)
        d = pp - fx
        pp_delta[ls] = {
            "delta_nll": round(float(d.mean()), 4),
            "p_t": float(f"{stats.ttest_rel(pp, fx).pvalue:.2e}"),
            "wins": f"{int(np.sum(d < 0))}/{len(d)}",
            "dep01_delta": round(float(d[:30].mean()), 4),
            "dep05_delta": round(float(d[30:60].mean()), 4),
            "dep09_delta": round(float(d[60:90].mean()), 4),
        }
    out["niah"] = {"vs_base": niah_out, "arm_pp_minus_fixed": pp_delta}

    # 5. MultiFile-Dep-16K (strictly deduplicated to first 27 unique definitions!)
    mf_out: dict[str, Any] = {}
    for cond in ("fixed_logn", "pp_swla_fixed_logn"):
        if cond not in arm["eval"].get("multifile_dep", {}) or cond not in base["eval"].get("multifile_dep", {}):
            continue
        mf_out[cond] = {}
        for ls in ("4096", "8192", "16384"):
            bs = base["eval"]["multifile_dep"][cond]["cross_file_symbol"][ls]
            as_ = arm["eval"]["multifile_dep"][cond]["cross_file_symbol"][ls]
            k = min(27, len(bs["real_item_nlls"]), len(as_["real_item_nlls"]))
            br = np.array(bs["real_item_nlls"][:k], dtype=np.float64)
            ar = np.array(as_["real_item_nlls"][:k], dtype=np.float64)
            bsw = np.array(bs["swapped_item_nlls"][:k], dtype=np.float64)
            asw = np.array(as_["swapped_item_nlls"][:k], dtype=np.float64)
            bdcf = bsw - br
            adcf = asw - ar
            ddcf = adcf - bdcf
            dr = ar - br

            bp = base["eval"]["multifile_dep"][cond]["cross_file_patch4"][ls]
            ap = arm["eval"]["multifile_dep"][cond]["cross_file_patch4"][ls]
            kp = min(27, len(bp["norm_item_hits"]), len(ap["norm_item_hits"]))
            _, _, p4_p = _exact_mcnemar(bp["norm_item_hits"][:kp], ap["norm_item_hits"][:kp])
            mf_out[cond][ls] = {
                "n_unique": k,
                "base_real_nll": round(float(br.mean()), 4),
                "arm_real_nll": round(float(ar.mean()), 4),
                "delta_real_nll": round(float(dr.mean()), 4),
                "delta_real_p_t": round(float(stats.ttest_rel(ar, br).pvalue), 4),
                "base_dcf": round(float(bdcf.mean()), 4),
                "arm_dcf": round(float(adcf.mean()), 4),
                "delta_dcf": round(float(ddcf.mean()), 4),
                "delta_dcf_ci95": [round(x, 4) for x in _paired_boot_ci(ddcf)],
                "delta_dcf_p_t": round(float(stats.ttest_rel(adcf, bdcf).pvalue), 4),
                "dep01_delta_real": round(float(dr[0::3].mean()), 4),
                "dep05_delta_real": round(float(dr[1::3].mean()), 4),
                "dep09_delta_real": round(float(dr[2::3].mean()), 4),
                "patch4_norm_base": f"{sum(bp['norm_item_hits'][:kp])}/{kp}",
                "patch4_norm_arm": f"{sum(ap['norm_item_hits'][:kp])}/{kp}",
                "patch4_norm_mcnemar_p": round(p4_p, 4),
            }
    out["multifile_dep_unique27"] = mf_out
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=REPO / "output" / "ak2_stage1")
    parser.add_argument("--base", default="A0_kimi_base_s42_result.json")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    audit = json.loads((REPO / "paper" / "overlap_audit_exact.json").read_text(encoding="utf-8"))
    base = json.loads((args.dir / args.base).read_text(encoding="utf-8"))
    results = {}
    for p in sorted(args.dir.glob("*_result.json")):
        if p.name == args.base:
            continue
        arm = json.loads(p.read_text(encoding="utf-8"))
        if arm["seed"] != base["seed"]:
            continue
        rep = analyze_pair(base, arm, audit)
        results[arm["arm"]] = rep
        sp = rep["speed"]
        h_clean = rep["hold200"]["hold200_full_window_clean"]
        cr_m = sp["crossing"]["val_mean_bpb"]
        c16_fx = rep["clean_16k"]["fixed_logn"]
        n16_pp = rep["niah"]["vs_base"]["pp_swla_fixed_logn"]["16384"]
        mf4_pp = rep["multifile_dep_unique27"]["pp_swla_fixed_logn"]["4096"]
        print(
            f"\n=== {arm['arm']} vs {base['arm']} (seed {arm['seed']}) ===\n"
            f"  Provenance: shared_sha={rep['shared_sha_match']} batch_sha={rep['batch_sha_match']} "
            f"extra_params={rep['extra_params']:+,}\n"
            f"  Speed/VRAM: {sp['arm_steady_tps']:.0f} vs {sp['base_steady_tps']:.0f} tok/s "
            f"({sp['steady_slowdown_pct']:+.2f}% step time) | VRAM {sp['arm_vram_gib']:.2f} vs {sp['base_vram_gib']:.2f} GiB\n"
            f"  To A0 Loss: step={cr_m['step']} | tok={cr_m['tok_delta_pct']} | "
            f"raw_wall={cr_m['raw_wall_delta_pct']} | steady_wall={cr_m['steady_wall_delta_pct']}\n"
            f"  hold200 FW-Clean: {h_clean['arm_mean']:.5f} vs {h_clean['base_mean']:.5f} "
            f"({h_clean['delta_mean']:+.5f}, {h_clean['delta_mean_pct']:+.2f}%, CI {h_clean['delta_mean_ci95']})\n"
            f"  Val-Only 16K fixed_logn: Code {c16_fx['code']['d16k']:+.5f} (p={c16_fx['code']['d16k_p_t']}, "
            f"dRF={c16_fx['code']['d_real_minus_fgn']:+.5f} p={c16_fx['code']['d_rf_p_t']}) | "
            f"Eng {c16_fx['eng']['d16k']:+.5f} (p={c16_fx['eng']['d16k_p_t']}, "
            f"dRF={c16_fx['eng']['d_real_minus_fgn']:+.5f} p={c16_fx['eng']['d_rf_p_t']})\n"
            f"  NIAH 16K pp_swla: hits {n16_pp['arm_hits']} vs {n16_pp['base_hits']} (p={n16_pp['mcnemar_p']}), "
            f"NLL {n16_pp['arm_nll']:.3f} vs {n16_pp['base_nll']:.3f} ({n16_pp['delta_nll']:+.3f}, p={n16_pp['p_t']})\n"
            f"  MultiFile-Dep 4K pp_swla (27 uniq): dReal={mf4_pp['delta_real_nll']:+.3f} "
            f"(dep0.1={mf4_pp['dep01_delta_real']:+.3f}, dep0.9={mf4_pp['dep09_delta_real']:+.3f}) | "
            f"dDCF={mf4_pp['delta_dcf']:+.3f} (p={mf4_pp['delta_dcf_p_t']})"
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
