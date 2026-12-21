"""Independent statistical analysis & Stage 1-3 kill-gate evaluator for AnchorKDA-2 runs.

Recomputes every metric directly from raw per-span / per-doc / per-case arrays in
`output/ak2_stage1/*_result.json` or nested `{arm}_s{seed}/result.json` directories:
  1. Provenance, matched-init (`shared_sha256`, `batch_prefix_sha256`), and recursive
     non-finite (NaN/Inf) verification across every numeric value.
  2. Token-efficiency & REAL wall-clock-to-target-loss (raw and steady-state, stripping
     cold-start Triton/CUDA JIT compile spikes on the first eval segment).
  3. 1K `hold200` (Full, Target-Clean, Full-Window-Clean) with paired IID bootstrap,
     contiguous block-8 bootstrap, and paired t-tests.
  4. 0%-overlap `validation_only` 1K--16K exact 3-way decomposition:
       Delta_16K = Delta_1K + Delta_(Fgn-1K) + Delta_(Real-Fgn)
     with paired bootstrap CIs, exact/MC sign-flip p-values, and leave-one-out checks.
  5. 90-case NIAH (overall & exact interleaved depth-stratified 0.1/0.5/0.9) with
     exact McNemar & paired NLL t-tests.
  6. `MultiFile-Dep-16K` deduplicated to unique AST-clean held-out definitions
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


def _count_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(_count_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_nonfinite(v) for v in obj)
    return 0


def _paired_boot_ci(diffs: np.ndarray, *, n_boot: int = 10000, seed: int = 20261221) -> tuple[float, float]:
    if len(diffs) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _block_boot_mean_ci(
    dc: np.ndarray,
    de: np.ndarray,
    *,
    block_size: int = 8,
    n_boot: int = 10000,
    seed: int = 20261221,
) -> tuple[float, float]:
    """Contiguous non-overlapping block bootstrap for domain-equal-weighted hold200 mean."""
    rng = np.random.default_rng(seed)

    def _sample_dom(arr: np.ndarray) -> np.ndarray:
        n = len(arr)
        blocks = [arr[i : i + block_size] for i in range(0, n, block_size)]
        b_means = np.array([b.mean() for b in blocks], dtype=np.float64)
        b_lens = np.array([len(b) for b in blocks], dtype=np.float64)
        k = len(blocks)
        idx = rng.integers(0, k, size=(n_boot, k))
        return (b_means[idx] * b_lens[idx]).sum(axis=1) / b_lens[idx].sum(axis=1)

    bm = 0.5 * (_sample_dom(dc) + _sample_dom(de))
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(lo), float(hi)


def _safe_paired_t_p(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) != len(b) or len(a) < 2:
        return None
    diff = a - b
    if float(np.std(diff, ddof=1)) == 0.0:
        return 1.0 if float(np.mean(diff)) == 0.0 else 0.0
    p = float(stats.ttest_rel(a, b).pvalue)
    return None if not math.isfinite(p) else p


def _sign_flip_p(diffs: np.ndarray, *, n_mc: int = 50000, seed: int = 20261221) -> float:
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(diffs)))
    if n <= 14:
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).T.reshape(-1, n)
        vals = np.abs((signs * diffs[None, :]).mean(axis=1))
        return float(np.mean(vals >= obs - 1e-15))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    vals = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((np.sum(vals >= obs - 1e-15) + 1) / (n_mc + 1))


def _exact_mcnemar(hits_a: list[int], hits_b: list[int]) -> tuple[int, int, float]:
    b = sum(1 for a, x in zip(hits_a, hits_b, strict=True) if a == 0 and x == 1)
    c = sum(1 for a, x in zip(hits_a, hits_b, strict=True) if a == 1 and x == 0)
    if b + c == 0:
        return b, c, 1.0
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, p


def _steady_state_tps(curve: list[dict[str, Any]]) -> float:
    """Median post-warmup interval throughput (strips cold-start JIT & single-segment hiccups)."""
    if len(curve) < 2:
        return float(curve[-1]["tok_per_s"]) if curve else 0.0
    seg_tps: list[float] = []
    for prev, cur in zip(curve[:-1], curve[1:]):
        if int(prev["step"]) <= 0:
            continue
        dt = float(cur["train_wall_s"]) - float(prev["train_wall_s"])
        dtok = int(cur["tokens"]) - int(prev["tokens"])
        if dt > 0 and dtok > 0:
            seg_tps.append(dtok / dt)
    if seg_tps:
        return float(np.median(seg_tps))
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
    if not curve:
        return {"step": None, "tokens": None, "raw_wall_s": None, "steady_wall_s": None}
    if float(curve[0][key]) <= target_val:
        tok = float(curve[0]["tokens"])
        return {
            "step": float(curve[0]["step"]),
            "tokens": tok,
            "raw_wall_s": float(curve[0]["train_wall_s"]),
            "steady_wall_s": tok / max(steady_tps, 1e-9),
        }
    for prev, cur in zip(curve[:-1], curve[1:]):
        y0, y1 = float(prev[key]), float(cur[key])
        if y0 >= target_val >= y1:
            frac = 0.0 if y0 == y1 else (y0 - target_val) / (y0 - y1)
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
        "base_nonfinite_count": _count_nonfinite(base),
        "arm_nonfinite_count": _count_nonfinite(arm),
        "extra_params": int(arm["params"]) - int(base["params"]),
    }

    # 1. Throughput & wall-clock-to-target
    b_tps_steady = _steady_state_tps(base["curve"])
    a_tps_steady = _steady_state_tps(arm["curve"])
    b_total_tok = float(base["total_tokens"])
    b_steady_wall = b_total_tok / max(b_tps_steady, 1e-9)

    cross = {}
    for key in ("val_mean_bpb", "val_code_bpb", "val_eng_bpb"):
        tgt = float(base["curve"][-1][key])
        c = _crossing_step_and_wall(arm["curve"], key, tgt, a_tps_steady)
        cross[key] = {
            "target": tgt,
            "step": c["step"],
            "tok_delta_pct": None if c["tokens"] is None else round(100.0 * (c["tokens"] - b_total_tok) / b_total_tok, 3),
            "raw_wall_delta_pct": None
            if c["raw_wall_s"] is None
            else round(100.0 * (c["raw_wall_s"] - float(base["train_wall_s"])) / float(base["train_wall_s"]), 3),
            "steady_wall_delta_pct": None
            if c["steady_wall_s"] is None
            else round(100.0 * (c["steady_wall_s"] - b_steady_wall) / b_steady_wall, 3),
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

    # 2. hold200 subsets from raw per_span_bpb (IID + block-8 bootstrap + paired t-tests)
    b_eval = base.get("eval", {})
    a_eval = arm.get("eval", {})
    hold_out: dict[str, Any] = {}
    if "hold200_full" in b_eval and "hold200_full" in a_eval:
        b_sp = b_eval["hold200_full"]["per_span_bpb"]
        a_sp = a_eval["hold200_full"]["per_span_bpb"]
        for subset in ("full", "hold200_target_clean", "hold200_full_window_clean"):
            if subset != "full" and (len(b_sp["code"]) != 256 or len(b_sp["eng"]) != 256):
                continue
            c_hits = set() if subset == "full" else set(audit[subset]["code_hit_indices"])
            e_hits = set() if subset == "full" else set(audit[subset]["eng_hit_indices"])
            bc = np.array([v for i, v in enumerate(b_sp["code"]) if i not in c_hits], dtype=np.float64)
            ac = np.array([v for i, v in enumerate(a_sp["code"]) if i not in c_hits], dtype=np.float64)
            be = np.array([v for i, v in enumerate(b_sp["eng"]) if i not in e_hits], dtype=np.float64)
            ae = np.array([v for i, v in enumerate(a_sp["eng"]) if i not in e_hits], dtype=np.float64)
            dc, de = ac - bc, ae - be
            d_mean = 0.5 * (dc.mean() + de.mean())
            rng = np.random.default_rng(20261221)
            ic = rng.integers(0, len(dc), size=(10000, len(dc)))
            ie = rng.integers(0, len(de), size=(10000, len(de)))
            bm = 0.5 * (dc[ic].mean(axis=1) + de[ie].mean(axis=1))
            lo_m, hi_m = np.percentile(bm, [2.5, 97.5])
            blo_m, bhi_m = _block_boot_mean_ci(dc, de, block_size=8)
            p_c = _safe_paired_t_p(ac, bc)
            p_e = _safe_paired_t_p(ae, be)
            hold_out[subset] = {
                "base_mean": round(float(0.5 * (bc.mean() + be.mean())), 6),
                "arm_mean": round(float(0.5 * (ac.mean() + ae.mean())), 6),
                "delta_mean": round(float(d_mean), 6),
                "delta_mean_pct": round(100.0 * float(d_mean) / float(0.5 * (bc.mean() + be.mean())), 3),
                "delta_mean_ci95_iid": [round(float(lo_m), 6), round(float(hi_m), 6)],
                "delta_mean_ci95_block8": [round(float(blo_m), 6), round(float(bhi_m), 6)],
                "delta_code": round(float(dc.mean()), 6),
                "delta_code_p_t": None if p_c is None else float(f"{p_c:.3e}"),
                "delta_eng": round(float(de.mean()), 6),
                "delta_eng_p_t": None if p_e is None else float(f"{p_e:.3e}"),
                "code_wins": f"{int(np.sum(dc < 0))}/{len(dc)}",
                "eng_wins": f"{int(np.sum(de < 0))}/{len(de)}",
            }
    out["hold200"] = hold_out

    # 3. 0%-overlap validation_only 16K 3-way decomposition + leave-one-out checks
    sdoc_out: dict[str, Any] = {}
    b_sdoc = b_eval.get("clean_single_doc", {})
    a_sdoc = a_eval.get("clean_single_doc", {})
    for cond in ("native", "fixed_logn", "pp_swla_fixed_logn"):
        if cond not in b_sdoc or cond not in a_sdoc:
            continue
        cond_dict: dict[str, Any] = {}
        for dom in ("code", "eng"):
            if dom not in b_sdoc[cond] or dom not in a_sdoc[cond]:
                continue
            b_dom = b_sdoc[cond][dom]
            a_dom = a_sdoc[cond][dom]
            if (
                "1024" not in b_dom.get("by_len", {})
                or "16384" not in b_dom.get("by_len", {})
                or "foreign_control" not in b_dom
                or "1024" not in a_dom.get("by_len", {})
                or "16384" not in a_dom.get("by_len", {})
                or "foreign_control" not in a_dom
            ):
                continue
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
            p16 = _safe_paired_t_p(a16, b16)
            prf = _safe_paired_t_p(a16 - afg, b16 - bfg)
            d16_loo = None if len(d16) < 2 else round(float(np.delete(d16, int(np.argmin(d16))).mean()), 5)
            drf_loo = None if len(drf) < 2 else round(float(np.delete(drf, int(np.argmin(drf))).mean()), 5)
            cond_dict[dom] = {
                "base_16k": round(float(b16.mean()), 5),
                "arm_16k": round(float(a16.mean()), 5),
                "d16k": round(float(d16.mean()), 5),
                "d16k_ci95": [round(x, 5) for x in _paired_boot_ci(d16)],
                "d16k_p_t": None if p16 is None else round(p16, 4),
                "d16k_wins": f"{int(np.sum(d16 < 0))}/{len(d16)}",
                "d16k_loo_drop_best": d16_loo,
                "d1k": round(float(d1k.mean()), 5),
                "d_fgn_minus_1k": round(float(dfgn.mean()), 5),
                "d_real_minus_fgn": round(float(drf.mean()), 5),
                "d_rf_ci95": [round(x, 5) for x in _paired_boot_ci(drf)],
                "d_rf_p_t": None if prf is None else round(prf, 4),
                "d_rf_p_sf": round(_sign_flip_p(drf), 4),
                "d_rf_loo_drop_best": drf_loo,
                "arm_real_minus_fgn": round(float((a16 - afg).mean()), 5),
                "base_real_minus_fgn": round(float((b16 - bfg).mean()), 5),
            }
        if cond_dict:
            sdoc_out[cond] = cond_dict
    out["clean_16k"] = sdoc_out

    # 4. NIAH (90 cases) + EXACT interleaved depth-stratified (0.1 / 0.5 / 0.9 via [0::3], [1::3], [2::3])
    b_niah = b_eval.get("niah", {})
    a_niah = a_eval.get("niah", {})
    niah_out: dict[str, Any] = {}
    for cond in ("native", "fixed_logn", "pp_swla_fixed_logn"):
        if cond not in b_niah or cond not in a_niah:
            continue
        niah_out[cond] = {}
        for ls in ("1024", "4096", "8192", "16384"):
            if ls not in b_niah[cond] or ls not in a_niah[cond]:
                continue
            bn = b_niah[cond][ls]
            an = a_niah[cond][ls]
            b_nll = np.array(bn["item_nlls"], dtype=np.float64)
            a_nll = np.array(an["item_nlls"], dtype=np.float64)
            dn = a_nll - b_nll
            _, _, mc_p = _exact_mcnemar(bn["item_hits"], an["item_hits"])
            pt = _safe_paired_t_p(a_nll, b_nll)
            entry: dict[str, Any] = {
                "base_hits": f"{sum(bn['item_hits'])}/{len(bn['item_hits'])}",
                "arm_hits": f"{sum(an['item_hits'])}/{len(an['item_hits'])}",
                "mcnemar_p": round(mc_p, 4),
                "base_nll": round(float(b_nll.mean()), 4),
                "arm_nll": round(float(a_nll.mean()), 4),
                "delta_nll": round(float(dn.mean()), 4),
                "delta_nll_ci95": [round(x, 4) for x in _paired_boot_ci(dn)],
                "p_t": None if pt is None else float(f"{pt:.2e}"),
                "wins": f"{int(np.sum(dn < 0))}/{len(dn)}",
            }
            if len(dn) >= 3 and len(dn) % 3 == 0:
                entry["dep01_delta_nll"] = round(float(dn[0::3].mean()), 4)
                entry["dep05_delta_nll"] = round(float(dn[1::3].mean()), 4)
                entry["dep09_delta_nll"] = round(float(dn[2::3].mean()), 4)
            niah_out[cond][ls] = entry

    pp_delta: dict[str, Any] = {}
    if "fixed_logn" in a_niah and "pp_swla_fixed_logn" in a_niah:
        for ls in ("4096", "8192", "16384"):
            if ls not in a_niah["fixed_logn"] or ls not in a_niah["pp_swla_fixed_logn"]:
                continue
            fx = np.array(a_niah["fixed_logn"][ls]["item_nlls"], dtype=np.float64)
            pp = np.array(a_niah["pp_swla_fixed_logn"][ls]["item_nlls"], dtype=np.float64)
            d = pp - fx
            pt = _safe_paired_t_p(pp, fx)
            row: dict[str, Any] = {
                "delta_nll": round(float(d.mean()), 4),
                "p_t": None if pt is None else float(f"{pt:.2e}"),
                "wins": f"{int(np.sum(d < 0))}/{len(d)}",
            }
            # build_niah_cases interleaves depths=[0.1, 0.5, 0.9] via ci % 3!
            if len(d) >= 3 and len(d) % 3 == 0:
                row["dep01_delta"] = round(float(d[0::3].mean()), 4)
                row["dep05_delta"] = round(float(d[1::3].mean()), 4)
                row["dep09_delta"] = round(float(d[2::3].mean()), 4)
            pp_delta[ls] = row
    out["niah"] = {"vs_base": niah_out, "arm_pp_minus_fixed": pp_delta}

    # 5. MultiFile-Dep-16K (deduplicated to first 27 unique definitions on legacy 36-case suites)
    mf_out: dict[str, Any] = {}
    b_mf = b_eval.get("multifile_dep", {})
    a_mf = a_eval.get("multifile_dep", {})
    for cond in ("native", "fixed_logn", "pp_swla_fixed_logn"):
        if cond not in b_mf or cond not in a_mf:
            continue
        mf_out[cond] = {}
        for ls in ("4096", "8192", "16384"):
            if ls not in b_mf[cond]["cross_file_symbol"] or ls not in a_mf[cond]["cross_file_symbol"]:
                continue
            bs = b_mf[cond]["cross_file_symbol"][ls]
            as_ = a_mf[cond]["cross_file_symbol"][ls]
            raw_n = min(len(bs["real_item_nlls"]), len(as_["real_item_nlls"]))
            # Legacy 36-case suite had 27 unique defs + 9 lag-27 duplicates; cap at 27 if raw_n == 36.
            k = 27 if raw_n == 36 else raw_n
            if k == 0:
                continue
            br = np.array(bs["real_item_nlls"][:k], dtype=np.float64)
            ar = np.array(as_["real_item_nlls"][:k], dtype=np.float64)
            bsw = np.array(bs["swapped_item_nlls"][:k], dtype=np.float64)
            asw = np.array(as_["swapped_item_nlls"][:k], dtype=np.float64)
            bdcf = bsw - br
            adcf = asw - ar
            ddcf = adcf - bdcf
            dr = ar - br

            bp = b_mf[cond]["cross_file_patch4"][ls]
            ap = a_mf[cond]["cross_file_patch4"][ls]
            kp = 27 if min(len(bp["norm_item_hits"]), len(ap["norm_item_hits"])) == 36 else min(
                len(bp["norm_item_hits"]), len(ap["norm_item_hits"])
            )
            _, _, p4_p = _exact_mcnemar(bp["norm_item_hits"][:kp], ap["norm_item_hits"][:kp])
            p_real = _safe_paired_t_p(ar, br)
            p_dcf = _safe_paired_t_p(adcf, bdcf)
            item: dict[str, Any] = {
                "n_unique": k,
                "base_real_nll": round(float(br.mean()), 4),
                "arm_real_nll": round(float(ar.mean()), 4),
                "delta_real_nll": round(float(dr.mean()), 4),
                "delta_real_p_t": None if p_real is None else round(p_real, 4),
                "base_dcf": round(float(bdcf.mean()), 4),
                "arm_dcf": round(float(adcf.mean()), 4),
                "delta_dcf": round(float(ddcf.mean()), 4),
                "delta_dcf_ci95": [round(x, 4) for x in _paired_boot_ci(ddcf)],
                "delta_dcf_p_t": None if p_dcf is None else round(p_dcf, 4),
                "patch4_norm_base": f"{sum(bp['norm_item_hits'][:kp])}/{kp}",
                "patch4_norm_arm": f"{sum(ap['norm_item_hits'][:kp])}/{kp}",
                "patch4_norm_mcnemar_p": round(p4_p, 4),
            }
            if k >= 3 and k % 3 == 0:
                item["dep01_delta_real"] = round(float(dr[0::3].mean()), 4)
                item["dep05_delta_real"] = round(float(dr[1::3].mean()), 4)
                item["dep09_delta_real"] = round(float(dr[2::3].mean()), 4)
            mf_out[cond][ls] = item
    out["multifile_dep_unique"] = mf_out
    return out


def _discover_result_files(root: Path) -> list[Path]:
    flat = sorted(root.glob("*_result.json"))
    nested = sorted(root.glob("*/result.json"))
    seen: set[Path] = set()
    out: list[Path] = []
    for p in flat + nested:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=REPO / "output" / "ak2_stage1")
    parser.add_argument("--base", default="A0_kimi_base_s42_result.json")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    audit = json.loads((REPO / "paper" / "overlap_audit_exact.json").read_text(encoding="utf-8"))
    base_path = args.dir / args.base
    if not base_path.exists():
        # Also allow nested directory name e.g. A0_kimi_base_s42/result.json
        cand = args.dir / args.base.replace("_result.json", "") / "result.json"
        if cand.exists():
            base_path = cand
    base = json.loads(base_path.read_text(encoding="utf-8"))

    results = {}
    for p in _discover_result_files(args.dir):
        if p.resolve() == base_path.resolve():
            continue
        arm = json.loads(p.read_text(encoding="utf-8"))
        if arm["seed"] != base["seed"]:
            continue
        rep = analyze_pair(base, arm, audit)
        results[arm["arm"]] = rep
        sp = rep["speed"]
        cr_m = sp["crossing"]["val_mean_bpb"]
        print(
            f"\n=== {arm['arm']} vs {base['arm']} (seed {arm['seed']}) ===\n"
            f"  Provenance: shared_sha={rep['shared_sha_match']} batch_sha={rep['batch_sha_match']} "
            f"nonfinite=(base:{rep['base_nonfinite_count']}, arm:{rep['arm_nonfinite_count']}) "
            f"extra_params={rep['extra_params']:+,}\n"
            f"  Speed/VRAM: {sp['arm_steady_tps']:.0f} vs {sp['base_steady_tps']:.0f} tok/s "
            f"({sp['steady_slowdown_pct']:+.2f}% step time) | VRAM {sp['arm_vram_gib']:.2f} vs {sp['base_vram_gib']:.2f} GiB\n"
            f"  To A0 Loss: step={cr_m['step']} | tok={cr_m['tok_delta_pct']}% | "
            f"raw_wall={cr_m['raw_wall_delta_pct']}% | steady_wall={cr_m['steady_wall_delta_pct']}%"
        )
        if "hold200_full_window_clean" in rep["hold200"]:
            h = rep["hold200"]["hold200_full_window_clean"]
            print(
                f"  hold200 FW-Clean: {h['arm_mean']:.5f} vs {h['base_mean']:.5f} "
                f"({h['delta_mean']:+.5f}, {h['delta_mean_pct']:+.2f}%, "
                f"IID CI {h['delta_mean_ci95_iid']}, Blk8 CI {h['delta_mean_ci95_block8']})"
            )
        if "fixed_logn" in rep["clean_16k"]:
            c16 = rep["clean_16k"]["fixed_logn"]
            print(
                f"  Val-Only 16K fixed_logn: Code {c16['code']['d16k']:+.5f} (p={c16['code']['d16k_p_t']}, "
                f"LOO={c16['code']['d16k_loo_drop_best']:+.5f}, dRF={c16['code']['d_real_minus_fgn']:+.5f} p={c16['code']['d_rf_p_t']}) | "
                f"Eng {c16['eng']['d16k']:+.5f} (p={c16['eng']['d16k_p_t']}, "
                f"LOO={c16['eng']['d16k_loo_drop_best']:+.5f}, dRF={c16['eng']['d_real_minus_fgn']:+.5f} p={c16['eng']['d_rf_p_t']})"
            )
        if "pp_swla_fixed_logn" in rep["niah"]["vs_base"] and "16384" in rep["niah"]["vs_base"]["pp_swla_fixed_logn"]:
            n16 = rep["niah"]["vs_base"]["pp_swla_fixed_logn"]["16384"]
            pp16 = rep["niah"]["arm_pp_minus_fixed"].get("16384", {})
            print(
                f"  NIAH 16K pp_swla: hits {n16['arm_hits']} vs {n16['base_hits']} (p={n16['mcnemar_p']}), "
                f"NLL {n16['arm_nll']:.3f} vs {n16['base_nll']:.3f} ({n16['delta_nll']:+.3f}, p={n16['p_t']}) | "
                f"PP-Fix dep=(0.1:{pp16.get('dep01_delta')}, 0.5:{pp16.get('dep05_delta')}, 0.9:{pp16.get('dep09_delta')})"
            )
        if "pp_swla_fixed_logn" in rep["multifile_dep_unique"] and "4096" in rep["multifile_dep_unique"]["pp_swla_fixed_logn"]:
            mf4 = rep["multifile_dep_unique"]["pp_swla_fixed_logn"]["4096"]
            print(
                f"  MultiFile-Dep 4K pp_swla ({mf4['n_unique']} uniq): dReal={mf4['delta_real_nll']:+.3f} "
                f"(dep0.1={mf4.get('dep01_delta_real')}, dep0.9={mf4.get('dep09_delta_real')}) | "
                f"dDCF={mf4['delta_dcf']:+.3f} (p={mf4['delta_dcf_p_t']})"
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
