"""Exact 129-token train/validation overlap audit for AnchorKDA evaluation panels.

Audits exact verbatim 129-token matches against the 1.01B-token training archive
(`rung2_gpu/runs/pilot40/data/train.bin`, built with the same repo_name/doc-ID MD5
split used across GPU studies) across three evaluation pools:
  1. Companion route panels (`paper/route_manifest.json`: 144 Python, 144 English;
     confirm English = 96, screen English = 48).
  2. Main 3-seed 200M holdout (`hold200`, Table 7: 256 packed 1K Python + 256 English
     windows; scans stride-64 129-token slices across the 512 scored targets and
     across the full 1,025-token window, then recomputes all 5 arms on clean windows).
  3. Tier A 16K holdout (`tier_a_holdout.json`, Table 4: 10 Python + 10 English
     spans; scans stride-64 129-token slices across the final 512 scored targets,
     then recomputes Table 4 16K scores on clean spans).

Usage:
    python3 -m paper.overlap_audit --rebuild   # requires local train.bin & holdouts
    python3 -m paper.overlap_audit --verify    # runs anywhere on committed JSONs
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"
OUT_PATH = PAPER / "overlap_audit.json"

ARM_MAP_200M: dict[str, list[tuple[str, str, str]]] = {
    "baseline": [("42", "continuation200", "B01"), ("137", "continuation200", "B03"), ("2026", "option_b", "B05")],
    "detached": [("42", "continuation200", "D01"), ("137", "continuation200", "D02"), ("2026", "option_b", "D03")],
    "static": [("42", "continuation200", "B07"), ("137", "continuation200", "B08"), ("2026", "option_b", "B09")],
    "half_tanh": [("42", "option_b", "T01"), ("137", "option_b", "T02"), ("2026", "option_b", "T03")],
    "signed": [("42", "continuation200", "B02"), ("137", "continuation200", "B04"), ("2026", "option_b", "B06")],
}


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _stride_offsets(length: int, width: int = 129, stride: int = 64) -> list[int]:
    """Offsets covering [0, length) with 129-token windows, always including the tail."""
    assert length >= width
    offs = list(range(0, length - width + 1, stride))
    if offs[-1] != length - width:
        offs.append(length - width)
    return offs


def _cluster_block_bootstrap(
    a_code: np.ndarray,
    a_eng: np.ndarray,
    b_code: np.ndarray,
    b_eng: np.ndarray,
    clean_code: list[int],
    clean_eng: list[int],
    *,
    block_size: int = 8,
    n_draws: int = 10000,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Paired cluster bootstrap preserving the original 8-window contiguous blocks."""
    n_blocks = len(a_code) // block_size
    assert len(a_code) == len(a_eng) == n_blocks * block_size

    def _block_stats(a: np.ndarray, b: np.ndarray, keep: list[int]) -> tuple[np.ndarray, np.ndarray]:
        mask = np.zeros(len(a), dtype=bool)
        mask[keep] = True
        d = a - b
        sums = np.array([d[i * block_size : (i + 1) * block_size][mask[i * block_size : (i + 1) * block_size]].sum()
                         for i in range(n_blocks)], dtype=np.float64)
        cnts = np.array([mask[i * block_size : (i + 1) * block_size].sum()
                         for i in range(n_blocks)], dtype=np.float64)
        return sums, cnts

    sc, nc = _block_stats(a_code, b_code, clean_code)
    se, ne = _block_stats(a_eng, b_eng, clean_eng)
    rng = np.random.default_rng(seed)
    ic = rng.integers(0, n_blocks, size=(n_draws, n_blocks))
    ie = rng.integers(0, n_blocks, size=(n_draws, n_blocks))
    dc_draws = sc[ic].sum(1) / nc[ic].sum(1)
    de_draws = se[ie].sum(1) / ne[ie].sum(1)
    comb_draws = 0.5 * (dc_draws + de_draws)

    code_diff = float(sc.sum() / nc.sum())
    eng_diff = float(se.sum() / ne.sum())
    comb_diff = 0.5 * (code_diff + eng_diff)
    lo, hi = np.quantile(comb_draws, [0.025, 0.975])
    clo, chi = np.quantile(dc_draws, [0.025, 0.975])
    elo, ehi = np.quantile(de_draws, [0.025, 0.975])
    return {
        "diff": round(comb_diff, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "code_diff": round(code_diff, 6),
        "code_ci95": [round(float(clo), 6), round(float(chi), 6)],
        "eng_diff": round(eng_diff, 6),
        "eng_ci95": [round(float(elo), 6), round(float(ehi), 6)],
    }


def summarize_route_manifest(manifest_data: dict[str, Any]) -> dict[str, Any]:
    """Summarize exact matches recorded in committed paper/route_manifest.json."""
    matches = set(manifest_data["matches"])
    idx = 0
    panels: dict[str, dict[str, Any]] = {}
    for name, entry in manifest_data["manifest"].items():
        if name.startswith("clip"):
            continue
        n = len(entry["ids"])
        hit_local = sorted(m - idx for m in matches if idx <= m < idx + n)
        panels[name] = {"n": n, "hits": len(hit_local), "pct": round(100.0 * len(hit_local) / n, 2)}
        idx += n
    py_n = panels["screen_code"]["n"] + panels["confirm_code"]["n"]
    py_h = panels["screen_code"]["hits"] + panels["confirm_code"]["hits"]
    en_n = panels["screen_eng"]["n"] + panels["confirm_eng"]["n"]
    en_h = panels["screen_eng"]["hits"] + panels["confirm_eng"]["hits"]
    return {
        "train_sha256": manifest_data["train_sha256"],
        "train_length": manifest_data["train_length"],
        "window_tokens": 129,
        "panels": panels,
        "python_total": {"n": py_n, "hits": py_h, "pct": round(100.0 * py_h / py_n, 2)},
        "english_total": {"n": en_n, "hits": en_h, "pct": round(100.0 * en_h / en_n, 2)},
    }


def summarize_tier_a_clean(tier_a: dict[str, Any], code_hits: list[int], eng_hits: list[int]) -> dict[str, Any]:
    """Recompute Tier A 16K means on all 10 spans vs clean (non-overlapping) spans."""
    out: dict[str, Any] = {}
    for dom, hits in (("code", code_hits), ("eng", eng_hits)):
        clean = [i for i in range(10) if i not in set(hits)]
        dom_out: dict[str, Any] = {"n_total": 10, "hit_indices": hits, "n_clean": len(clean), "pairs": {}}
        for pair in ("68m_s137", "164m_s42"):
            p = tier_a["a1_a3"]["pairs"][pair]
            k_raw = np.asarray(p["kimi_a1"][dom]["16384"]["per_span_bpb"], dtype=np.float64)
            k_fix = np.asarray(p["a3_inference_time_scaling_on_kimi"][dom]["ssmax_1.0"]["16384"]["per_span_bpb"], dtype=np.float64)
            a_lrn = np.asarray(p["anchor_a1"][dom]["16384"]["per_span_bpb"], dtype=np.float64)
            a_fix = np.asarray(
                tier_a["a2_a4_a5"]["models"]["anchor_" + pair]["slope_controls"][dom]["16384"]["ssmax_1.0"]["per_span_bpb"],
                dtype=np.float64,
            )
            dom_out["pairs"][pair] = {
                "all": {
                    "kimi_raw": round(float(k_raw.mean()), 6),
                    "kimi_fixed": round(float(k_fix.mean()), 6),
                    "anchor_learned": round(float(a_lrn.mean()), 6),
                    "anchor_fixed": round(float(a_fix.mean()), 6),
                    "common_fixed_anchor_minus_kimi": round(float((a_fix - k_fix).mean()), 6),
                },
                "clean": {
                    "kimi_raw": round(float(k_raw[clean].mean()), 6),
                    "kimi_fixed": round(float(k_fix[clean].mean()), 6),
                    "anchor_learned": round(float(a_lrn[clean].mean()), 6),
                    "anchor_fixed": round(float(a_fix[clean].mean()), 6),
                    "common_fixed_anchor_minus_kimi": round(float((a_fix[clean] - k_fix[clean]).mean()), 6),
                },
            }
        out[dom] = dom_out
    return out


def rebuild() -> dict[str, Any]:
    from paper.archive_probes.route_audit import scan

    route_manifest = json.loads((PAPER / "archive_probes" / "route_manifest.json").read_text(encoding="utf-8"))
    tier_a = json.loads((PAPER / "tier_a_results.json").read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))

    train_path = REPO / "rung2_gpu/runs/pilot40/data/train.bin"
    train_sha = _sha256(train_path)
    assert train_sha == route_manifest["train_sha256"], "train.bin SHA-256 mismatch"
    train = np.memmap(train_path, dtype=np.uint16, mode="r")

    hold_dir = REPO / "rung2_gpu/runs/hold200"
    hold_sha: dict[str, str] = {}
    windows: list[np.ndarray] = []
    meta: list[tuple[str, str, int, int]] = []

    # 1. hold200: scan stride-64 129-token windows across the full 1,025-token window
    # (offsets >= 512 fall inside the 512 scored targets [512:1025]).
    full_offs = _stride_offsets(1025, 129, 64)
    target_offs = [o for o in full_offs if o >= 512]
    assert target_offs[0] == 512 and target_offs[-1] == 896
    for dom in ("code", "eng"):
        npz = hold_dir / f"{dom}.npz"
        hold_sha[dom] = _sha256(npz)
        assert hold_sha[dom] == optb["meta"]["holdout_sha256"][dom], f"hold200 {dom} SHA-256 mismatch"
        arr = np.load(npz)["packed"]
        assert arr.shape == (256, 1025)
        for i in range(len(arr)):
            for off in full_offs:
                windows.append(arr[i, off : off + 129])
                meta.append(("hold200", dom, i, off))

    # 2. Tier A holdout: scan stride-64 129-token windows across final 512 scored targets
    ta_path = REPO / "rung1/cache/tier_a_holdout.json"
    ta_sha = _sha256(ta_path)
    assert ta_sha == tier_a["tier_a_holdout.json_sha256"], "tier_a_holdout.json SHA-256 mismatch"
    ta_data = json.loads(ta_path.read_text(encoding="utf-8"))
    ta_offs = _stride_offsets(513, 129, 64)
    for dom in ("code", "eng"):
        for i, sp in enumerate(ta_data[dom + "_spans"][:10]):
            tail = np.asarray(sp["tokens"], dtype=np.uint16)[-513:]
            for off in ta_offs:
                windows.append(tail[off : off + 129])
                meta.append(("tier_a", dom, i, off))

    hit_rows = scan(train, np.stack(windows))

    hold_target_hits: dict[str, set[int]] = {"code": set(), "eng": set()}
    hold_any_hits: dict[str, set[int]] = {"code": set(), "eng": set()}
    ta_hits: dict[str, set[int]] = {"code": set(), "eng": set()}
    for h in hit_rows:
        src, dom, idx, off = meta[h]
        if src == "hold200":
            hold_any_hits[dom].add(idx)
            if off >= 512:
                hold_target_hits[dom].add(idx)
        else:
            ta_hits[dom].add(idx)

    # Load Table 7 per-window scores and verify exact parity with option_b_results.json
    raw_200m: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for arm, entries in ARM_MAP_200M.items():
        raw_200m[arm] = {}
        for sd, run_dir, tag in entries:
            dev = json.loads((REPO / f"rung2_gpu/runs/{run_dir}/results/{tag}/dev6103.json").read_text(encoding="utf-8"))
            wc = np.asarray(dev["per_span_bpb"]["code"]["packed"], dtype=np.float64)
            we = np.asarray(dev["per_span_bpb"]["eng"]["packed"], dtype=np.float64)
            expected = optb["main_200m_3seed"][arm]["seeds"][sd]
            assert abs(float(wc.mean()) - expected["code"]) < 1e-12
            assert abs(float(we.mean()) - expected["eng"]) < 1e-12
            raw_200m[arm][sd] = {"code": wc, "eng": we}

    def _eval_hold200_subset(code_drop: set[int], eng_drop: set[int]) -> dict[str, Any]:
        clean_code = [i for i in range(256) if i not in code_drop]
        clean_eng = [i for i in range(256) if i not in eng_drop]
        arms_out: dict[str, Any] = {}
        for arm in ARM_MAP_200M:
            seeds_out: dict[str, Any] = {}
            for sd in ("42", "137", "2026"):
                c_val = float(raw_200m[arm][sd]["code"][clean_code].mean())
                e_val = float(raw_200m[arm][sd]["eng"][clean_eng].mean())
                seeds_out[sd] = {"code": round(c_val, 6), "eng": round(e_val, 6), "mean": round(0.5 * (c_val + e_val), 6)}
            m3 = float(np.mean([0.5 * (raw_200m[arm][sd]["code"][clean_code].mean() + raw_200m[arm][sd]["eng"][clean_eng].mean())
                                for sd in ("42", "137", "2026")]))
            c3 = float(np.mean([raw_200m[arm][sd]["code"][clean_code].mean() for sd in ("42", "137", "2026")]))
            e3 = float(np.mean([raw_200m[arm][sd]["eng"][clean_eng].mean() for sd in ("42", "137", "2026")]))
            arms_out[arm] = {"seeds": seeds_out, "mean_3seed": round(m3, 6), "code_mean_3seed": round(c3, 6), "eng_mean_3seed": round(e3, 6)}
        base_m = arms_out["baseline"]["mean_3seed"]
        signed_gain = base_m - arms_out["signed"]["mean_3seed"]
        for arm in arms_out:
            delta = arms_out[arm]["mean_3seed"] - base_m
            arms_out[arm]["delta_vs_baseline"] = round(delta, 6)
            arms_out[arm]["rel_pct_vs_baseline"] = round(100.0 * delta / base_m, 3)
            arms_out[arm]["share_of_signed_gain_pct"] = round(100.0 * (-delta) / signed_gain, 1)

        contrasts: dict[str, Any] = {}
        for cname, a_arm, b_arm in (
            ("signed_minus_baseline", "signed", "baseline"),
            ("signed_minus_half_tanh", "signed", "half_tanh"),
            ("static_minus_baseline", "static", "baseline"),
            ("detached_minus_baseline", "detached", "baseline"),
        ):
            by_seed = {}
            for sd in ("42", "137", "2026"):
                by_seed[sd] = _cluster_block_bootstrap(
                    raw_200m[a_arm][sd]["code"],
                    raw_200m[a_arm][sd]["eng"],
                    raw_200m[b_arm][sd]["code"],
                    raw_200m[b_arm][sd]["eng"],
                    clean_code,
                    clean_eng,
                )
            contrasts[cname] = {
                "by_seed": by_seed,
                "mean_diff_3seed": round(float(np.mean([by_seed[sd]["diff"] for sd in ("42", "137", "2026")])), 6),
            }
        return {
            "n_code_dropped": len(code_drop),
            "n_code_clean": len(clean_code),
            "pct_code_dropped": round(100.0 * len(code_drop) / 256.0, 2),
            "n_eng_dropped": len(eng_drop),
            "n_eng_clean": len(clean_eng),
            "pct_eng_dropped": round(100.0 * len(eng_drop) / 256.0, 2),
            "code_hit_indices": sorted(code_drop),
            "eng_hit_indices": sorted(eng_drop),
            "arms_3seed": arms_out,
            "contrasts_3seed": contrasts,
        }

    report = {
        "meta": {
            "train_bin_sha256": train_sha,
            "train_bin_tokens": int(len(train)),
            "window_tokens": 129,
            "stride_tokens": 64,
            "hold200_sha256": hold_sha,
            "tier_a_holdout_sha256": ta_sha,
        },
        "route_panels": summarize_route_manifest(route_manifest),
        "hold200_target_clean": _eval_hold200_subset(hold_target_hits["code"], hold_target_hits["eng"]),
        "hold200_full_window_clean": _eval_hold200_subset(hold_any_hits["code"], hold_any_hits["eng"]),
        "tier_a_16k_target_clean": summarize_tier_a_clean(tier_a, sorted(ta_hits["code"]), sorted(ta_hits["eng"])),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {OUT_PATH}")
    return report


def verify(report_path: Path = OUT_PATH) -> dict[str, Any]:
    """Verify paper/overlap_audit.json against committed JSONs (no train.bin required)."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    route_manifest = json.loads((PAPER / "archive_probes" / "route_manifest.json").read_text(encoding="utf-8"))
    tier_a = json.loads((PAPER / "tier_a_results.json").read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))

    assert report["meta"]["train_bin_sha256"] == route_manifest["train_sha256"]
    assert report["meta"]["train_bin_tokens"] == route_manifest["train_length"]
    assert report["meta"]["hold200_sha256"] == optb["meta"]["holdout_sha256"]
    assert report["meta"]["tier_a_holdout_sha256"] == tier_a["tier_a_holdout.json_sha256"]

    expected_route = summarize_route_manifest(route_manifest)
    assert report["route_panels"] == expected_route, "route_panels mismatch vs paper/route_manifest.json"

    ta_sec = report["tier_a_16k_target_clean"]
    expected_ta = summarize_tier_a_clean(tier_a, ta_sec["code"]["hit_indices"], ta_sec["eng"]["hit_indices"])
    assert ta_sec == expected_ta, "tier_a_16k_target_clean mismatch vs paper/tier_a_results.json"

    for key in ("hold200_target_clean", "hold200_full_window_clean"):
        sec = report[key]
        assert sec["n_code_dropped"] == len(sec["code_hit_indices"])
        assert sec["n_code_clean"] == 256 - sec["n_code_dropped"]
        assert sec["n_eng_dropped"] == len(sec["eng_hit_indices"])
        assert sec["n_eng_clean"] == 256 - sec["n_eng_dropped"]
        arms = sec["arms_3seed"]
        base_m = arms["baseline"]["mean_3seed"]
        sign_gain = base_m - arms["signed"]["mean_3seed"]
        for arm, row in arms.items():
            re_m = sum(row["seeds"][s]["mean"] for s in ("42", "137", "2026")) / 3.0
            assert abs(re_m - row["mean_3seed"]) < 2e-6
            assert abs((row["mean_3seed"] - base_m) - row["delta_vs_baseline"]) < 2e-6
            assert abs(round(100.0 * (base_m - row["mean_3seed"]) / sign_gain, 1) - row["share_of_signed_gain_pct"]) <= 0.11

    print("[PASS] Verified paper/overlap_audit.json against route_manifest.json, option_b_results.json, and tier_a_results.json.")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit exact 129-token train/val overlaps.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rebuild", action="store_true", help="Rescan local train.bin and rewrite paper/overlap_audit.json.")
    group.add_argument("--verify", action="store_true", help="Verify committed paper/overlap_audit.json (default).")
    args = parser.parse_args(argv)
    if args.rebuild:
        rebuild()
    verify()


if __name__ == "__main__":
    main()
