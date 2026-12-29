"""Audit every 129-token start against the 1.01B-token reference archive.

The target mask requires the match to lie entirely inside the final 512
labels. Full-window masks include context and boundary-crossing matches.
Archive membership does not establish exposure in an optimization batch.

python3 -m paper.overlap_audit --rebuild   # local data, per-row scores and cc
python3 -m paper.overlap_audit --verify    # committed reports only

overlap_audit.json is the historical stride-64 audit (513-token tail).
Keep its bytes and dependent historical summaries separate from new results.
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
LEGACY_PATH = PAPER / "overlap_audit.json"
OUT_PATH = PAPER / "overlap_audit_exact.json"
REFERENCE = REPO / "output/audit-6533737/report.json"
WIDTH = 129
TARGET_LEN = 512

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


def _scan_panels(train: np.ndarray, panels: dict[str, np.ndarray]) -> dict[str, dict[str, list[int]]]:
    """Collect full and scored-only masks for rectangular token panels in one pass."""
    from paper.exact_overlap import match_offsets

    rows = [row for matrix in panels.values() for row in matrix]
    hits = iter(match_offsets(train, rows, WIDTH))
    result = {}
    for name, matrix in panels.items():
        if matrix.shape[1] < TARGET_LEN:
            raise ValueError(f"{name} has fewer tokens than the target length")
        target_start = matrix.shape[1] - TARGET_LEN
        full, target = [], []
        for i in range(len(matrix)):
            offsets = next(hits)
            if np.any(offsets >= 0):
                full.append(i)
                if np.any(offsets[target_start:] >= 0):
                    target.append(i)
        result[name] = {"full_hits": full, "target_hits": target}
    return result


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
    if not (len(a_code) == len(a_eng) == n_blocks * block_size):
        raise ValueError('Check failed: len(a_code) == len(a_eng) == n_blocks * block_size')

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


def rebuild(archive_root: Path = REPO) -> dict[str, Any]:
    route_manifest = json.loads((PAPER / "archive_probes" / "route_manifest.json").read_text(encoding="utf-8"))
    tier_a = json.loads((PAPER / "tier_a_results.json").read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))

    train_path = archive_root / "rung2_gpu/runs/pilot40/data/train.bin"
    train_sha = _sha256(train_path)
    if train_sha != route_manifest["train_sha256"]:
        raise ValueError("train.bin SHA-256 mismatch")
    train = np.memmap(train_path, dtype=np.uint16, mode="r")

    hold_dir = archive_root / "rung2_gpu/runs/hold200"
    hold_sha: dict[str, str] = {}
    panels = {}
    for dom in ("code", "eng"):
        npz = hold_dir / f"{dom}.npz"
        hold_sha[dom] = _sha256(npz)
        if hold_sha[dom] != optb["meta"]["holdout_sha256"][dom]:
            raise ValueError(f"hold200 {dom} SHA-256 mismatch")
        with np.load(npz) as data:
            panels["hold_" + dom] = data["packed"]
        np.testing.assert_equal(panels["hold_" + dom].shape, (256, 1025))

    ta_path = archive_root / "rung1/cache/tier_a_holdout.json"
    ta_sha = _sha256(ta_path)
    if ta_sha != tier_a["tier_a_holdout.json_sha256"]:
        raise ValueError("tier_a_holdout.json SHA-256 mismatch")
    ta_data = json.loads(ta_path.read_text(encoding="utf-8"))
    for dom in ("code", "eng"):
        rows = [sp["tokens"] for sp in ta_data[dom + "_spans"][:10]]
        panels["tier_" + dom] = np.asarray(rows)
        np.testing.assert_equal(panels["tier_" + dom].shape, (10, 16385))
    masks = _scan_panels(train, panels)

    # Load Table 7 per-window scores and verify exact parity with option_b_results.json
    reference = json.loads(REFERENCE.read_text())
    raw_200m: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for arm, entries in ARM_MAP_200M.items():
        raw_200m[arm] = {}
        for sd, run_dir, tag in entries:
            rel = f"runs/{run_dir}/results/{tag}/dev6103.json"
            path = archive_root / "rung2_gpu" / rel
            if _sha256(path) != reference["sha256"][rel]:
                raise ValueError(f"{rel} SHA-256 mismatch")
            dev = json.loads(path.read_text(encoding="utf-8"))
            wc = np.asarray(dev["per_span_bpb"]["code"]["packed"], dtype=np.float64)
            we = np.asarray(dev["per_span_bpb"]["eng"]["packed"], dtype=np.float64)
            expected = optb["main_200m_3seed"][arm]["seeds"][sd]
            np.testing.assert_allclose(
                [wc.mean(), we.mean()], [expected["code"], expected["eng"]], atol=1e-12, rtol=0
            )
            raw_200m[arm][sd] = {"code": wc, "eng": we}

    def _eval_hold200_subset(key: str) -> dict[str, Any]:
        code_drop = set(masks["hold_code"][key])
        eng_drop = set(masks["hold_eng"][key])
        clean_code = [i for i in range(256) if i not in code_drop]
        clean_eng = [i for i in range(256) if i not in eng_drop]
        arms_out: dict[str, Any] = {}
        means = {}
        for arm in ARM_MAP_200M:
            seeds_out: dict[str, Any] = {}
            for sd in ("42", "137", "2026"):
                c_val = float(raw_200m[arm][sd]["code"][clean_code].mean())
                e_val = float(raw_200m[arm][sd]["eng"][clean_eng].mean())
                seeds_out[sd] = {"code": round(c_val, 6), "eng": round(e_val, 6), "mean": round(0.5 * (c_val + e_val), 6)}
            c3 = float(np.mean([raw_200m[arm][sd]["code"][clean_code].mean() for sd in ("42", "137", "2026")]))
            e3 = float(np.mean([raw_200m[arm][sd]["eng"][clean_eng].mean() for sd in ("42", "137", "2026")]))
            means[arm] = 0.5 * (c3 + e3)
            arms_out[arm] = {"seeds": seeds_out, "mean_3seed": round(means[arm], 6), "code_mean_3seed": round(c3, 6), "eng_mean_3seed": round(e3, 6)}
        base_m = means["baseline"]
        signed_gain = base_m - means["signed"]
        for arm, row in arms_out.items():
            delta = means[arm] - base_m
            row["delta_vs_baseline"] = round(delta, 6)
            row["rel_pct_vs_baseline"] = round(100.0 * delta / base_m, 3)
            row["share_of_signed_gain_pct"] = round(100.0 * (-delta) / signed_gain, 1)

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
                "mean_diff_3seed": round(means[a_arm] - means[b_arm], 6),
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
            "train_bin_tokens": len(train),
            "window_tokens": WIDTH,
            "stride_tokens": 1,
            "target_tokens": TARGET_LEN,
            "reference_report_sha256": _sha256(REFERENCE),
            "bootstrap": {"block_size": 8, "draws_per_seed": 10000, "rng_seed": 20261217},
            "hold200_sha256": hold_sha,
            "tier_a_holdout_sha256": ta_sha,
        },
        "route_panels": summarize_route_manifest(route_manifest),
        "hold200_target_clean": _eval_hold200_subset("target_hits"),
        "hold200_full_window_clean": _eval_hold200_subset("full_hits"),
        "tier_a_16k_target_clean": summarize_tier_a_clean(
            tier_a, masks["tier_code"]["target_hits"], masks["tier_eng"]["target_hits"]
        ),
        "tier_a_16k_full_hit_indices": {d: masks["tier_" + d]["full_hits"] for d in ("code", "eng")},
    }
    _check_reference(report)
    OUT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {OUT_PATH}")
    return report


def _check_reference(report: dict[str, Any]) -> None:
    """Compare masks and means to the independent exhaustive audit of the same files."""
    ref = json.loads(REFERENCE.read_text())
    meta = report["meta"]
    np.testing.assert_equal(meta["reference_report_sha256"], _sha256(REFERENCE))
    np.testing.assert_equal([meta["stride_tokens"], ref["stride"]], [1, 1])
    np.testing.assert_equal([meta["window_tokens"], ref["width"]], [WIDTH, WIDTH])
    np.testing.assert_equal([meta["target_tokens"], ref["targets"]], [TARGET_LEN, TARGET_LEN])
    np.testing.assert_equal(meta["train_bin_tokens"], ref["training_archive_tokens"])
    np.testing.assert_equal(meta["train_bin_sha256"], ref["sha256"]["runs/pilot40/data/train.bin"])
    np.testing.assert_equal(meta["tier_a_holdout_sha256"], ref["sha256"]["rung1/cache/tier_a_holdout.json"])
    for dom in ("code", "eng"):
        np.testing.assert_equal(meta["hold200_sha256"][dom], ref["sha256"][f"runs/hold200/{dom}.npz"])
        tier = ref["panels"]["tier_" + dom]
        np.testing.assert_equal(report["tier_a_16k_target_clean"][dom]["hit_indices"], tier["target_hits"])
        np.testing.assert_equal(report["tier_a_16k_full_hit_indices"][dom], tier["full_hits"])
    for kind, key in (("target", "hold200_target_clean"), ("full", "hold200_full_window_clean")):
        sec = report[key]
        for dom in ("code", "eng"):
            np.testing.assert_equal(sec[dom + "_hit_indices"], ref["panels"]["hold_" + dom][kind + "_hits"])
        expected = ref["sensitivity"][f"hold200_drop_{kind}_hits"]
        np.testing.assert_equal(sorted(sec["arms_3seed"]), sorted(ARM_MAP_200M))
        for arm, scores in sec["arms_3seed"].items():
            values = expected["base" if arm == "baseline" else arm]
            np.testing.assert_allclose(scores["mean_3seed"], values["mean"], atol=1e-6, rtol=0)
            for seed, mean in zip(("42", "137", "2026"), values["seeds_42_137_2026"], strict=True):
                np.testing.assert_allclose(scores["seeds"][seed]["mean"], mean, atol=1e-6, rtol=0)


def verify(report_path: Path = OUT_PATH) -> dict[str, Any]:
    """Check committed evidence. Only --rebuild rescans the archive."""
    report_path = report_path.resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    route_manifest = json.loads((PAPER / "archive_probes" / "route_manifest.json").read_text(encoding="utf-8"))
    tier_a = json.loads((PAPER / "tier_a_results.json").read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))

    if report_path == LEGACY_PATH:
        reference = json.loads(REFERENCE.read_text())
        np.testing.assert_equal(_sha256(report_path), reference["sha256"]["paper/overlap_audit.json"])
        np.testing.assert_equal(report["meta"]["stride_tokens"], 64)
    else:
        _check_reference(report)

    np.testing.assert_equal(report["meta"]["train_bin_sha256"], route_manifest["train_sha256"])
    np.testing.assert_equal(report["meta"]["train_bin_tokens"], route_manifest["train_length"])
    np.testing.assert_equal(report["meta"]["hold200_sha256"], optb["meta"]["holdout_sha256"])
    np.testing.assert_equal(report["meta"]["tier_a_holdout_sha256"], tier_a["tier_a_holdout.json_sha256"])

    expected_route = summarize_route_manifest(route_manifest)
    np.testing.assert_equal(report["route_panels"], expected_route)

    ta_sec = report["tier_a_16k_target_clean"]
    expected_ta = summarize_tier_a_clean(tier_a, ta_sec["code"]["hit_indices"], ta_sec["eng"]["hit_indices"])
    np.testing.assert_equal(ta_sec, expected_ta)

    for key in ("hold200_target_clean", "hold200_full_window_clean"):
        sec = report[key]
        np.testing.assert_equal(sec["n_code_dropped"], len(sec["code_hit_indices"]))
        np.testing.assert_equal(sec["n_code_clean"], 256 - sec["n_code_dropped"])
        np.testing.assert_equal(sec["n_eng_dropped"], len(sec["eng_hit_indices"]))
        np.testing.assert_equal(sec["n_eng_clean"], 256 - sec["n_eng_dropped"])
        arms = sec["arms_3seed"]
        base_m = arms["baseline"]["mean_3seed"]
        sign_gain = base_m - arms["signed"]["mean_3seed"]
        for row in arms.values():
            values = [row["seeds"][s] for s in ("42", "137", "2026")]
            for v in values:
                np.testing.assert_allclose(v["mean"], 0.5 * (v["code"] + v["eng"]), atol=2e-6, rtol=0)
            for dom, key3 in (("mean", "mean_3seed"), ("code", "code_mean_3seed"), ("eng", "eng_mean_3seed")):
                np.testing.assert_allclose(np.mean([v[dom] for v in values]), row[key3], atol=2e-6, rtol=0)
            delta = row["mean_3seed"] - base_m
            np.testing.assert_allclose(delta, row["delta_vs_baseline"], atol=2e-6, rtol=0)
            np.testing.assert_allclose(-100.0 * delta / sign_gain, row["share_of_signed_gain_pct"], atol=0.11, rtol=0)
        for label, contrast in sec["contrasts_3seed"].items():
            a, b = label.split("_minus_")
            diff = arms[a]["mean_3seed"] - arms[b]["mean_3seed"]
            np.testing.assert_allclose(diff, contrast["mean_diff_3seed"], atol=2e-6, rtol=0)

    kind = "legacy stride-64" if report_path == LEGACY_PATH else "exhaustive stride-1"
    print(f"[PASS] Verified {report_path.name} ({kind}) against committed evidence.")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit exact 129-token train/val overlaps.")
    parser.add_argument("--archive-root",type=Path,default=REPO,help="Directory containing the historical rung1 and rung2_gpu inputs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rebuild", action="store_true", help="Rescan local train.bin and write paper/overlap_audit_exact.json.")
    group.add_argument("--verify", action="store_true", help="Check exact and legacy reports against committed evidence (default).")
    args = parser.parse_args(argv)
    if args.rebuild:
        rebuild(args.archive_root)
    verify()
    verify(LEGACY_PATH)


if __name__ == "__main__":
    main()
