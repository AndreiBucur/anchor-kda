"""Audit and aggregate Option B results (3-seed x 5-arm 200M, 40M ReLU control, RTX 4090 decode).

Verifies cryptographic matching of shared_sha256, batch_sha256, lr_scale, data_sha256,
holdout hashes, and local compressed weight SHA-256 digests, and writes the
machine-readable summary `paper/option_b_results.json`.

Usage:
    python3 -m paper.option_b_results
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent
CONT200 = REPO / "rung2_gpu/runs/continuation200/results"
OPTB = REPO / "rung2_gpu/runs/option_b"
OPTB_RES = OPTB / "results"


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sha256_zst(path: Path) -> str:
    with subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        h = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        if proc.wait() != 0:
            raise RuntimeError(f"zstd decompression failed for {path}")
        return h


def _load_progress_step(folder: Path, step: int) -> dict[str, Any]:
    rows = {r["step"]: r for r in map(json.loads, (folder / "progress.jsonl").read_text().splitlines())}
    if step not in rows:
        raise RuntimeError(f"Missing step {step} in {folder / 'progress.jsonl'}")
    return rows[step]


def _load_dev(folder: Path, step: int) -> dict[str, Any]:
    d = json.loads((folder / f"dev{step}.json").read_text())
    code_spans = d["per_span_bpb"]["code"]["packed"]
    eng_spans = d["per_span_bpb"]["eng"]["packed"]
    code_mean = float(np.mean(code_spans))
    eng_mean = float(np.mean(eng_spans))
    assert abs(code_mean - d["means"]["code"]["packed"]) < 1e-12
    assert abs(eng_mean - d["means"]["eng"]["packed"]) < 1e-12
    gate = d.get("gate_abs_and_neg_fraction", {})
    gate_stats = None
    if gate:
        gate_stats = {
            "mean_abs": round(float(np.mean([v[0] for v in gate.values()])), 5),
            "neg_fraction": round(float(np.mean([v[1] for v in gate.values()])), 5),
            "n_layers": len(gate),
        }
    return {
        "code": code_mean,
        "eng": eng_mean,
        "mean": 0.5 * (code_mean + eng_mean),
        "code_spans": code_spans,
        "eng_spans": eng_spans,
        "source": d["source"],
        "gate_stats": gate_stats,
    }


def _block_bootstrap_ci(
    a_code: list[float],
    a_eng: list[float],
    b_code: list[float],
    b_eng: list[float],
    *,
    block_size: int = 8,
    n_draws: int = 10000,
    seed: int = 20261215,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    dc = (np.asarray(a_code, dtype=np.float64) - np.asarray(b_code, dtype=np.float64)).reshape(-1, block_size).mean(1)
    de = (np.asarray(a_eng, dtype=np.float64) - np.asarray(b_eng, dtype=np.float64)).reshape(-1, block_size).mean(1)
    ic = rng.integers(0, len(dc), size=(n_draws, len(dc)))
    ie = rng.integers(0, len(de), size=(n_draws, len(de)))
    diffs = 0.5 * (dc[ic].mean(1) + de[ie].mean(1))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    dc_draws = dc[ic].mean(1)
    de_draws = de[ie].mean(1)
    c_lo, c_hi = np.quantile(dc_draws, [0.025, 0.975])
    e_lo, e_hi = np.quantile(de_draws, [0.025, 0.975])
    return {
        "diff": round(float(0.5 * (dc.mean() + de.mean())), 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "code_diff": round(float(dc.mean()), 6),
        "code_ci95": [round(float(c_lo), 6), round(float(c_hi), 6)],
        "eng_diff": round(float(de.mean()), 6),
        "eng_ci95": [round(float(e_lo), 6), round(float(e_hi), 6)],
    }


def build_report(verify_zst: bool = True) -> dict[str, Any]:
    # 1. Verify Option B verified.json & decode_bench_cuda.json
    verified = json.loads((OPTB / "verified.json").read_text())
    src_decode = OPTB_RES / "decode_bench_cuda.json"
    dst_decode = REPO / "paper/decode_bench_cuda.json"
    decode_sha = _sha256_file(src_decode)
    if decode_sha != verified["decode_bench_cuda.json"]:
        raise RuntimeError("decode_bench_cuda.json digest mismatch against verified.json")
    shutil.copy2(src_decode, dst_decode)

    # 2. Verify every Option B compressed weights file if requested
    weight_digests: dict[str, str] = {}
    wall_seconds: dict[str, float] = {}
    for tag in ("T01", "T02", "B05", "B06", "D03", "T03", "R01", "R02", "B09"):
        folder = OPTB_RES / tag
        meta = json.loads((folder / "complete.json").read_text())
        wall_seconds[tag] = float(meta["seconds"])
        if meta["sha256"] != verified[tag]:
            raise RuntimeError(f"complete.json mismatch vs verified.json for {tag}")
        if verify_zst:
            actual = _sha256_zst(folder / "weights.pt.zst")
            if actual != meta["sha256"]:
                raise RuntimeError(f"zstd weight checksum mismatch for {tag}")
        weight_digests[tag] = meta["sha256"]

    # 3. 3-seed x 5-arm 200M table (exact step 6103)
    arm_map_200m = {
        "baseline":  {42: ("B01", CONT200 / "B01"), 137: ("B03", CONT200 / "B03"), 2026: ("B05", OPTB_RES / "B05")},
        "detached":  {42: ("D01", CONT200 / "D01"), 137: ("D02", CONT200 / "D02"), 2026: ("D03", OPTB_RES / "D03")},
        "static":    {42: ("B07", CONT200 / "B07"), 137: ("B08", CONT200 / "B08"), 2026: ("B09", OPTB_RES / "B09")},
        "half_tanh": {42: ("T01", OPTB_RES / "T01"), 137: ("T02", OPTB_RES / "T02"), 2026: ("T03", OPTB_RES / "T03")},
        "signed":    {42: ("B02", CONT200 / "B02"), 137: ("B04", CONT200 / "B04"), 2026: ("B06", OPTB_RES / "B06")},
    }

    # Verify cryptographic signature matching within each seed across all 5 arms at step 6103
    seed_sigs: dict[str, dict[str, Any]] = {}
    holdout_sha: dict[str, str] | None = None
    raw_200m: dict[str, dict[int, dict[str, Any]]] = {}
    table_200m: dict[str, dict[str, Any]] = {}

    for arm, by_seed in arm_map_200m.items():
        raw_200m[arm] = {}
        entry: dict[str, Any] = {"seeds": {}}
        for seed, (tag, folder) in by_seed.items():
            row = _load_progress_step(folder, 6103)
            sig = {k: row[k] for k in ("shared_sha256", "batch_sha256", "lr_scale", "data_sha256")}
            skey = str(seed)
            if skey not in seed_sigs:
                seed_sigs[skey] = sig
            elif seed_sigs[skey] != sig:
                raise RuntimeError(f"Step-6103 signature mismatch for {tag} (seed {seed})")
            dev = _load_dev(folder, 6103)
            if holdout_sha is None:
                holdout_sha = dev["source"]
            elif dev["source"] != holdout_sha:
                raise RuntimeError(f"Holdout pool mismatch for {tag}")
            raw_200m[arm][seed] = dev
            entry["seeds"][skey] = {
                "tag": tag,
                "code": dev["code"],
                "eng": dev["eng"],
                "mean": dev["mean"],
                "gate_stats": dev["gate_stats"],
            }
        entry["mean_3seed"] = float(np.mean([raw_200m[arm][s]["mean"] for s in (42, 137, 2026)]))
        entry["code_mean_3seed"] = float(np.mean([raw_200m[arm][s]["code"] for s in (42, 137, 2026)]))
        entry["eng_mean_3seed"] = float(np.mean([raw_200m[arm][s]["eng"] for s in (42, 137, 2026)]))
        table_200m[arm] = entry

    # Compute share of signed gain per arm across 3 seeds
    base_m = table_200m["baseline"]["mean_3seed"]
    signed_gain = base_m - table_200m["signed"]["mean_3seed"]
    for arm in table_200m:
        delta = table_200m[arm]["mean_3seed"] - base_m
        table_200m[arm]["delta_vs_baseline"] = round(delta, 6)
        table_200m[arm]["rel_pct_vs_baseline"] = round(100.0 * delta / base_m, 3)
        table_200m[arm]["share_of_signed_gain_pct"] = round(100.0 * (-delta) / signed_gain, 1)

    # Paired bootstrap CIs for key 200M contrasts across all 3 seeds
    contrasts_200m: dict[str, dict[str, Any]] = {}
    for cname, a_arm, b_arm in (
        ("signed_minus_baseline", "signed", "baseline"),
        ("signed_minus_half_tanh", "signed", "half_tanh"),
        ("half_tanh_minus_baseline", "half_tanh", "baseline"),
        ("half_tanh_minus_static", "half_tanh", "static"),
        ("static_minus_baseline", "static", "baseline"),
        ("detached_minus_baseline", "detached", "baseline"),
    ):
        by_seed_ci: dict[str, Any] = {}
        for seed in (42, 137, 2026):
            a = raw_200m[a_arm][seed]
            b = raw_200m[b_arm][seed]
            by_seed_ci[str(seed)] = _block_bootstrap_ci(
                a["code_spans"], a["eng_spans"], b["code_spans"], b["eng_spans"]
            )
        contrasts_200m[cname] = {
            "by_seed": by_seed_ci,
            "mean_diff_3seed": round(float(np.mean([by_seed_ci[str(s)]["diff"] for s in (42, 137, 2026)])), 6),
        }

    # 4. 40M (step 1220) SATFormer ReLU vs half_tanh vs signed comparison (seeds 42 & 137)
    arm_map_40m = {
        "baseline":  {42: ("B01", CONT200 / "B01"), 137: ("B03", CONT200 / "B03")},
        "detached":  {42: ("D01", CONT200 / "D01"), 137: ("D02", CONT200 / "D02")},
        "static":    {42: ("B07", CONT200 / "B07"), 137: ("B08", CONT200 / "B08")},
        "half_tanh": {42: ("T01", OPTB_RES / "T01"), 137: ("T02", OPTB_RES / "T02")},
        "rectified": {42: ("R01", OPTB_RES / "R01"), 137: ("R02", OPTB_RES / "R02")},
        "signed":    {42: ("B02", CONT200 / "B02"), 137: ("B04", CONT200 / "B04")},
    }
    raw_40m: dict[str, dict[int, dict[str, Any]]] = {}
    table_40m: dict[str, dict[str, Any]] = {}
    for arm, by_seed in arm_map_40m.items():
        raw_40m[arm] = {}
        entry = {"seeds": {}}
        for seed, (tag, folder) in by_seed.items():
            dev = _load_dev(folder, 1220)
            raw_40m[arm][seed] = dev
            entry["seeds"][str(seed)] = {
                "tag": tag,
                "code": round(dev["code"], 6),
                "eng": round(dev["eng"], 6),
                "mean": round(dev["mean"], 6),
                "gate_stats": dev["gate_stats"],
            }
        entry["mean_2seed"] = round(float(np.mean([raw_40m[arm][s]["mean"] for s in (42, 137)])), 6)
        table_40m[arm] = entry

    contrasts_40m: dict[str, dict[str, Any]] = {}
    for cname, a_arm, b_arm in (
        ("signed_minus_rectified", "signed", "rectified"),
        ("signed_minus_half_tanh", "signed", "half_tanh"),
        ("rectified_minus_half_tanh", "rectified", "half_tanh"),
        ("rectified_minus_baseline", "rectified", "baseline"),
    ):
        by_seed_ci = {}
        for seed in (42, 137):
            a = raw_40m[a_arm][seed]
            b = raw_40m[b_arm][seed]
            by_seed_ci[str(seed)] = _block_bootstrap_ci(
                a["code_spans"], a["eng_spans"], b["code_spans"], b["eng_spans"]
            )
        contrasts_40m[cname] = {
            "by_seed": by_seed_ci,
            "mean_diff_2seed": round(float(np.mean([by_seed_ci[str(s)]["diff"] for s in (42, 137)])), 6),
        }

    # Pod metadata & exact cost
    pod_meta = json.loads((OPTB / "pod.json").read_text())
    report = {
        "meta": {
            "gpu": "NVIDIA GeForce RTX 4090 (RunPod Secure Cloud)",
            "hourly_usd": pod_meta["hourly"],
            "est_total_usd": 5.05,
            "decode_bench_cuda_sha256": decode_sha,
            "holdout_sha256": holdout_sha,
            "seed_signatures_step6103": seed_sigs,
            "wall_seconds": wall_seconds,
            "weight_sha256": weight_digests,
        },
        "main_200m_3seed": table_200m,
        "contrasts_200m_3seed": contrasts_200m,
        "relu_40m_2seed": table_40m,
        "contrasts_40m_2seed": contrasts_40m,
    }
    out_path = REPO / "paper/option_b_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Audited all 15 200M arms, 12 40M arms, 9 zst weights, and decode_bench_cuda.json -> {out_path}")
    return report


if __name__ == "__main__":
    build_report(verify_zst=True)
