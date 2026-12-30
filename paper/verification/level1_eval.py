"""Level 1 CUDA evaluation runner: verified 0%-overlap single-doc 16K + fixed >1K
foreign-prefix control, and 3-seed matched-init 200M SWLA+Log-N NIAH with raw per-case
hit vectors and exact paired McNemar tests.

Preserves all historical JSON artifacts intact; writes only to fresh output paths:
  - `paper/clean_validation_16k.json`
  - `paper/swla_niah_200m_signed.json`

Usage (in the exported workspace on a CUDA GPU):
    python3 -m paper.level1_eval --phase all --device cuda --dtype bf16 \
        --pool-npz independent/level1/validation_only.npz \
        --pool-manifest output/revision-b028f95/validation_only.json \
        --ckpts-200m-dir independent/level1/ckpts_200m \
        --out-dir independent/level1/out

Offline verification of committed outputs:
    python3 -m paper.level1_eval --verify
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest

from paper.clean_long_eval import eval_clean_single_doc
from paper.swla_niah import CHECKPOINTS as STAGE34_CKPTS
from paper.swla_niah import forward_swla_mla
from experiments.checkpoint import _load_checkpoint_model
from experiments.gold_eval import build_niah_cases
from experiments.training import PRESETS, matched_model

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"

DEFAULT_CLEAN16K_OUT = PAPER / "clean_validation_16k.json"
DEFAULT_SWLA200M_OUT = PAPER / "swla_niah_200m_signed.json"

ARM_SPECS_200M: tuple[tuple[str, str, int, str, str], ...] = (
    ("B01", "base", 42, "continuation200", "resume.pt.zst"),
    ("B02", "signed", 42, "continuation200", "resume.pt.zst"),
    ("B03", "base", 137, "continuation200", "resume.pt.zst"),
    ("B04", "signed", 137, "continuation200", "resume.pt.zst"),
    ("B05", "base", 2026, "option_b", "weights.pt.zst"),
    ("B06", "signed", 2026, "option_b", "weights.pt.zst"),
)

SWLA_CONDITIONS: tuple[tuple[str, bool, str], ...] = (
    ("native", False, "native"),
    ("fixed_logn", False, "ssmax_1.0"),
    ("swla_only", True, "native"),
    ("swla_fixed_logn", True, "ssmax_1.0"),
)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clopper_pearson_ci95(hits: int, n: int) -> list[float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval."""
    if n <= 0 or not 0 <= hits <= n:
        raise ValueError(f"Invalid binomial counts: hits={hits}, n={n}")
    lo = 0.0 if hits == 0 else float(beta_dist.ppf(0.025, hits, n - hits + 1))
    hi = 1.0 if hits == n else float(beta_dist.ppf(0.975, hits + 1, n - hits))
    return [round(lo, 6), round(hi, 6)]


def exact_mcnemar_from_hits(a_hits: Sequence[int], b_hits: Sequence[int]) -> dict[str, Any]:
    """Paired exact two-sided McNemar test on binary 0/1 outcome vectors."""
    if len(a_hits) != len(b_hits) or not a_hits:
        raise ValueError("Paired hit vectors must be non-empty and equal length")
    a = [int(x) for x in a_hits]
    b = [int(x) for x in b_hits]
    if any(x not in (0, 1) for x in a + b):
        raise ValueError("Hit vectors must contain only 0 and 1")
    n = len(a)
    a_only = sum(x == 1 and y == 0 for x, y in zip(a, b))
    b_only = sum(x == 0 and y == 1 for x, y in zip(a, b))
    disc = a_only + b_only
    p = float(binomtest(a_only, disc).pvalue) if disc else 1.0
    return {
        "n": n,
        "a_hits": sum(a),
        "b_hits": sum(b),
        "a_acc": round(sum(a) / n, 6),
        "b_acc": round(sum(b) / n, 6),
        "diff_pp": round(100.0 * (sum(a) - sum(b)) / n, 4),
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "discordant": disc,
        "mcnemar_p": p,
    }


def paired_doc_bootstrap(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    n_resamples: int = 100_000,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Paired document-level bootstrap for mean(a - b) with 95% percentile CI."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("Expected non-empty 1D paired arrays of equal length")
    diff = a - b
    n = diff.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n_docs": int(n),
        "a_mean": round(float(a.mean()), 6),
        "b_mean": round(float(b.mean()), 6),
        "a_minus_b": round(float(diff.mean()), 6),
        "paired_doc_ci95": [round(float(lo), 6), round(float(hi), 6)],
        "a_wins_docs": int(np.sum(diff < 0.0)),
        "b_wins_docs": int(np.sum(diff > 0.0)),
        "n_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
    }


def load_200m_arm(
    tag: str,
    variant: str,
    seed: int,
    run_dir: str,
    fname: str,
    *,
    ckpts_200m_dir: Path | None,
    device: torch.device,
) -> tuple[torch.nn.Module, str]:
    """Load a verified 200M B01-B06 checkpoint from either staged weights or local runs."""
    mech = json.loads((PAPER / "v0_mechanism_200m.json").read_text(encoding="utf-8"))
    arm_key = "baseline" if variant == "base" else variant
    expected_sha = mech["arms"][arm_key]["seeds"][str(seed)]["sha256"]

    if ckpts_200m_dir is not None:
        staged_zst = ckpts_200m_dir / f"{tag}_weights.pt.zst"
        staged_pt = ckpts_200m_dir / f"{tag}_weights.pt"
        src = staged_zst if staged_zst.exists() else staged_pt
    else:
        src = REPO / f"rung2_gpu/runs/{run_dir}/results/{tag}/{fname}"
    if not src.exists():
        raise FileNotFoundError(f"Missing 200M checkpoint for {tag}: {src}")

    if str(src).endswith(".zst"):
        h = hashlib.sha256()
        buf = io.BytesIO()
        with subprocess.Popen(["zstd", "-qdc", "--", str(src)], stdout=subprocess.PIPE) as proc:
            if not (proc.stdout is not None):
                raise ValueError('Check failed: proc.stdout is not None')
            while chunk := proc.stdout.read(4 << 20):
                h.update(chunk)
                buf.write(chunk)
            if proc.wait() != 0:
                raise RuntimeError(f"zstd decompression failed for {src}")
        raw_sha = h.hexdigest()
        if raw_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {tag}: got {raw_sha}, expected {expected_sha}")
        buf.seek(0)
        ck = torch.load(buf, map_location="cpu", weights_only=True)
    else:
        raw_sha = _sha256_file(src)
        if raw_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {tag}: got {raw_sha}, expected {expected_sha}")
        ck = torch.load(src, map_location="cpu", weights_only=True)

    if ck["variant"] != variant or int(ck["seed"]) != seed:
        raise ValueError(f"Metadata mismatch for {tag}: {ck['variant']} s{ck['seed']}")

    model, _, _ = matched_model(variant, seed, dict(PRESETS["50m"], vocab_size=50304), False)
    model.load_state_dict(ck["model"], strict=True)
    del ck
    return model.to(device=device, dtype=torch.float32).eval(), raw_sha


@torch.no_grad()
def eval_niah_with_vectors(
    model: torch.nn.Module,
    vocab_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    eval_lens: Sequence[int] = (1024, 4096, 8192, 16384),
    n_cases: int = 90,
    use_swla: bool = False,
    window_size: int = 1024,
    stride: int = 256,
    logn_mode: str = "native",
    overwrite: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate NIAH and retain exact per-case binary hits and target NLLs."""
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    out: dict[str, Any] = {}
    for L in eval_lens:
        cases = build_niah_cases(vocab_size, seq_len=L, n_cases=n_cases, overwrite=overwrite, seed=seed)
        n = len(cases)
        item_hits = [0] * n
        item_nlls = [0.0] * n
        item_depths = [round(float(c.depth), 4) for c in cases]
        prompt_hashes = [
            hashlib.sha256(np.asarray(c.prompt_ids, dtype=np.int32).tobytes()).hexdigest()[:16]
            for c in cases
        ]

        # Batch by exact prompt length to avoid padding artifacts, preserving original case index.
        by_len: dict[int, list[tuple[int, Any]]] = {}
        for idx, c in enumerate(cases):
            by_len.setdefault(len(c.prompt_ids), []).append((idx, c))

        bs = 15 if L <= 1024 else (6 if L <= 4096 else (3 if L <= 8192 else 2))
        if device.type == "cpu":
            bs = min(bs, 4)

        depth_hits: dict[str, list[int]] = {}
        for group in by_len.values():
            for start in range(0, len(group), bs):
                batch = group[start : start + bs]
                x = torch.tensor([c.prompt_ids for _, c in batch], dtype=torch.long, device=device)
                with amp_ctx:
                    lg = forward_swla_mla(
                        model,
                        x,
                        use_swla=use_swla,
                        window_size=window_size,
                        stride=stride,
                        logn_mode=logn_mode,
                    )
                last = lg[:, -1].float()
                logp = F.log_softmax(last, dim=-1)
                preds = last.argmax(dim=-1).tolist()
                for bi, (orig_idx, c) in enumerate(batch):
                    hit = int(preds[bi] == c.target_id)
                    nll = float(-logp[bi, c.target_id].item())
                    item_hits[orig_idx] = hit
                    item_nlls[orig_idx] = round(nll, 6)
                    depth_hits.setdefault(f"d{int(round(c.depth * 100)):02d}", []).append(hit)
                del x, lg, last, logp

        hits_total = sum(item_hits)
        nll_arr = np.asarray(item_nlls, dtype=np.float64)
        out[str(L)] = {
            "n_cases": n,
            "hits": hits_total,
            "exact_acc": round(hits_total / n, 6),
            "clopper_pearson_ci95": clopper_pearson_ci95(hits_total, n),
            "target_nll": round(float(nll_arr.mean()), 6),
            "target_nll_se": round(float(nll_arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 6),
            "by_depth_acc": {k: round(sum(v) / len(v), 4) for k, v in sorted(depth_hits.items())},
            "item_hits": item_hits,
            "item_nlls": item_nlls,
            "item_depths": item_depths,
            "prompt_sha256_prefix": prompt_hashes,
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def summarize_clean16k_contrasts(models_out: dict[str, Any]) -> dict[str, Any]:
    """Compute paired document bootstrap contrasts for Stage 3/4 and 3-seed 200M models."""
    contrasts: dict[str, Any] = {}
    for pair_key, a_key, b_key in (
        ("68m_s137_anchor_minus_kimi", "anchor_68m_s137", "kimi_68m_s137"),
        ("164m_s42_anchor_minus_kimi", "anchor_164m_s42", "kimi_164m_s42"),
    ):
        if a_key not in models_out or b_key not in models_out:
            continue
        p_out: dict[str, Any] = {}
        for mode in ("native", "ssmax_1.0"):
            m_out: dict[str, Any] = {}
            for dom in ("code", "eng"):
                a_dom = models_out[a_key][mode][dom]
                b_dom = models_out[b_key][mode][dom]
                m_out[dom] = {
                    "16384": paired_doc_bootstrap(
                        a_dom["by_len"]["16384"]["per_span_bpb"],
                        b_dom["by_len"]["16384"]["per_span_bpb"],
                    ),
                    "1024": paired_doc_bootstrap(
                        a_dom["by_len"]["1024"]["per_span_bpb"],
                        b_dom["by_len"]["1024"]["per_span_bpb"],
                    ),
                    "real_minus_short_16k": paired_doc_bootstrap(
                        np.asarray(a_dom["by_len"]["16384"]["per_span_bpb"])
                        - np.asarray(a_dom["by_len"]["1024"]["per_span_bpb"]),
                        np.asarray(b_dom["by_len"]["16384"]["per_span_bpb"])
                        - np.asarray(b_dom["by_len"]["1024"]["per_span_bpb"]),
                    ),
                    "foreign_16k": paired_doc_bootstrap(
                        a_dom["foreign_control"]["per_span_foreign_bpb"],
                        b_dom["foreign_control"]["per_span_foreign_bpb"],
                    ),
                }
            p_out[mode] = m_out
        contrasts[pair_key] = p_out

    # 3-seed matched 200M signed vs base
    if all(tag in models_out for tag in ("B01", "B02", "B03", "B04", "B05", "B06")):
        m200: dict[str, Any] = {}
        pairs = (("42", "B02", "B01"), ("137", "B04", "B03"), ("2026", "B06", "B05"))
        for mode in ("native", "ssmax_1.0"):
            m_out = {}
            for dom in ("code", "eng"):
                a_16 = [np.asarray(models_out[s_tag][mode][dom]["by_len"]["16384"]["per_span_bpb"]) for _, s_tag, _ in pairs]
                b_16 = [np.asarray(models_out[b_tag][mode][dom]["by_len"]["16384"]["per_span_bpb"]) for _, _, b_tag in pairs]
                a_1k = [np.asarray(models_out[s_tag][mode][dom]["by_len"]["1024"]["per_span_bpb"]) for _, s_tag, _ in pairs]
                b_1k = [np.asarray(models_out[b_tag][mode][dom]["by_len"]["1024"]["per_span_bpb"]) for _, _, b_tag in pairs]
                a_fg = [np.asarray(models_out[s_tag][mode][dom]["foreign_control"]["per_span_foreign_bpb"]) for _, s_tag, _ in pairs]
                b_fg = [np.asarray(models_out[b_tag][mode][dom]["foreign_control"]["per_span_foreign_bpb"]) for _, _, b_tag in pairs]
                a_mean_16 = np.mean(a_16, axis=0)
                b_mean_16 = np.mean(b_16, axis=0)
                a_mean_1k = np.mean(a_1k, axis=0)
                b_mean_1k = np.mean(b_1k, axis=0)
                per_seed = {
                    seed: paired_doc_bootstrap(a_arr, b_arr)
                    for (seed, _, _), a_arr, b_arr in zip(pairs, a_16, b_16)
                }
                m_out[dom] = {
                    "seed_averaged_16384": paired_doc_bootstrap(a_mean_16, b_mean_16),
                    "seed_averaged_1024": paired_doc_bootstrap(a_mean_1k, b_mean_1k),
                    "seed_averaged_real_minus_short_16k": paired_doc_bootstrap(
                        a_mean_16 - a_mean_1k, b_mean_16 - b_mean_1k,
                    ),
                    "seed_averaged_foreign_16k": paired_doc_bootstrap(
                        np.mean(a_fg, axis=0), np.mean(b_fg, axis=0),
                    ),
                    "per_seed_16384": per_seed,
                }
            m200[mode] = m_out
        contrasts["200m_3seed_signed_minus_base"] = m200
    return contrasts


def summarize_swla_200m(models_out: dict[str, Any], eval_lens: Sequence[int]) -> dict[str, Any]:
    """Compute 3-seed aggregate accuracies, Clopper-Pearson CIs, and exact paired McNemar tests."""
    pairs = (("42", "B02", "B01"), ("137", "B04", "B03"), ("2026", "B06", "B05"))
    summary: dict[str, Any] = {"by_arm": {}, "paired_signed_minus_base": {}, "paired_swla_minus_fixed": {}}
    for arm, tags in (("base", ("B01", "B03", "B05")), ("signed", ("B02", "B04", "B06"))):
        arm_sum: dict[str, Any] = {}
        for cond, _, _ in SWLA_CONDITIONS:
            c_sum: dict[str, Any] = {}
            for L in eval_lens:
                ls = str(L)
                hits = sum(models_out[t]["conditions"][cond][ls]["hits"] for t in tags)
                n_tot = sum(models_out[t]["conditions"][cond][ls]["n_cases"] for t in tags)
                nlls = [models_out[t]["conditions"][cond][ls]["target_nll"] for t in tags]
                accs = [models_out[t]["conditions"][cond][ls]["exact_acc"] for t in tags]
                c_sum[ls] = {
                    "pooled_hits": hits,
                    "pooled_n": n_tot,
                    "mean_acc": round(float(np.mean(accs)), 6),
                    "per_seed_hits": [models_out[t]["conditions"][cond][ls]["hits"] for t in tags],
                    "per_seed_acc": [round(a, 6) for a in accs],
                    "mean_target_nll": round(float(np.mean(nlls)), 6),
                    "pooled_clopper_pearson_ci95": clopper_pearson_ci95(hits, n_tot),
                }
            arm_sum[cond] = c_sum
        summary["by_arm"][arm] = arm_sum

    for cond, _, _ in SWLA_CONDITIONS:
        c_pair: dict[str, Any] = {}
        for L in eval_lens:
            ls = str(L)
            per_seed = {}
            a_all, b_all = [], []
            for seed, s_tag, b_tag in pairs:
                ah = models_out[s_tag]["conditions"][cond][ls]["item_hits"]
                bh = models_out[b_tag]["conditions"][cond][ls]["item_hits"]
                per_seed[seed] = exact_mcnemar_from_hits(ah, bh)
                a_all.extend(ah)
                b_all.extend(bh)
            c_pair[ls] = {
                "pooled_over_3seeds": exact_mcnemar_from_hits(a_all, b_all),
                "per_seed": per_seed,
            }
        summary["paired_signed_minus_base"][cond] = c_pair

    for arm, tags in (("base", ("B01", "B03", "B05")), ("signed", ("B02", "B04", "B06"))):
        a_pair: dict[str, Any] = {}
        for L in eval_lens:
            ls = str(L)
            sw_all, fx_all = [], []
            per_seed = {}
            for tag in tags:
                sw = models_out[tag]["conditions"]["swla_fixed_logn"][ls]["item_hits"]
                fx = models_out[tag]["conditions"]["fixed_logn"][ls]["item_hits"]
                per_seed[tag] = exact_mcnemar_from_hits(sw, fx)
                sw_all.extend(sw)
                fx_all.extend(fx)
            a_pair[ls] = {
                "pooled_over_3seeds": exact_mcnemar_from_hits(sw_all, fx_all),
                "per_tag": per_seed,
            }
        summary["paired_swla_minus_fixed"][arm] = a_pair
    return summary


def run_clean_validation_16k(
    *,
    pool_npz: Path,
    pool_manifest: Path,
    ckpt_root: Path,
    ckpts_200m_dir: Path | None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    out_path: Path,
) -> dict[str, Any]:
    manifest = json.loads(pool_manifest.read_text(encoding="utf-8"))
    actual_pool_sha = _sha256_file(pool_npz)
    if actual_pool_sha != manifest["pool_sha256"]:
        raise ValueError(f"Pool SHA-256 mismatch: {actual_pool_sha} != {manifest['pool_sha256']}")

    with np.load(pool_npz) as z:
        pool_code, pool_eng = z["code"], z["eng"]
    if not (pool_code.shape == (manifest["code"]["n_selected"], manifest["seq_len"] + 1)):
        raise ValueError('Check failed: pool_code.shape == (manifest["code"]["n_selected"], manifest["seq_len"] + 1)')
    if not (pool_eng.shape == (manifest["eng"]["n_selected"], manifest["seq_len"] + 1)):
        raise ValueError('Check failed: pool_eng.shape == (manifest["eng"]["n_selected"], manifest["seq_len"] + 1)')

    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        models_out = report.setdefault("models", {})
    else:
        report = {
            "meta": {
                "protocol": "clean_validation_16k_v2",
                "device": str(device),
                "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "amp_dtype": str(amp_dtype),
                "torch_version": torch.__version__,
                "pool_sha256": actual_pool_sha,
                "pool_manifest": str(pool_manifest.name),
                "n_code_docs": int(pool_code.shape[0]),
                "n_eng_docs": int(pool_eng.shape[0]),
                "seq_len": int(manifest["seq_len"]),
                "overlap_count_code": int(manifest["code"]["overlap_count"]),
                "overlap_count_eng": int(manifest["eng"]["overlap_count"]),
                "stream_extra_eng": bool(manifest["stream_extra_eng"]),
                "foreign_control": "matched_short_context (last 1025 tokens preserved, 3 donors averaged)",
            },
            "models": {},
        }
        models_out = report["models"]

    # 1. Stage 3/4 checkpoints
    for name, (rel_path, expected_sha) in STAGE34_CKPTS.items():
        if name in models_out:
            print(f"[clean16k] Skipping already-completed {name}", flush=True)
            continue
        t0 = time.time()
        p = ckpt_root / rel_path
        sha = _sha256_file(p)
        if sha != expected_sha:
            raise ValueError(f"SHA mismatch for {name}: {sha} != {expected_sha}")
        model, info = _load_checkpoint_model(p, device)
        entry: dict[str, Any] = {"ckpt": rel_path, "sha256": sha, "params": info["params"]}
        for mode in ("native", "ssmax_1.0"):
            entry[mode] = eval_clean_single_doc(
                model, pool_code, pool_eng, device, amp_dtype,
                logn_mode=mode, legacy_foreign_control=False,
            )
            c16 = entry[mode]["code"]["by_len"]["16384"]["mean_bpb"]
            e16 = entry[mode]["eng"]["by_len"]["16384"]["mean_bpb"]
            cg = entry[mode]["code"]["foreign_control"]["real_prefix_gain_bpb"]
            eg = entry[mode]["eng"]["foreign_control"]["real_prefix_gain_bpb"]
            print(f"[clean16k] {name:16s} {mode:9s} | C16K={c16:.4f} (Real>Fgn {cg:+.4f}) | E16K={e16:.4f} ({eg:+.4f})", flush=True)
        entry["elapsed_s"] = round(time.time() - t0, 1)
        models_out[name] = entry
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _atomic_write_json(out_path, report)

    # 2. Matched 200M B01-B06 checkpoints
    for tag, variant, seed, run_dir, fname in ARM_SPECS_200M:
        if tag in models_out:
            print(f"[clean16k] Skipping already-completed {tag}", flush=True)
            continue
        t0 = time.time()
        model, sha = load_200m_arm(tag, variant, seed, run_dir, fname, ckpts_200m_dir=ckpts_200m_dir, device=device)
        entry = {"tag": tag, "variant": variant, "seed": seed, "sha256": sha}
        for mode in ("native", "ssmax_1.0"):
            entry[mode] = eval_clean_single_doc(
                model, pool_code, pool_eng, device, amp_dtype,
                logn_mode=mode, legacy_foreign_control=False,
            )
            c16 = entry[mode]["code"]["by_len"]["16384"]["mean_bpb"]
            e16 = entry[mode]["eng"]["by_len"]["16384"]["mean_bpb"]
            cg = entry[mode]["code"]["foreign_control"]["real_prefix_gain_bpb"]
            print(f"[clean16k] {tag} ({variant:6s} s{seed:4d}) {mode:9s} | C16K={c16:.4f} (Real>Fgn {cg:+.4f}) | E16K={e16:.4f}", flush=True)
        entry["elapsed_s"] = round(time.time() - t0, 1)
        models_out[tag] = entry
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _atomic_write_json(out_path, report)

    report["contrasts"] = summarize_clean16k_contrasts(models_out)
    _atomic_write_json(out_path, report)
    return report


def run_swla_200m_signed(
    *,
    ckpts_200m_dir: Path | None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    out_path: Path,
    eval_lens: Sequence[int] = (1024, 4096, 8192, 16384),
    n_cases: int = 90,
) -> dict[str, Any]:
    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        models_out = report.setdefault("models", {})
    else:
        report = {
            "meta": {
                "protocol": "swla_niah_200m_signed_v1",
                "device": str(device),
                "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "amp_dtype": str(amp_dtype),
                "torch_version": torch.__version__,
                "eval_lens": list(eval_lens),
                "n_cases": int(n_cases),
                "window_size": 1024,
                "stride": 256,
                "seed": 2026,
                "note": "Direct test of training-free SWLA + fixed Log-N on signed-only (no learned Log-N, no beta>1) vs baseline 68M 200M-token checkpoints across 3 matched seeds.",
            },
            "models": {},
        }
        models_out = report["models"]

    for tag, variant, seed, run_dir, fname in ARM_SPECS_200M:
        if tag in models_out:
            print(f"[swla200m] Skipping already-completed {tag}", flush=True)
            continue
        t0 = time.time()
        model, sha = load_200m_arm(tag, variant, seed, run_dir, fname, ckpts_200m_dir=ckpts_200m_dir, device=device)
        conds: dict[str, Any] = {}
        for cond_name, use_swla, logn_mode in SWLA_CONDITIONS:
            conds[cond_name] = eval_niah_with_vectors(
                model, 50304, device, amp_dtype,
                eval_lens=eval_lens, n_cases=n_cases,
                use_swla=use_swla, window_size=1024, stride=256, logn_mode=logn_mode,
            )
            acc16 = conds[cond_name][str(eval_lens[-1])]["exact_acc"] * 100
            hits16 = conds[cond_name][str(eval_lens[-1])]["hits"]
            nll16 = conds[cond_name][str(eval_lens[-1])]["target_nll"]
            print(f"[swla200m] {tag} ({variant:6s} s{seed:4d}) {cond_name:16s} | 16K={hits16:2d}/{n_cases} ({acc16:5.1f}%, NLL={nll16:.2f})", flush=True)
        models_out[tag] = {
            "tag": tag,
            "variant": variant,
            "seed": seed,
            "sha256": sha,
            "conditions": conds,
            "elapsed_s": round(time.time() - t0, 1),
        }
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _atomic_write_json(out_path, report)

    report["summary"] = summarize_swla_200m(models_out, eval_lens)
    _atomic_write_json(out_path, report)
    return report


def verify_committed(clean16k_path: Path = DEFAULT_CLEAN16K_OUT, swla200m_path: Path = DEFAULT_SWLA200M_OUT) -> None:
    """Recompute all contrasts, binomial CIs, and exact McNemar p-values from committed vectors."""
    if not clean16k_path.exists() and not swla200m_path.exists():
        raise FileNotFoundError(
            f"Neither {clean16k_path} nor {swla200m_path} exists to verify"
        )
    if clean16k_path.exists():
        data = json.loads(clean16k_path.read_text(encoding="utf-8"))
        recomputed = summarize_clean16k_contrasts(data["models"])
        if recomputed != data["contrasts"]:
            raise ValueError(f"Contrasts mismatch in {clean16k_path}")
        print(f"[PASS] Verified {clean16k_path.name} ({len(data['models'])} models, exact paired bootstraps)")
    if swla200m_path.exists():
        data = json.loads(swla200m_path.read_text(encoding="utf-8"))
        eval_lens = data["meta"]["eval_lens"]
        for tag, rec in data["models"].items():
            for cond, by_len in rec["conditions"].items():
                for ls, c in by_len.items():
                    if sum(c["item_hits"]) != c["hits"] or len(c["item_hits"]) != c["n_cases"]:
                        raise ValueError(f"Hit vector mismatch for {tag} {cond} {ls}")
                    if clopper_pearson_ci95(c["hits"], c["n_cases"]) != c["clopper_pearson_ci95"]:
                        raise ValueError(f"Binomial CI mismatch for {tag} {cond} {ls}")
        recomputed = summarize_swla_200m(data["models"], eval_lens)
        if recomputed != data["summary"]:
            raise ValueError(f"SWLA summary mismatch in {swla200m_path}")
        print(f"[PASS] Verified {swla200m_path.name} ({len(data['models'])} models, per-case vectors & exact McNemar)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", default="all", choices=("all", "clean16k", "swla200m"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--pool-npz", type=Path)
    parser.add_argument("--pool-manifest", type=Path, default=REPO / "output/revision-b028f95/validation_only.json")
    parser.add_argument("--ckpt-root", type=Path, default=REPO)
    parser.add_argument("--ckpts-200m-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=PAPER)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)

    if args.verify:
        verify_committed(args.out_dir / DEFAULT_CLEAN16K_OUT.name, args.out_dir / DEFAULT_SWLA200M_OUT.name)
        return

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.exit(1, "CUDA requested (--device cuda) but no CUDA device is available.\n")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}
    amp_dtype = amp_map[args.dtype]

    if args.phase in ("all", "clean16k"):
        if args.pool_npz is None:
            parser.error("--pool-npz is required for clean16k")
        run_clean_validation_16k(
            pool_npz=args.pool_npz,
            pool_manifest=args.pool_manifest,
            ckpt_root=args.ckpt_root,
            ckpts_200m_dir=args.ckpts_200m_dir,
            device=device,
            amp_dtype=amp_dtype,
            out_path=args.out_dir / DEFAULT_CLEAN16K_OUT.name,
        )
    if args.phase in ("all", "swla200m"):
        run_swla_200m_signed(
            ckpts_200m_dir=args.ckpts_200m_dir,
            device=device,
            amp_dtype=amp_dtype,
            out_path=args.out_dir / DEFAULT_SWLA200M_OUT.name,
        )


if __name__ == "__main__":
    main()
