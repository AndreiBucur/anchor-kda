"""Extract, offline-verify, and plot the 40M -> 120M -> 200M matched-init trajectory.

Extracts the original ordered packed per-window bpb arrays (256 Python code,
256 English windows on hold200) for the 3-seed matched-init 68M KDA arms
(B01-B06, D01-D03) at shared checkpoints 1220 (40M), 3662 (120M), and 6103
(200M) into `paper/trajectory.json` for offline reproducibility without local
run artifacts, verifies full and full-window overlap-filtered means against
`paper/overlap_audit_exact.json`, and plots `paper/figures/trajectory.png`.

Usage:
    python3 paper/trajectory.py --extract
    python3 paper/trajectory.py --verify
    python3 paper/trajectory.py --plot
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"
DATA_PATH = PAPER / "trajectory.json"
OVERLAP_PATH = PAPER / "overlap_audit_exact.json"
OPTION_B_PATH = PAPER / "option_b_results.json"
PILOT_PATH = PAPER / "pilot_results.json"
FIG_PATH = PAPER / "figures" / "trajectory.png"

WINDOWS_PER_DOMAIN = 256
DOMAINS = ("code", "eng")
SEEDS = ("42", "137", "2026")
ARMS = ("baseline", "signed", "detached")
STEPS: tuple[tuple[int, int, str], ...] = (
    (1220, 39976960, "40M"),
    (3662, 119996416, "120M"),
    (6103, 199983104, "200M"),
)

RUN_MAP: dict[str, dict[str, tuple[str, str]]] = {
    "baseline": {
        "42": ("continuation200", "B01"),
        "137": ("continuation200", "B03"),
        "2026": ("option_b", "B05"),
    },
    "signed": {
        "42": ("continuation200", "B02"),
        "137": ("continuation200", "B04"),
        "2026": ("option_b", "B06"),
    },
    "detached": {
        "42": ("continuation200", "D01"),
        "137": ("continuation200", "D02"),
        "2026": ("option_b", "D03"),
    },
}

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _format_compact_json(obj: Any, indent: int = 2, _level: int = 0) -> str:
    """Deterministic pretty JSON with compact single-line leaf arrays."""
    pad = " " * (indent * _level)
    child_pad = " " * (indent * (_level + 1))
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [
            f"{child_pad}{json.dumps(k, allow_nan=False)}: {_format_compact_json(v, indent, _level + 1)}"
            for k, v in obj.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if all(isinstance(x, (int, float, str, bool)) or x is None for x in obj):
            return json.dumps(obj, separators=(",", ":"), allow_nan=False)
        items = [f"{child_pad}{_format_compact_json(v, indent, _level + 1)}" for v in obj]
        return "[\n" + ",\n".join(items) + f"\n{pad}]"
    return json.dumps(obj, allow_nan=False)


def _full_window_keep_indices(overlap: dict[str, Any]) -> tuple[list[int], list[int]]:
    fw = overlap["hold200_full_window_clean"]
    code_hits = set(fw["code_hit_indices"])
    eng_hits = set(fw["eng_hit_indices"])
    code_keep = [i for i in range(WINDOWS_PER_DOMAIN) if i not in code_hits]
    eng_keep = [i for i in range(WINDOWS_PER_DOMAIN) if i not in eng_hits]
    if len(code_keep) != fw["n_code_clean"] or len(eng_keep) != fw["n_eng_clean"]:
        raise ValueError("Full-window clean index counts disagree with overlap_audit_exact.json")
    return code_keep, eng_keep


def _compute_subset_summary(
    per_window: dict[str, dict[str, dict[str, dict[str, list[float]]]]],
    code_idx: list[int],
    eng_idx: list[int],
) -> dict[str, Any]:
    steps_out: dict[str, Any] = {}
    for step, tokens, label in STEPS:
        skey = str(step)
        arms_out: dict[str, Any] = {}
        arm_seed_means: dict[str, dict[str, float]] = {}
        for arm in ARMS:
            seeds_out: dict[str, Any] = {}
            arm_seed_means[arm] = {}
            c_vals: list[float] = []
            e_vals: list[float] = []
            m_vals: list[float] = []
            for sd in SEEDS:
                c_arr = np.asarray(per_window[arm][sd][skey]["code"], dtype=np.float64)
                e_arr = np.asarray(per_window[arm][sd][skey]["eng"], dtype=np.float64)
                c_mean = float(c_arr[code_idx].mean())
                e_mean = float(e_arr[eng_idx].mean())
                m_mean = 0.5 * (c_mean + e_mean)
                c_vals.append(c_mean)
                e_vals.append(e_mean)
                m_vals.append(m_mean)
                arm_seed_means[arm][sd] = m_mean
                seeds_out[sd] = {"code": c_mean, "eng": e_mean, "mean": m_mean}
            arms_out[arm] = {
                "seeds": seeds_out,
                "code_mean_3seed": float(np.mean(c_vals)),
                "eng_mean_3seed": float(np.mean(e_vals)),
                "mean_3seed": float(np.mean(m_vals)),
            }
        deltas_out: dict[str, Any] = {}
        for arm in ("signed", "detached"):
            by_seed = {
                sd: float(arm_seed_means[arm][sd] - arm_seed_means["baseline"][sd])
                for sd in SEEDS
            }
            deltas_out[arm] = {
                "seeds": by_seed,
                "mean_3seed": float(arms_out[arm]["mean_3seed"] - arms_out["baseline"]["mean_3seed"]),
            }
        steps_out[skey] = {
            "tokens": tokens,
            "label": label,
            "arms": arms_out,
            "deltas_vs_baseline": deltas_out,
        }
    return {
        "n_code": len(code_idx),
        "n_eng": len(eng_idx),
        "n_code_dropped": WINDOWS_PER_DOMAIN - len(code_idx),
        "n_eng_dropped": WINDOWS_PER_DOMAIN - len(eng_idx),
        "steps": steps_out,
    }


def _load_step_signature(suite: str, tag: str, step: int, pilot_runs: dict[str, Any]) -> dict[str, Any]:
    if suite == "continuation200" and step == 1220:
        rows = {int(r["step"]): r for r in pilot_runs[tag]["logs"]}
    else:
        prog_path = REPO / f"rung2_gpu/runs/{suite}/results/{tag}/progress.jsonl"
        rows = {int(r["step"]): r for r in map(json.loads, prog_path.read_text(encoding="utf-8").splitlines())}
    if step not in rows:
        raise ValueError(f"Missing step {step} progress record for {suite}/{tag}")
    row = rows[step]
    return {
        "tokens": int(row["tokens"]),
        "shared_sha256": str(row["shared_sha256"]),
        "batch_sha256": str(row["batch_sha256"]),
        "data_sha256": str(row["data_sha256"]),
        "lr_scale": float(row["lr_scale"]),
    }


def extract(
    out_path: Path = DATA_PATH,
    overlap_path: Path = OVERLAP_PATH,
) -> dict[str, Any]:
    """Extract original ordered per-window bpb arrays and public provenance hashes."""
    overlap = json.loads(overlap_path.read_text(encoding="utf-8"))
    pilot_runs = json.loads(PILOT_PATH.read_text(encoding="utf-8"))["runs"]
    expected_holdout = overlap["meta"]["hold200_sha256"]
    expected_data_sha = overlap["meta"]["train_bin_sha256"]

    per_window: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}
    dev_json_sha256: dict[str, str] = {}
    seed_signatures: dict[str, dict[str, Any]] = {}

    for arm in ARMS:
        per_window[arm] = {}
        for sd in SEEDS:
            suite, tag = RUN_MAP[arm][sd]
            per_window[arm][sd] = {}
            for step, expected_tokens, _ in STEPS:
                rel = f"runs/{suite}/results/{tag}/dev{step}.json"
                dev_path = REPO / "rung2_gpu" / rel
                if not dev_path.is_file():
                    raise FileNotFoundError(f"Missing source evaluation file: {dev_path}")
                dev_json_sha256[rel] = _sha256(dev_path)
                dev = json.loads(dev_path.read_text(encoding="utf-8"))
                if dev["source"] != expected_holdout:
                    raise ValueError(f"Holdout SHA-256 mismatch in {rel}")

                dom_arrays: dict[str, list[float]] = {}
                for dom in DOMAINS:
                    arr = dev["per_span_bpb"][dom]["packed"]
                    if len(arr) != WINDOWS_PER_DOMAIN:
                        raise ValueError(f"Expected {WINDOWS_PER_DOMAIN} windows in {rel} ({dom}), got {len(arr)}")
                    np_arr = np.asarray(arr, dtype=np.float64)
                    if not np.isfinite(np_arr).all():
                        raise ValueError(f"Non-finite bpb value in {rel} ({dom})")
                    np.testing.assert_allclose(
                        float(np_arr.mean()),
                        float(dev["means"][dom]["packed"]),
                        atol=1e-12,
                        rtol=0,
                    )
                    dom_arrays[dom] = [float(x) for x in arr]
                per_window[arm][sd][str(step)] = dom_arrays

                # Verify cryptographic training-stream parity across matched arms.
                sig = _load_step_signature(suite, tag, step, pilot_runs)
                if sig["tokens"] != expected_tokens:
                    raise ValueError(f"Token count mismatch for {suite}/{tag} step {step}: {sig['tokens']}")
                if sig["data_sha256"] != expected_data_sha:
                    raise ValueError(f"Training data SHA-256 mismatch for {suite}/{tag} step {step}")
                entry = seed_signatures.setdefault(
                    sd,
                    {"shared_sha256": sig["shared_sha256"], "batch_sha256_by_step": {}},
                )
                if entry["shared_sha256"] != sig["shared_sha256"]:
                    raise ValueError(f"shared_sha256 mismatch for seed {sd} ({tag} step {step})")
                skey = str(step)
                if skey not in entry["batch_sha256_by_step"]:
                    entry["batch_sha256_by_step"][skey] = sig["batch_sha256"]
                elif entry["batch_sha256_by_step"][skey] != sig["batch_sha256"]:
                    raise ValueError(f"batch_sha256 mismatch for seed {sd} step {step} ({tag})")

    all_idx = list(range(WINDOWS_PER_DOMAIN))
    code_keep, eng_keep = _full_window_keep_indices(overlap)

    payload: dict[str, Any] = {
        "meta": {
            "description": (
                "Original ordered packed per-window bpb arrays on hold200 (256 Python code, "
                "256 English windows) for 3-seed matched-init 68M KDA trajectory arms "
                "(B01-B06, D01-D03) at steps 1220, 3662, and 6103."
            ),
            "windows_per_domain": WINDOWS_PER_DOMAIN,
            "domains": list(DOMAINS),
            "arms": list(ARMS),
            "seeds": list(SEEDS),
            "steps": [
                {"step": step, "tokens": tokens, "label": label}
                for step, tokens, label in STEPS
            ],
            "runs": {
                arm: {
                    sd: {"suite": suite, "tag": tag}
                    for sd, (suite, tag) in RUN_MAP[arm].items()
                }
                for arm in ARMS
            },
        },
        "provenance": {
            "data_sha256": expected_data_sha,
            "holdout_sha256": expected_holdout,
            "overlap_audit_exact_sha256": _sha256(overlap_path),
            "seed_signatures": seed_signatures,
            "dev_json_sha256": dict(sorted(dev_json_sha256.items())),
        },
        "per_window_bpb": per_window,
        "summary": {
            "all_windows": _compute_subset_summary(per_window, all_idx, all_idx),
            "full_window_filtered": _compute_subset_summary(per_window, code_keep, eng_keep),
        },
    }

    out_path.write_text(_format_compact_json(payload) + "\n", encoding="utf-8")
    print(f"[PASS] Extracted 27 checkpoints (54 x 256 arrays) -> {out_path.relative_to(REPO)}")
    return payload


def _assert_summary_close(actual: dict[str, Any], expected: dict[str, Any], atol: float = 1e-12) -> None:
    for key in ("n_code", "n_eng", "n_code_dropped", "n_eng_dropped"):
        if actual[key] != expected[key]:
            raise ValueError(f"Summary count mismatch for {key}: {actual[key]} vs {expected[key]}")
    for step, _, _ in STEPS:
        skey = str(step)
        a_step = actual["steps"][skey]
        e_step = expected["steps"][skey]
        for arm in ARMS:
            for k in ("code_mean_3seed", "eng_mean_3seed", "mean_3seed"):
                np.testing.assert_allclose(a_step["arms"][arm][k], e_step["arms"][arm][k], atol=atol, rtol=0)
            for sd in SEEDS:
                for k in ("code", "eng", "mean"):
                    np.testing.assert_allclose(
                        a_step["arms"][arm]["seeds"][sd][k],
                        e_step["arms"][arm]["seeds"][sd][k],
                        atol=atol,
                        rtol=0,
                    )
        for arm in ("signed", "detached"):
            np.testing.assert_allclose(
                a_step["deltas_vs_baseline"][arm]["mean_3seed"],
                e_step["deltas_vs_baseline"][arm]["mean_3seed"],
                atol=atol,
                rtol=0,
            )
            for sd in SEEDS:
                np.testing.assert_allclose(
                    a_step["deltas_vs_baseline"][arm]["seeds"][sd],
                    e_step["deltas_vs_baseline"][arm]["seeds"][sd],
                    atol=atol,
                    rtol=0,
                )


def verify(
    data_path: Path = DATA_PATH,
    overlap_path: Path = OVERLAP_PATH,
    *,
    quiet: bool = False,
) -> dict[str, Any]:
    """Offline recalculation and verification of full and full-window filtered means."""
    data = json.loads(data_path.read_text(encoding="utf-8"))
    overlap = json.loads(overlap_path.read_text(encoding="utf-8"))

    # 1. Verify provenance hashes against committed public audit artifacts.
    prov = data["provenance"]
    if prov["overlap_audit_exact_sha256"] != _sha256(overlap_path):
        raise ValueError("overlap_audit_exact.json SHA-256 mismatch")
    if prov["holdout_sha256"] != overlap["meta"]["hold200_sha256"]:
        raise ValueError("holdout_sha256 mismatch vs overlap_audit_exact.json")
    if prov["data_sha256"] != overlap["meta"]["train_bin_sha256"]:
        raise ValueError("data_sha256 mismatch vs overlap_audit_exact.json")
    if len(prov["dev_json_sha256"]) != 27:
        raise ValueError(f"Expected 27 dev_json_sha256 entries, found {len(prov['dev_json_sha256'])}")
    for rel, digest in prov["dev_json_sha256"].items():
        if not rel.startswith("runs/") or not _HEX64.match(digest):
            raise ValueError(f"Invalid provenance entry: {rel} -> {digest}")
    for sd in SEEDS:
        sig = prov["seed_signatures"][sd]
        if not _HEX64.match(sig["shared_sha256"]):
            raise ValueError(f"Invalid shared_sha256 for seed {sd}")
        for step, _, _ in STEPS:
            if not _HEX64.match(sig["batch_sha256_by_step"][str(step)]):
                raise ValueError(f"Invalid batch_sha256 for seed {sd} step {step}")

    # 2. Validate raw per-window arrays.
    per_window = data["per_window_bpb"]
    for arm in ARMS:
        for sd in SEEDS:
            for step, _, _ in STEPS:
                skey = str(step)
                for dom in DOMAINS:
                    arr = per_window[arm][sd][skey][dom]
                    if len(arr) != WINDOWS_PER_DOMAIN:
                        raise ValueError(f"Bad array length for {arm}/{sd}/{skey}/{dom}: {len(arr)}")
                    if not np.isfinite(np.asarray(arr, dtype=np.float64)).all():
                        raise ValueError(f"Non-finite values in {arm}/{sd}/{skey}/{dom}")

    # 3. Recompute full and full-window filtered summaries offline.
    all_idx = list(range(WINDOWS_PER_DOMAIN))
    code_keep, eng_keep = _full_window_keep_indices(overlap)
    recomputed_all = _compute_subset_summary(per_window, all_idx, all_idx)
    recomputed_filt = _compute_subset_summary(per_window, code_keep, eng_keep)

    _assert_summary_close(recomputed_all, data["summary"]["all_windows"], atol=1e-12)
    _assert_summary_close(recomputed_filt, data["summary"]["full_window_filtered"], atol=1e-12)

    # 4. Cross-check step 6103 full-window filtered means against paper/overlap_audit_exact.json.
    fw_arms = overlap["hold200_full_window_clean"]["arms_3seed"]
    s6103_filt = recomputed_filt["steps"]["6103"]
    for arm in ARMS:
        np.testing.assert_allclose(s6103_filt["arms"][arm]["mean_3seed"], fw_arms[arm]["mean_3seed"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            s6103_filt["arms"][arm]["code_mean_3seed"], fw_arms[arm]["code_mean_3seed"], atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            s6103_filt["arms"][arm]["eng_mean_3seed"], fw_arms[arm]["eng_mean_3seed"], atol=1e-6, rtol=0
        )
        for sd in SEEDS:
            for k in ("code", "eng", "mean"):
                np.testing.assert_allclose(
                    s6103_filt["arms"][arm]["seeds"][sd][k], fw_arms[arm]["seeds"][sd][k], atol=1e-6, rtol=0
                )
    for arm in ("signed", "detached"):
        np.testing.assert_allclose(
            s6103_filt["deltas_vs_baseline"][arm]["mean_3seed"],
            fw_arms[arm]["delta_vs_baseline"],
            atol=1e-6,
            rtol=0,
        )

    # 5. Cross-check step 6103 all-window means against committed paper/option_b_results.json if present.
    if OPTION_B_PATH.is_file():
        optb = json.loads(OPTION_B_PATH.read_text(encoding="utf-8"))["main_200m_3seed"]
        s6103_all = recomputed_all["steps"]["6103"]
        for arm in ARMS:
            np.testing.assert_allclose(s6103_all["arms"][arm]["mean_3seed"], optb[arm]["mean_3seed"], atol=1e-12, rtol=0)
            for sd in SEEDS:
                for k in ("code", "eng", "mean"):
                    np.testing.assert_allclose(
                        s6103_all["arms"][arm]["seeds"][sd][k], optb[arm]["seeds"][sd][k], atol=1e-12, rtol=0
                    )
        for arm in ("signed", "detached"):
            np.testing.assert_allclose(
                s6103_all["deltas_vs_baseline"][arm]["mean_3seed"],
                optb[arm]["delta_vs_baseline"],
                atol=1e-6,
                rtol=0,
            )

    if not quiet:
        for title, summary in (
            ("All windows (256 code, 256 eng)", recomputed_all),
            (f"Full-window filtered ({summary_counts(recomputed_filt)})", recomputed_filt),
        ):
            print(f"=== {title} ===")
            for step, _, label in STEPS:
                st = summary["steps"][str(step)]
                b = st["arms"]["baseline"]["mean_3seed"]
                s = st["arms"]["signed"]["mean_3seed"]
                d = st["arms"]["detached"]["mean_3seed"]
                ds = st["deltas_vs_baseline"]["signed"]["mean_3seed"]
                dd = st["deltas_vs_baseline"]["detached"]["mean_3seed"]
                print(
                    f"  step {step} ({label:>4s}): base={b:.6f}  signed={s:.6f} (Δ={ds:+.6f})  "
                    f"detached={d:.6f} (Δ={dd:+.6f})"
                )

        print(f"[PASS] Offline verification succeeded for {data_path.relative_to(REPO)} and {overlap_path.relative_to(REPO)}.")
    return {"all_windows": recomputed_all, "full_window_filtered": recomputed_filt}


def summary_counts(summary: dict[str, Any]) -> str:
    return f"{summary['n_code']} code, {summary['n_eng']} eng"


def plot(
    data_path: Path = DATA_PATH,
    overlap_path: Path = OVERLAP_PATH,
    out_path: Path = FIG_PATH,
) -> Path:
    """Plot clean 2-panel (6.4 x 2.2 in, 400 dpi) trajectory figure offline."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    recomputed = verify(data_path=data_path, overlap_path=overlap_path, quiet=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#334155",
            "xtick.color": "#1e293b",
            "ytick.color": "#1e293b",
            "text.color": "#0f172a",
            "axes.labelcolor": "#0f172a",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    c_signed = "#059669"    # Emerald (AnchorKDA signed tanh, matches paper palette)
    c_detached = "#dc2626"  # Crimson (detached stop-grad control, matches Fig. 6)
    c_zero = "#475569"      # Slate zero reference

    xs = np.array([tokens / 1e6 for _, tokens, _ in STEPS], dtype=np.float64)
    tick_x = [40.0, 120.0, 200.0]
    tick_lbl = ["40M", "120M", "200M"]
    yticks = [-0.020, -0.015, -0.010, -0.005, 0.000, 0.005]

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2), sharey=True)
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.285, top=0.88, wspace=0.09)

    panels = (
        ("A. All windows (256 code, 256 eng)", recomputed["all_windows"]),
        (
            f"B. Filtered ({recomputed['full_window_filtered']['n_code']} code, "
            f"{recomputed['full_window_filtered']['n_eng']} eng)",
            recomputed["full_window_filtered"],
        ),
    )

    series_specs = (
        ("signed", c_signed, "o", 5.2, 3.0),
        ("detached", c_detached, "D", 4.5, 2.6),
    )

    for idx, (ax, (panel_title, summary)) in enumerate(zip(axes, panels, strict=True)):
        ax.grid(axis="y", color="#cbd5e1", linestyle=":", linewidth=0.65, alpha=0.85, zorder=0)
        ax.axhline(0.0, color=c_zero, linestyle="--", linewidth=0.95, zorder=2)

        for arm, color, marker, ms_mean, ms_seed in series_specs:
            # Faint individual seed trajectories
            for sd in SEEDS:
                ys_seed = [
                    summary["steps"][str(step)]["deltas_vs_baseline"][arm]["seeds"][sd]
                    for step, _, _ in STEPS
                ]
                ax.plot(
                    xs,
                    ys_seed,
                    color=color,
                    linestyle="-",
                    linewidth=0.85,
                    alpha=0.28,
                    marker=marker,
                    markersize=ms_seed,
                    markeredgewidth=0.0,
                    zorder=3,
                )
            # Strong 3-seed mean trajectory
            ys_mean = [
                summary["steps"][str(step)]["deltas_vs_baseline"][arm]["mean_3seed"]
                for step, _, _ in STEPS
            ]
            ax.plot(
                xs,
                ys_mean,
                color=color,
                linestyle="-",
                linewidth=2.0,
                marker=marker,
                markersize=ms_mean,
                markeredgecolor="white",
                markeredgewidth=0.7,
                zorder=5,
            )

        ax.set_title(panel_title, loc="left", pad=4.5)
        ax.set_xticks(tick_x)
        ax.set_xticklabels(tick_lbl)
        ax.set_xlim(24.0, 216.0)
        ax.set_ylim(-0.0238, 0.0052)
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(
            FuncFormatter(
                lambda v, _: "0.000"
                if abs(v) < 1e-9
                else (f"+{v:.3f}" if v > 0 else f"\u2212{abs(v):.3f}")
            )
        )
        ax.set_xlabel("Training tokens", labelpad=2.5)
        ax.tick_params(axis="both", which="major", length=3.0, width=0.75, pad=2.2)
        if idx == 1:
            ax.tick_params(axis="y", labelleft=False, length=0)

    axes[0].set_ylabel("\u0394 bpb vs. baseline (\u2193 better)", labelpad=3.0)

    legend_handles = [
        Line2D(
            [0], [0], color=c_signed, lw=2.0, marker="o", ms=4.8,
            markeredgecolor="white", markeredgewidth=0.6,
            label="Signed \u2212 base (mean)",
        ),
        Line2D(
            [0], [0], color=c_detached, lw=2.0, marker="D", ms=4.2,
            markeredgecolor="white", markeredgewidth=0.6,
            label="Detached \u2212 base (mean)",
        ),
        Line2D(
            [0], [0], color="#64748b", lw=0.9, alpha=0.45, marker="o", ms=2.6,
            markeredgewidth=0.0,
            label="Individual seeds (3)",
        ),
        Line2D(
            [0], [0], color=c_zero, lw=0.95, ls="--",
            label="Baseline (\u0394 = 0)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.555, 0.014),
        ncol=4,
        fontsize=7.2,
        frameon=False,
        columnspacing=1.15,
        handlelength=1.75,
        handletextpad=0.45,
        borderaxespad=0.0,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=400, facecolor="white")
    plt.close(fig)
    print(f"[PASS] Saved figure -> {out_path.relative_to(REPO)}")
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract original per-window bpb arrays from local rung2_gpu/runs into paper/trajectory.json.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Offline verification of paper/trajectory.json against paper/overlap_audit_exact.json.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate paper/figures/trajectory.png offline from paper/trajectory.json.",
    )
    args = parser.parse_args(argv)

    run_verify = args.verify or not (args.extract or args.plot)
    if args.extract:
        extract()
    if run_verify:
        verify()
    if args.plot:
        plot()


if __name__ == "__main__":
    main()
