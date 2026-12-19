"""Generate Publication-Quality Figures (`300 DPI PNG` + Vector `SVG`) from Raw Experimental JSON Logs.

Produces 6 figures in `paper/figures/`:
  - `fig1_scaling_law.{png,svg}`         : 20M -> 68M -> 164M three-scale training study (both 68M seeds shown)
  - `fig2_68m_showdown_pareto.{png,svg}` : 68M @ 1.0B peer showdown (log2 horizon axis, both s42/s137 curves, state MiB)
  - `fig3_ablation_and_adamw.{png,svg}`  : 68M stepwise/bundled ablation, LR check, and Plain-AdamW comparison
  - `fig4_mechanisms.{png,svg}`          : Descriptive activation traces + signed v0 geometry on intact checkpoints
  - `fig5_tier_a_causal.{png,svg}`       : Tier A identical-target 1K->16K, A3 inference-time Log-N replacement, A2 causal
                                           intervention matrix, A4 FP32 attention N_eff, and A6 full 5,153-item LAMBADA
  - `fig6_mechanism_and_rope.{png,svg}`  : 6-arm (18-checkpoint) Layer-0 effective rank vs. 1K loss (incl. RWKV-7 convex)
                                           + 0%-overlap 1K->16K single-doc comparison vs. Transformer++ (RoPE + YaRN)

Every plotted point is loaded directly from `rung2_gpu/*.json` and `paper/*.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Publication typography & Okabe-Ito colorblind-safe palette
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#d4d4d8",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

C_NEXUS = "#059669"   # Emerald green (AnchorKDA)
C_NEXUS2 = "#10b981"  # Light emerald (AnchorKDA s137)
C_KIMI = "#2563eb"    # Royal blue (Kimi-KDA)
C_KIMI2 = "#60a5fa"   # Light blue (Kimi-KDA s137)
C_QWEN = "#d97706"    # Amber (Qwen-GDN)
C_AGDN = "#92400e"    # Deep amber-brown (AnchorGDN)
C_TF = "#dc2626"      # Crimson (Transformer++)
C_GRAY = "#64748b"    # Slate gray
C_PURP = "#7c3aed"    # Violet (inference-time fixed scaling)


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.svg")
    plt.close(fig)
    print(f"[fig] Saved {stem}.png & {stem}.svg", flush=True)


def _by_tag(models: list[dict]) -> dict[str, dict]:
    return {m["tag"]: m for m in models}


def make_fig1_scaling_law(s3: dict, s4: dict) -> None:
    m3 = _by_tag(s3["models"])
    m4 = _by_tag(s4["models"])

    scales = np.array([19.9, 67.6, 164.0])
    scale_labels = ["20M\n(300M tok)", "68M\n(1.0B, 2-seed)", "164M\n(1.5B tok)"]

    def _s3_mean(tags: list[str], fn) -> float:
        return float(np.mean([fn(m3[t]) for t in tags]))

    kimi_c16 = [
        m4["a1_20m_kimi"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"],
        _s3_mean(["kimi_kda_s42", "kimi_kda_s137"], lambda m: m["gold_eval"]["code_bpb"]["16384"]["val_bpb"]),
        m4["c1_150m_kimi"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"],
    ]
    n7_c16 = [
        m4["a2_20m_nexus7"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"],
        _s3_mean(["nexus7_s42", "nexus7_s137"], lambda m: m["gold_eval"]["code_bpb"]["16384"]["val_bpb"]),
        m4["c2_150m_nexus7"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"],
    ]
    k_c16_s42 = m3["kimi_kda_s42"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"]
    k_c16_s137 = m3["kimi_kda_s137"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"]
    n7_c16_s42 = m3["nexus7_s42"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"]
    n7_c16_s137 = m3["nexus7_s137"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"]

    kimi_e8 = [
        m4["a1_20m_kimi"]["gold_eval"]["eng_bpb"]["8192"]["val_bpb"],
        _s3_mean(["kimi_kda_s42", "kimi_kda_s137"], lambda m: m["gold_eval"]["eng_bpb"]["8192"]["val_bpb"]),
        m4["c1_150m_kimi"]["gold_eval"]["eng_bpb"]["8192"]["val_bpb"],
    ]
    n7_e8 = [
        m4["a2_20m_nexus7"]["gold_eval"]["eng_bpb"]["8192"]["val_bpb"],
        _s3_mean(["nexus7_s42", "nexus7_s137"], lambda m: m["gold_eval"]["eng_bpb"]["8192"]["val_bpb"]),
        m4["c2_150m_nexus7"]["gold_eval"]["eng_bpb"]["8192"]["val_bpb"],
    ]
    k_e8_seeds = [m3["kimi_kda_s42"]["gold_eval"]["eng_bpb"]["8192"]["val_bpb"],
                  m3["kimi_kda_s137"]["gold_eval"]["eng_bpb"]["8192"]["val_bpb"]]
    n7_e8_seeds = [m3["nexus7_s42"]["gold_eval"]["eng_bpb"]["8192"]["val_bpb"],
                   m3["nexus7_s137"]["gold_eval"]["eng_bpb"]["8192"]["val_bpb"]]

    kimi_lmb = [
        m4["a1_20m_kimi"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc"] * 100.0,
        _s3_mean(["kimi_kda_s42", "kimi_kda_s137"], lambda m: m["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc"] * 100.0),
        m4["c1_150m_kimi"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc"] * 100.0,
    ]
    n7_lmb = [
        m4["a2_20m_nexus7"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc"] * 100.0,
        _s3_mean(["nexus7_s42", "nexus7_s137"], lambda m: m["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc"] * 100.0),
        m4["c2_150m_nexus7"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc"] * 100.0,
    ]
    kimi_lmb_se = [
        m4["a1_20m_kimi"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc_se"] * 100.0,
        _s3_mean(["kimi_kda_s42", "kimi_kda_s137"], lambda m: m["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc_se"] * 100.0),
        m4["c1_150m_kimi"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc_se"] * 100.0,
    ]
    n7_lmb_se = [
        m4["a2_20m_nexus7"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc_se"] * 100.0,
        _s3_mean(["nexus7_s42", "nexus7_s137"], lambda m: m["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc_se"] * 100.0),
        m4["c2_150m_nexus7"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["exact_acc_se"] * 100.0,
    ]
    kimi_ppl = [
        m4["a1_20m_kimi"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["word_ppl"],
        math.exp(_s3_mean(["kimi_kda_s42", "kimi_kda_s137"], lambda m: m["gold_eval"]["public_benchmarks"]["lambada_openai"]["word_nll"])),
        m4["c1_150m_kimi"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["word_ppl"],
    ]
    n7_ppl = [
        m4["a2_20m_nexus7"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["word_ppl"],
        math.exp(_s3_mean(["nexus7_s42", "nexus7_s137"], lambda m: m["gold_eval"]["public_benchmarks"]["lambada_openai"]["word_nll"])),
        m4["c2_150m_nexus7"]["gold_eval"]["public_benchmarks"]["lambada_openai"]["word_ppl"],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))

    # Panel A: Code 16K (with BOTH individual 68M seeds clearly visible and zero annotation overlap)
    ax = axes[0]
    ax.plot(scales, kimi_c16, "o-", color=C_KIMI, lw=2.2, ms=6.2, label="Kimi-KDA (3:1)")
    ax.plot(scales, n7_c16, "s-", color=C_NEXUS, lw=2.5, ms=6.6, label="AnchorKDA (3:1)")
    ax.scatter([scales[1], scales[1]], [k_c16_s42, k_c16_s137], color=C_KIMI, s=22, alpha=0.55, zorder=5)
    ax.scatter([scales[1], scales[1]], [n7_c16_s42, n7_c16_s137], color=C_NEXUS, s=24, alpha=0.6, zorder=5)
    ax.hlines(kimi_c16[2], scales[1], scales[2], colors=C_QWEN, linestyles=":", lw=1.5)
    ax.annotate(
        "s42 68M (0.573)\n≈ 164M Kimi (0.573)",
        xy=(105, kimi_c16[2] - 0.002),
        xytext=(58, 0.495),
        fontsize=7.3,
        color="#b45309",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_QWEN, lw=1.0),
    )
    for x, yk, yn in zip(scales, kimi_c16, n7_c16):
        ax.text(x, yk + 0.016, f"{yk:.3f}", ha="center", va="bottom", fontsize=7.9, color=C_KIMI)
        ax.text(x, yn - 0.022, f"{yn:.3f}", ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_NEXUS)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticks(scales)
    ax.set_xticklabels(scale_labels)
    ax.set_xlim(15.0, 230)
    ax.set_ylim(0.46, 0.94)
    ax.set_ylabel("Held-Out Code approx. bpb @ 16K ↓")
    ax.set_title("A. Code 16K Extrapolation (2-seed @ 68M)")
    ax.legend(loc="upper right", fontsize=8.1)

    # Panel B: English 8K (with both 68M seeds)
    ax = axes[1]
    ax.plot(scales, kimi_e8, "o-", color=C_KIMI, lw=2.2, ms=6.2, label="Kimi-KDA (3:1)")
    ax.plot(scales, n7_e8, "s-", color=C_NEXUS, lw=2.5, ms=6.6, label="AnchorKDA (3:1)")
    ax.scatter([scales[1], scales[1]], k_e8_seeds, color=C_KIMI, s=22, alpha=0.55, zorder=5)
    ax.scatter([scales[1], scales[1]], n7_e8_seeds, color=C_NEXUS, s=24, alpha=0.6, zorder=5)
    for x, yk, yn in zip(scales, kimi_e8, n7_e8):
        ax.text(x, yk + 0.011, f"{yk:.3f}", ha="center", va="bottom", fontsize=7.9, color=C_KIMI)
        ax.text(x, yn - 0.017, f"{yn:.3f}", ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_NEXUS)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticks(scales)
    ax.set_xticklabels(scale_labels)
    ax.set_xlim(15.0, 230)
    ax.set_ylim(0.99, 1.35)
    ax.set_ylabel("Held-Out English approx. bpb @ 8K ↓")
    ax.set_title("B. English 8K Extrapolation")
    ax.text(
        0.5, 0.08,
        "Chunk paired t = −16.4 to −22.2\n(N=32 chunks/run, all 3 scales)",
        transform=ax.transAxes,
        ha="center",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec=C_NEXUS, lw=0.8),
    )

    # Panel C: LAMBADA-OpenAI (500-item stage eval + note on full 5,153-item McNemar confirmation)
    ax = axes[2]
    ax.errorbar(scales, kimi_lmb, yerr=kimi_lmb_se, fmt="o-", color=C_KIMI, lw=2.1, ms=5.8, capsize=3, label="Kimi-KDA (3:1)")
    ax.errorbar(scales, n7_lmb, yerr=n7_lmb_se, fmt="s-", color=C_NEXUS, lw=2.4, ms=6.2, capsize=3, label="AnchorKDA (3:1)")
    for x, yk, yn, pk, pn, sek, sen in zip(scales, kimi_lmb, n7_lmb, kimi_ppl, n7_ppl, kimi_lmb_se, n7_lmb_se):
        ax.text(x, yk - sek - 0.9, f"{yk:.1f}%\n({pk:.0f} ppl)", ha="center", va="top", fontsize=7.2, color=C_KIMI)
        ax.text(x, yn + sen + 0.8, f"{yn:.1f}%\n({pn:.0f} ppl)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_NEXUS)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticks(scales)
    ax.set_xticklabels(scale_labels)
    ax.set_xlim(15.0, 230)
    ax.set_ylim(1.0, 29.0)
    ax.set_ylabel("Zero-Shot LAMBADA Acc (% ± item SE) ↑")
    ax.set_title("C. Zero-Shot LAMBADA-OpenAI (500)")

    fig.suptitle("Three-Scale Training Study (20M → 68M → 164M, 8.2× Total / 18× Non-Embedding Span)", y=1.02, fontsize=11.2, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig1_scaling_law")


def make_fig2_68m_showdown(s3: dict, s5: dict) -> None:
    m3 = _by_tag(s3["models"])
    m5 = _by_tag(s5["models"])
    fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.25))

    # Panel A: Multi-horizon 1K -> 16K Code approx. bpb on TRUE log2 x-axis!
    ax = axes[0]
    lens = [1024, 4096, 8192, 16384]
    x_log = np.log2(lens)
    peers = [
        ("AnchorKDA (s42)", m3["nexus7_s42"], C_NEXUS, "s-", 2.5),
        ("AnchorKDA (s137)", m3["nexus7_s137"], C_NEXUS2, "s--", 1.8),
        ("Kimi-KDA (s42)", m3["kimi_kda_s42"], C_KIMI, "o-", 2.2),
        ("Kimi-KDA (s137)", m3["kimi_kda_s137"], C_KIMI2, "o--", 1.6),
        ("AnchorGDN (Qwen+Anchor, s42*)", m5["anchor_gdn_s42"], C_AGDN, "^-", 2.3),
        ("Qwen-GDN (s42)", m3["qwen_gdn_s42"], "#f59e0b", "^--", 1.9),
    ]
    for lbl, m, col, sty, lw in peers:
        ys = [m["gold_eval"]["code_bpb"][str(L)]["val_bpb"] for L in lens]
        ax.plot(x_log, ys, sty, color=col, lw=lw, ms=5.3, label=lbl)
    aq16 = m5["anchor_gdn_s42"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"]
    ax.annotate(
        "−0.122 bpb",
        xy=(14.0, aq16 + 0.008),
        xytext=(12.75, 0.775),
        fontsize=7.6,
        fontweight="bold",
        color=C_AGDN,
        arrowprops=dict(arrowstyle="->", color=C_AGDN, lw=1.2),
    )
    tf_1k = m3["transformer_s42"]["gold_eval"]["code_bpb"]["1024"]["val_bpb"]
    ax.plot([10.0], [tf_1k], "D", color=C_TF, ms=6.2, label="Transformer++ NoPE (4K=2.27, 16K=3.62)")
    ax.set_xticks(x_log)
    ax.set_xticklabels(["1K\n(1×)", "4K\n(4×)", "8K\n(8×)", "16K\n(16×)"])
    ax.set_xlim(9.7, 14.3)
    ax.set_ylim(0.47, 0.91)
    ax.set_xlabel("Context Horizon (log₂ scale)")
    ax.set_ylabel("Held-Out Code approx. bpb ↓")
    ax.set_title("A. 16× Context Extrapolation (68M @ 1.0B)")
    ax.legend(loc="upper left", fontsize=6.3)

    # Panel B: Training Spend vs Lightweight 1K Curve Loss — BOTH s42 AND s137 shown!
    ax = axes[1]
    curve_specs = [
        ("AnchorKDA (s42)", m3["nexus7_s42"], C_NEXUS, "-", 2.5),
        ("AnchorKDA (s137)", m3["nexus7_s137"], C_NEXUS2, "--", 1.7),
        ("Kimi-KDA (s42)", m3["kimi_kda_s42"], C_KIMI, "-", 2.1),
        ("Kimi-KDA (s137)", m3["kimi_kda_s137"], C_KIMI2, "--", 1.6),
        ("Qwen-GDN (s42)", m3["qwen_gdn_s42"], C_QWEN, "-", 1.9),
        ("Transformer++ NoPE (s42)", m3["transformer_s42"], C_TF, ":", 1.9),
    ]
    for lbl, m, col, ls, lw in curve_specs:
        xs = [c["gpu_usd"] for c in m["curve"]]
        ys = [c["code_bpb_1x"] for c in m["curve"]]
        ax.plot(xs, ys, ls=ls, color=col, lw=lw, label=lbl)
    ax.set_xlabel("Train-Loop Spend on RTX 4090 (USD, excl. eval)")
    ax.set_ylabel("Curve Code approx. bpb @ 1K (16-batch) ↓")
    ax.set_ylim(0.57, 0.88)
    ax.set_title("B. Dollars-to-Loss Curve (Both Seeds)")
    ax.legend(loc="upper right", fontsize=6.8)

    # Panel C: 16K Persistent Tensor-State Footprint (MiB = bytes / 1024^2)
    ax = axes[2]
    names = ["AnchorKDA\n(3:1)", "Kimi-KDA\n(3:1)", "Qwen-GDN /\nAnchorGDN", "Transformer++\n(Full MHA)"]
    rams = [
        m3["nexus7_s42"]["gold_eval"]["inference_scaling"]["16384"]["state_mb"],
        m3["kimi_kda_s42"]["gold_eval"]["inference_scaling"]["16384"]["state_mb"],
        m3["qwen_gdn_s42"]["gold_eval"]["inference_scaling"]["16384"]["state_mb"],
        m3["transformer_s42"]["gold_eval"]["inference_scaling"]["16384"]["state_mb"],
    ]
    cols = [C_NEXUS, C_KIMI, C_QWEN, C_TF]
    bars = ax.bar(np.arange(len(names)), rams, color=cols, alpha=0.88, width=0.58)
    for b, r in zip(bars, rams):
        ratio = rams[-1] / r
        tag = f"{r:.1f} MiB\n({ratio:.1f}× less)" if ratio > 1.2 else f"{r:.1f} MiB\n(1.0×)"
        ax.text(b.get_x() + b.get_width() / 2, r + 14, tag, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=7.7)
    ax.set_ylim(0, 680)
    ax.set_ylabel("Persistent Tensor State @ 16K (MiB) ↓")
    ax.set_title("C. 16K Logical Tensor-State Payload (B=1)")

    fig.suptitle("68M 1.0B-Token Architecture Comparison (4 Same-Host Local Models + Cross-Host AnchorGDN*)", y=1.02, fontsize=11.0, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig2_68m_showdown_pareto")


def make_fig3_ablation_and_adamw(s2: dict, s2_nohh: dict, s4: dict) -> None:
    m2 = _by_tag(s2["models"])
    m_nohh = s2_nohh["models"][0]
    m4 = _by_tag(s4["models"])

    fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.2))

    # Panel A: 68M Stepwise + LR Check (Code 16K Δbpb vs Kimi 1.0x)
    ax = axes[0]
    ref_16k = m2["01_kimi_lr1x"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"]
    items = [
        ("Kimi 0.5× LR", m2["06_kimi_lr05x"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"] - ref_16k, C_TF),
        ("+ β∈(0,2) only", m2["02_plus_hh"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"] - ref_16k, "#ef4444"),
        ("Kimi 1.5× LR (sweep max)", m2["07_kimi_lr15x"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"] - ref_16k, C_KIMI),
        ("+ β∈(0,2) + Gated v0†", m2["03_plus_hh_v0"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"] - ref_16k, "#14b8a6"),
        ("AnchorKDA (+LogN)", m2["04_nexus7_clean"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"] - ref_16k, C_NEXUS),
        (r"AnchorKDA w/o $\beta\in(0,2)^*$", m_nohh["gold_eval"]["code_bpb"]["16384"]["val_bpb"] - ref_16k, "#0d9488"),
        ("AnchorKDA+Nov+x0", m2["05_nexus7_full"]["gold_eval"]["code_bpb"]["16384"]["val_bpb"] - ref_16k, C_PURP),
    ]
    y_pos = np.arange(len(items))
    vals = [v for _, v, _ in items]
    cols = [c for _, _, c in items]
    ax.barh(y_pos, vals, color=cols, alpha=0.88, height=0.62)
    ax.axvline(0.0, color="#1e293b", lw=1.0)
    for y, v in zip(y_pos, vals):
        ha = "right" if v < 0 else "left"
        off = -0.003 if v < 0 else 0.003
        ax.text(v + off, y, f"{v:+.4f}", va="center", ha=ha, fontsize=7.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([n for n, _, _ in items], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(-0.114, 0.052)
    ax.set_xlabel("Code 16K Δbpb vs Kimi 1.0× LR (N=16 chunks)")
    ax.set_title("A. 68M Stepwise & LR Ablation (40M tok)")

    # Panel B: Bundled 2x2 Factorial S3 Supervised Adaptation Probe (experimental factor)
    ax = axes[1]
    s3_items = [
        ("Kimi\n(base)", m2["01_kimi_lr1x"], C_KIMI),
        ("+β∈(0,2)\nonly", m2["02_plus_hh"], C_TF),
        (r"v0+LogN*" + "\n" + r"(no $\beta\in(0,2)$)", m_nohh, "#0d9488"),
        ("AnchorKDA\n(full)", m2["04_nexus7_clean"], C_NEXUS),
    ]
    x = np.arange(len(s3_items))
    w = 0.25
    for idx, (L_str, lbl, alpha) in enumerate([("16", "L=16 (ID)", 0.55), ("32", "L=32 (2× OOD)", 0.78), ("64", "L=64 (4× OOD)", 1.0)]):
        ys = [m["gold_eval"]["state_s3_probe"]["horizons"][L_str]["final_acc"] * 100.0 for _, m, _ in s3_items]
        bars = ax.bar(x + (idx - 1) * w, ys, width=w, label=lbl, color=[c for _, _, c in s3_items], alpha=alpha, edgecolor="white", lw=0.6)
        if L_str == "64":
            for b, yv in zip(bars, ys):
                y_txt = yv + 3.2 if abs(yv - 16.7) < 4.0 else yv + 1.4
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    y_txt,
                    f"{yv:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
                )
    ax.axhline(100.0 / 6.0, color=C_GRAY, ls="--", lw=1.1, label="6-way chance (16.7%)")
    ax.axhline(100.0 / 3.0, color="#b45309", ls=":", lw=1.2, label="Parity-only ceiling (33.3%)")
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _, _ in s3_items], fontsize=7.5)
    ax.set_ylim(0, 56)
    ax.set_ylabel("S3 6-Class Probe Final-State Acc (%) ↑")
    ax.set_title("B. Bundled 2×2 S3 Probe (120-step FT)")
    ax.legend(loc="upper left", fontsize=6.6)

    # Panel C: Plain AdamW (Zero Muon) 68M Comparison across all 7 horizons
    ax = axes[2]
    horizons = [
        ("C-1K", "code_bpb", "1024"),
        ("C-4K", "code_bpb", "4096"),
        ("C-8K", "code_bpb", "8192"),
        ("C-16K", "code_bpb", "16384"),
        ("E-1K", "eng_bpb", "1024"),
        ("E-4K", "eng_bpb", "4096"),
        ("E-8K", "eng_bpb", "8192"),
    ]
    nb = m4["b2_68m_adamw_nexus7"]
    deltas = []
    ts = []
    for _, sect, L_str in horizons:
        psec = "code" if sect == "code_bpb" else "eng"
        deltas.append(nb["paired_vs_base"][psec][L_str]["delta_bpb"])
        ts.append(nb["paired_vs_base"][psec][L_str]["z_score"])
    x_h = np.arange(len(horizons))
    bars = ax.bar(x_h, deltas, color=C_NEXUS, alpha=0.88, width=0.6)
    ax.axhline(0.0, color="#1e293b", lw=1.0)
    for b, dv, tv in zip(bars, deltas, ts):
        ax.text(b.get_x() + b.get_width() / 2, dv - 0.002, f"{dv:.3f}\n(t={tv:.0f})", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#065f46")
    ax.set_xticks(x_h)
    ax.set_xticklabels([h[0] for h in horizons], fontsize=8.0)
    ax.set_ylim(-0.084, 0.008)
    ax.set_ylabel("Plain-AdamW Δbpb (AnchorKDA − Kimi) ↓")
    ax.set_title("C. Plain-AdamW Check (68M, 80M tok)")

    fig.suptitle("Controlled 68M Ablations — Stepwise / Bundled 2×2 Check, LR Sweep & Plain-AdamW", y=1.02, fontsize=10.9, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig3_ablation_and_adamw")


def make_fig4_mechanisms(mech: dict, tier_a: dict) -> None:
    m68 = mech["models"]["nexus7_68m_s137"]
    m164 = mech["models"]["nexus7_164m"]
    magdn = mech["models"].get("anchor_gdn_68m_s42")
    init_fracs = mech.get("init_beta_gt_1_frac", {})
    init_pct = float(np.mean(list(init_fracs.values())) * 100.0) if init_fracs else 1.8

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8))

    # Panel A: Layer-wise Token-Gated v_0 magnitude & bias-only magnitude (legend placed cleanly in middle-right open space)
    ax = axes[0, 0]
    series_a = [
        ("AnchorKDA 164M (16L)", m164, C_NEXUS, "s-", 15.0),
        ("AnchorKDA 68M s137 (12L)", m68, C_KIMI, "o-", 11.0),
    ]
    if magdn is not None:
        series_a.append(("AnchorGDN 68M s42 (12L)", magdn, C_AGDN, "^-", 11.0))
    for lbl, m, col, mk, denom in series_a:
        layers = [l for l in m["code_trace"]["kda_layers"] if l.get("v0_active")]
        xs = [l["layer_idx"] / denom for l in layers]
        ys = [l["g_v0_abs_mean"] for l in layers]
        bs = [l["g_v0_bias_abs_mean"] for l in layers]
        ax.plot(xs, ys, mk, color=col, lw=2.1, ms=5.0, label=lbl)
        ax.plot(xs, bs, ":", color=col, lw=1.3, alpha=0.8)
    ax.plot([], [], ":", color=C_GRAY, lw=1.4, label="Dotted: |tanh(bias)| only")
    ax.set_xlabel("Normalized Network Depth (Layer Index / Max Layer)")
    ax.set_ylabel("Gate Magnitude |tanh(W_v0 h + b)|")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("A. Learned |g_v0| vs Bias-Only Magnitude (Code Probe)")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.36), fontsize=7.0, ncol=1)

    # Panel B: A5 v0 Vector Geometry — Relative Injection Norm & Signed Mean
    ax = axes[0, 1]
    geom_specs = [
        ("AnchorKDA 164M", "anchor_164m_s42", C_NEXUS, "s-", 15.0),
        ("AnchorKDA 68M s137", "anchor_68m_s137", C_KIMI, "o-", 11.0),
        ("AnchorGDN 68M s42", "anchor_gdn_68m_s42", C_AGDN, "^-", 11.0),
    ]
    for lbl, mk_key, col, mk, denom in geom_specs:
        gd = tier_a["a2_a4_a5"]["models"][mk_key]["a5_v0_geometry"]
        lis = sorted(int(k) for k in gd.keys())
        xs = [li / denom for li in lis]
        ratios = [gd[str(li)]["norm_ratio_gv0_over_vraw"] for li in lis]
        smeans = [gd[str(li)]["signed_mean"] for li in lis]
        ax.plot(xs, ratios, mk, color=col, lw=2.0, ms=4.8, label=f"{lbl}: ||g·v0||/||v_raw||")
        ax.plot(xs, smeans, "--", color=col, lw=1.5, alpha=0.85)
    ax.axhline(0.0, color="#1e293b", lw=0.9)
    ax.plot([], [], "--", color=C_GRAY, lw=1.5, label="Dashed: signed mean E[g_v0]")
    ax.set_xlabel("Normalized Network Depth")
    ax.set_ylabel("Relative Norm (solid) / Signed Mean (dashed)")
    ax.set_ylim(-1.02, 0.80)
    ax.set_title("B. v0 Vector Geometry: Injection Norm and Mean Gate")
    ax.legend(loc="lower left", fontsize=6.5, ncol=1, framealpha=0.92)

    # Panel C: Per-Head Learned logn_alpha Coefficient across MLA Layers (164M — highlights negative slopes)
    ax = axes[1, 0]
    mla_164 = m164["logn_mla_layers"]
    positions = np.arange(len(mla_164))
    for i, l in enumerate(mla_164):
        hs = l["heads"]
        jitter = np.linspace(-0.18, 0.18, len(hs))
        cols_h = [C_TF if h < 0 else C_NEXUS for h in hs]
        ax.scatter(np.full(len(hs), i) + jitter, hs, c=cols_h, s=34, alpha=0.85, zorder=3)
        ax.hlines(l["mean"], i - 0.25, i + 0.25, color="#064e3b", lw=2.5, zorder=4)
        ax.text(i, max(hs) + 0.06, f"μ={l['mean']:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46")
    ax.axhline(0.5, color=C_GRAY, ls="--", lw=1.2, label="Init α = 0.50 (affine log-ratio)")
    ax.axhline(0.0, color=C_TF, ls=":", lw=1.1, alpha=0.85, label="α = 0.0 (red dots: α_h < 0)")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"MLA #{i+1}\n(Layer {l['layer_idx']})" for i, l in enumerate(mla_164)])
    ax.set_ylim(-0.48, 1.15)
    ax.set_ylabel("Learned Per-Head Coefficient α_h")
    ax.set_title("C. Per-Head Log-N Coefficients (164M, 48 Heads)")
    ax.legend(loc="lower right", fontsize=7.2)

    # Panel D: Token-Category & Novelty Selectivity of |g_v0| (164M, REAL computed SEs on ALL 7 points!)
    ax = axes[1, 1]
    sel_code = m164["code_trace"]["token_selectivity"]
    sel_eng = m164["eng_trace"]["token_selectivity"]
    cats = [
        (f"Code Novel\n(n={sel_code['repeat_vs_novel_w256']['novel_n']})", sel_code["repeat_vs_novel_w256"]["novel_mean_abs"], sel_code["repeat_vs_novel_w256"]["novel_se"], C_NEXUS),
        (f"Code Repeat\n(n={sel_code['repeat_vs_novel_w256']['repeated_n']})", sel_code["repeat_vs_novel_w256"]["repeated_mean_abs"], sel_code["repeat_vs_novel_w256"]["repeated_se"], C_NEXUS2),
        (f"Code Num\n(n={sel_code['by_category']['number']['n']})", sel_code["by_category"]["number"]["mean_abs"], sel_code["by_category"]["number"]["se"], C_KIMI),
        (f"Code Ident\n(n={sel_code['by_category']['identifier']['n']})", sel_code["by_category"]["identifier"]["mean_abs"], sel_code["by_category"]["identifier"]["se"], "#3b82f6"),
        (f"Code Punct\n(n={sel_code['by_category']['punct_op']['n']})", sel_code["by_category"]["punct_op"]["mean_abs"], sel_code["by_category"]["punct_op"]["se"], C_GRAY),
        (f"Eng Novel\n(n={sel_eng['repeat_vs_novel_w256']['novel_n']})", sel_eng["repeat_vs_novel_w256"]["novel_mean_abs"], sel_eng["repeat_vs_novel_w256"]["novel_se"], C_PURP),
        (f"Eng Repeat\n(n={sel_eng['repeat_vs_novel_w256']['repeated_n']})", sel_eng["repeat_vs_novel_w256"]["repeated_mean_abs"], sel_eng["repeat_vs_novel_w256"]["repeated_se"], "#a78bfa"),
    ]
    x_d = np.arange(len(cats))
    for xi, (_, val, se, col) in enumerate(cats):
        ax.errorbar([xi], [val], yerr=[se], fmt="o", color=col, ms=7.8, capsize=4, lw=1.8, zorder=4)
        ax.text(xi, val + se + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)
    ax.set_xticks(x_d)
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.0)
    ax.set_ylim(0.55, 0.91)
    ax.set_ylabel("Mean Gate Magnitude |g_v0| (±1 token SE)")
    ax.set_title(r"D. 164M Token-Type & Novelty Profile ($\pm 1$ SE)")

    fig.suptitle(f"Activation Traces & v0 Vector Geometry on Intact Checkpoints (init β>1 ≈ {init_pct:.1f}%)", y=1.01, fontsize=11.1, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig4_mechanisms")


def make_fig5_tier_a_causal(tier_a: dict) -> None:
    """Figure 5: Complete Tier A Causal, Identical-Target, Entropy & Full-LAMBADA Evidence."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.1))

    # Panel A: Identical-Target 16K Decomposition (A1 + A3 + AnchorKDA with fixed Log-N)
    ax = axes[0, 0]
    groups = ["68M Code\n16K", "68M Eng\n16K", "164M Code\n16K", "164M Eng\n16K"]
    p68 = tier_a["a1_a3"]["pairs"]["68m_s137"]
    p164 = tier_a["a1_a3"]["pairs"]["164m_s42"]
    m68_a2 = tier_a["a2_a4_a5"]["models"]["anchor_68m_s137"]["a2_interventions"]
    m164_a2 = tier_a["a2_a4_a5"]["models"]["anchor_164m_s42"]["a2_interventions"]

    # Plot Δbpb relative to unscaled Kimi-KDA at 16K on the exact same final 512 target tokens!
    k_base = [
        p68["kimi_a1"]["code"]["16384"]["exact_bpb"],
        p68["kimi_a1"]["eng"]["16384"]["exact_bpb"],
        p164["kimi_a1"]["code"]["16384"]["exact_bpb"],
        p164["kimi_a1"]["eng"]["16384"]["exact_bpb"],
    ]
    k_ssmax = [
        p68["a3_inference_time_scaling_on_kimi"]["code"]["ssmax_1.0"]["16384"]["exact_bpb"] - k_base[0],
        p68["a3_inference_time_scaling_on_kimi"]["eng"]["ssmax_1.0"]["16384"]["exact_bpb"] - k_base[1],
        p164["a3_inference_time_scaling_on_kimi"]["code"]["ssmax_1.0"]["16384"]["exact_bpb"] - k_base[2],
        p164["a3_inference_time_scaling_on_kimi"]["eng"]["ssmax_1.0"]["16384"]["exact_bpb"] - k_base[3],
    ]
    anc_raw = [
        p68["anchor_a1"]["code"]["16384"]["exact_bpb"] - k_base[0],
        p68["anchor_a1"]["eng"]["16384"]["exact_bpb"] - k_base[1],
        p164["anchor_a1"]["code"]["16384"]["exact_bpb"] - k_base[2],
        p164["anchor_a1"]["eng"]["16384"]["exact_bpb"] - k_base[3],
    ]
    anc_ssmax = [
        m68_a2["code"]["16384"]["ssmax_1.0"]["exact_bpb"] - k_base[0],
        m68_a2["eng"]["16384"]["ssmax_1.0"]["exact_bpb"] - k_base[1],
        m164_a2["code"]["16384"]["ssmax_1.0"]["exact_bpb"] - k_base[2],
        m164_a2["eng"]["16384"]["ssmax_1.0"]["exact_bpb"] - k_base[3],
    ]
    x = np.arange(len(groups))
    w = 0.25
    b1 = ax.bar(x - w, k_ssmax, width=w, color=C_KIMI2, edgecolor="white", label="Kimi-KDA, fixed Log-N (zero retrain)")
    b2 = ax.bar(x, anc_raw, width=w, color=C_NEXUS, edgecolor="white", label="AnchorKDA (learned α_h)")
    b3 = ax.bar(x + w, anc_ssmax, width=w, color=C_PURP, edgecolor="white", label="AnchorKDA, fixed Log-N")
    ax.axhline(0.0, color="#1e293b", lw=1.0)
    for bars, col in [(b1, C_KIMI), (b2, "#065f46"), (b3, "#5b21b6")]:
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v - 0.003, f"{v:.3f}", ha="center", va="top", fontsize=6.5, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.3)
    ax.set_ylim(-0.155, 0.012)
    ax.set_ylabel("Identical-Target 16K Δbpb vs Unscaled Kimi ↓")
    ax.set_title("A. 16K Loss With Learned and Fixed Scaling")
    ax.legend(loc="lower right", fontsize=6.9)

    # Panel B: A2 Causal Intervention Matrix at L=8192 Code across all 3 intact checkpoints
    ax = axes[0, 1]
    cond_specs = [
        ("const_rms_v0", "Static RMS v0"),
        ("const_mean_v0", "Static Mean v0"),
        ("delay1_v0", "One-token delay"),
        ("donor_v0", "Donor gate"),
        ("disable_logn", "Disable Log-N (α=0)"),
        ("cap_beta_1.0", "Cap β ≤ 1.0"),
        ("ssmax_1.0", "Fixed Log-N"),
    ]
    y_c = np.arange(len(cond_specs))
    h = 0.25
    mod_specs = [
        ("AnchorKDA 68M s137", "anchor_68m_s137", C_KIMI, -h),
        ("AnchorKDA 164M s42", "anchor_164m_s42", C_NEXUS, 0.0),
        ("AnchorGDN 68M s42", "anchor_gdn_68m_s42", C_AGDN, +h),
    ]
    for lbl, mk_key, col, off in mod_specs:
        d_c = tier_a["a2_a4_a5"]["models"][mk_key]["a2_interventions"]["code"]["8192"]
        vals = [d_c[ck]["delta_vs_full_bpb"]["mean_diff"] for ck, _ in cond_specs]
        ax.barh(y_c + off, vals, height=h, color=col, alpha=0.88, edgecolor="white", label=lbl)
    ax.axvline(0.0, color="#1e293b", lw=1.0)
    ax.set_yticks(y_c)
    ax.set_yticklabels([lbl for _, lbl in cond_specs], fontsize=8.1)
    ax.invert_yaxis()
    ax.set_xlim(-0.045, max(0.175, ax.get_xlim()[1] * 1.15))
    ax.set_xlabel("Code 8K Δbpb vs Unperturbed Model (negative = better)")
    ax.set_title("B. Causal Interventions @ 8K Code (Zero gate = +0.63 to +0.93)")
    ax.legend(loc="lower right", fontsize=7.2)

    # Panel C: A4 Direct FP32 Attention Effective Support N_eff = exp(H) across positions 511 -> 8191
    ax = axes[1, 0]
    pos_list = [511, 2047, 4095, 7679, 8191]
    pos_x = np.arange(len(pos_list))
    ent_specs = [
        ("AnchorKDA 68M (L10)", "anchor_68m_s137", "10", C_KIMI),
        ("AnchorKDA 164M (L14)", "anchor_164m_s42", "14", C_NEXUS),
        ("AnchorGDN 68M (L10)", "anchor_gdn_68m_s42", "10", C_AGDN),
    ]
    for lbl, mk_key, li, col in ent_specs:
        e_mod = tier_a["a2_a4_a5"]["models"][mk_key]["a4_attention_entropy"]
        y_full = [e_mod["full"][li][str(p)]["mean_neff"] for p in pos_list]
        y_zero = [e_mod["disable_logn"][li][str(p)]["mean_neff"] for p in pos_list]
        ax.plot(pos_x, y_full, "s-", color=col, lw=2.2, ms=5.2, label=f"{lbl}: Log-N on")
        ax.plot(pos_x, y_zero, "o--", color=col, lw=1.6, ms=4.5, alpha=0.72, label=f"{lbl}: α=0")
    ax.set_xticks(pos_x)
    ax.set_xticklabels(["512", "2K", "4K", "7.7K", "8K"])
    ax.set_xlabel("Query Token Position t (Final Sparse Attention Layer)")
    ax.set_ylabel("Effective Attended Keys N_eff = exp(H) ↓")
    ax.set_title("C. Direct FP32 Attention Dispersion N_eff (Log-N vs α=0)")
    ax.legend(loc="upper left", fontsize=6.4, ncol=2)

    # Panel D: A6 Full LAMBADA-OpenAI Test Split (All 5,153 Items) + Exact McNemar p-values
    ax = axes[1, 1]
    a6 = tier_a["a6_lambada"]["pairs"]
    pair_lbls = ["68M (s137)\nN = 5,153", "164M (s42)\nN = 5,153"]
    n_tot = tier_a["a6_lambada"]["n_items"]
    k_acc = [a6["68m_s137"]["kimi"]["hits"] / n_tot * 100, a6["164m_s42"]["kimi"]["hits"] / n_tot * 100]
    a_acc = [a6["68m_s137"]["anchor"]["hits"] / n_tot * 100, a6["164m_s42"]["anchor"]["hits"] / n_tot * 100]
    k_ppl = [a6["68m_s137"]["kimi"]["word_ppl"], a6["164m_s42"]["kimi"]["word_ppl"]]
    a_ppl = [a6["68m_s137"]["anchor"]["word_ppl"], a6["164m_s42"]["anchor"]["word_ppl"]]
    pvals = [a6["68m_s137"]["paired_acc_diff"]["mcnemar_p"], a6["164m_s42"]["paired_acc_diff"]["mcnemar_p"]]
    d_accs = [a6["68m_s137"]["paired_acc_diff"]["delta_acc"] * 100, a6["164m_s42"]["paired_acc_diff"]["delta_acc"] * 100]

    x6 = np.arange(2)
    w6 = 0.32
    bk = ax.bar(x6 - w6 / 2, k_acc, width=w6, color=C_KIMI, alpha=0.88, label="Kimi-KDA (3:1)")
    ba = ax.bar(x6 + w6 / 2, a_acc, width=w6, color=C_NEXUS, alpha=0.92, label="AnchorKDA (3:1)")
    for i in range(2):
        ax.text(x6[i] - w6 / 2, k_acc[i] + 0.45, f"{k_acc[i]:.2f}%\n({k_ppl[i]:.0f} ppl)", ha="center", va="bottom", fontsize=7.6, color=C_KIMI)
        ax.text(x6[i] + w6 / 2, a_acc[i] + 0.45, f"{a_acc[i]:.2f}%\n({a_ppl[i]:.0f} ppl)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NEXUS)
        ax.text(
            x6[i],
            max(k_acc[i], a_acc[i]) + 4.3,
            f"Δ = +{d_accs[i]:.2f} pp\nMcNemar p = {pvals[i]:.2e}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec=C_NEXUS, lw=0.8),
        )
    ax.set_xticks(x6)
    ax.set_xticklabels(pair_lbls, fontsize=8.8)
    ax.set_ylim(0, 31.5)
    ax.set_ylabel("Exact Final-Word Accuracy (%) ↑")
    ax.set_title("D. Full Official LAMBADA-OpenAI Split (All 5,153 Items)")
    ax.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Checkpoint Interventions, Identical-Target 16K Scaling, Attention Entropy & Full-Split LAMBADA", y=1.01, fontsize=11.1, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig5_tier_a_causal")


def make_fig6_mechanism_and_rope(
    optb: dict, v0_mech: dict, cvx: dict, clean_16k: dict, rope_tf: dict
) -> None:
    """Figure 6: 18-Checkpoint v0 Effective-Rank Mechanism Law & 0%-Overlap 16K vs. RoPE+YaRN Transformer++."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Panel A: 6 matched-init arms (18 checkpoints, 3 seeds) — Layer-0 Eff Rank vs hold200 1K bpb
    ax = axes[0]
    seeds = ("42", "137", "2026")
    optb_key = {
        "baseline": "base",
        "detached": "detached",
        "static": "static",
        "half_tanh": "half_tanh",
        "signed": "signed",
    }
    arm_specs = [
        ("baseline", "Baseline KDA", C_GRAY, "o", (-10, -28)),
        ("detached", "Detached (stopgrad)", C_TF, "X", (12, 4)),
        ("static", "Static signed", C_KIMI, "s", (12, 16)),
        ("convex", "RWKV-7 Convex [0,1]\n(aniso=0.398, corr=+0.068)", C_QWEN, "D", (-145, -22)),
        ("half_tanh", "Non-neg half_tanh", C_PURP, "^", (12, 8)),
        ("signed", "Signed tanh\n(aniso=0.264, corr=-0.155)", C_NEXUS, "*", (-140, -10)),
    ]

    xs_mean, ys_mean = [], []
    for key, lbl, col, mk, (dx, dy) in arm_specs:
        if key == "convex":
            seed_x = [cvx["seeds"][sd]["v0_mechanism"]["v0_eff_rank"] for sd in seeds]
            seed_y = [cvx["seeds"][sd]["hold200"]["full_mean"] for sd in seeds]
        else:
            seed_x = [v0_mech["arms"][key]["seeds"][sd]["v0_eff_rank"] for sd in seeds]
            seed_y = [optb["main_200m_3seed"][key]["seeds"][sd]["mean"] for sd in seeds]

        ax.scatter(seed_x, seed_y, color=col, marker=mk, s=26, alpha=0.38, zorder=3)
        mx, my = float(np.mean(seed_x)), float(np.mean(seed_y))
        xs_mean.append(mx)
        ys_mean.append(my)
        ms = 140 if mk == "*" else 85
        ax.scatter([mx], [my], color=col, marker=mk, s=ms, edgecolors="white", linewidths=0.9, zorder=5)
        ax.annotate(
            f"{lbl}\n({mx:.1f}, {my:.5f})",
            xy=(mx, my),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold" if key in ("signed", "convex") else "normal",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.8),
        )

    # Linear fit across all 6 arm means
    coef = np.polyfit(xs_mean, ys_mean, 1)
    r_val = float(np.corrcoef(xs_mean, ys_mean)[0, 1])
    x_line = np.linspace(25.0, 34.4, 50)
    ax.plot(x_line, np.polyval(coef, x_line), "--", color="#475569", lw=1.2, alpha=0.7, zorder=2,
            label=f"6-arm linear trend (r = {r_val:.3f})")
    ax.set_xlim(24.5, 35.0)
    ax.set_ylim(0.9935, 1.0155)
    ax.set_xlabel("Layer-0 Centered Roy–Vetterli Effective Rank ↑")
    ax.set_ylabel("Matched-Init 200M hold200 1K bpb ↓")
    ax.set_title("A. 18-Checkpoint Mechanism Law (6 Arms × 3 Seeds)")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel B: 0%-Overlap Pure Single-Document 1K -> 16K Code vs. Transformer++ (RoPE + YaRN)
    ax = axes[1]
    lens_str = ["1024", "4096", "8192", "16384"]
    x_pos = np.array([0, 2, 3, 4], dtype=float)  # log2(L / 1024)
    c68_k = clean_16k["models"]["kimi_68m_s137"]
    c68_a = clean_16k["models"]["anchor_68m_s137"]

    y_kimi_nat = [c68_k["native"]["code"]["by_len"][L]["mean_bpb"] for L in lens_str]
    y_kimi_fix = [c68_k["ssmax_1.0"]["code"]["by_len"][L]["mean_bpb"] for L in lens_str]
    y_anc_nat = [c68_a["native"]["code"]["by_len"][L]["mean_bpb"] for L in lens_str]
    y_anc_fix = [c68_a["ssmax_1.0"]["code"]["by_len"][L]["mean_bpb"] for L in lens_str]
    y_yarn = [rope_tf["clean_single_doc_16k"]["yarn_auto"]["code"]["by_len"][L]["mean_bpb"] for L in lens_str]
    y_rope_nat = [rope_tf["clean_single_doc_16k"]["native_rope"]["code"]["by_len"][L]["mean_bpb"] for L in lens_str]

    ax.plot(x_pos, y_kimi_nat, "o--", color=C_KIMI, lw=1.7, ms=5.0, alpha=0.8, label="Kimi-KDA (Native NoPE, 48.6 MiB)")
    ax.plot(x_pos, y_yarn, "^-", color=C_TF, lw=2.3, ms=6.2, label="Transformer++ RoPE+YaRN (576 MiB, 11.8×)")
    ax.plot(x_pos, y_kimi_fix, "o-", color=C_KIMI2, lw=2.0, ms=5.4, label="Kimi-KDA (Fixed Log-N, 48.6 MiB)")
    ax.plot(x_pos, y_anc_nat, "s--", color=C_NEXUS2, lw=1.8, ms=5.0, label="AnchorKDA (Learned Log-N, 48.6 MiB)")
    ax.plot(x_pos, y_anc_fix, "s-", color=C_NEXUS, lw=2.6, ms=6.2, label="AnchorKDA (Fixed Log-N, 48.6 MiB)")

    # Endpoint labels at 16K
    ax.text(4.07, y_kimi_nat[-1], f"{y_kimi_nat[-1]:.4f}", va="center", fontsize=7.2, color=C_KIMI)
    ax.text(4.07, y_yarn[-1] + 0.004, f"{y_yarn[-1]:.4f}", va="center", fontsize=7.4, fontweight="bold", color=C_TF)
    ax.text(4.07, y_kimi_fix[-1] - 0.004, f"{y_kimi_fix[-1]:.4f}", va="center", fontsize=7.2, color=C_KIMI)
    ax.text(4.07, y_anc_nat[-1], f"{y_anc_nat[-1]:.4f}", va="center", fontsize=7.2, color=C_NEXUS2)
    ax.text(4.07, y_anc_fix[-1], f"{y_anc_fix[-1]:.4f}", va="center", fontsize=7.6, fontweight="bold", color=C_NEXUS)

    ax.plot(x_pos[:2], y_rope_nat[:2], "^:", color=C_TF, lw=1.4, ms=4.5, alpha=0.65)
    # Callout noting Native RoPE divergence off-scale
    ax.annotate(
        f"Native RoPE (no YaRN)\n4K={y_rope_nat[1]:.3f}, 8K={y_rope_nat[2]:.2f}, 16K={y_rope_nat[3]:.2f} ↑",
        xy=(2.0, y_rope_nat[1]),
        xytext=(0.1, 0.650),
        fontsize=7.1,
        color=C_TF,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec=C_TF, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_TF, lw=0.9),
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["1K", "4K", "8K", "16K"])
    ax.set_xlim(-0.2, 4.65)
    ax.set_ylim(0.525, 0.805)
    ax.set_xlabel("Single-Document Context Length (log2 scale; 0% overlap, 0 EOT)")
    ax.set_ylabel("Exact-Byte Python Code bpb ↓")
    ax.set_title("B. 68M (1.0B) Leak-Free Single-Doc 16K vs. RoPE+YaRN")
    ax.legend(loc="upper left", fontsize=6.9)

    fig.suptitle("Matched-Init Mechanism Across 6 Gate Designs & 0%-Overlap 16K Scaling vs. Transformer++ (RoPE+YaRN)", y=1.02, fontsize=10.8, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig6_mechanism_and_rope")


def main() -> None:
    s2 = json.loads((REPO_ROOT / "rung2_gpu" / "stage2_ablation_results.json").read_text())
    s2_nohh = json.loads((REPO_ROOT / "rung2_gpu" / "stage2_nohh_results.json").read_text())
    s3 = json.loads((REPO_ROOT / "rung2_gpu" / "stage3_chinchilla_results.json").read_text())
    s4 = json.loads((REPO_ROOT / "rung2_gpu" / "stage4_scaling_results.json").read_text())
    s5 = json.loads((REPO_ROOT / "rung2_gpu" / "stage5_qwen_anchor_results.json").read_text())
    mech = json.loads((REPO_ROOT / "paper" / "mechanism_analysis.json").read_text())
    tier_a = json.loads((REPO_ROOT / "paper" / "tier_a_results.json").read_text())
    optb = json.loads((REPO_ROOT / "paper" / "option_b_results.json").read_text())
    v0_mech = json.loads((REPO_ROOT / "paper" / "v0_mechanism_200m.json").read_text())
    cvx = json.loads((REPO_ROOT / "paper" / "convex_200m.json").read_text())
    clean_16k = json.loads((REPO_ROOT / "paper" / "clean_single_doc_68m_164m.json").read_text())
    rope_tf = json.loads((REPO_ROOT / "paper" / "rope_tf_1b.json").read_text())

    make_fig1_scaling_law(s3, s4)
    make_fig2_68m_showdown(s3, s5)
    make_fig3_ablation_and_adamw(s2, s2_nohh, s4)
    make_fig4_mechanisms(mech, tier_a)
    make_fig5_tier_a_causal(tier_a)
    make_fig6_mechanism_and_rope(optb, v0_mech, cvx, clean_16k, rope_tf)
    print("[fig] All 6 publication figures generated cleanly!", flush=True)


if __name__ == "__main__":
    main()
