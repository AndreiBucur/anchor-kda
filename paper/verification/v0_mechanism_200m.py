"""Mechanistic representation & negative-gate geometry audit across the 15 200M checkpoints.

Answers two core mechanistic questions on the 3-seed x 5-arm matched-initialization 68M
200M-token checkpoints (`baseline`, `detached`, `static`, `half_tanh`, `signed` x seeds
`42, 137, 2026`) using hold200 windows. New runs use the exhaustive mask. The archived table used stride 64.
  1. How does the direct backward gradient reshape layer-0 values `v^(0)`?
     Measures RMS norm, Roy-Vetterli effective rank, token-to-token anisotropy, and
     cosine similarity vs each seed's matched `baseline` checkpoint.
  2. Why do KDA layers predominantly learn negative `v_0` gates (unlike SATFormer's ReLU
     in softmax Transformers)?
     Measures raw alignment `cos(v_raw^(l), v^(0))`, post-gate alignment
     `cos(v_raw^(l) + g v^(0), v^(0))`, normalized cross-term `C`, energy ratio `R`, and
     pooled head-token Pearson correlation `corr(g_t, cos(v_raw_t, v0_t))` across all 8 deeper
     KDA layers.

Usage (on Colab, RunPod, or local machine with >=2 GiB free RAM):
    python3 -m paper.v0_mechanism_200m --device cuda --n-windows 16
    python3 -m paper.v0_mechanism_200m --verify   # verify committed JSON without checkpoints
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from anchor_kda.ops import fast_causal_conv4
from anchor_kda.kda import fast_chunkwise_kda
from experiments.training import PRESETS, matched_model

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"
OUT_PATH = PAPER / "v0_mechanism_200m.json"
EXACT_PATH = PAPER / "v0_mechanism_200m_exact.json"

ARM_SPECS: dict[str, list[tuple[str, str, str, str]]] = {
    "baseline": [
        ("42", "continuation200", "B01", "resume.pt.zst"),
        ("137", "continuation200", "B03", "resume.pt.zst"),
        ("2026", "option_b", "B05", "weights.pt.zst"),
    ],
    "detached": [
        ("42", "continuation200", "D01", "resume.pt.zst"),
        ("137", "continuation200", "D02", "resume.pt.zst"),
        ("2026", "option_b", "D03", "weights.pt.zst"),
    ],
    "static": [
        ("42", "continuation200", "B07", "resume.pt.zst"),
        ("137", "continuation200", "B08", "resume.pt.zst"),
        ("2026", "option_b", "B09", "weights.pt.zst"),
    ],
    "half_tanh": [
        ("42", "option_b", "T01", "weights.pt.zst"),
        ("137", "option_b", "T02", "weights.pt.zst"),
        ("2026", "option_b", "T03", "weights.pt.zst"),
    ],
    "signed": [
        ("42", "continuation200", "B02", "resume.pt.zst"),
        ("137", "continuation200", "B04", "resume.pt.zst"),
        ("2026", "option_b", "B06", "weights.pt.zst"),
    ],
}


def effective_rank(x: torch.Tensor) -> float:
    """Mean Roy-Vetterli effective rank of centered covariance matrices, exp(H(sigma^2 / sum sigma^2)) across heads.

    x: [H, L, d_v] float tensor.
    """
    x_f = x.detach().float()
    # Center tokens per head before SVD so a shared mean vector does not dominate rank
    x_c = x_f - x_f.mean(dim=1, keepdim=True)
    ranks: list[float] = []
    for h in range(x_c.size(0)):
        sv = torch.linalg.svdvals(x_c[h])
        p = sv.pow(2)
        total = float(p.sum().item())
        if total <= 1e-18:
            ranks.append(1.0)
            continue
        p = (p / total).clamp_min(1e-12)
        ent = float(-(p * p.log()).sum().item())
        ranks.append(math.exp(ent))
    return float(np.mean(ranks))


def mean_pairwise_token_cosine(x: torch.Tensor, max_tokens: int = 256) -> float:
    """Mean off-diagonal cosine similarity across tokens, averaged over heads.

    x: [H, L, d_v] float tensor.
    """
    x_f = x.detach().float()
    if x_f.size(1) > max_tokens:
        idx = torch.linspace(0, x_f.size(1) - 1, max_tokens, dtype=torch.long)
        x_f = x_f[:, idx, :]
    u = F.normalize(x_f, dim=-1, eps=1e-8)
    gram = torch.bmm(u, u.transpose(1, 2))  # [H, M, M]
    m = gram.size(1)
    off = (gram.sum(dim=(1, 2)) - m) / max(1, m * (m - 1))
    return float(off.mean().item())


@torch.no_grad()
def analyze_model_on_windows(
    model: torch.nn.Module,
    windows: torch.Tensor,
    device: torch.device,
    baseline_v0_bank: list[torch.Tensor] | None = None,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Collect layer-0 `v0` geometry and deeper KDA layer gate/alignment metrics.

    windows: [N, L] LongTensor on CPU.
    Returns (summary_dict, list of per-window CPU float16 `v0` tensors [H, L, d_v]).
    """
    model.eval()
    v0_rms_list: list[float] = []
    v0_rank_list: list[float] = []
    v0_iso_list: list[float] = []
    v0_base_cos_list: list[float] = []
    v0_bank: list[torch.Tensor] = []

    layer_stats: dict[int, dict[str, list[float]]] = {}

    for wi in range(windows.size(0)):
        tok = windows[wi : wi + 1].to(device)
        x = model.tok_emb(tok)
        x0 = x
        v0: torch.Tensor | None = None

        for li, (bt, blk) in enumerate(zip(model.block_types, model.blocks)):
            if bt == "mla":
                if getattr(blk, "use_x0_skip", False):
                    x, _ = blk.forward_parallel(x, x0=x0)
                else:
                    x, _ = blk.forward_parallel(x)
                continue

            if getattr(blk, "use_novelty", False) or getattr(blk, "use_novelty_alpha", False):
                raise ValueError("v0_mechanism_200m does not support novelty-gated blocks")
            B, L, _ = x.shape
            H = blk.n_heads
            st = blk.init_state(B, device)
            S, conv_buf = st[0], st[1]
            if getattr(blk, "use_x0_skip", False):
                x = x + blk.x0_scale.to(x.dtype) * x0
            h = blk.norm1(x)
            qkv_raw = blk.qkv_proj(h)
            if conv_buf.dtype != qkv_raw.dtype:
                conv_buf = conv_buf.to(qkv_raw.dtype)
            qkv, _ = fast_causal_conv4(qkv_raw, conv_buf, blk.conv_w, blk.conv_b)
            q, k, v_raw = torch.split(qkv, [blk.k_total, blk.k_total, blk.v_total], dim=-1)
            q = F.normalize(q.view(B, L, H, blk.d_k), dim=-1, eps=1e-6).transpose(1, 2)
            k = F.normalize(k.view(B, L, H, blk.d_k), dim=-1, eps=1e-6).transpose(1, 2)
            v_raw = v_raw.view(B, L, H, blk.d_v).transpose(1, 2)

            if v0 is None:
                v0 = v_raw
                v0_h = v0[0].float()  # [H, L, d_v]
                v0_rms_list.append(float(v0_h.pow(2).mean().sqrt().item()))
                v0_rank_list.append(effective_rank(v0_h))
                v0_iso_list.append(mean_pairwise_token_cosine(v0_h))
                if baseline_v0_bank is not None:
                    b_v0 = baseline_v0_bank[wi].to(v0_h.device, dtype=torch.float32)
                    v0_base_cos_list.append(float(F.cosine_similarity(v0_h, b_v0, dim=-1).mean().item()))
                v0_bank.append(v0_h.to(device="cpu", dtype=torch.float16))
                v = v_raw
            else:
                v_raw_f = v_raw[0].float()
                v0_f = v0[0].float()
                raw_cos = F.cosine_similarity(v_raw_f, v0_f, dim=-1)  # [H, L]

                rec = layer_stats.setdefault(
                    li,
                    {
                        "raw_v0_cos": [],
                        "mixed_v0_cos": [],
                        "gate_mean": [],
                        "gate_abs_mean": [],
                        "gate_neg_frac": [],
                        "cross_term": [],
                        "energy_ratio": [],
                        "gate_rawcos_corr": [],
                    },
                )
                rec["raw_v0_cos"].append(float(raw_cos.mean().item()))

                if getattr(blk, "use_gated_v0", False):
                    g_v0 = blk.value_gate(h).transpose(1, 2).unsqueeze(-1).to(v_raw.dtype)
                    if getattr(blk, "gate_kind", "signed") == "convex":
                        u = g_v0 * (v0 - v_raw)
                        v = v_raw + u
                    else:
                        u = g_v0 * v0
                        v = v_raw + u
                    g_f = g_v0[0, :, :, 0].float()  # [H, L]
                    u_f = u[0].float()
                    v_f = v[0].float()
                    mixed_cos = F.cosine_similarity(v_f, v0_f, dim=-1)
                    v_norm2 = float(v_raw_f.pow(2).sum().item())
                    cross = float((2.0 * (v_raw_f * u_f).sum().item()) / max(v_norm2, 1e-12))
                    energy = float(v_f.pow(2).sum().item() / max(v_norm2, 1e-12))

                    # Per-token correlation between gate g_t and raw alignment cos(v_raw_t, v0_t)
                    g_flat = g_f.reshape(-1)
                    c_flat = raw_cos.reshape(-1)
                    g_std = float(g_flat.std(unbiased=False).item())
                    c_std = float(c_flat.std(unbiased=False).item())
                    if g_std > 1e-7 and c_std > 1e-7:
                        corr = float(((g_flat - g_flat.mean()) * (c_flat - c_flat.mean())).mean().item() / (g_std * c_std))
                    else:
                        corr = 0.0

                    rec["mixed_v0_cos"].append(float(mixed_cos.mean().item()))
                    rec["gate_mean"].append(float(g_f.mean().item()))
                    rec["gate_abs_mean"].append(float(g_f.abs().mean().item()))
                    rec["gate_neg_frac"].append(float((g_f < 0.0).float().mean().item()))
                    rec["cross_term"].append(cross)
                    rec["energy_ratio"].append(energy)
                    rec["gate_rawcos_corr"].append(corr)
                else:
                    v = v_raw
                    rec["mixed_v0_cos"].append(float(raw_cos.mean().item()))
                    rec["gate_mean"].append(0.0)
                    rec["gate_abs_mean"].append(0.0)
                    rec["gate_neg_frac"].append(0.0)
                    rec["cross_term"].append(0.0)
                    rec["energy_ratio"].append(1.0)
                    rec["gate_rawcos_corr"].append(0.0)

            alpha_logit = blk.gates_proj_a_up(F.silu(blk.gates_proj_a_down(h))).view(B, L, H, blk.d_k).transpose(1, 2)
            beta_logit = blk.gates_proj_beta(h).transpose(1, 2)
            alpha = torch.sigmoid(alpha_logit)
            beta = (2.0 * torch.sigmoid(beta_logit)) if getattr(blk, "use_householder", False) else torch.sigmoid(beta_logit)
            if S.dtype != v.dtype:
                S = S.to(v.dtype)
            o, _ = fast_chunkwise_kda(q, k, v, alpha, beta, S, chunk_size=blk.chunk_size)
            o = blk.head_norm(o).transpose(1, 2).contiguous().view(B, L, blk.v_total) * torch.sigmoid(blk.g_out(h))
            x = x + blk.out_proj(o)
            h2 = blk.norm2(x)
            x = x + blk.w_down(F.silu(blk.w_gate(h2)) * blk.w_up(h2))

    per_layer = {
        str(li): {k: round(float(np.mean(vals)), 6) for k, vals in d.items()}
        for li, d in sorted(layer_stats.items())
    }
    mean_deeper = {
        k: round(float(np.mean([per_layer[li][k] for li in per_layer])), 6)
        for k in ("raw_v0_cos", "mixed_v0_cos", "gate_mean", "gate_abs_mean", "gate_neg_frac", "cross_term", "energy_ratio", "gate_rawcos_corr")
    }
    summary = {
        "v0_rms": round(float(np.mean(v0_rms_list)), 6),
        "v0_eff_rank": round(float(np.mean(v0_rank_list)), 4),
        "v0_token_cos": round(float(np.mean(v0_iso_list)), 6),
        "v0_cos_vs_baseline": round(float(np.mean(v0_base_cos_list)), 6) if v0_base_cos_list else 1.0,
        "deeper_mean": mean_deeper,
        "by_layer": per_layer,
    }
    return summary, v0_bank


def _load_200m_checkpoint(run_dir: str, tag: str, fname: str, expected_sha: str | None, device: torch.device, base_root: Path | None = None) -> tuple[torch.nn.Module, str]:
    if base_root is not None:
        path = base_root / tag / fname
    else:
        path = REPO / f"rung2_gpu/runs/{run_dir}/results/{tag}/{fname}"
    h = hashlib.sha256()
    if str(path).endswith(".zst"):
        with io.BytesIO() as buf:
            with subprocess.Popen(["zstd", "-qdc", "--", str(path)], stdout=subprocess.PIPE) as proc:
                if not (proc.stdout is not None):
                    raise ValueError('Check failed: proc.stdout is not None')
                while chunk := proc.stdout.read(4 << 20):
                    h.update(chunk)
                    buf.write(chunk)
                if proc.wait() != 0:
                    raise RuntimeError(f"zstd failed on {path}")
            actual = h.hexdigest()
            if expected_sha is not None and actual != expected_sha:
                raise RuntimeError(f"SHA-256 mismatch for {tag}: {actual} != {expected_sha}")
            buf.seek(0)
            ck = torch.load(buf, map_location="cpu", weights_only=True)
    else:
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if expected_sha is not None and actual != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {tag}: {actual} != {expected_sha}")
        ck = torch.load(path, map_location="cpu", weights_only=True)
    variant = ck["variant"]
    seed = int(ck["seed"])
    state = ck["model"]
    del ck
    model, _, _ = matched_model(variant, seed, dict(PRESETS["50m"], vocab_size=50304), False)
    model.load_state_dict(state, strict=True)
    del state
    return model.to(device=device, dtype=torch.float32).eval(), actual


def load_clean_hold200_windows(
    hold_dir: Path | None = None,
    n_windows_per_domain: int = 16,
) -> tuple[torch.Tensor, list[int], list[int]]:
    """Select windows with no full-window 129-token hit in the reference archive."""
    overlap = json.loads((PAPER / "overlap_audit_exact.json").read_text(encoding="utf-8"))
    hdir = hold_dir if hold_dir is not None else (REPO / "rung2_gpu/runs/hold200")
    full_clean = overlap["hold200_full_window_clean"]

    def select(domain):
        path = hdir / f"{domain}.npz"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != overlap["meta"]["hold200_sha256"][domain]:
                raise ValueError(f"{path} differs from the holdout used for the overlap mask")
        hits = set(full_clean[f"{domain}_hit_indices"])
        with np.load(path) as arrays:
            packed = arrays["packed"]
            eligible = [i for i in range(len(packed)) if i not in hits]
            if not 0 < n_windows_per_domain <= len(eligible):
                raise ValueError(f"Requested window count outside [1, {len(eligible)}] for {domain}")
            selected = eligible[:n_windows_per_domain]
            return packed[selected, :1024], selected

    code_arr, clean_code_idx = select("code")
    eng_arr, clean_eng_idx = select("eng")
    windows = torch.from_numpy(np.concatenate([code_arr, eng_arr], axis=0).astype(np.int64))
    return windows, clean_code_idx, clean_eng_idx


def run_all(
    device_name: str = "cpu",
    n_windows_per_domain: int = 16,
    seeds: tuple[str, ...] = ("42", "137", "2026"),
    convex_dir: Path | None = None,
    ckpt_root: Path = REPO,
    hold_dir: Path | None = None,
    out_path: Path = EXACT_PATH,
) -> dict[str, Any]:
    if out_path.resolve() == OUT_PATH.resolve():
        raise ValueError("Choose a separate output for the exhaustive mask")
    cont = json.loads((PAPER / "continuation_results.json").read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))
    windows, clean_code_idx, clean_eng_idx = load_clean_hold200_windows(
        n_windows_per_domain=n_windows_per_domain, hold_dir=hold_dir or ckpt_root / "rung2_gpu/runs/hold200"
    )

    device = torch.device(device_name)
    arm_order = ["baseline", "detached", "static", "half_tanh", "signed"]
    specs = dict(ARM_SPECS)
    if convex_dir is not None:
        arm_order.append("convex")
        specs["convex"] = [
            ("42", "convex", "C01", "weights.pt"),
            ("137", "convex", "C02", "weights.pt"),
            ("2026", "convex", "C03", "weights.pt"),
        ]

    results: dict[str, dict[str, Any]] = {arm: {"seeds": {}} for arm in arm_order}
    baseline_banks: dict[str, list[torch.Tensor]] = {}
    seed_set = set(seeds)

    for arm in arm_order:
        for sd, run_dir, tag, fname in specs[arm]:
            if sd not in seed_set:
                continue
            if arm == "convex":
                expected_sha = json.loads((PAPER / "convex_200m.json").read_text())["seeds"][sd]["weights_sha256"]
                base_root = convex_dir
            else:
                expected_sha = cont["checkpoint_sha256"][tag] if run_dir == "continuation200" else optb["meta"]["weight_sha256"][tag]
                base_root = ckpt_root / "rung2_gpu/runs" / run_dir / "results"
            print(f"[v0_mech] {arm:10s} seed={sd} ({tag}) ...", flush=True)
            model, actual_sha = _load_200m_checkpoint(run_dir, tag, fname, expected_sha, device, base_root=base_root)
            summary, bank = analyze_model_on_windows(
                model,
                windows,
                device,
                baseline_v0_bank=None if arm == "baseline" else baseline_banks[sd],
            )
            if arm == "baseline":
                baseline_banks[sd] = bank
            results[arm]["seeds"][sd] = {"tag": tag, "sha256": actual_sha, **summary}
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()

        # Multi-seed aggregate over evaluated seeds
        seed_rows = [results[arm]["seeds"][sd] for sd in seeds if sd in results[arm]["seeds"]]
        agg_key = "mean_3seed" if len(seed_rows) == 3 else f"mean_{len(seed_rows)}seed"
        results[arm][agg_key] = {
            "v0_rms": round(float(np.mean([r["v0_rms"] for r in seed_rows])), 6),
            "v0_eff_rank": round(float(np.mean([r["v0_eff_rank"] for r in seed_rows])), 4),
            "v0_token_cos": round(float(np.mean([r["v0_token_cos"] for r in seed_rows])), 6),
            "v0_cos_vs_baseline": round(float(np.mean([r["v0_cos_vs_baseline"] for r in seed_rows])), 6),
            "deeper_mean": {
                k: round(float(np.mean([r["deeper_mean"][k] for r in seed_rows])), 6)
                for k in seed_rows[0]["deeper_mean"]
            },
        }

    report = {
        "meta": {
            "device": str(device),
            "seeds": list(seeds),
            "n_windows_per_domain": n_windows_per_domain,
            "overlap_report": "overlap_audit_exact.json",
            "clean_code_indices": clean_code_idx,
            "clean_eng_indices": clean_eng_idx,
            "hold200_sha256": optb["meta"]["holdout_sha256"],
        },
        "arms": results,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {out_path}")
    return report


def verify(report_path: Path = OUT_PATH) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    optb = json.loads((PAPER / "option_b_results.json").read_text(encoding="utf-8"))
    if not (report["meta"]["hold200_sha256"] == optb["meta"]["holdout_sha256"]):
        raise ValueError('Check failed: report["meta"]["hold200_sha256"] == optb["meta"]["holdout_sha256"]')
    deep_keys = (
        "raw_v0_cos",
        "mixed_v0_cos",
        "gate_mean",
        "gate_abs_mean",
        "gate_neg_frac",
        "cross_term",
        "energy_ratio",
        "gate_rawcos_corr",
    )
    for arm, data in report["arms"].items():
        for sd in ("42", "137", "2026"):
            if sd not in data["seeds"]:
                raise ValueError(f"Missing seed {sd} in {arm}")
            srow = data["seeds"][sd]
            by_layer = srow["by_layer"]
            if len(by_layer) != 8:
                raise ValueError(f"Expected 8 deeper KDA layers for {arm} s{sd}, got {len(by_layer)}")
            for dk in deep_keys:
                layer_mean = float(np.mean([by_layer[li][dk] for li in by_layer]))
                if abs(layer_mean - srow["deeper_mean"][dk]) >= 1e-5:
                    raise ValueError(f"Layer mean mismatch {arm}.s{sd}.{dk}")
        for k, tol in (
            ("v0_rms", 1e-5),
            ("v0_eff_rank", 1e-4),
            ("v0_token_cos", 1e-5),
            ("v0_cos_vs_baseline", 1e-5),
        ):
            re_m = float(np.mean([data["seeds"][s][k] for s in ("42", "137", "2026")]))
            if abs(re_m - data["mean_3seed"][k]) >= tol:
                raise ValueError(f"Mismatch {arm}.{k}")
        for dk in deep_keys:
            re_d = float(np.mean([data["seeds"][s]["deeper_mean"][dk] for s in ("42", "137", "2026")]))
            if abs(re_d - data["mean_3seed"]["deeper_mean"][dk]) >= 1e-5:
                raise ValueError(f"Mismatch {arm}.deeper_mean.{dk}")
    print(f"[PASS] Verified {report_path}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="200M v0 representation & negative-gate geometry diagnostic.")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--n-windows", type=int, default=16, help="Clean hold200 windows per domain.")
    parser.add_argument("--seeds", nargs="+", default=["42", "137", "2026"])
    parser.add_argument("--ckpt-root",type=Path,default=REPO)
    parser.add_argument("--hold-dir",type=Path)
    parser.add_argument("--convex-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true", help="Verify committed JSON without loading checkpoints.")
    args = parser.parse_args(argv)
    if args.verify:
        verify(args.out or OUT_PATH)
    else:
        run_all(
            device_name=args.device,
            n_windows_per_domain=args.n_windows,
            seeds=tuple(args.seeds),
            convex_dir=args.convex_dir, ckpt_root=args.ckpt_root, hold_dir=args.hold_dir,
            out_path=args.out or EXACT_PATH,
        )


if __name__ == "__main__":
    main()
