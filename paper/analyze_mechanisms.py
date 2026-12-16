"""Zero-Cost Mechanistic Analysis of Trained 68M & 164M AnchorKDA / AnchorGDN Checkpoints.

Inspects real trained weights and forward activations on two descriptive probe sequences
(an unseen repo Python file `rung2_gpu/gold_eval.py` and a synthetic repeated English passage):
  1. Layer-by-layer Token-Gated v_0 residual profile (`mean |g_v0|`, `tok_std`, `bias_abs`).
  2. Token-category & repetition selectivity of `|g_v0|` with exact sample counts and SEs.
  3. Per-head learned `logn_alpha` query-scaling coefficients across all attention/MLA layers.
  4. Negative-eigenvalue `beta ∈ (0, 2)` utilization (`beta > 1.0`) vs measured step-0 init fraction.

Outputs `paper/mechanism_analysis.json` with SHA-256 hashes of every analyzed checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from rung2_gpu.eval_suite import _load_checkpoint_model


ENGLISH_SAMPLE = """
In statistical mechanics and information theory, the relationship between memory capacity and
computational efficiency governs how physical systems compress long histories into finite state.
When a recurrent neural architecture processes a lengthy document, every token must decide how much
of the existing state to retain, how strongly to overwrite outdated bindings, and whether to recall
a literal representation from the input embedding layer. Standard quadratic attention avoids lossy
compression by storing every past key and value vector explicitly, but its memory footprint grows
linearly with sequence length and its prefill cost grows quadratically. Linear-time recurrent models
maintain a fixed-size associative matrix state per head, achieving constant memory per layer, yet
they often lose sharp lexical fidelity over thousands of tokens unless paired with sparse attention
layers and direct value pathways. Understanding how learned gates distribute computation across
depth reveals why tiny parameter additions can yield large gains in long-context perplexity and
discourse prediction without increasing inference memory or wall-clock latency.
""".strip() * 4


def _classify_token(tok_str: str) -> str:
    s = tok_str.strip()
    if not s:
        return "whitespace"
    if re.fullmatch(r"[0-9]+(\.[0-9]+)?", s):
        return "number"
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s):
        if s in {
            "def", "class", "return", "if", "else", "elif", "for", "while", "in",
            "import", "from", "as", "with", "try", "except", "None", "True", "False",
            "and", "or", "not", "is", "assert", "raise", "pass", "break", "continue",
        }:
            return "keyword"
        return "identifier"
    return "punct_op"


@torch.no_grad()
def inspect_nexus7_checkpoint(
    ckpt_path: Path,
    code_ids: list[int],
    eng_ids: list[int],
    enc: tiktoken.Encoding,
) -> dict[str, Any]:
    device = torch.device("cpu")
    model, info = _load_checkpoint_model(ckpt_path, device)
    model.eval()
    for blk in model.blocks:
        if hasattr(blk, "chunk_size") and device.type == "cpu":
            blk.chunk_size = min(int(blk.chunk_size), 16)

    # 1. Static parameter inspection: logn_alpha per MLA layer & v0 bias/weight stats
    logn_layers: list[dict[str, Any]] = []
    for li, (blk, bt) in enumerate(zip(model.blocks, model.block_types)):
        if bt in ("attn", "mla") and hasattr(blk, "logn_alpha"):
            vals = blk.logn_alpha.detach().float().view(-1).tolist()
            logn_layers.append(
                {
                    "layer_idx": li,
                    "heads": [round(v, 4) for v in vals],
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals)), 4),
                    "min": round(float(np.min(vals)), 4),
                    "max": round(float(np.max(vals)), 4),
                }
            )

    def _trace_sequence(tok_ids: list[int], domain: str) -> dict[str, Any]:
        x = torch.tensor([tok_ids], dtype=torch.long, device=device)
        B, L = x.shape
        x0 = model.tok_emb(x)
        h_cur = x0
        v0 = None

        kda_layer_stats: list[dict[str, Any]] = []
        all_g_v0_abs: list[np.ndarray] = []  # per KDA layer (excluding first KDA layer where v0 is None): [L]

        for li, (blk, bt) in enumerate(zip(model.blocks, model.block_types)):
            if bt == "mla":
                h_cur, _ = blk.forward_parallel(h_cur, x0=x0)
            elif bt == "attn":
                h_cur, _ = blk.forward_parallel(h_cur)
            else:
                # Recompute block internals cleanly to inspect g_v0 and beta directly
                h_in = h_cur
                if getattr(blk, "use_x0_skip", False):
                    h_in = h_in + blk.x0_scale.to(h_in.dtype) * x0
                h_norm = blk.norm1(h_in)

                # Householder beta statistics
                beta_logit = blk.gates_proj_beta(h_norm).transpose(1, 2)  # [1, H, L]
                beta = (2.0 * torch.sigmoid(beta_logit)) if getattr(blk, "use_householder", False) else torch.sigmoid(beta_logit)
                b_np = beta[0].float().numpy()  # [H, L]

                rec: dict[str, Any] = {
                    "layer_idx": li,
                    "beta_mean": round(float(b_np.mean()), 4),
                    "beta_p90": round(float(np.percentile(b_np, 90)), 4),
                    "beta_p95": round(float(np.percentile(b_np, 95)), 4),
                    "beta_gt_1_frac": round(float((b_np > 1.0).mean()), 4),
                    "beta_gt_1_per_head": [round(float((b_np[h] > 1.0).mean()), 4) for h in range(b_np.shape[0])],
                }

                # Token-Gated v_0 statistics (active on all KDA layers after Layer 0)
                if getattr(blk, "use_gated_v0", False) and v0 is not None:
                    g_v0 = torch.tanh(blk.gates_proj_v0(h_norm))[0].float().numpy()  # [L, H]
                    g_abs = np.abs(g_v0)
                    tok_mean_abs = g_abs.mean(axis=-1)  # [L]
                    all_g_v0_abs.append(tok_mean_abs)
                    # Decompose static bias vs token-dynamic logit variance
                    bias_only = np.tanh(blk.gates_proj_v0.bias.detach().float().numpy())
                    rec.update(
                        {
                            "v0_active": True,
                            "g_v0_abs_mean": round(float(g_abs.mean()), 4),
                            "g_v0_signed_mean": round(float(g_v0.mean()), 4),
                            "g_v0_tok_std": round(float(g_v0.std(axis=0).mean()), 4),
                            "g_v0_p90": round(float(np.percentile(g_abs, 90)), 4),
                            "g_v0_max": round(float(g_abs.max()), 4),
                            "g_v0_bias_abs_mean": round(float(np.abs(bias_only).mean()), 4),
                            "g_v0_per_head_abs": [round(float(g_abs[:, h].mean()), 4) for h in range(g_abs.shape[1])],
                        }
                    )
                else:
                    rec["v0_active"] = False

                kda_layer_stats.append(rec)
                # Run exact block forward to keep hidden state exact
                st = blk.init_state(B, device)
                if bt == "rnn":
                    h_cur, _, v_raw = blk.forward_parallel(h_cur, st, v0=v0, return_v_raw=True)
                else:
                    h_cur, _, v_raw = blk.forward_parallel(h_cur, st, v0=v0, x0=x0)
                if v0 is None:
                    v0 = v_raw

        # Token-category & repetition selectivity averaged over active v0 KDA layers
        token_selectivity: dict[str, Any] = {}
        if all_g_v0_abs:
            mean_gate_per_tok = np.mean(np.stack(all_g_v0_abs, axis=0), axis=0)  # [L]
            tok_strs = [enc.decode([tid]) for tid in tok_ids]
            cats: dict[str, list[float]] = {}
            rep_vals: list[float] = []
            new_vals: list[float] = []

            for i, (tid, tstr) in enumerate(zip(tok_ids, tok_strs)):
                val = float(mean_gate_per_tok[i])
                cat = _classify_token(tstr)
                cats.setdefault(cat, []).append(val)
                # Skip first 32 tokens for repeat check
                if i >= 32:
                    window = tok_ids[max(0, i - 256) : i]
                    if tid in window:
                        rep_vals.append(val)
                    else:
                        new_vals.append(val)

            order = np.argsort(mean_gate_per_tok)
            top_toks = [
                {"tok": repr(tok_strs[int(i)]), "pos": int(i), "g_abs": round(float(mean_gate_per_tok[int(i)]), 4)}
                for i in order[-12:][::-1]
            ]
            bot_toks = [
                {"tok": repr(tok_strs[int(i)]), "pos": int(i), "g_abs": round(float(mean_gate_per_tok[int(i)]), 4)}
                for i in order[:12]
            ]

            token_selectivity = {
                "overall_mean_abs": round(float(mean_gate_per_tok.mean()), 4),
                "overall_tok_std": round(float(mean_gate_per_tok.std()), 4),
                "by_category": {
                    k: {"n": len(v), "mean_abs": round(float(np.mean(v)), 4), "se": round(float(np.std(v, ddof=1) / np.sqrt(len(v))), 4) if len(v) > 1 else 0.0}
                    for k, v in sorted(cats.items())
                },
                "repeat_vs_novel_w256": {
                    "repeated_n": len(rep_vals),
                    "repeated_mean_abs": round(float(np.mean(rep_vals)), 4) if rep_vals else 0.0,
                    "repeated_se": round(float(np.std(rep_vals, ddof=1) / np.sqrt(len(rep_vals))), 4) if len(rep_vals) > 1 else 0.0,
                    "novel_n": len(new_vals),
                    "novel_mean_abs": round(float(np.mean(new_vals)), 4) if new_vals else 0.0,
                    "novel_se": round(float(np.std(new_vals, ddof=1) / np.sqrt(len(new_vals))), 4) if len(new_vals) > 1 else 0.0,
                    "diff_rep_minus_novel": round(float(np.mean(rep_vals) - np.mean(new_vals)), 4) if (rep_vals and new_vals) else 0.0,
                },
                "top_tokens": top_toks,
                "bottom_tokens": bot_toks,
            }

        return {
            "domain": domain,
            "seq_len": L,
            "kda_layers": kda_layer_stats,
            "token_selectivity": token_selectivity,
        }

    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    try:
        rel_ckpt = str(Path(info["ckpt_path"]).resolve().relative_to(REPO_ROOT))
    except ValueError:
        rel_ckpt = str(info["ckpt_path"])
    return {
        "checkpoint": rel_ckpt,
        "sha256": sha256,
        "arch": info["arch"],
        "preset": info["preset"],
        "params": info["params"],
        "logn_mla_layers": logn_layers,
        "code_trace": _trace_sequence(code_ids, "python_code"),
        "eng_trace": _trace_sequence(eng_ids, "english_prose"),
    }


@torch.no_grad()
def _measure_init_beta_gt_1(arch: str, preset: str, overrides: dict[str, Any], code_ids: list[int]) -> float:
    """Measure the actual step-0 fraction of tokens/heads with beta > 1.0 under random init weights."""
    from rung2_gpu.train_cuda import PRESETS, build_arch

    pcfg = dict(PRESETS[preset])
    pcfg["vocab_size"] = 50304
    torch.manual_seed(42)
    m = build_arch(arch, pcfg, seed=42, extra_overrides=overrides).eval()
    x = torch.tensor([code_ids[:512]], dtype=torch.long)
    h_cur = m.tok_emb(x)
    v0 = None
    fracs: list[float] = []
    for blk, bt in zip(m.blocks, m.block_types):
        if bt in ("mla", "attn"):
            h_cur, _ = blk.forward_parallel(h_cur)
        else:
            h_norm = blk.norm1(h_cur)
            b = 2.0 * torch.sigmoid(blk.gates_proj_beta(h_norm))
            fracs.append(float((b > 1.0).float().mean().item()))
            st = blk.init_state(1, x.device)
            if bt == "rnn":
                h_cur, _, v_raw = blk.forward_parallel(h_cur, st, v0=v0, return_v_raw=True)
            else:
                h_cur, _, v_raw = blk.forward_parallel(h_cur, st, v0=v0)
            if v0 is None:
                v0 = v_raw
    return round(float(np.mean(fracs)), 4)


def main() -> None:
    enc = tiktoken.get_encoding("gpt2")
    # Descriptive probe sequences (disclosed explicitly in paper):
    # 1) First 1,536 GPT-2 tokens of this repo's `rung2_gpu/gold_eval.py`
    # 2) First 768 GPT-2 tokens of a hand-written architecture paragraph repeated 4x
    code_txt = (REPO_ROOT / "rung2_gpu" / "gold_eval.py").read_text(encoding="utf-8")[:12000]
    code_ids = enc.encode_ordinary(code_txt)[:1536]
    eng_ids = enc.encode_ordinary(ENGLISH_SAMPLE)[:768]

    targets = [
        ("nexus7_68m_s137", REPO_ROOT / "rung2_gpu" / "stage3_ckpts" / "nexus7_s137_final.pt", "8190d5dcbcd9"),
        ("nexus7_164m", REPO_ROOT / "rung2_gpu" / "stage4_ckpts" / "c2_150m_nexus7_final.pt", "fa773daa0f1c"),
        ("anchor_gdn_68m_s42", REPO_ROOT / "rung2_gpu" / "stage5_ckpts" / "anchor_gdn_s42_final.pt", "83ad9a6d9c3e"),
    ]
    missing = [str(p) for _, p, _ in targets if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Refusing to overwrite mechanism_analysis.json because {len(missing)} checkpoint(s) are missing: {missing}"
        )

    init_beta_gt_1 = {
        "anchor_kda_20m": _measure_init_beta_gt_1(
            "nexus7_kda", "20m",
            {"kda_chunk_size": 16, "logn_ref_len": 1024, "use_householder": True, "use_gated_v0": True, "use_logn_mla": True, "use_novelty": False, "use_x0_skip": False},
            code_ids,
        ),
        "anchor_kda_68m": _measure_init_beta_gt_1(
            "nexus7_kda", "50m",
            {"kda_chunk_size": 16, "logn_ref_len": 1024, "use_householder": True, "use_gated_v0": True, "use_logn_mla": True, "use_novelty": False, "use_x0_skip": False},
            code_ids,
        ),
        "anchor_kda_164m": _measure_init_beta_gt_1(
            "nexus7_kda", "150m",
            {"kda_chunk_size": 16, "logn_ref_len": 1024, "use_householder": True, "use_gated_v0": True, "use_logn_mla": True, "use_novelty": False, "use_x0_skip": False},
            code_ids,
        ),
        "anchor_gdn_68m": _measure_init_beta_gt_1(
            "anchor_gdn", "50m",
            {"kda_chunk_size": 16, "logn_ref_len": 1024, "use_householder": True, "use_gated_v0": True, "use_logn_attn": True},
            code_ids,
        ),
    }

    out: dict[str, Any] = {
        "probe_provenance": {
            "python_code": "first 1,536 GPT-2 tokens of rung2_gpu/gold_eval.py",
            "english_prose": "208-token hand-written architecture paragraph repeated 4x (832 tokens) and truncated to 768 tokens",
            "execution_precision": "CPU FP32 forward pass on bf16-rounded saved checkpoint weights",
        },
        "init_beta_gt_1_frac": init_beta_gt_1,
        "models": {},
    }
    print(f"[analyze] Measured step-0 beta>1.0 fraction: {init_beta_gt_1}", flush=True)
    for key, path, expected_prefix in targets:
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if not actual_sha.startswith(expected_prefix):
            raise ValueError(f"SHA-256 mismatch for {path}: got {actual_sha[:12]}, expected {expected_prefix}")
        ck_meta = torch.load(path, map_location="cpu", weights_only=False)
        if str(ck_meta.get("preset", "")) == "dryrun":
            raise ValueError(f"Refusing to analyze dryrun checkpoint: {path}")
        print(f"[analyze] Inspecting {key} ({path.name}, sha256={actual_sha[:12]})...", flush=True)
        res = inspect_nexus7_checkpoint(path, code_ids, eng_ids, enc)
        out["models"][key] = res

        ct = res["code_trace"]
        et = res["eng_trace"]
        b_gt1 = [l["beta_gt_1_frac"] for l in ct["kda_layers"]]
        v0_c = [l["g_v0_abs_mean"] for l in ct["kda_layers"] if l.get("v0_active")]
        v0_e = [l["g_v0_abs_mean"] for l in et["kda_layers"] if l.get("v0_active")]
        stds_c = [l["g_v0_tok_std"] for l in ct["kda_layers"] if l.get("v0_active")]
        bias_c = [l["g_v0_bias_abs_mean"] for l in ct["kda_layers"] if l.get("v0_active")]
        logn_all = [h for l in res["logn_mla_layers"] for h in l["heads"]]
        print(
            f"  sha256={res['sha256'][:12]} params={res['params']:,} | beta>1 mean={np.mean(b_gt1)*100:.1f}% (max {np.max(b_gt1)*100:.1f}%) | "
            f"|g_v0| code={np.mean(v0_c):.3f} eng={np.mean(v0_e):.3f} tok_std=[{min(stds_c):.3f},{max(stds_c):.3f}] bias=[{min(bias_c):.3f},{max(bias_c):.3f}] | "
            f"logn=[{min(logn_all):.3f}, {max(logn_all):.3f}] mean={np.mean(logn_all):.3f}",
            flush=True,
        )
        sel = ct["token_selectivity"]
        if sel:
            print("  code categories:", {k: (v["n"], v["mean_abs"], v["se"]) for k, v in sel["by_category"].items()}, flush=True)
            print("  code repeat vs novel:", sel["repeat_vs_novel_w256"], flush=True)
            print("  eng  repeat vs novel:", et["token_selectivity"]["repeat_vs_novel_w256"], flush=True)

    out_path = REPO_ROOT / "paper" / "mechanism_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[analyze] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
