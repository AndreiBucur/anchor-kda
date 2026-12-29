"""Training-free Sliding-Window Linear Attention (SWLA) + Fixed Log-N NIAH experiment.

Implements the chunked SWLA approximation of Liu, He, & Qiu (arXiv:2610.10114, Sec. 6.2)
for frozen 3:1 KDA--NoPE MLA hybrids without retraining or custom kernels:
  - In each KDA layer, computes `q, k, v, alpha, beta` across the full sequence (preserving
    the 4-tap conv and `v_0` residual), then runs `fast_chunkwise_kda` from zero state on
    overlapping windows `[0, W), [S, S+W), [2S, 2S+W), ...` (default `W=1024=L_ref`,
    `S=256`, matching Liu et al.'s 4:1 window:stride ratio), keeping `[0, W)` from window 0
    and the final `S` tokens from each subsequent window.
  - In each sparse NoPE MLA layer, keeps full global causal attention over all `L` tokens,
    optionally applying fixed Log-N scaling `max(1, log(t+1)/log(L_ref+1))` (`ssmax_1.0`).

Compares 4 inference-only conditions on `gold_eval.build_niah_cases` (1K--16K):
  1. `native`          : unmodified checkpoint
  2. `fixed_logn`      : global KDA + fixed Log-N on MLA
  3. `swla_only`       : SWLA (W=1024, S=256) on KDA + native MLA
  4. `swla_fixed_logn` : SWLA (W=1024, S=256) on KDA + fixed Log-N on MLA (EME)

Usage (on Colab, RunPod, or local machine with sufficient RAM):
    python3 -m paper.swla_niah --device cuda --dtype bf16 --n-cases 90
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from anchor_kda.ops import fast_causal_conv4
from anchor_kda.kda import fast_chunkwise_kda
from experiments.checkpoint import _load_checkpoint_model
from experiments.gold_eval import build_niah_cases

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"
OUT_PATH = PAPER / "swla_niah.json"

CHECKPOINTS = {
    "kimi_68m_s137": (
        "rung2_gpu/stage3_ckpts/kimi_kda_s137_final.pt",
        "df11a74ae5566d1cc757f1661b7d5c72aa66556ce6b4cd7f333997959e0c132f",
    ),
    "anchor_68m_s137": (
        "rung2_gpu/stage3_ckpts/nexus7_s137_final.pt",
        "8190d5dcbcd9963b34e73b32df093a7416ab144e42e94fbb8e149747d2fecf44",
    ),
    "kimi_164m_s42": (
        "rung2_gpu/stage4_ckpts/c1_150m_kimi_final.pt",
        "d9b29ac799698663b0a158e1cac5a1ebb22c0f33de3ba7a0bedc7e08291cb009",
    ),
    "anchor_164m_s42": (
        "rung2_gpu/stage4_ckpts/c2_150m_nexus7_final.pt",
        "fa773daa0f1c3ce29cc0692a35203434cda8e4a1ac93bb05d5e604c21e11afa3",
    ),
}


def swla_chunkwise_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int,
    window_size: int = 1024,
    stride: int = 256,
    max_win_batch: int = 16,
) -> torch.Tensor:
    """Chunked Sliding-Window Linear Attention (Liu et al., arXiv:2610.10114 Sec. 6.2).

    Exact identity with `fast_chunkwise_kda` whenever `L <= window_size`, and strictly
    causal for all `L > window_size`. Batches full-width sliding windows into parallel
    `fast_chunkwise_kda` calls (exact mathematical equivalence since every window starts
    from zero state `S0=0`).
    """
    B, H, L, d_k = q.shape
    d_v = v.size(-1)
    if not (0 < stride <= window_size):
        raise ValueError('Check failed: 0 < stride <= window_size')
    if L <= window_size:
        S0 = torch.zeros(B, H, d_k, d_v, device=q.device, dtype=v.dtype)
        o, _ = fast_chunkwise_kda(q, k, v, alpha, beta, S0, chunk_size=chunk_size)
        return o

    # All full-width windows [start, start + window_size) for start = 0, stride, 2*stride, ...
    n_full = 1 + (L - window_size) // stride
    # unfold gives [B, H, n_full, d, window_size] -> permute to [B, n_full, H, window_size, d]
    q_u = q.unfold(2, window_size, stride).permute(0, 2, 1, 4, 3)
    k_u = k.unfold(2, window_size, stride).permute(0, 2, 1, 4, 3)
    v_u = v.unfold(2, window_size, stride).permute(0, 2, 1, 4, 3)
    a_u = alpha.unfold(2, window_size, stride).permute(0, 2, 1, 4, 3)
    b_u = beta.unfold(2, window_size, stride).permute(0, 2, 1, 3)

    pieces: list[torch.Tensor] = []
    step_w = max(1, max_win_batch // max(1, B))
    for w0 in range(0, n_full, step_w):
        w1 = min(n_full, w0 + step_w)
        nw = w1 - w0
        S0 = torch.zeros(B * nw, H, d_k, d_v, device=q.device, dtype=v.dtype)
        ow, _ = fast_chunkwise_kda(
            q_u[:, w0:w1].reshape(B * nw, H, window_size, d_k).contiguous(),
            k_u[:, w0:w1].reshape(B * nw, H, window_size, d_k).contiguous(),
            v_u[:, w0:w1].reshape(B * nw, H, window_size, d_v).contiguous(),
            a_u[:, w0:w1].reshape(B * nw, H, window_size, d_k).contiguous(),
            b_u[:, w0:w1].reshape(B * nw, H, window_size).contiguous(),
            S0,
            chunk_size=chunk_size,
        )
        ow = ow.view(B, nw, H, window_size, d_v)
        for j in range(nw):
            if w0 + j == 0:
                pieces.append(ow[:, j])
            else:
                pieces.append(ow[:, j, :, -stride:])

    prev_end = window_size + (n_full - 1) * stride
    if prev_end < L:
        start = n_full * stride
        S0_rem = torch.zeros(B, H, d_k, d_v, device=q.device, dtype=v.dtype)
        ow, _ = fast_chunkwise_kda(
            q[:, :, start:L],
            k[:, :, start:L],
            v[:, :, start:L],
            alpha[:, :, start:L],
            beta[:, :, start:L],
            S0_rem,
            chunk_size=chunk_size,
        )
        pieces.append(ow[:, :, prev_end - start :])

    out = torch.cat(pieces, dim=2)
    if not (out.size(2) == L):
        raise ValueError('Check failed: out.size(2) == L')
    return out


@torch.no_grad()
def forward_swla_mla(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    *,
    use_swla: bool = False,
    window_size: int = 1024,
    stride: int = 256,
    logn_mode: str = "native",
    logn_ref_len: int = 1024,
) -> torch.Tensor:
    """Forward pass supporting optional SWLA on KDA layers and fixed Log-N on MLA layers."""
    if logn_mode not in {"native", "ssmax_1.0"}:
        raise ValueError(f"Unknown logn_mode: {logn_mode!r}")

    B, L = tokens.shape
    device = tokens.device
    x = model.tok_emb(tokens)
    x0 = x
    v0: torch.Tensor | None = None
    ref_log = math.log(float(logn_ref_len) + 1.0)

    for bt, blk in zip(model.block_types, model.blocks):
        if bt == "mla":
            if getattr(blk, "use_x0_skip", False):
                x = x + blk.x0_scale.to(x.dtype) * x0
            h = blk.norm1(x)
            H, dh = blk.n_heads, blk.d_head
            q = blk.q_norm(blk.w_q(h).view(B, L, H, dh)).transpose(1, 2)
            if logn_mode == "ssmax_1.0":
                pos = torch.arange(1, L + 1, device=device, dtype=torch.float32).view(1, 1, L, 1)
                scale = (torch.log(pos + 1.0) / ref_log).clamp(min=1.0).to(q.dtype)
                q = q * scale
            elif getattr(blk, "use_logn_mla", False) or getattr(blk, "fixed_logn", False):
                pos = torch.arange(1, L + 1, device=device, dtype=torch.float32).view(1, 1, L, 1)
                q = blk._apply_logn(q, pos)

            c_kv = blk.norm_kv(blk.w_dkv(h))
            k = blk.k_norm(blk.w_uk(c_kv).view(B, L, H, dh)).transpose(1, 2)
            v = blk.w_uv(c_kv).view(B, L, H, dh).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            o = o.transpose(1, 2).contiguous().view(B, L, blk.d_model)
            if getattr(blk, "use_output_gate", False):
                o = o * torch.sigmoid(blk.g_out(h))
            x = x + blk.out_proj(o)
            h2 = blk.norm2(x)
            x = x + blk.w_down(F.silu(blk.w_gate(h2)) * blk.w_up(h2))
            continue

        if getattr(blk, "use_novelty", False) or getattr(blk, "use_novelty_alpha", False):
            raise ValueError("SWLA evaluation does not support novelty modulation")
        # KDA layer (supports both KimiKDABlock and NEXUS7KDABlock)
        H = blk.n_heads
        if getattr(blk, "use_x0_skip", False):
            x = x + blk.x0_scale.to(x.dtype) * x0
        h = blk.norm1(x)
        qkv_raw = blk.qkv_proj(h)
        conv_buf = torch.zeros(B, 2 * blk.k_total + blk.v_total, 3, device=device, dtype=qkv_raw.dtype)
        qkv, _ = fast_causal_conv4(qkv_raw, conv_buf, blk.conv_w, blk.conv_b)
        q, k, v_raw = torch.split(qkv, [blk.k_total, blk.k_total, blk.v_total], dim=-1)
        q = F.normalize(q.view(B, L, H, blk.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        k = F.normalize(k.view(B, L, H, blk.d_k), dim=-1, eps=1e-6).transpose(1, 2)
        v_raw = v_raw.view(B, L, H, blk.d_v).transpose(1, 2)

        if v0 is None:
            v0 = v_raw
            v = v_raw
        elif getattr(blk, "use_gated_v0", False):
            g_v0 = blk.value_gate(h).transpose(1, 2).unsqueeze(-1).to(v_raw.dtype)
            if getattr(blk, "gate_kind", "signed") == "convex":
                v = v_raw + g_v0 * (v0 - v_raw)
            else:
                v = v_raw + g_v0 * v0
        else:
            v = v_raw

        alpha_logit = blk.gates_proj_a_up(F.silu(blk.gates_proj_a_down(h))).view(B, L, H, blk.d_k).transpose(1, 2)
        beta_logit = blk.gates_proj_beta(h).transpose(1, 2)
        alpha = torch.sigmoid(alpha_logit)
        beta = (2.0 * torch.sigmoid(beta_logit)) if getattr(blk, "use_householder", False) else torch.sigmoid(beta_logit)

        if use_swla:
            o = swla_chunkwise_kda(
                q, k, v, alpha, beta, chunk_size=blk.chunk_size, window_size=window_size, stride=stride
            )
        else:
            S0 = torch.zeros(B, H, blk.d_k, blk.d_v, device=device, dtype=v.dtype)
            o, _ = fast_chunkwise_kda(q, k, v, alpha, beta, S0, chunk_size=blk.chunk_size)

        o = blk.head_norm(o).transpose(1, 2).contiguous().view(B, L, blk.v_total) * torch.sigmoid(blk.g_out(h))
        x = x + blk.out_proj(o)
        h2 = blk.norm2(x)
        x = x + blk.w_down(F.silu(blk.w_gate(h2)) * blk.w_up(h2))

    return model.lm_head(model.norm_f(x))


@torch.no_grad()
def eval_niah_condition(
    model: torch.nn.Module,
    vocab_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    eval_lens: Sequence[int],
    n_cases: int,
    use_swla: bool,
    window_size: int,
    stride: int,
    logn_mode: str,
    overwrite: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    out: dict[str, Any] = {}
    for L in eval_lens:
        cases = build_niah_cases(vocab_size, seq_len=L, n_cases=n_cases, overwrite=overwrite, seed=seed)
        hits = 0
        nlls: list[float] = []
        depth_hits: dict[str, list[int]] = {}
        # Group cases by exact prompt length so batching introduces zero padding artifacts
        by_len: dict[int, list[Any]] = {}
        for c in cases:
            by_len.setdefault(len(c.prompt_ids), []).append(c)
        bs = 15 if L <= 1024 else (6 if L <= 4096 else (3 if L <= 8192 else 2))
        if device.type == "cpu":
            bs = min(bs, 4)
        for group in by_len.values():
            for i in range(0, len(group), bs):
                batch_cases = group[i : i + bs]
                x = torch.tensor([c.prompt_ids for c in batch_cases], dtype=torch.long, device=device)
                with amp_ctx:
                    lg = forward_swla_mla(
                        model,
                        x,
                        use_swla=use_swla,
                        window_size=window_size,
                        stride=stride,
                        logn_mode=logn_mode,
                    )
                last_batch = lg[:, -1].float()
                logp_batch = F.log_softmax(last_batch, dim=-1)
                preds = last_batch.argmax(dim=-1).tolist()
                for bi, c in enumerate(batch_cases):
                    hit = int(preds[bi] == c.target_id)
                    hits += hit
                    nlls.append(float(-logp_batch[bi, c.target_id].item()))
                    depth_hits.setdefault(f"d{int(round(c.depth * 100)):02d}", []).append(hit)
                del x, lg, last_batch, logp_batch
        n = max(1, len(cases))
        acc = hits / n
        nll_arr = np.asarray(nlls, dtype=np.float64)
        out[str(L)] = {
            "n_cases": n,
            "exact_acc": round(acc, 4),
            "exact_acc_se": round(math.sqrt(max(acc * (1.0 - acc), 0.0) / n), 4),
            "target_nll": round(float(nll_arr.mean()), 4),
            "target_nll_se": round(float(nll_arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 4),
            "by_depth_acc": {k: round(sum(v) / len(v), 3) for k, v in sorted(depth_hits.items())},
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate training-free SWLA + fixed Log-N on NIAH.")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--dtype", default="bf16", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--n-cases", type=int, default=90)
    parser.add_argument("--lens", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--models", nargs="+", default=["anchor_68m_s137", "kimi_68m_s137"])
    parser.add_argument("--ckpt-root",type=Path,default=REPO,help="Root of the historical checkpoint tree")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    amp_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    conditions = [
        ("native", False, "native"),
        ("fixed_logn", False, "ssmax_1.0"),
        ("swla_only", True, "native"),
        ("swla_fixed_logn", True, "ssmax_1.0"),
    ]

    report: dict[str, Any] = {
        "meta": {
            "device": str(device),
            "dtype": args.dtype,
            "n_cases": args.n_cases,
            "eval_lens": list(args.lens),
            "window_size": args.window,
            "stride": args.stride,
        },
        "models": {},
    }

    for key in args.models:
        rel, expected_sha = CHECKPOINTS[key]
        ckpt_path = args.ckpt_root / rel
        with ckpt_path.open("rb") as f:
            actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
        if not (actual_sha == expected_sha):
            raise ValueError(f"SHA-256 mismatch for {key}: {actual_sha}")
        model, _ = _load_checkpoint_model(ckpt_path, device)
        model.eval()
        m_out: dict[str, Any] = {"sha256": actual_sha, "conditions": {}}
        for cname, use_swla, logn_mode in conditions:
            print(f"[swla_niah] {key} :: {cname}", flush=True)
            m_out["conditions"][cname] = eval_niah_condition(
                model,
                vocab_size=50304,
                device=device,
                amp_dtype=amp_dtype,
                eval_lens=args.lens,
                n_cases=args.n_cases,
                use_swla=use_swla,
                window_size=args.window,
                stride=args.stride,
                logn_mode=logn_mode,
            )
        report["models"][key] = m_out
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {args.out}")


if __name__ == "__main__":
    main()
