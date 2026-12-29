"""Tier A (CUDA/MPS/CPU) Causal, Identical-Target, Entropy & Full-LAMBADA Suite (`paper/tier_a_causal_suite.py`).

Runs strictly on the intact, SHA-256-verified checkpoints currently on disk:
  - 68M s137 pair : `kimi_kda_s137_final.pt` (`df11a74ae556`) vs `nexus7_s137_final.pt` (`8190d5dcbcd9`)
  - 164M s42 pair : `c1_150m_kimi_final.pt`  (`d9b29ac79969`) vs `c2_150m_nexus7_final.pt` (`fa773daa0f1c`)
  - 68M GDN       : `anchor_gdn_s42_final.pt` (`83ad9a6d9c3e`)

Sub-experiments (all saved with per-span / per-item raw arrays to `paper/tier_a_results.json`):
  - A1: Identical-Target Context Evaluation (1K, 4K, 8K, 16K on the EXACT SAME final 512 tokens)
        with exact per-span UTF-8 byte bpb, context gain Δ(L), and difference-in-differences D(L) + bootstrap CI.
  - A3: Decisive Inference-Time Log-N / SSMax Intervention on unmodified Kimi-KDA baselines (no retraining!).
  - A2: Multi-condition Causal Intervention Matrix (disable v0, mean/RMS constant v0, delayed, past-only and donor gates,
        disable Log-N, init Log-N 0.5, layer-mean Log-N, cap beta<=1, joint disable v0+Log-N).
  - A4: Direct FP32 Attention Entropy H_h(t), N_eff=exp(H), H/log(t), top-1/top-16/remote mass (full vs α=0).
  - A5: v0 Vector Geometry (||g*v0||/||v_raw||, cos(v_raw, v0), signed saturation).
  - A6: Full LAMBADA-OpenAI Test Split (all 5,153 items) with exact McNemar test & paired bootstrap 95% CI.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from rung15.fast_ops import fast_causal_conv4
from rung15.sota_2026_models import fast_chunkwise_kda
from rung2_gpu.eval_suite import _load_checkpoint_model
from rung2_gpu.peer_models import gdn_chunk

HOLDOUT_CACHE = REPO_ROOT / "rung1" / "cache" / "tier_a_holdout.json"
OUT_JSON = REPO_ROOT / "paper" / "tier_a_results.json"

VERIFIED_CKPTS: dict[str, tuple[Path, str]] = {
    "kimi_68m_s137": (REPO_ROOT / "rung2_gpu" / "stage3_ckpts" / "kimi_kda_s137_final.pt", "df11a74ae5566d1cc757f1661b7d5c72aa66556ce6b4cd7f333997959e0c132f"),
    "anchor_68m_s137": (REPO_ROOT / "rung2_gpu" / "stage3_ckpts" / "nexus7_s137_final.pt", "8190d5dcbcd9963b34e73b32df093a7416ab144e42e94fbb8e149747d2fecf44"),
    "kimi_164m_s42": (REPO_ROOT / "rung2_gpu" / "stage4_ckpts" / "c1_150m_kimi_final.pt", "d9b29ac799698663b0a158e1cac5a1ebb22c0f33de3ba7a0bedc7e08291cb009"),
    "anchor_164m_s42": (REPO_ROOT / "rung2_gpu" / "stage4_ckpts" / "c2_150m_nexus7_final.pt", "fa773daa0f1c3ce29cc0692a35203434cda8e4a1ac93bb05d5e604c21e11afa3"),
    "anchor_gdn_68m_s42": (REPO_ROOT / "rung2_gpu" / "stage5_ckpts" / "anchor_gdn_s42_final.pt", "83ad9a6d9c3e2109867fedb2d682bc7f086af2d3648189ae3d1aa9df5a055279"),
}


def _is_val_hash(key: str) -> bool:
    return (int(hashlib.md5(key.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % 20) == 0


def _pick_device(req: str = "auto") -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _clear_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _load_verified_model(key: str, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    path, prefix = VERIFIED_CKPTS[key]
    if not path.exists():
        raise FileNotFoundError(f"Missing verified checkpoint {path}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if not sha.startswith(prefix):
        raise ValueError(f"SHA-256 mismatch for {path}: got {sha[:12]}, expected {prefix}")
    model, info = _load_checkpoint_model(path, device)
    model.eval()
    for blk in model.blocks:
        if hasattr(blk, "chunk_size"):
            blk.chunk_size = min(int(blk.chunk_size), 16)
    info["sha256"] = sha
    return model, info


def _paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and studentized t-statistic on diff = a - b."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean_d = float(diff.mean())
    se_d = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    t_stat = mean_d / se_d if se_d > 1e-12 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_diff": round(mean_d, 5),
        "se": round(se_d, 5),
        "t_stat": round(t_stat, 2),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "a_beats_b_frac": round(float((diff < 0).mean()), 4),
    }


# ---------------------------------------------------------------------------
# Blockwise Exact Causal Attention (0.12 GiB peak VRAM at L=16384 on MPS!)
# ---------------------------------------------------------------------------
def _chunked_causal_sdpa(
    q: torch.Tensor,  # [B, H, L, dh]
    k: torch.Tensor,  # [B, H, L, dh]
    v: torch.Tensor,  # [B, H, L, dh]
    q_block: int = 256,
    k_block: int = 1024,
    entropy_positions: Optional[list[int]] = None,
) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
    """Exact online-softmax causal attention with FIXED (q_block, k_block) shapes.

    Avoids MPSGraph's per-shape compiled-graph cache blowup (which otherwise holds >7 GiB
    across 64 variable-length SDPA slices at L=16384), keeping peak MPS memory <0.6 GiB
    even on 164M models at L=16384 with exact FP32 accumulation.
    """
    if q.is_cuda and not entropy_positions:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True), None
    B, H, L, dh = q.shape
    scale = 1.0 / math.sqrt(dh)
    out = torch.empty((B, H, L, dh), device=q.device, dtype=q.dtype)
    ent_records: dict[int, dict[str, Any]] = {}
    pos_set = set(entropy_positions) if entropy_positions else set()

    # Pre-pad K, V to a multiple of k_block so EVERY matmul uses ONE fixed MPSGraph shape!
    pad_k = (-L) % k_block
    if pad_k:
        k_pad = F.pad(k, (0, 0, 0, pad_k))
        v_pad = F.pad(v, (0, 0, 0, pad_k))
    else:
        k_pad, v_pad = k, v

    for q0 in range(0, L, q_block):
        q1 = min(L, q0 + q_block)
        Q = q1 - q0
        qb = q[:, :, q0:q1, :].float()  # [B, H, Q, dh]

        # Exact FP32 entropy / attention mass diagnostics at requested positions
        want_in_blk = [p for p in pos_set if q0 <= p < q1]
        if want_in_blk:
            for p in want_in_blk:
                qi = q[:, :, p : p + 1, :].float()
                ki = k[:, :, : p + 1, :].float()
                scores = torch.matmul(qi, ki.transpose(-2, -1)) * scale
                probs = F.softmax(scores, dim=-1)[0, :, 0, :]
                H_h = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                neff_h = torch.exp(H_h)
                top1_h = probs.max(dim=-1).values
                k16 = min(16, p + 1)
                top16_h = probs.topk(k16, dim=-1).values.sum(dim=-1)
                remote_h = probs[:, : max(0, p + 1 - 1024)].sum(dim=-1) if p >= 1024 else torch.zeros_like(top1_h)
                ent_records[p] = {
                    "entropy_per_head": [round(float(x), 4) for x in H_h.cpu().tolist()],
                    "neff_per_head": [round(float(x), 2) for x in neff_h.cpu().tolist()],
                    "norm_entropy_mean": round(float((H_h / math.log(p + 1)).mean().item()), 4) if p > 0 else 0.0,
                    "top1_mass_mean": round(float(top1_h.mean().item()), 4),
                    "top16_mass_mean": round(float(top16_h.mean().item()), 4),
                    "remote_gt1k_mass_mean": round(float(remote_h.mean().item()), 4),
                }

        # Online-softmax accumulation over fixed-size key blocks k0..k0+k_block
        m_i = torch.full((B, H, Q, 1), float("-inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((B, H, Q, 1), device=q.device, dtype=torch.float32)
        acc = torch.zeros((B, H, Q, dh), device=q.device, dtype=torch.float32)

        q_idx = torch.arange(q0, q1, device=q.device).unsqueeze(1)
        for k0 in range(0, q1, k_block):
            k1 = k0 + k_block
            kb = k_pad[:, :, k0:k1, :].float()
            vb = v_pad[:, :, k0:k1, :].float()
            scores = torch.matmul(qb, kb.transpose(-2, -1)) * scale  # FIXED shape [B, H, Q, k_block]!
            if k1 > q0:
                k_idx = torch.arange(k0, k1, device=q.device).unsqueeze(0)
                scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
            m_blk = scores.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_blk)
            alpha_prev = torch.exp(m_i - m_new)
            p_blk = torch.exp(scores - m_new)
            l_i = l_i * alpha_prev + p_blk.sum(dim=-1, keepdim=True)
            acc = acc * alpha_prev + torch.matmul(p_blk, vb)
            m_i = m_new

        out[:, :, q0:q1, :] = (acc / l_i).to(q.dtype)

    return out, (ent_records if entropy_positions else None)


# ---------------------------------------------------------------------------
# Unified Instrumented Forward (Supports KimiKDA, AnchorKDA, QwenGDN, AnchorGDN)
# ---------------------------------------------------------------------------
def _past_gates(g: torch.Tensor, mode: str, seed: int) -> torch.Tensor:
    """Zero-fill unavailable history. Sampling uses only earlier indices."""
    length = g.shape[2]
    t = torch.arange(length)
    if mode == "past32":
        rng = torch.Generator().manual_seed(seed)
        lag = 1 + (torch.rand(length, generator=rng) * t.clamp(max=32)).long()
    else:
        lag = {"delay1": 1, "delay8": 8, "delay32": 32}[mode]
    idx = (t - lag).to(g.device)
    return g.index_select(2, idx.clamp_min(0)).masked_fill((idx < 0)[None, None, :, None], 0)


def _slope_mask(model, seed=2026):
    """Match the number of negative slopes per layer with random nonnegative heads."""
    rng = torch.Generator().manual_seed(seed)
    masks = {}
    for li, block in enumerate(model.blocks):
        if not hasattr(block, "logn_alpha"):
            continue
        a = block.logn_alpha.detach().cpu().flatten()
        pool = torch.where(a >= 0)[0]
        n = int((a < 0).sum())
        if len(pool) < n:
            raise ValueError("Insufficient nonnegative heads")
        chosen = pool[torch.randperm(len(pool), generator=rng)[:n]]
        mask = torch.zeros_like(a, dtype=torch.bool)
        mask[chosen] = True
        masks[li] = mask.view_as(block.logn_alpha)
    return masks


@torch.no_grad()
def forward_instrumented(
    model: torch.nn.Module,
    tokens: torch.Tensor,  # [1, L]
    *,
    v0_mode: str = "normal",          # normal | zero | const_mean | const_rms | past32
    v0_cal: Optional[dict[int, dict[str, torch.Tensor]]] = None,
    logn_mode: str = "normal",        # normal | zero | fixed_0.5 | fixed_1.0 | layer_mean | sqrt_extrap | ssmax_0.5 | ssmax_1.0 | transplant
    logn_transplant: Optional[dict[int, torch.Tensor]] = None,
    cap_beta_1: bool = False,
    logn_ref_len: int = 1024,
    entropy_positions: Optional[list[int]] = None,
    collect_v0_geom: bool = False,
    collect_v0_cal: bool = False,
    q_block: int = 256,
    control_seed: int = 2026,
    slope_mask: Optional[dict[int, torch.Tensor]] = None,
    last_k_logits: Optional[int] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact instrumented forward pass supporting all Tier A causal & inference-time interventions."""
    B, L = tokens.shape
    device = tokens.device
    x = model.tok_emb(tokens)
    x0 = x
    v0: Optional[torch.Tensor] = None
    ref_log = math.log(float(logn_ref_len) + 1.0)
    pos = torch.arange(1, L + 1, device=device, dtype=torch.float32).view(1, 1, L, 1)
    ratio = torch.log(pos + 1.0) / ref_log - 1.0

    diag: dict[str, Any] = {"entropy": {}, "v0_geom": {}, "v0_cal_raw": {}}

    for li, (blk, bt) in enumerate(zip(model.blocks, model.block_types)):
        if bt in ("mla", "attn"):
            if getattr(blk, "use_x0_skip", False):
                x = x + blk.x0_scale.to(x.dtype) * x0
            h = blk.norm1(x)
            H = blk.n_heads
            dh = blk.d_head
            D = x.size(-1)

            if bt == "mla":
                q = blk.q_norm(blk.w_q(h).view(B, L, H, dh)).transpose(1, 2)
                c_kv = blk.norm_kv(blk.w_dkv(h))
                k = blk.k_norm(blk.w_uk(c_kv).view(B, L, H, dh)).transpose(1, 2)
                v = blk.w_uv(c_kv).view(B, L, H, dh).transpose(1, 2)
            else:
                q, k, v = blk._qkv(h)

            # Query scaling intervention (supports both trained Log-N models and unmodified baselines!)
            has_logn = hasattr(blk, "logn_alpha")
            if logn_mode == "normal":
                if has_logn:
                    scale_q = (1.0 + blk.logn_alpha.to(q.dtype) * ratio.to(q.dtype)).clamp(0.5, 2.5)
                    q = q * scale_q
            elif logn_mode in ("clip_neg", "neg_one", "random_one", "extrap_one"):
                a = blk.logn_alpha.to(q.dtype)
                if logn_mode == "clip_neg":
                    a = a.clamp_min(0)
                elif logn_mode == "neg_one":
                    a = torch.where(a < 0, 1., a)
                elif logn_mode == "random_one":
                    assert slope_mask is not None
                    a = torch.where(slope_mask[li].to(device), 1., a)
                else:
                    a = torch.where(pos > logn_ref_len, 1., a)
                q = q * (1.0 + a * ratio.to(q.dtype)).clamp(0.5, 2.5)
            elif logn_mode == "zero":
                pass  # unscaled NoPE
            elif logn_mode == "fixed_0.5":
                scale_q = (1.0 + 0.5 * ratio.to(q.dtype)).clamp(0.5, 2.5)
                q = q * scale_q
            elif logn_mode == "fixed_1.0":
                scale_q = (1.0 + 1.0 * ratio.to(q.dtype)).clamp(0.5, 2.5)
                q = q * scale_q
            elif logn_mode == "sqrt_extrap":
                # Exact sqrt(log(t+1)/log(L_ref+1)) ONLY for t > L_ref, 1.0 for t <= L_ref
                r_pos = (torch.log(pos + 1.0) / ref_log).clamp(min=1.0)
                q = q * torch.sqrt(r_pos).to(q.dtype)
            elif logn_mode == "ssmax_0.5":
                r_pos = (torch.log(pos + 1.0) / ref_log).clamp(min=1.0)
                q = q * (1.0 + 0.5 * (r_pos - 1.0)).to(q.dtype)
            elif logn_mode == "ssmax_1.0":
                r_pos = (torch.log(pos + 1.0) / ref_log).clamp(min=1.0)
                q = q * r_pos.to(q.dtype)
            elif logn_mode == "layer_mean":
                if has_logn:
                    a_mean = blk.logn_alpha.detach().mean()
                    scale_q = (1.0 + a_mean.to(q.dtype) * ratio.to(q.dtype)).clamp(0.5, 2.5)
                    q = q * scale_q
            elif logn_mode == "transplant":
                if logn_transplant is not None and li in logn_transplant:
                    a_t = logn_transplant[li].to(device=q.device, dtype=q.dtype)
                    scale_q = (1.0 + a_t * ratio.to(q.dtype)).clamp(0.5, 2.5)
                    q = q * scale_q
            else:
                raise ValueError(f"Unknown logn_mode: {logn_mode}")

            o, ent_rec = _chunked_causal_sdpa(q, k, v, q_block=q_block, entropy_positions=entropy_positions)
            if ent_rec is not None:
                diag["entropy"][str(li)] = ent_rec
            o = o.transpose(1, 2).contiguous().view(B, L, D)
            if getattr(blk, "use_output_gate", False):
                o = o * torch.sigmoid(blk.g_out(h))
            x = x + blk.out_proj(o)
            del q, k, v, o
            h2 = blk.norm2(x)
            x = x + blk.w_down(F.silu(blk.w_gate(h2)) * blk.w_up(h2))
            del h, h2
            if L >= 8192 and device.type == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()

        else:
            # Recurrent block: KimiKDABlock / NEXUS7KDABlock (`bt=="kda"`) or QwenGDNBlock (`bt=="rnn"`)
            if getattr(blk, "use_x0_skip", False):
                x = x + blk.x0_scale.to(x.dtype) * x0
            h = blk.norm1(x)
            H = blk.n_heads
            qkv_raw = blk.qkv_proj(h)
            conv_buf = torch.zeros(B, 2 * blk.k_total + blk.v_total, 3, device=device, dtype=qkv_raw.dtype)
            qkv, _ = fast_causal_conv4(qkv_raw, conv_buf, blk.conv_w, blk.conv_b)
            q, k, v_raw_flat = torch.split(qkv, [blk.k_total, blk.k_total, blk.v_total], dim=-1)
            q = F.normalize(q.view(B, L, H, blk.d_k), dim=-1, eps=1e-6).transpose(1, 2)
            k = F.normalize(k.view(B, L, H, blk.d_k), dim=-1, eps=1e-6).transpose(1, 2)
            v_raw = v_raw_flat.view(B, L, H, blk.d_v).transpose(1, 2)

            if getattr(blk, "use_gated_v0", False) and v0 is not None:
                gates = blk.value_gate(h) if hasattr(blk, "value_gate") else torch.tanh(blk.gates_proj_v0(h))
                g_true = gates.transpose(1, 2).unsqueeze(-1)  # [B, H, L, 1]
                if collect_v0_cal:
                    g_f = g_true[0, :, :, 0].float().cpu()  # [H, L]
                    diag["v0_cal_raw"][li] = g_f
                if collect_v0_geom:
                    g_f = g_true[0, :, :, 0].float()
                    gv0 = g_true.to(v_raw.dtype) * v0
                    norm_gv0 = gv0.float().norm(dim=-1).mean().item()
                    norm_vraw = v_raw.float().norm(dim=-1).mean().item()
                    cos_v = F.cosine_similarity(v_raw.float(), v0.float(), dim=-1).mean().item()
                    raw = v_raw.float()
                    energy = raw.square().sum().clamp_min(1e-12)
                    diag["v0_geom"][str(li)] = {
                        "cross_term": float((2 * raw * gv0.float()).sum() / energy),
                        "injection_energy": float(gv0.float().square().sum() / energy),
                        "energy_ratio": float((raw + gv0.float()).square().sum() / energy),
                        "norm_ratio_gv0_over_vraw": round(norm_gv0 / max(norm_vraw, 1e-8), 4),
                        "cos_vraw_v0": round(cos_v, 4),
                        "frac_pos": round(float((g_f > 0).float().mean().item()), 4),
                        "frac_sat_gt_095": round(float((g_f.abs() > 0.95).float().mean().item()), 4),
                        "signed_mean": round(float(g_f.mean().item()), 4),
                        "abs_mean": round(float(g_f.abs().mean().item()), 4),
                    }

                if v0_mode == "normal":
                    g_use = g_true.to(v_raw.dtype)
                elif v0_mode == "zero":
                    g_use = torch.zeros_like(g_true, dtype=v_raw.dtype)
                elif v0_mode == "const_mean":
                    assert v0_cal is not None and li in v0_cal
                    g_use = v0_cal[li]["mean"].to(device=device, dtype=v_raw.dtype).view(1, H, 1, 1)
                elif v0_mode == "const_rms":
                    assert v0_cal is not None and li in v0_cal
                    g_use = v0_cal[li]["signed_rms"].to(device=device, dtype=v_raw.dtype).view(1, H, 1, 1)
                elif v0_mode in ("past32", "delay1", "delay8", "delay32"):
                    g_use = _past_gates(g_true, v0_mode, control_seed + li).to(v_raw.dtype)
                elif v0_mode == "donor":
                    assert v0_cal is not None
                    g_use = v0_cal[li]["donor"][:, -L:].to(v_raw)[None, :, :, None]
                else:
                    raise ValueError(f"Unknown v0_mode: {v0_mode}")
                v = v_raw + g_use * v0
            else:
                v = v_raw

            S = torch.zeros(B, H, blk.d_k, blk.d_v, device=device, dtype=v.dtype)
            seg_len = 2048
            if bt == "rnn":
                g_log = blk._log_decay(h).transpose(1, 2)
                beta_raw = torch.sigmoid(blk.gates_proj_beta(h)).transpose(1, 2)
                beta = (2.0 * beta_raw) if getattr(blk, "use_householder", False) else beta_raw
                if cap_beta_1:
                    beta = beta.clamp(max=1.0)
                if L <= seg_len:
                    o, S = gdn_chunk(q, k, v, g_log, beta, S, blk.chunk_size)
                else:
                    o_segs = []
                    for s0 in range(0, L, seg_len):
                        s1 = min(L, s0 + seg_len)
                        osg, S = gdn_chunk(
                            q[:, :, s0:s1], k[:, :, s0:s1], v[:, :, s0:s1],
                            g_log[:, :, s0:s1], beta[:, :, s0:s1], S, blk.chunk_size,
                        )
                        o_segs.append(osg)
                    o = torch.cat(o_segs, dim=2)
                o = blk.head_norm(o).transpose(1, 2).contiguous().view(B, L, blk.v_total) * F.silu(blk.g_out(h).clamp(-10.0, 10.0))
            else:
                alpha_logit = blk.gates_proj_a_up(F.silu(blk.gates_proj_a_down(h))).view(B, L, H, blk.d_k).transpose(1, 2)
                beta_logit = blk.gates_proj_beta(h).transpose(1, 2)
                alpha = torch.sigmoid(alpha_logit)
                beta = (2.0 * torch.sigmoid(beta_logit)) if getattr(blk, "use_householder", False) else torch.sigmoid(beta_logit)
                if cap_beta_1:
                    beta = beta.clamp(max=1.0)
                if L <= seg_len:
                    o, S = fast_chunkwise_kda(q, k, v, alpha, beta, S, chunk_size=blk.chunk_size)
                else:
                    o_segs = []
                    for s0 in range(0, L, seg_len):
                        s1 = min(L, s0 + seg_len)
                        osg, S = fast_chunkwise_kda(
                            q[:, :, s0:s1], k[:, :, s0:s1], v[:, :, s0:s1],
                            alpha[:, :, s0:s1], beta[:, :, s0:s1], S, chunk_size=blk.chunk_size,
                        )
                        o_segs.append(osg)
                        if device.type == "mps":
                            torch.mps.synchronize()
                            torch.mps.empty_cache()
                    o = torch.cat(o_segs, dim=2)
                o = blk.head_norm(o).transpose(1, 2).contiguous().view(B, L, blk.v_total) * torch.sigmoid(blk.g_out(h))

            x = x + blk.out_proj(o)
            del qkv_raw, qkv, q, k, v, o
            h2 = blk.norm2(x)
            x = x + blk.w_down(F.silu(blk.w_gate(h2)) * blk.w_up(h2))
            del h, h2
            if v0 is None:
                v0 = v_raw
            else:
                del v_raw
            if L >= 8192 and device.type == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()

    x_out = x[:, -last_k_logits:] if (last_k_logits is not None and last_k_logits < L) else x
    logits = model.lm_head(model.norm_f(x_out))
    return logits, diag


# ---------------------------------------------------------------------------
# Part 1: Build Disjoint Held-Out 16K Spans (Exact Deterministic MD5 Split)
# ---------------------------------------------------------------------------
def load_or_build_holdout(n_spans: int = 24, n_cal: int = 6, span_len: int = 16384, target_len: int = 512) -> dict[str, Any]:
    if HOLDOUT_CACHE.exists():
        d = json.loads(HOLDOUT_CACHE.read_text(encoding="utf-8"))
        if (d["provenance"]["span_len"] == span_len and d["provenance"]["target_len"] == target_len
                and all(len(d[dom + "_spans"]) >= n_spans and len(d[dom + "_cal"]) >= n_cal
                        for dom in ("code", "eng"))):
            print(f"[TierA] Loaded cached holdout from {HOLDOUT_CACHE} ({len(d['code_spans'])} code, {len(d['eng_spans'])} eng)", flush=True)
            return d

    from datasets import load_dataset  # type: ignore

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    need_toks = (n_spans + n_cal) * (span_len + 1) + 4096

    def _collect(ds_name: str, ds_cfg: Optional[str], text_key: str, id_keys: tuple[str, ...]) -> tuple[list[int], list[str]]:
        print(f"[TierA] Streaming MD5 validation holdout from {ds_name} ({ds_cfg or 'default'})...", flush=True)
        ds = load_dataset(ds_name, ds_cfg, split="train", streaming=True) if ds_cfg else load_dataset(ds_name, split="train", streaming=True)
        toks: list[int] = []
        ids_used: list[str] = []
        for row in ds:
            txt = row.get(text_key) or ""
            if len(txt) < 120:
                continue
            key_val = None
            for k in id_keys:
                if row.get(k):
                    key_val = str(row[k])
                    break
            if key_val is None:
                continue  # strict metadata-only MD5 split (zero fallback to Python hash!)
            if not _is_val_hash(key_val):
                continue
            t = enc.encode_ordinary(txt)
            t.append(eot)
            toks.extend(t)
            ids_used.append(key_val)
            if len(toks) >= need_toks:
                break
        return toks, ids_used

    code_toks, code_ids = _collect("codeparrot/codeparrot-clean", None, "content", ("repo_name", "path"))
    eng_toks, eng_ids = _collect("HuggingFaceFW/fineweb-edu", "sample-10BT", "text", ("id", "url"))

    def _slice_spans(toks: list[int], count: int, start_idx: int) -> list[dict[str, Any]]:
        out = []
        stride = span_len + 1
        for i in range(count):
            s = start_idx + i * stride
            seq = toks[s : s + span_len + 1]
            # Exact UTF-8 byte count of the final `target_len` target tokens!
            tgt_toks = seq[-target_len:]
            exact_bytes = len(enc.decode_bytes(tgt_toks))
            out.append({"tokens": seq, "target_bytes": exact_bytes})
        return out

    data = {
        "provenance": {
            "code_dataset": "codeparrot/codeparrot-clean (strict MD5 repo/path val split, 5%)",
            "eng_dataset": "HuggingFaceFW/fineweb-edu sample-10BT (strict MD5 id/url val split, 5%)",
            "span_len": span_len,
            "target_len": target_len,
            "n_test_spans_each": n_spans,
            "n_cal_spans_each": n_cal,
            "n_code_docs_consumed": len(code_ids),
            "n_eng_docs_consumed": len(eng_ids),
        },
        "code_spans": _slice_spans(code_toks, n_spans, 0),
        "code_cal": _slice_spans(code_toks, n_cal, n_spans * (span_len + 1)),
        "eng_spans": _slice_spans(eng_toks, n_spans, 0),
        "eng_cal": _slice_spans(eng_toks, n_cal, n_spans * (span_len + 1)),
    }
    HOLDOUT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    HOLDOUT_CACHE.write_text(json.dumps(data))
    print(f"[TierA] Cached disjoint holdout -> {HOLDOUT_CACHE}", flush=True)
    return data


def _score_identical_targets(
    model: torch.nn.Module,
    spans: list[dict[str, Any]],
    ctx_len: int,
    target_len: int,
    device: torch.device,
    **fwd_kwargs: Any,
) -> dict[str, Any]:
    """Score the EXACT SAME final `target_len` tokens of each span using `ctx_len` context."""
    nlls: list[float] = []
    bpbs: list[float] = []
    batch = 5 if device.type == "cuda" else 1
    for start in range(0, len(spans), batch):
        group = spans[start:start + batch]
        sub = torch.tensor([sp["tokens"][-(ctx_len + 1):] for sp in group], device=device)
        assert sub.shape[1] == ctx_len + 1 and target_len <= ctx_len
        logits, _ = forward_instrumented(model, sub[:, :-1], last_k_logits=target_len, **fwd_kwargs)
        losses = F.cross_entropy(logits.float().flatten(0, 1), sub[:, -target_len:].reshape(-1),
                                 reduction="none").view(len(group), target_len).mean(1)
        for loss, sp in zip(losses.tolist(), group):
            nlls.append(loss)
            bpbs.append(loss * target_len / (math.log(2.0) * int(sp["target_bytes"])))
        del logits
    if device.type != "cuda":
        _clear_mem(device)
    nll_arr = np.asarray(nlls, dtype=np.float64)
    bpb_arr = np.asarray(bpbs, dtype=np.float64)
    return {
        "n_spans": len(spans),
        "ctx_len": ctx_len,
        "target_len": target_len,
        "mean_nll": round(float(nll_arr.mean()), 5),
        "nll_se": round(float(nll_arr.std(ddof=1) / math.sqrt(len(nll_arr))), 5),
        "exact_bpb": round(float(bpb_arr.mean()), 5),
        "exact_bpb_se": round(float(bpb_arr.std(ddof=1) / math.sqrt(len(bpb_arr))), 5),
        "target_bytes": [int(sp["target_bytes"]) for sp in spans],
        "per_span_nll": nlls,
        "per_span_bpb": bpbs,
    }


def run_a1_a3(
    holdout: dict[str, Any],
    device: torch.device,
    n_spans: int,
    ctx_lens: tuple[int, ...],
    save_cb: Any = None,
) -> dict[str, Any]:
    """A1: Identical-Target 1K->16K Eval + A3: Inference-Time Log-N/SSMax on unmodified Kimi-KDA."""
    target_len = int(holdout["provenance"]["target_len"])
    code_spans = holdout["code_spans"][:n_spans]
    eng_spans = holdout["eng_spans"][:n_spans]
    out: dict[str, Any] = {"ctx_lens": list(ctx_lens), "n_spans": n_spans, "target_len": target_len, "pairs": {}}

    pairs = [
        ("68m_s137", "kimi_68m_s137", "anchor_68m_s137"),
        ("164m_s42", "kimi_164m_s42", "anchor_164m_s42"),
    ]
    for pname, kimi_key, anchor_key in pairs:
        print(f"\n=== [A1 + A3] Pair: {pname} ({kimi_key} vs {anchor_key}) ===", flush=True)
        # First load AnchorKDA to extract its learned logn_alpha (for A3 transplant) AND run A1
        m_anc, info_anc = _load_verified_model(anchor_key, device)
        anc_alphas = {
            li: blk.logn_alpha.detach().cpu().clone()
            for li, (blk, bt) in enumerate(zip(m_anc.blocks, m_anc.block_types))
            if bt in ("mla", "attn") and hasattr(blk, "logn_alpha")
        }
        anc_res: dict[str, dict[str, Any]] = {"code": {}, "eng": {}}
        for dom, spans in [("code", code_spans), ("eng", eng_spans)]:
            for L in ctx_lens:
                t0 = time.perf_counter()
                rec = _score_identical_targets(m_anc, spans, L, target_len, device, logn_mode="normal")
                anc_res[dom][str(L)] = rec
                print(f"  [A1 {anchor_key}] {dom} L={L:5d}: nll={rec['mean_nll']:.4f} bpb={rec['exact_bpb']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        del m_anc
        _clear_mem(device)

        # Now load unmodified Kimi-KDA baseline and run A1 (unscaled) + A3 (inference-time Log-N/SSMax!)
        m_kimi, info_kimi = _load_verified_model(kimi_key, device)
        kimi_res: dict[str, dict[str, Any]] = {"code": {}, "eng": {}}
        for dom, spans in [("code", code_spans), ("eng", eng_spans)]:
            for L in ctx_lens:
                t0 = time.perf_counter()
                rec = _score_identical_targets(m_kimi, spans, L, target_len, device, logn_mode="zero")
                kimi_res[dom][str(L)] = rec
                print(f"  [A1 {kimi_key}] {dom} L={L:5d}: nll={rec['mean_nll']:.4f} bpb={rec['exact_bpb']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Compute A1 paired diffs & Difference-in-Differences D(L)
        a1_summary: dict[str, dict[str, Any]] = {"code": {}, "eng": {}}
        for dom in ("code", "eng"):
            anc_1k = np.asarray(anc_res[dom][str(ctx_lens[0])]["per_span_bpb"])
            kim_1k = np.asarray(kimi_res[dom][str(ctx_lens[0])]["per_span_bpb"])
            for L in ctx_lens:
                anc_L = np.asarray(anc_res[dom][str(L)]["per_span_bpb"])
                kim_L = np.asarray(kimi_res[dom][str(L)]["per_span_bpb"])
                a1_summary[dom][str(L)] = {
                    "anchor_vs_kimi_bpb": _paired_bootstrap_ci(anc_L, kim_L),
                    "anchor_ctx_gain_vs_1k": _paired_bootstrap_ci(anc_L, anc_1k),
                    "kimi_ctx_gain_vs_1k": _paired_bootstrap_ci(kim_L, kim_1k),
                    "did_D_L": _paired_bootstrap_ci(anc_L - anc_1k, kim_L - kim_1k),
                }

        # A3: Decisive Inference-Time Log-N / SSMax Interventions on unmodified Kimi-KDA
        a3_modes = [
            ("fixed_0.5",   ctx_lens),
            ("sqrt_extrap", ctx_lens),
            ("ssmax_1.0",   ctx_lens),
            ("transplant",  ctx_lens),
        ]
        a3_res: dict[str, dict[str, Any]] = {"code": {}, "eng": {}}
        for mode, mode_lens in a3_modes:
            for dom, spans in [("code", code_spans), ("eng", eng_spans)]:
                a3_res[dom].setdefault(mode, {})
                for L in mode_lens:
                    t0 = time.perf_counter()
                    rec = _score_identical_targets(
                        m_kimi,
                        spans,
                        L,
                        target_len,
                        device,
                        logn_mode=mode,
                        logn_transplant=(anc_alphas if mode == "transplant" else None),
                    )
                    vs_kimi = _paired_bootstrap_ci(
                        np.asarray(rec["per_span_bpb"]),
                        np.asarray(kimi_res[dom][str(L)]["per_span_bpb"]),
                    )
                    vs_anc = _paired_bootstrap_ci(
                        np.asarray(rec["per_span_bpb"]),
                        np.asarray(anc_res[dom][str(L)]["per_span_bpb"]),
                    )
                    rec["vs_unscaled_kimi_bpb"] = vs_kimi
                    rec["vs_trained_anchor_bpb"] = vs_anc
                    a3_res[dom][mode][str(L)] = rec
                    if L == mode_lens[-1]:
                        print(
                            f"  [A3 {kimi_key} + {mode:11s}] {dom} L={L}: bpb={rec['exact_bpb']:.4f} "
                            f"(Δkimi={vs_kimi['mean_diff']:+.4f}, gap_to_anchor={vs_anc['mean_diff']:+.4f}, {time.perf_counter()-t0:.1f}s)",
                            flush=True,
                        )
        del m_kimi
        _clear_mem(device)

        out["pairs"][pname] = {
            "kimi_sha256": info_kimi["sha256"],
            "anchor_sha256": info_anc["sha256"],
            "anchor_a1": anc_res,
            "kimi_a1": kimi_res,
            "a1_paired": a1_summary,
            "a3_inference_time_scaling_on_kimi": a3_res,
        }
        if save_cb is not None:
            save_cb("a1_a3", out)
    return out


# ---------------------------------------------------------------------------
# Part 3: A2 (Multi-condition Causal Intervention Matrix) + A4 (Entropy) + A5 (v0 Geometry)
# ---------------------------------------------------------------------------
def run_a2_a4_a5(holdout: dict[str, Any], device: torch.device, n_spans: int = 16, save_cb: Any = None) -> dict[str, Any]:
    target_len = int(holdout["provenance"]["target_len"])
    code_spans = holdout["code_spans"][:n_spans]
    eng_spans = holdout["eng_spans"][:n_spans]
    cal_spans = holdout["code_cal"][:4] + holdout["eng_cal"][:4]

    out: dict[str, Any] = {"n_spans": n_spans, "target_len": target_len, "models": {}}

    for mkey in ("anchor_68m_s137", "anchor_164m_s42", "anchor_gdn_68m_s42"):
        print(f"\n=== [A2 + A4 + A5] Causal Interventions & Entropy on {mkey} ===", flush=True)
        model, info = _load_verified_model(mkey, device)

        # 1. Calibrate per-head mean(g_v0) & RMS(g_v0) strictly on separate calibration split!
        cal_accum: dict[int, list[torch.Tensor]] = {}
        geom_accum: dict[str, list[dict[str, float]]] = {}
        for sp in cal_spans:
            x = torch.tensor([sp["tokens"][:2048]], dtype=torch.long, device=device)
            _, diag = forward_instrumented(model, x, collect_v0_cal=True, collect_v0_geom=True, last_k_logits=1)
            for li, g_f in diag["v0_cal_raw"].items():
                cal_accum.setdefault(li, []).append(g_f)
            for li_s, g_d in diag["v0_geom"].items():
                geom_accum.setdefault(li_s, []).append(g_d)
            del x
        _clear_mem(device)

        v0_cal: dict[int, dict[str, torch.Tensor]] = {}
        for li, chunks in cal_accum.items():
            cat = torch.cat(chunks, dim=1)  # [H, total_L]
            m_h = cat.mean(dim=1)
            rms_h = cat.pow(2).mean(dim=1).sqrt()
            sgn = torch.where(m_h >= 0, torch.ones_like(m_h), -torch.ones_like(m_h))
            v0_cal[li] = {"mean": m_h, "signed_rms": sgn * rms_h}

        # Aggregate A5 v0 geometry across calibration spans
        a5_geom: dict[str, Any] = {}
        for li_s, recs in sorted(geom_accum.items(), key=lambda kv: int(kv[0])):
            a5_geom[li_s] = {k: round(float(np.mean([r[k] for r in recs])), 4) for k in recs[0]}

        # 2. A2: Multi-condition Causal Intervention Matrix at 1K and 8K (Code + Eng)
        conditions_full = [
            ("full",                {"v0_mode": "normal",         "logn_mode": "normal",     "cap_beta_1": False}),
            ("disable_v0",          {"v0_mode": "zero",           "logn_mode": "normal",     "cap_beta_1": False}),
            ("const_mean_v0",       {"v0_mode": "const_mean",     "logn_mode": "normal",     "cap_beta_1": False}),
            ("const_rms_v0",        {"v0_mode": "const_rms",      "logn_mode": "normal",     "cap_beta_1": False}),
            *((mode + "_v0", {"v0_mode": mode})
              for mode in ("delay1", "delay8", "delay32", "past32", "donor")),
            ("disable_logn",        {"v0_mode": "normal",         "logn_mode": "zero",       "cap_beta_1": False}),
            ("init_logn_0.5",       {"v0_mode": "normal",         "logn_mode": "fixed_0.5",  "cap_beta_1": False}),
            ("layer_mean_logn",     {"v0_mode": "normal",         "logn_mode": "layer_mean", "cap_beta_1": False}),
            ("ssmax_1.0",           {"v0_mode": "normal",         "logn_mode": "ssmax_1.0",  "cap_beta_1": False}),
            ("cap_beta_1.0",        {"v0_mode": "normal",         "logn_mode": "normal",     "cap_beta_1": True}),
            ("disable_v0_and_logn", {"v0_mode": "zero",           "logn_mode": "zero",       "cap_beta_1": False}),
        ]
        eng_8k_keep = {"full", "disable_v0", "const_mean_v0", "past32_v0", "delay1_v0", "delay8_v0", "delay32_v0", "donor_v0", "disable_logn", "ssmax_1.0", "cap_beta_1.0"}

        a2_res: dict[str, dict[str, Any]] = {"code": {}, "eng": {}}
        for dom, spans in [("code", code_spans), ("eng", eng_spans)]:
            donor = holdout[dom + "_cal"][4]
            assert all(donor["tokens"] != sp["tokens"] for sp in spans)
            donor_x = torch.tensor([donor["tokens"][-8193:-1]], device=device)
            _, donor_diag = forward_instrumented(model, donor_x, collect_v0_cal=True, last_k_logits=1)
            for li, trace in donor_diag["v0_cal_raw"].items():
                v0_cal[li]["donor"] = trace
            for L in (1024, 8192):
                a2_res[dom][str(L)] = {}
                conds_here = conditions_full if (dom == "code" or L == 1024) else [c for c in conditions_full if c[0] in eng_8k_keep]
                base_bpb_arr = None
                for cname, kw in conds_here:
                    rec = _score_identical_targets(model, spans, L, target_len, device, v0_cal=v0_cal, **kw)
                    cur_arr = np.asarray(rec["per_span_bpb"])
                    if cname == "full":
                        base_bpb_arr = cur_arr
                    else:
                        assert base_bpb_arr is not None
                        rec["delta_vs_full_bpb"] = _paired_bootstrap_ci(cur_arr, base_bpb_arr)
                    a2_res[dom][str(L)][cname] = rec
                    dstr = "" if cname == "full" else f" (Δ={rec['delta_vs_full_bpb']['mean_diff']:+.4f}, t={rec['delta_vs_full_bpb']['t_stat']:+.1f})"
                    print(f"  [A2 {mkey}] {dom:4s} L={L:4d} {cname:20s}: bpb={rec['exact_bpb']:.4f}{dstr}", flush=True)

        slopes = {}
        if mkey in ("anchor_68m_s137", "anchor_164m_s42"):
            masks = _slope_mask(model)
            for dom, spans in [("code", code_spans), ("eng", eng_spans)]:
                slopes[dom] = {}
                for L in (1024, 16384):
                    rows = slopes[dom][str(L)] = {}
                    for mode in ("normal", "clip_neg", "neg_one", "random_one", "extrap_one", "ssmax_1.0"):
                        rec = _score_identical_targets(model, spans, L, target_len, device,
                                                       logn_mode=mode, slope_mask=masks)
                        rows[mode] = rec
                        if mode != "normal":
                            rec["delta_vs_full_bpb"] = _paired_bootstrap_ci(
                                rec["per_span_bpb"], rows["normal"]["per_span_bpb"])
                        print(f"  [slope {mkey}] {dom} L={L} {mode}: {rec['exact_bpb']}", flush=True)
                a2_res[dom]["16384"] = {"ssmax_1.0": slopes[dom]["16384"]["ssmax_1.0"]}
            slopes["random_heads"] = {str(i): torch.where(m.flatten())[0].tolist() for i,m in masks.items()}
            slopes["negative_heads"] = {str(i): torch.where(model.blocks[i].logn_alpha.flatten() < 0)[0].tolist()
                                         for i in masks}

        # 3. A4: Direct FP32 Attention Entropy H_h(t), N_eff, top-1/top-16/remote mass at L=8192 (full vs disable_logn)
        ent_pos = [511, 2047, 4095, 7679, 8191]
        a4_ent: dict[str, Any] = {"positions": ent_pos, "full": {}, "disable_logn": {}, "span_delta_H_vs_delta_nll": []}
        ent_spans = code_spans[:8]
        for mode_lbl, lm in [("full", "normal"), ("disable_logn", "zero")]:
            accum_e: dict[str, dict[int, list[dict[str, Any]]]] = {}
            for sp in ent_spans:
                sub = sp["tokens"][-(8192 + 1) :]
                x = torch.tensor([sub[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([sub[1:]], dtype=torch.long, device=device)
                lg, diag = forward_instrumented(model, x, logn_mode=lm, entropy_positions=ent_pos, last_k_logits=target_len)
                loss_tail = float(F.cross_entropy(lg[0].float(), y[0, -target_len:]).item())
                for li_s, pos_map in diag["entropy"].items():
                    for p, rec_p in pos_map.items():
                        accum_e.setdefault(li_s, {}).setdefault(p, []).append({**rec_p, "tail_nll": loss_tail})
                del x, y, lg
            _clear_mem(device)
            # Average per layer & position
            for li_s, pos_map in sorted(accum_e.items(), key=lambda kv: int(kv[0])):
                a4_ent[mode_lbl][li_s] = {}
                for p, recs in sorted(pos_map.items()):
                    H_mat = np.asarray([r["entropy_per_head"] for r in recs])  # [S, H]
                    neff_mat = np.asarray([r["neff_per_head"] for r in recs])
                    a4_ent[mode_lbl][li_s][str(p)] = {
                        "per_span": recs,
                        "mean_entropy": round(float(H_mat.mean()), 4),
                        "mean_neff": round(float(neff_mat.mean()), 2),
                        "norm_entropy": round(float(np.mean([r["norm_entropy_mean"] for r in recs])), 4),
                        "top1_mass": round(float(np.mean([r["top1_mass_mean"] for r in recs])), 4),
                        "top16_mass": round(float(np.mean([r["top16_mass_mean"] for r in recs])), 4),
                        "remote_gt1k_mass": round(float(np.mean([r["remote_gt1k_mass_mean"] for r in recs])), 4),
                        "tail_nll": round(float(np.mean([r["tail_nll"] for r in recs])), 5),
                    }
        # Print crisp summary of final attention layer entropy at pos=8191
        last_li = str(max(int(k) for k in a4_ent["full"].keys()))
        ef = a4_ent["full"][last_li]["8191"]
        ez = a4_ent["disable_logn"][last_li]["8191"]
        print(
            f"  [A4 {mkey} L{last_li} @8191] full: H={ef['mean_entropy']:.3f} N_eff={ef['mean_neff']:.1f} top16={ef['top16_mass']:.3f} nll={ef['tail_nll']:.4f} | "
            f"α=0: H={ez['mean_entropy']:.3f} N_eff={ez['mean_neff']:.1f} top16={ez['top16_mass']:.3f} nll={ez['tail_nll']:.4f}",
            flush=True,
        )

        out["models"][mkey] = {
            "sha256": info["sha256"],
            "a2_interventions": a2_res,
            "a4_attention_entropy": a4_ent,
            "a5_v0_geometry": a5_geom,
            "a5_per_span": geom_accum,
            "slope_controls": slopes,
        }
        if save_cb is not None:
            save_cb("a2_a4_a5", out)
        del model
        _clear_mem(device)
    return out


# ---------------------------------------------------------------------------
# Part 4: A6 — Full LAMBADA-OpenAI Test Split (All 5,153 Items) + McNemar's Test
# ---------------------------------------------------------------------------
def _mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary hit vectors."""
    a = np.asarray(hits_a, dtype=np.int32)
    b = np.asarray(hits_b, dtype=np.int32)
    n10 = int(((a == 1) & (b == 0)).sum())  # A right, B wrong
    n01 = int(((a == 0) & (b == 1)).sum())  # B right, A wrong
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        from scipy.stats import binomtest
        p_val = binomtest(n10, n_disc, p=0.5, alternative="two-sided").pvalue
    return {"a_only_wins": n10, "b_only_wins": n01, "discordant": n_disc, "mcnemar_p": float(p_val)}


@torch.no_grad()
def _score_lambada_full(model: torch.nn.Module, items: list[tuple[list[int], int]], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Bucketed exact LAMBADA scoring on MPS/CPU (padded to multiples of 32 to avoid MPSGraph cache bloat)."""
    hits = np.zeros(len(items), dtype=np.int32)
    nlls = np.zeros(len(items), dtype=np.float64)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    s0 = 0
    done = 0
    next_print = 1000
    while s0 < len(order):
        peek_L = len(items[order[min(len(order) - 1, s0 + 7)]][0]) - 1
        bs = 8 if (device.type in ("mps", "cuda") and peek_L <= 160) else (4 if device.type in ("mps", "cuda") else 4)
        if device.type == "cuda":
            bs = 32 if len(items[order[min(len(order) - 1, s0 + 31)]][0]) <= 192 else 8
        batch_idx = order[s0 : s0 + bs]
        raw_max_L = max(len(items[i][0]) - 1 for i in batch_idx)
        # Round up to multiple of 32 (max 8 distinct shapes across all 5,153 items -> zero MPSGraph heap thrashing!)
        pad_L = ((raw_max_L + 31) // 32) * 32
        x = torch.zeros((len(batch_idx), pad_L), dtype=torch.long, device=device)
        for bi, idx in enumerate(batch_idx):
            fids = items[idx][0]
            L_i = len(fids) - 1
            x[bi, :L_i] = torch.tensor(fids[:-1], dtype=torch.long, device=device)
        logits, _, _ = model.forward_sequence(x, state=None)
        for bi, idx in enumerate(batch_idx):
            fids, ctx_len = items[idx]
            L_i = len(fids) - 1
            cont_lg = logits[bi, ctx_len - 1 : L_i].float()
            cont_y = torch.tensor(fids[ctx_len:], dtype=torch.long, device=device)
            logp = F.log_softmax(cont_lg, dim=-1)
            preds = cont_lg.argmax(dim=-1)
            hits[idx] = int((preds == cont_y).all().item())
            nlls[idx] = float(-logp.gather(1, cont_y.unsqueeze(1)).sum().item())
        del x, logits
        s0 += len(batch_idx)
        done = s0
        if device.type == "mps" and (done % 160 < bs):
            torch.mps.empty_cache()
        if done >= next_print:
            print(f"    ... {done}/{len(order)} LAMBADA items scored", flush=True)
            next_print += 1000
    return hits, nlls


def run_a6_lambada(device: torch.device, max_items: int = 5153, save_cb: Any = None) -> dict[str, Any]:
    print(f"\n=== [A6] Full LAMBADA-OpenAI Test Split (up to {max_items} items) ===", flush=True)
    cached = HOLDOUT_CACHE.with_name("tier_a_lambada.json")
    if cached.exists():
        ds = [{"text": t} for t in json.loads(cached.read_text())]
    else:
        from datasets import load_dataset
        ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    enc = tiktoken.get_encoding("gpt2")
    items: list[tuple[list[int], int]] = []
    for row in ds:
        s = (row.get("text") or "").strip()
        if " " not in s:
            continue
        ctx_str, target_word = s.rsplit(" ", 1)
        ctx_ids = enc.encode_ordinary(ctx_str)
        full_ids = enc.encode_ordinary(ctx_str + " " + target_word)
        if len(full_ids) <= len(ctx_ids) or len(ctx_ids) == 0:
            continue
        n_cont = len(full_ids) - len(ctx_ids)
        if len(full_ids) > 1024:
            full_ids = full_ids[-1024:]
            ctx_len = len(full_ids) - n_cont
            if ctx_len <= 0:
                continue
        else:
            ctx_len = len(ctx_ids)
        items.append((full_ids, ctx_len))
        if len(items) >= max_items:
            break
    if len(items) != max_items:
        raise ValueError(f"Expected {max_items} items, got {len(items)}")
    print(f"  Loaded {len(items)} valid LAMBADA-OpenAI test items.", flush=True)

    out: dict[str, Any] = {"n_items": len(items), "pairs": {}}
    for pname, kimi_key, anchor_key in [
        ("68m_s137", "kimi_68m_s137", "anchor_68m_s137"),
        ("164m_s42", "kimi_164m_s42", "anchor_164m_s42"),
    ]:
        t0 = time.perf_counter()
        m_k, info_k = _load_verified_model(kimi_key, device)
        hits_k, nlls_k = _score_lambada_full(m_k, items, device)
        del m_k
        _clear_mem(device)
        print(f"  [A6 {kimi_key}] acc={hits_k.mean()*100:.2f}% ({hits_k.sum()}/{len(items)}) word_ppl={math.exp(nlls_k.mean()):.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        t1 = time.perf_counter()
        m_a, info_a = _load_verified_model(anchor_key, device)
        hits_a, nlls_a = _score_lambada_full(m_a, items, device)
        del m_a
        _clear_mem(device)
        print(f"  [A6 {anchor_key}] acc={hits_a.mean()*100:.2f}% ({hits_a.sum()}/{len(items)}) word_ppl={math.exp(nlls_a.mean()):.2f} ({time.perf_counter()-t1:.1f}s)", flush=True)

        mcn = _mcnemar_exact(hits_a, hits_k)
        # Note: for accuracy higher is better, so pass -hits to _paired_bootstrap_ci or compute directly
        acc_diff = hits_a.astype(np.float64) - hits_k.astype(np.float64)
        rng = np.random.default_rng(2026)
        idx = rng.integers(0, len(items), size=(10_000, len(items)))
        acc_lo, acc_hi = np.percentile(acc_diff[idx].mean(axis=1), [2.5, 97.5])
        nll_boot = _paired_bootstrap_ci(nlls_a, nlls_k)
        print(
            f"  [A6 PAIRED {pname}] Δacc={acc_diff.mean()*100:+.2f} pp (95% CI [{acc_lo*100:+.2f}, {acc_hi*100:+.2f}]) | "
            f"McNemar: {mcn} | Δnll={nll_boot['mean_diff']:+.4f} (95% CI [{nll_boot['ci95_lo']:+.4f}, {nll_boot['ci95_hi']:+.4f}])",
            flush=True,
        )
        out["pairs"][pname] = {
            "kimi_sha256": info_k["sha256"],
            "anchor_sha256": info_a["sha256"],
            "kimi": {
                "item_hits": hits_k.tolist(), "item_nll": nlls_k.tolist(),
                "exact_acc": round(float(hits_k.mean()), 5),
                "hits": int(hits_k.sum()),
                "word_nll": round(float(nlls_k.mean()), 5),
                "word_ppl": round(math.exp(float(nlls_k.mean())), 3),
            },
            "anchor": {
                "item_hits": hits_a.tolist(), "item_nll": nlls_a.tolist(),
                "exact_acc": round(float(hits_a.mean()), 5),
                "hits": int(hits_a.sum()),
                "word_nll": round(float(nlls_a.mean()), 5),
                "word_ppl": round(math.exp(float(nlls_a.mean())), 3),
            },
            "paired_acc_diff": {
                "delta_acc": round(float(acc_diff.mean()), 5),
                "ci95_lo": round(float(acc_lo), 5),
                "ci95_hi": round(float(acc_hi), 5),
                **mcn,
            },
            "paired_nll_diff": nll_boot,
        }
        if save_cb is not None:
            save_cb("a6_lambada", out)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Tier A Causal, Identical-Target, Entropy & Full-LAMBADA Suite")
    p.add_argument("--parts", default="a1_a3,a2_a4_a5,a6_lambada", help="Comma-separated parts to run")
    p.add_argument("--device", default="auto")
    p.add_argument("--n-spans-a1", type=int, default=10, help="Disjoint 16K spans per domain for A1/A3")
    p.add_argument("--n-spans-a2", type=int, default=10, help="Disjoint spans per domain for A2 interventions")
    p.add_argument("--lambada-items", type=int, default=5153, help="LAMBADA test items (5153 = full split)")
    p.add_argument("--out-json", default=str(OUT_JSON.with_name("tier_a_rerun.json")))
    args = p.parse_args()

    device = _pick_device(args.device)
    print(f"[TierA] device={device} | torch={torch.__version__}", flush=True)
    out_path = Path(args.out_json)
    if out_path.exists():
        raise FileExistsError(f"Choose a fresh --out-json path: {out_path}")
    payload = {"device": str(device), "torch": str(torch.__version__),
               "hardware": torch.cuda.get_device_name() if device.type == "cuda" else device.type}
    for path in (HOLDOUT_CACHE, HOLDOUT_CACHE.with_name("tier_a_lambada.json"), Path(__file__)):
        if path.exists():
            payload[path.name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    parts = [x.strip() for x in args.parts.split(",") if x.strip()]

    holdout = None
    if any(pt in parts for pt in ("a1_a3", "a2_a4_a5")):
        holdout = load_or_build_holdout(n_spans=max(20, args.n_spans_a1, args.n_spans_a2), n_cal=6, span_len=16384, target_len=512)
        payload["holdout_provenance"] = holdout["provenance"]

    def _save(k: str, v: Any) -> None:
        payload[k] = v
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        tmp.replace(out_path)
        print(f"[TierA] Saved incremental `{k}` -> {out_path}", flush=True)

    if "a1_a3" in parts:
        assert holdout is not None
        run_a1_a3(holdout, device, n_spans=args.n_spans_a1, ctx_lens=(1024, 4096, 8192, 16384), save_cb=_save)

    if "a2_a4_a5" in parts:
        assert holdout is not None
        run_a2_a4_a5(holdout, device, n_spans=args.n_spans_a2, save_cb=_save)

    if "a6_lambada" in parts:
        run_a6_lambada(device, max_items=args.lambada_items, save_cb=_save)

    print("[TierA ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
