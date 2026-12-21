"""AnchorKDA-2 Colab GPU Training & Evaluation Suite (Stages 1, 2, 3).

Crash-resumable, SHA-256-verified matched-initialization runner for:
  - Stage 1 (`stage1`): 68M 7-arm 200M-token matched-init ablation (seed 42)
      A0_kimi_base -> A1_signed_v0 -> A2_block_attnres -> A3_attnres_signed_v0
      -> A4_dual_anchor -> A5_anchorkda2_ssr (+ A5b_base_ssr control)
  - Stage 2 (`stage2`): 68M 3-seed confirmation (seeds 137, 2026) on winning arms
  - Stage 3 (`stage3`): 164M Chinchilla-scale flagship (3.0B tokens, 85% L=1024 + 15% L=4096)

Logs wall-clock seconds, tokens/s, peak CUDA VRAM, and periodic 1K validation loss
so dollars/CU-to-target-loss is measured directly without extrapolation noise.
Evaluates every finished arm under `native`, `fixed_logn`, and `pp_swla_fixed_logn` on:
  1. `hold200` 1K (full & exhaustive 0%-overlap clean subset)
  2. `validation_only.npz` 1K--16K single-doc + fixed >1K foreign-prefix control
  3. 90-case NIAH (1K--16K, with per-case hit vectors & Clopper-Pearson CIs)
  4. `MultiFile-Dep-16K` (cross-file symbol completion + Swapped-Def + 4-way patch choice)

Local CPU dry-run (0 CU):
    python3 -m rung2_gpu.anchor_kda2_colab --dry-run --out-dir /tmp/ak2_dry
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from paper.clean_long_eval import eval_clean_single_doc
from paper.level1_eval import clopper_pearson_ci95
from paper.multifile_code_eval import (
    build_multifile_suite,
    evaluate_multifile_suite,
    load_multifile_suite,
)
from rung15.anchor_kda2 import ANCHORKDA2_ARMS, AnchorKDA2, create_anchor_kda2
from rung15.test_muon_ablation import MuonAdamW
from rung2_gpu.gold_eval import build_niah_cases
from rung2_gpu.run_tier_b import MemmapTokenStream

REPO = Path(__file__).resolve().parent.parent

STAGE1_ARMS = (
    "A0_kimi_base",
    "A1_signed_v0",
    "A2_block_attnres",
    "A3_attnres_signed_v0",
    "A4_dual_anchor",
    "A5_anchorkda2_ssr",
    "A5b_base_ssr",
)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _file_sha256(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _mla_kv_bytes_per_token_per_layer(model: AnchorKDA2, elem_bytes: int = 2) -> int:
    return int(model.d_kv_latent) * int(elem_bytes)


def _shared_weight_sha256(model: torch.nn.Module, ref_keys: Sequence[str]) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(ref_keys):
        t = sd[k].detach().cpu().float().contiguous()
        h.update(k.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _lr_factor(step: int, total_steps: int, warmup_steps: int = 400, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def eval_packed_val_bpb(
    model: AnchorKDA2,
    code_arr: np.ndarray,
    eng_arr: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    max_windows: int = 64,
    target_len: int = 512,
    bpt_code: float = 2.210393,
    bpt_eng: float = 4.616183,
    use_exact_bytes: bool = True,
    return_per_span: bool = False,
) -> dict[str, Any]:
    """Deterministic 1K validation bpb matching rung2_gpu/pilot_eval.py exact decode_bytes."""
    model.eval()
    model.set_inference_controls(fixed_logn=False, clear_pp_swla=True)
    enc = tiktoken.get_encoding("gpt2") if use_exact_bytes else None
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    scores: dict[str, Any] = {}
    per_span: dict[str, list[float]] = {}
    for dom, arr, bpt in (("code", code_arr, bpt_code), ("eng", eng_arr, bpt_eng)):
        sub = arr[:max_windows]
        span_vals: list[float] = []
        bs = 8 if device.type == "cuda" else 2
        for i in range(0, len(sub), bs):
            rows = sub[i : i + bs]
            batch = torch.from_numpy(rows.astype(np.int64)).to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            with amp_ctx:
                lg = model.forward_sequence(x)[0]
            tlen = min(target_len, y.size(1))
            tok_loss = F.cross_entropy(
                lg[:, -tlen:].float().reshape(-1, lg.size(-1)),
                y[:, -tlen:].reshape(-1),
                reduction="none",
            ).view(batch.size(0), tlen)
            nll_sums = tok_loss.sum(dim=1).cpu().numpy()
            if enc is not None:
                byte_counts = np.asarray(
                    [max(1, len(enc.decode_bytes(row[-tlen:].tolist()))) for row in rows],
                    dtype=np.float64,
                )
            else:
                byte_counts = np.full(len(rows), float(tlen) * bpt, dtype=np.float64)
            win_bpb = nll_sums / (math.log(2.0) * byte_counts)
            span_vals.extend(round(float(v), 6) for v in win_bpb.tolist())
        per_span[dom] = span_vals
        scores[dom] = round(float(np.mean(span_vals)) if span_vals else 0.0, 6)
    scores["mean"] = round(0.5 * (scores["code"] + scores["eng"]), 6)
    if return_per_span:
        scores["per_span_bpb"] = per_span
    return scores


def _apply_hold200_clean_subsets(full_res: dict[str, Any]) -> dict[str, Any]:
    """Compute exhaustive 0%-overlap hold200 subsets using paper/overlap_audit_exact.json."""
    audit_path = REPO / "paper" / "overlap_audit_exact.json"
    if not audit_path.exists() or "per_span_bpb" not in full_res:
        return {}
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    wc = full_res["per_span_bpb"]["code"]
    we = full_res["per_span_bpb"]["eng"]
    if len(wc) != 256 or len(we) != 256:
        return {}
    out: dict[str, Any] = {}
    for key in ("hold200_target_clean", "hold200_full_window_clean"):
        c_hits = set(audit[key]["code_hit_indices"])
        e_hits = set(audit[key]["eng_hit_indices"])
        c_clean = [v for i, v in enumerate(wc) if i not in c_hits]
        e_clean = [v for i, v in enumerate(we) if i not in e_hits]
        cm = float(np.mean(c_clean))
        em = float(np.mean(e_clean))
        out[key] = {
            "n_code_clean": len(c_clean),
            "n_eng_clean": len(e_clean),
            "code": round(cm, 6),
            "eng": round(em, 6),
            "mean": round(0.5 * (cm + em), 6),
        }
    return out


@torch.no_grad()
def eval_niah_ak2(
    model: AnchorKDA2,
    vocab_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    eval_lens: Sequence[int] = (1024, 4096, 8192, 16384),
    n_cases: int = 90,
    fixed_logn: bool = False,
    pp_swla_window: int | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    model.eval()
    model.set_inference_controls(
        fixed_logn=fixed_logn,
        pp_swla_window=pp_swla_window,
        clear_pp_swla=(pp_swla_window is None),
    )
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    out: dict[str, Any] = {}
    for L in eval_lens:
        cases = build_niah_cases(vocab_size, seq_len=L, n_cases=n_cases, overwrite=False, seed=seed)
        n = len(cases)
        item_hits = [0] * n
        item_nlls = [0.0] * n
        by_len: dict[int, list[tuple[int, Any]]] = {}
        for idx, c in enumerate(cases):
            by_len.setdefault(len(c.prompt_ids), []).append((idx, c))
        bs = 15 if L <= 1024 else (6 if L <= 4096 else (3 if L <= 8192 else 2))
        if device.type == "cpu":
            bs = min(bs, 2)
        for group in by_len.values():
            for start in range(0, len(group), bs):
                batch = group[start : start + bs]
                x = torch.tensor([c.prompt_ids for _, c in batch], dtype=torch.long, device=device)
                with amp_ctx:
                    lg = model.forward_sequence(x)[0]
                last = lg[:, -1].float()
                logp = F.log_softmax(last, dim=-1)
                preds = last.argmax(dim=-1).tolist()
                for bi, (orig_idx, c) in enumerate(batch):
                    item_hits[orig_idx] = int(preds[bi] == c.target_id)
                    item_nlls[orig_idx] = round(float(-logp[bi, c.target_id].item()), 6)
                del x, lg, last, logp
        hits = sum(item_hits)
        out[str(L)] = {
            "n_cases": n,
            "hits": hits,
            "exact_acc": round(hits / n, 6),
            "clopper_pearson_ci95": clopper_pearson_ci95(hits, n),
            "target_nll": round(float(np.mean(item_nlls)), 6),
            "item_hits": item_hits,
            "item_nlls": item_nlls,
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def train_and_eval_arm(
    arm: str,
    *,
    stage: str = "stage1",
    scale: str,
    seed: int,
    total_steps: int,
    schedule_steps: int,
    micro_batch: int,
    grad_accum: int,
    seq_len: int,
    eval_every: int,
    train_bin: Path | None,
    hold_code: np.ndarray,
    hold_eng: np.ndarray,
    pool_code: np.ndarray | None,
    pool_eng: np.ndarray | None,
    multifile_suite: dict[str, Any] | None,
    out_dir: Path,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    ref_base_keys: Sequence[str],
    dry_run: bool = False,
    long_seq_len: int = 4096,
    long_phase_frac: float = 0.15,
    checkpoint_every_evals: int = 1,
    max_segment_wall_s: float | None = None,
    run_post_eval: bool = True,
    provenance: dict[str, Any] | None = None,
    base_params: int | None = None,
) -> dict[str, Any] | None:
    arm_dir = out_dir / f"{arm}_s{seed}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    result_path = arm_dir / "result.json"
    weights_path = arm_dir / "weights.pt"
    train_meta_path = arm_dir / "train_meta.json"
    resume_path = arm_dir / "resume.pt"

    if result_path.exists():
        print(f"[skip] {arm} s{seed} already completed", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    use_long_phase = (stage == "stage3" and long_phase_frac > 0.0 and long_seq_len > seq_len)
    effective_train_len = long_seq_len if use_long_phase else seq_len
    overrides = {"ssr_windows": (16, 32)} if dry_run else None
    model = create_anchor_kda2(arm, scale, seed=seed, logn_ref_len=effective_train_len, overrides=overrides)
    shared_sha = _shared_weight_sha256(model, ref_base_keys)
    n_params = sum(p.numel() for p in model.parameters())
    model = model.to(device)

    muon_lr = 0.015 if scale != "164m" else 0.012
    adam_lr = 0.002 if scale != "164m" else 0.0015
    opt = MuonAdamW(model, muon_lr=muon_lr, adam_lr=adam_lr)
    if device.type == "cuda" and amp_dtype == torch.float16:
        raise ValueError("Use --dtype bf16 or fp32 for MuonAdamW training (fp16 GradScaler is unsupported with Muon)")
    warmup = min(400, max(10, total_steps // 15))

    start_step = 0
    elapsed_train_s = 0.0
    tokens_processed = 0
    prev_peak_vram_gib = 0.0
    curve: list[dict[str, Any]] = []
    batch_prefix_sha: str | None = None
    batch_prefix_buf = bytearray()

    vocab_size = model.tok_emb.num_embeddings
    stream_rng = np.random.default_rng(2026 + seed)
    stream = MemmapTokenStream(str(train_bin), vocab_size) if train_bin is not None else None
    syn_rng = torch.Generator().manual_seed(2026 + seed)

    # Post-eval crash recovery: if training already finished and saved weights.pt + train_meta.json,
    # skip retraining completely and jump directly to post-eval!
    skip_training = False
    if weights_path.exists() and train_meta_path.exists():
        meta = json.loads(train_meta_path.read_text(encoding="utf-8"))
        ck_w = torch.load(weights_path, map_location="cpu", weights_only=False)
        if ck_w.get("shared_sha256") != shared_sha:
            raise ValueError(f"Shared init SHA mismatch on post-eval recovery for {arm} s{seed}")
        model.load_state_dict(ck_w["model"], strict=True)
        elapsed_train_s = float(meta["elapsed_train_s"])
        tokens_processed = int(meta["tokens_processed"])
        prev_peak_vram_gib = float(meta["peak_vram_gib"])
        curve = list(meta["curve"])
        batch_prefix_sha = meta["batch_prefix_sha256"]
        start_step = total_steps
        skip_training = True
        print(f"[resume-eval] {arm} s{seed} loaded weights.pt; skipping training, running post-eval.", flush=True)
    elif resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ck.get("shared_sha256") != shared_sha:
            raise ValueError(f"Shared init SHA mismatch on resume for {arm} s{seed}")
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        elapsed_train_s = float(ck["elapsed_train_s"])
        tokens_processed = int(ck.get("tokens_processed", start_step * micro_batch * grad_accum * seq_len))
        prev_peak_vram_gib = float(ck.get("peak_vram_gib", 0.0))
        curve = list(ck["curve"])
        batch_prefix_sha = ck.get("batch_prefix_sha256")
        if ck.get("batch_prefix_buf") is not None:
            batch_prefix_buf = bytearray(ck["batch_prefix_buf"])
        if ck.get("stream_rng_state") is not None:
            stream_rng.bit_generator.state = ck["stream_rng_state"]
        if ck.get("syn_rng_state") is not None:
            syn_rng.set_state(ck["syn_rng_state"])
        if ck.get("ssr_rng_state") is not None:
            model._ssr_rng.setstate(ck["ssr_rng_state"])
        if ck.get("cpu_rng_state") is not None:
            torch.set_rng_state(ck["cpu_rng_state"])
        if device.type == "cuda" and ck.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng_state"], device)
        print(f"[resume] {arm} s{seed} from step {start_step}/{total_steps}", flush=True)

    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    tokens_per_step = micro_batch * grad_accum * seq_len
    long_start_step = int(round(total_steps * (1.0 - long_phase_frac))) if use_long_phase else total_steps
    t_call_start = time.perf_counter()
    t_seg = t_call_start

    for step in range(start_step, total_steps):
        lr_mult = _lr_factor(step, schedule_steps, warmup_steps=warmup)
        opt.set_lr_scale(lr_mult)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        if step >= long_start_step:
            cur_seq_len = long_seq_len
            ratio = max(1, cur_seq_len // seq_len)
            cur_mb = max(1, micro_batch // ratio)
            cur_ga = max(1, tokens_per_step // (cur_mb * cur_seq_len))
        else:
            cur_seq_len = seq_len
            cur_mb = micro_batch
            cur_ga = grad_accum

        for _ in range(cur_ga):
            if stream is not None:
                x_cpu, y_cpu = stream.sample_batch(cur_mb, cur_seq_len, stream_rng)
                if step < 4:
                    batch_prefix_buf.extend(x_cpu.numpy().tobytes())
                x = x_cpu.to(device, non_blocking=True)
                y = y_cpu.to(device, non_blocking=True)
            else:
                buf = torch.randint(0, vocab_size, (cur_mb, cur_seq_len + 1), generator=syn_rng)
                if step < 4:
                    batch_prefix_buf.extend(buf.numpy().tobytes())
                x, y = buf[:, :-1].to(device), buf[:, 1:].to(device)
            with amp_ctx:
                lg = model.forward_sequence(x)[0]
                loss = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1)) / float(cur_ga)
            loss.backward()
            step_loss += float(loss.detach().item())
            tokens_processed += cur_mb * cur_seq_len

        if step == 3 or (step == total_steps - 1 and batch_prefix_sha is None):
            batch_prefix_sha = hashlib.sha256(bytes(batch_prefix_buf)).hexdigest()[:16]
            batch_prefix_buf.clear()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        done_step = step + 1
        if not dry_run and done_step % 100 == 0 and done_step % eval_every != 0 and done_step != total_steps:
            seg_dt = time.perf_counter() - t_seg
            print(
                f"[{arm} s{seed}] step {done_step:5d}/{total_steps} | "
                f"train_loss={step_loss:.4f} | seg={seg_dt:.0f}s",
                flush=True,
            )
        if done_step % eval_every == 0 or done_step == total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_train_s += time.perf_counter() - t_seg
            val_scores = eval_packed_val_bpb(
                model, hold_code, hold_eng, device, amp_dtype,
                max_windows=8 if dry_run else 64,
                target_len=min(512, seq_len // 2),
                use_exact_bytes=not dry_run,
            )
            tok_done = tokens_processed
            tps = tok_done / max(elapsed_train_s, 1e-6)
            point = {
                "step": done_step,
                "tokens": tok_done,
                "train_wall_s": round(elapsed_train_s, 2),
                "tok_per_s": round(tps, 1),
                "train_loss": round(step_loss, 5),
                "val_code_bpb": val_scores["code"],
                "val_eng_bpb": val_scores["eng"],
                "val_mean_bpb": val_scores["mean"],
            }
            curve.append(point)
            print(
                f"[{arm} s{seed}] step {done_step:5d}/{total_steps} | "
                f"wall={elapsed_train_s:6.1f}s ({tps/1e3:5.1f}K tok/s) | "
                f"val_bpb={val_scores['mean']:.5f} (C={val_scores['code']:.5f} E={val_scores['eng']:.5f})",
                flush=True,
            )
            # Atomic crash-recovery checkpoint with full RNG & optimizer state
            need_pause = (
                max_segment_wall_s is not None
                and done_step < total_steps
                and (time.perf_counter() - t_call_start) >= max_segment_wall_s
            )
            if done_step < total_steps and (
                need_pause or (checkpoint_every_evals > 0 and done_step % (eval_every * checkpoint_every_evals) == 0)
            ):
                tmp_res = resume_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "shared_sha256": shared_sha,
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "opt": opt.state_dict(),
                        "step": done_step,
                        "elapsed_train_s": elapsed_train_s,
                        "tokens_processed": tokens_processed,
                        "peak_vram_gib": max(
                            prev_peak_vram_gib,
                            round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0,
                        ),
                        "curve": curve,
                        "batch_prefix_sha256": batch_prefix_sha,
                        "batch_prefix_buf": bytes(batch_prefix_buf) if batch_prefix_sha is None else None,
                        "stream_rng_state": stream_rng.bit_generator.state,
                        "syn_rng_state": syn_rng.get_state(),
                        "ssr_rng_state": model._ssr_rng.getstate(),
                        "cpu_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    },
                    tmp_res,
                )
                tmp_res.replace(resume_path)
                if need_pause:
                    print(f"[PAUSE_CHUNK] {arm} s{seed} saved resume.pt at step {done_step}/{total_steps}", flush=True)
                    del model, opt
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    return None
            model.train()
            t_seg = time.perf_counter()

    cur_peak_vram_gib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if (device.type == "cuda" and not skip_training) else 0.0
    )
    peak_vram_gib = max(prev_peak_vram_gib, cur_peak_vram_gib)

    if not skip_training:
        # Save stripped weights + train metadata atomically BEFORE post-eval so eval crashes never retrain!
        tmp_w = weights_path.with_suffix(".pt.tmp")
        torch.save(
            {"arm": arm, "scale": scale, "seed": seed, "shared_sha256": shared_sha,
             "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
            tmp_w,
        )
        tmp_w.replace(weights_path)
        _atomic_write_json(
            train_meta_path,
            {
                "elapsed_train_s": elapsed_train_s,
                "tokens_processed": tokens_processed,
                "peak_vram_gib": peak_vram_gib,
                "curve": curve,
                "batch_prefix_sha256": batch_prefix_sha or hashlib.sha256(bytes(batch_prefix_buf)).hexdigest()[:16],
            },
        )

    # Full post-training evaluation across native, fixed_logn, and pp_swla_fixed_logn!
    model.eval()
    eval_out: dict[str, Any] = {}
    if run_post_eval:
        print(f"[eval] {arm} s{seed} running hold200...", flush=True)
        h200_full = eval_packed_val_bpb(
            model, hold_code, hold_eng, device, amp_dtype,
            max_windows=len(hold_code), target_len=min(512, seq_len // 2),
            use_exact_bytes=not dry_run,
            return_per_span=True,
        )
        eval_out["hold200_full"] = h200_full
        eval_out.update(_apply_hold200_clean_subsets(h200_full))
        print(f"[eval] {arm} s{seed} hold200_full mean={h200_full['mean']:.5f}", flush=True)

        if pool_code is not None and pool_eng is not None:
            sdoc: dict[str, Any] = {}
            eval_lens = (seq_len,) if dry_run else (1024, 4096, 8192, 16384)
            for cond, flogn, pp_w in (
                ("native", False, None),
                ("fixed_logn", True, None),
                ("pp_swla_fixed_logn", True, effective_train_len),
            ):
                print(f"[eval] {arm} s{seed} clean_single_doc ({cond})...", flush=True)
                model.set_inference_controls(fixed_logn=flogn, pp_swla_window=pp_w, clear_pp_swla=(pp_w is None))
                sdoc[cond] = eval_clean_single_doc(
                    model, pool_code, pool_eng, device, amp_dtype,
                    eval_lens=eval_lens,
                    target_len=min(512, seq_len // 2),
                    logn_mode="native",  # AnchorKDA2 applies fixed_logn natively via set_inference_controls!
                    eval_foreign_16k=not dry_run,
                    legacy_foreign_control=False,
                )
            eval_out["clean_single_doc"] = sdoc

        niah_lens = (seq_len,) if dry_run else (1024, 4096, 8192, 16384)
        niah_n = 6 if dry_run else 90
        niah_out: dict[str, Any] = {}
        for cond, flogn, pp_w in (
            ("native", False, None),
            ("fixed_logn", True, None),
            ("pp_swla_fixed_logn", True, effective_train_len),
        ):
            print(f"[eval] {arm} s{seed} niah ({cond})...", flush=True)
            niah_out[cond] = eval_niah_ak2(
                model, vocab_size, device, amp_dtype,
                eval_lens=niah_lens, n_cases=niah_n,
                fixed_logn=flogn, pp_swla_window=pp_w,
            )
        eval_out["niah"] = niah_out

        if multifile_suite is not None:
            mf_out: dict[str, Any] = {}
            for cond, flogn, pp_w in (
                ("native", False, None),
                ("fixed_logn", True, None),
                ("pp_swla_fixed_logn", True, effective_train_len),
            ):
                print(f"[eval] {arm} s{seed} multifile_dep ({cond})...", flush=True)
                model.set_inference_controls(fixed_logn=flogn, pp_swla_window=pp_w, clear_pp_swla=(pp_w is None))
                mf_out[cond] = evaluate_multifile_suite(
                    lambda tok: model.forward_sequence(tok)[0], multifile_suite, device, amp_dtype,
                )
            eval_out["multifile_dep"] = mf_out
        print(f"[eval] {arm} s{seed} post-eval complete.", flush=True)

    from rung15 import sota_2026_models as _sota

    base_model_kv_bpt = _mla_kv_bytes_per_token_per_layer(model, elem_bytes=2)
    prov = dict(provenance or {})
    prov.update({
        "torch_version": torch.__version__,
        "device_type": device.type,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        "fla_chunk_kda_active": bool(getattr(_sota, "HAS_FLA_KDA", False)),
        "effective_train_len": int(effective_train_len),
        "mla_kv_bytes_per_tok_per_layer_bf16": base_model_kv_bpt,
        "mla_kv_bytes_overhead": 0,
    })

    record = {
        "arm": arm,
        "config": ANCHORKDA2_ARMS[arm],
        "stage": stage,
        "scale": scale,
        "seed": seed,
        "params": n_params,
        "extra_params": (n_params - base_params) if base_params is not None else None,
        "shared_sha256": shared_sha,
        "batch_prefix_sha256": batch_prefix_sha or hashlib.sha256(bytes(batch_prefix_buf)).hexdigest()[:16],
        "provenance": prov,
        "total_steps": total_steps,
        "total_tokens": tokens_processed,
        "train_wall_s": round(elapsed_train_s, 2),
        "train_tok_per_s": round(tokens_processed / max(elapsed_train_s, 1e-6), 1),
        "peak_vram_gib": peak_vram_gib,
        "curve": curve,
        "eval": eval_out,
    }
    _atomic_write_json(result_path, record)
    if resume_path.exists():
        resume_path.unlink()
    if train_meta_path.exists():
        train_meta_path.unlink()
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="stage1", choices=("stage1", "stage2", "stage3"))
    parser.add_argument("--arms", nargs="+", default=list(STAGE1_ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--scale", default="68m", choices=("dryrun", "68m", "164m"))
    parser.add_argument("--total-steps", type=int, default=6103)
    parser.add_argument("--schedule-steps", type=int, default=30517)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--long-seq-len", type=int, default=4096)
    parser.add_argument("--long-phase-frac", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--train-bin", type=Path, default=None)
    parser.add_argument("--val-code-bin", type=Path, default=None)
    parser.add_argument("--multifile-json", type=Path, default=None)
    parser.add_argument("--hold-dir", type=Path, default=None)
    parser.add_argument("--pool-npz", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--checkpoint-every-evals", type=int, default=1)
    parser.add_argument("--max-segment-wall-s", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run:
        args.device = "cpu"
        args.dtype = "fp32"
        args.scale = "dryrun"
        args.arms = ["A0_kimi_base", "A5_anchorkda2_ssr"]
        args.seeds = [42]
        args.total_steps = 6
        args.schedule_steps = 6
        args.micro_batch = 2
        args.grad_accum = 1
        args.seq_len = 64
        args.eval_every = 3

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.dtype]

    if args.dry_run:
        rng = np.random.default_rng(42)
        hold_code = rng.integers(0, 256, size=(8, args.seq_len + 1), dtype=np.uint16)
        hold_eng = rng.integers(0, 256, size=(8, args.seq_len + 1), dtype=np.uint16)
        pool_code, pool_eng = hold_code[:4], hold_eng[:4]
        mf_suite = None
    else:
        assert args.hold_dir is not None, "--hold-dir required outside --dry-run"
        hold_code = np.load(args.hold_dir / "code.npz")["packed"]
        hold_eng = np.load(args.hold_dir / "eng.npz")["packed"]
        if args.pool_npz is not None and args.pool_npz.exists():
            with np.load(args.pool_npz) as z:
                pool_code, pool_eng = z["code"], z["eng"]
        else:
            pool_code = pool_eng = None
        if args.multifile_json is not None and args.multifile_json.exists():
            mf_suite = load_multifile_suite(args.multifile_json)
        elif args.val_code_bin is not None and args.val_code_bin.exists():
            mf_suite = build_multifile_suite(args.val_code_bin, args.train_bin)
        else:
            mf_suite = None

    base_ref = create_anchor_kda2("A0_kimi_base", args.scale, seed=42)
    ref_keys = sorted(base_ref.state_dict().keys())
    base_params = sum(p.numel() for p in base_ref.parameters())
    del base_ref

    prov_cache: dict[str, Any] = {
        "train_bin_sha256": _file_sha256(args.train_bin),
        "pool_sha256": _file_sha256(args.pool_npz),
        "hold200_code_sha256": _file_sha256(args.hold_dir / "code.npz") if args.hold_dir is not None else None,
        "hold200_eng_sha256": _file_sha256(args.hold_dir / "eng.npz") if args.hold_dir is not None else None,
        "multifile_sha256": _file_sha256(args.multifile_json),
    }

    summary_path = args.out_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.setdefault("runs", {})
        summary["stage"] = args.stage
        summary["scale"] = args.scale
    else:
        summary = {"stage": args.stage, "scale": args.scale, "runs": {}}
    for seed in args.seeds:
        for arm in args.arms:
            rec = train_and_eval_arm(
                arm,
                stage=args.stage,
                scale=args.scale,
                seed=seed,
                total_steps=args.total_steps,
                schedule_steps=args.schedule_steps,
                micro_batch=args.micro_batch,
                grad_accum=args.grad_accum,
                seq_len=args.seq_len,
                eval_every=args.eval_every,
                train_bin=args.train_bin,
                hold_code=hold_code,
                hold_eng=hold_eng,
                pool_code=pool_code,
                pool_eng=pool_eng,
                multifile_suite=mf_suite,
                out_dir=args.out_dir,
                device=device,
                amp_dtype=amp_dtype,
                ref_base_keys=ref_keys,
                dry_run=args.dry_run,
                long_seq_len=args.long_seq_len,
                long_phase_frac=args.long_phase_frac,
                checkpoint_every_evals=args.checkpoint_every_evals,
                max_segment_wall_s=args.max_segment_wall_s,
                provenance=prov_cache,
                base_params=base_params,
            )
            if rec is None:
                print("[PAUSED_FOR_TOKEN_REFRESH] Resume cleanly with the same command.", flush=True)
                return
            summary["runs"][f"{arm}_s{seed}"] = rec
            _atomic_write_json(summary_path, summary)
    print(f"[DONE] Saved AnchorKDA-2 summary to {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
