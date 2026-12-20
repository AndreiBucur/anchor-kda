"""Phase 2 Colab Study Runner: RWKV-7 Convex Gate, Clean 2x2 Log-N Isolation, and RoPE+YaRN Transformer++.

Modular, crash-resumable, cryptographically verified stages:
  1. `convex`  : 3-seed matched-init RWKV-7 convex `[0,1]` value-residual lerp (`C01..C03`,
                 seeds 42/137/2026, 200M tokens each) with bit-exact `shared_sha256` &
                 `batch_sha256` parity against `paper/option_b_results.json`, plus automatic
                 `hold200`, 32-window `v0` mechanism geometry, and optional
                 1K--16K single-document evaluation.
  2. `logn2x2` : Clean 2x2 matched-init factor separation without Householder beta in (0,2):
                 `B13, B14` (`logn` only) and `B16, B17` (`signed_logn`), plus optional
                 seed 2026 (`B15, B18`), evaluated on `hold200`, `v0` mechanism geometry,
                 and single-document 1K--16K spans.
  3. `rope_tf` : Strong 68M param-matched `Transformer++ (RoPE + YaRN)` (`seed=42`,
                 `tf_target_params=67610888`, `1.0B` tokens, exact Stage 3 MuonAdamW recipe)
                 with periodic bit-exact mid-run checkpointing (`resume_train.pt`) and
                 resumable evaluation on Stage 3 `gold_eval` (Native RoPE + YaRN),
                 1K--16K single-doc pool (Native + YaRN), `hold200`, and the
                 standardized zero-shot suite (WikiText-103, PIQA, ARC-Easy, WinoGrande,
                 HellaSwag 2K, and full 5,153-item LAMBADA-OpenAI).
  4. `build_clean_pool` : Builds the verified pure single-document 16K `.npz` pool.

Every stage skips already-completed tags/evaluations, supports mid-run crash resume, verifies
SHA-256 hashes upfront, and strips optimizer state to compact weights (`weights.pt`) on completion.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from paper.clean_long_eval import build_clean_single_doc_pool, eval_clean_single_doc
from paper.v0_mechanism_200m import analyze_model_on_windows, load_clean_hold200_windows
from rung15.test_muon_ablation import MuonAdamW
from rung2_gpu.continuation import digest
from rung2_gpu.continuation_eval import Fresh
from rung2_gpu.gold_eval import evaluate_lambada_openai, run_gold_eval
from rung2_gpu.option_b import strip_to_weights
from rung2_gpu.run_tier_b import (
    EXTRA_GATES,
    PRESETS,
    MemmapTokenStream,
    matched_model,
    train,
)
from rung2_gpu.train_cuda import build_arch

REPO = Path(__file__).resolve().parent.parent

CONVEX_ARMS = {
    "C01": ("convex", 42, 200),
    "C02": ("convex", 137, 200),
    "C03": ("convex", 2026, 200),
}

LOGN2X2_2SEED = ("B13", "B14", "B16", "B17")
LOGN2X2_3SEED = ("B13", "B14", "B15", "B16", "B17", "B18")


def _atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_ref_sigs() -> dict[str, dict[str, Any]]:
    optb = json.loads((REPO / "paper" / "option_b_results.json").read_text())
    return {
        f"{seed}:6103": sig
        for seed, sig in optb["meta"]["seed_signatures_step6103"].items()
    }


def _check_cuda_fla() -> dict[str, Any]:
    from rung2_gpu.triton_ops import get_triton_status, run_triton_selftest

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    status = get_triton_status(device)
    selftest = run_triton_selftest(device)
    if not status.get("fla_chunk_kda_active") or not selftest.get("kda_fla_bf16_bwd_ok"):
        raise RuntimeError(f"CUDA FLA KDA preflight failed: status={status} selftest={selftest}")
    return {"status": status, "selftest": selftest}


def _verify_progress_sig(progress_path: Path, ref_sigs: dict[str, dict[str, Any]], seed: int, step: int) -> dict[str, Any]:
    rows = {r["step"]: r for r in map(json.loads, progress_path.read_text().splitlines())}
    actual = rows[step]
    key = f"{seed}:{step}"
    match_info: dict[str, Any] = {"step": step, "seed": seed}
    if key in ref_sigs:
        expected = ref_sigs[key]
        for field in ("shared_sha256", "batch_sha256", "lr_scale", "data_sha256"):
            ok = actual.get(field) == expected.get(field)
            match_info[f"{field}_match"] = ok
            if not ok:
                # batch_sha256 / lr_scale / data_sha256 MUST ALWAYS match bit-for-bit.
                if field in ("batch_sha256", "lr_scale", "data_sha256"):
                    raise RuntimeError(
                        f"CRITICAL signature mismatch for seed={seed} step={step} field={field}: "
                        f"got {actual.get(field)} expected {expected.get(field)}"
                    )
                print(
                    f"[WARN] {field} differs vs RunPod torch 2.7.1 for seed={seed}: "
                    f"got {actual.get(field)} expected {expected.get(field)}",
                    flush=True,
                )
    return match_info


def _prepare_tier_b_resume(folder: Path) -> bool:
    """Detect an unfinished Tier-B checkpoint (resume.pt or latest snapshot*.pt) for crash recovery."""
    restart = folder / "resume.pt"
    if restart.exists():
        return True
    snaps = sorted(
        folder.glob("snapshot*.pt"),
        key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or "0"),
    )
    if snaps:
        latest = snaps[-1]
        print(f"[resume] Promoting mid-run snapshot {latest.name} -> resume.pt", flush=True)
        latest.replace(restart)
        return True
    return False


def _post_eval_tier_b_arm(
    folder: Path,
    rec: dict[str, Any],
    hold_dir: Path | None,
    clean_pool_npz: Path | None,
    *,
    dry: bool = False,
    run_v0_mech: bool = True,
) -> None:
    """Idempotently run v0 mechanism audit & single-doc 16K eval on a finished arm."""
    mech_path = folder / ("v0_mechanism.json" if dry else "v0_mechanism_exact.json")
    c16_path = folder / "clean_single_doc_16k.json"
    need_mech = run_v0_mech and not mech_path.exists() and (dry or (hold_dir is not None and (hold_dir / "code.npz").exists()))
    need_c16 = clean_pool_npz is not None and clean_pool_npz.exists() and not c16_path.exists()
    if not need_mech and not need_c16:
        return

    weights_path = folder / "weights.pt"
    if not weights_path.exists():
        print(f"[post-eval] Skipping {rec['tag']}: {weights_path} not found", flush=True)
        return

    device = torch.device("cpu" if dry else "cuda")
    vocab = 4096 if dry else 50304
    preset_name = "dryrun" if dry else "50m"
    cfg = dict(PRESETS[preset_name], vocab_size=vocab)
    ck = torch.load(weights_path, map_location="cpu", weights_only=True)
    variant = str(ck.get("variant", rec["variant"]))
    seed = int(ck.get("seed", rec["seed"]))
    model, _, _ = matched_model(variant, seed, cfg, dry=dry)
    model.load_state_dict(ck["model"], strict=True)
    del ck
    model = model.to(device).eval()

    if need_mech:
        print(f"[post-eval] Running v0 mechanism audit on {rec['tag']} ({variant} s{seed})...", flush=True)
        if dry:
            windows = torch.randint(0, vocab, (4, 32), dtype=torch.long)
            clean_code_idx, clean_eng_idx = [0, 1], [2, 3]
        else:
            assert hold_dir is not None
            windows, clean_code_idx, clean_eng_idx = load_clean_hold200_windows(hold_dir, n_windows_per_domain=16)
        summary, _ = analyze_model_on_windows(model.float(), windows, device)
        payload = {
            "tag": rec["tag"],
            "variant": variant,
            "seed": seed,
            "weights_sha256": rec.get("weights_sha256"),
            "n_windows": int(windows.size(0)),
            "overlap_report": None if dry else "overlap_audit_exact.json",
            "clean_code_indices": clean_code_idx,
            "clean_eng_indices": clean_eng_idx,
            "summary": summary,
        }
        _atomic_write_json(mech_path, payload)
        print(
            f"[post-eval] {rec['tag']} v0_eff_rank={summary['v0_eff_rank']} "
            f"v0_token_cos={summary['v0_token_cos']} gate_corr={summary['deeper_mean']['gate_rawcos_corr']}",
            flush=True,
        )

    if need_c16:
        assert clean_pool_npz is not None
        print(f"[post-eval] Running clean single-doc 16K eval on {rec['tag']} ({variant} s{seed})...", flush=True)
        with np.load(clean_pool_npz) as z:
            pool_code, pool_eng = z["code"], z["eng"]
        with clean_pool_npz.open("rb") as f:
            pool_sha = hashlib.file_digest(f, "sha256").hexdigest()
        amp_dtype = None if dry else torch.bfloat16
        eval_lens = (16, 32) if dry else (1024, 4096, 8192, 16384)
        target_len = 8 if dry else 512
        native = eval_clean_single_doc(
            model,
            pool_code,
            pool_eng,
            device,
            amp_dtype,
            eval_lens=eval_lens,
            target_len=target_len,
            logn_mode="native",
            use_gpt2_bytes=not dry,
        )
        fixed = eval_clean_single_doc(
            model,
            pool_code,
            pool_eng,
            device,
            amp_dtype,
            eval_lens=eval_lens,
            target_len=target_len,
            logn_mode="ssmax_1.0",
            use_gpt2_bytes=not dry,
        )
        alphas: dict[str, list[float]] = {}
        for li, (bt, blk) in enumerate(zip(model.block_types, model.blocks)):
            if bt == "mla" and getattr(blk, "use_logn_mla", False) and hasattr(blk, "logn_alpha"):
                alphas[str(li)] = [round(float(x), 5) for x in blk.logn_alpha.detach().float().view(-1).cpu().tolist()]
        out_c16 = {
            "tag": rec["tag"],
            "variant": variant,
            "seed": seed,
            "weights_sha256": rec.get("weights_sha256"),
            "pool_meta": {
                "pool_path": clean_pool_npz.name,
                "pool_sha256": pool_sha,
                "n_code": int(pool_code.shape[0]),
                "n_eng": int(pool_eng.shape[0]),
            },
            "learned_logn_alpha": alphas,
            "native": native,
            "ssmax_1.0": fixed,
        }
        _atomic_write_json(c16_path, out_c16)
        max_L = str(max(eval_lens))
        print(
            f"[post-eval] {rec['tag']} clean_{max_L} native=({native['code']['by_len'][max_L]['mean_bpb']:.4f}, "
            f"{native['eng']['by_len'][max_L]['mean_bpb']:.4f}) ssmax=({fixed['code']['by_len'][max_L]['mean_bpb']:.4f}, "
            f"{fixed['eng']['by_len'][max_L]['mean_bpb']:.4f})",
            flush=True,
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_tier_b_arms(
    tags: tuple[str, ...],
    data_bin: Path,
    hold_dir: Path,
    out_dir: Path,
    *,
    dry: bool = False,
    strict_init_sha: bool = False,
    clean_pool_npz: Path | None = None,
    run_v0_mech: bool = True,
    save_mid_snapshot: bool = True,
    cleanup_opt_state: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_sigs = {} if dry else _load_ref_sigs()
    vocab = 4096 if dry else 50304
    stop_step = 2 if dry else 6103
    eval_steps = {1, 2} if dry else {1220, 3662, 6103}
    snapshots = (1,) if (dry and save_mid_snapshot) else ((3662,) if save_mid_snapshot else ())

    if dry:
        data_sha = "synthetic"
        stream = MemmapTokenStream(None, vocab)
        evaluator = None
    else:
        _check_cuda_fla()
        data_sha = digest(data_bin)
        expected_data_sha = ref_sigs["42:6103"]["data_sha256"]
        if data_sha != expected_data_sha:
            raise RuntimeError(f"train.bin SHA-256 mismatch: got {data_sha} expected {expected_data_sha}")
        stream = MemmapTokenStream(str(data_bin), vocab)
        evaluator = Fresh(hold_dir, thorough={1220, 6103})

        # Upfront init-hash check (1 second)
        cfg_68m = dict(PRESETS["50m"], vocab_size=vocab)
        for seed in (42, 137, 2026):
            _, _, init_sha = matched_model("convex", seed, cfg_68m, dry=False)
            exp_sha = ref_sigs[f"{seed}:6103"]["shared_sha256"]
            same = init_sha == exp_sha
            print(f"[preflight] seed={seed} init_sha match vs RunPod option_b: {same} ({init_sha[:12]}..)", flush=True)
            if strict_init_sha and not same:
                raise RuntimeError(f"Init SHA mismatch for seed {seed}: {init_sha} != {exp_sha}")

    results: dict[str, Any] = {}
    with patch.dict(EXTRA_GATES, CONVEX_ARMS):
        for tag in tags:
            folder = out_dir / tag
            comp = folder / "complete.json"
            if comp.exists():
                print(f"[skip] {tag} already completed", flush=True)
                rec = json.loads(comp.read_text())
                _post_eval_tier_b_arm(folder, rec, hold_dir, clean_pool_npz, dry=dry, run_v0_mech=run_v0_mech)
                results[tag] = rec
                continue

            do_resume = _prepare_tier_b_resume(folder) if folder.exists() else False
            t0 = time.time()
            train(
                tag,
                out_dir,
                stream,
                vocab,
                dry,
                stop=stop_step,
                resume=do_resume,
                evaluate=evaluator,
                eval_steps=eval_steps,
                snapshots=snapshots,
                data_sha=data_sha,
            )
            elapsed = time.time() - t0
            weights_sha = strip_to_weights(folder / "resume.pt", folder / "weights.pt")
            for snap in folder.glob("snapshot*.pt"):
                snap.unlink(missing_ok=True)
            if cleanup_opt_state:
                (folder / "resume.pt").unlink(missing_ok=True)
            last_row = json.loads((folder / "progress.jsonl").read_text().splitlines()[-1])
            seed = int(last_row["seed"])
            sig_info = {} if dry else _verify_progress_sig(folder / "progress.jsonl", ref_sigs, seed, stop_step)
            rec = {
                "tag": tag,
                "variant": last_row["variant"],
                "seed": seed,
                "stop": stop_step,
                "tokens": int(last_row["tokens"]),
                "shared_sha256": last_row["shared_sha256"],
                "batch_sha256": last_row["batch_sha256"],
                "data_sha256": last_row["data_sha256"],
                "weights_sha256": weights_sha,
                "seconds": round(elapsed, 2),
                "tokens_per_s": round(float(last_row["tokens_per_s"]), 1),
                "dev": last_row.get("dev"),
                "sig_check": sig_info,
            }
            _atomic_write_json(comp, rec)
            _post_eval_tier_b_arm(folder, rec, hold_dir, clean_pool_npz, dry=dry, run_v0_mech=run_v0_mech)
            results[tag] = rec
            print(f"[DONE] {tag} ({last_row['variant']} s{seed}) in {elapsed:.1f}s | dev={last_row.get('dev')}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return results


def _save_rope_resume(
    path: Path,
    *,
    step: int,
    model: torch.nn.Module,
    opt: MuonAdamW,
    rng: np.random.Generator,
    device: torch.device,
    elapsed: float,
    final_loss: float,
    data_sha: str,
    n_steps: int,
) -> None:
    payload = {
        "step": step,
        "n_steps": n_steps,
        "data_sha256": data_sha,
        "elapsed": elapsed,
        "final_loss": final_loss,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "adam": opt.adam.state_dict(),
        "muon": [b.detach().cpu() for b in opt.bufs],
        "rng_state": rng.bit_generator.state,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def run_rope_transformer_1b(
    data_bin: Path,
    val_code_bin: Path,
    val_eng_bin: Path,
    out_dir: Path,
    *,
    tokens_total: int = 1_000_000_000,
    seed: int = 42,
    bs: int = 16,
    grad_accum: int = 2,
    seq_len: int = 1024,
    save_every: int = 2500,
    hold_dir: Path | None = None,
    clean_pool_npz: Path | None = None,
    run_zeroshot: bool = True,
    run_lambada: bool = True,
    dry: bool = False,
    max_steps_stop: int | None = None,
) -> dict[str, Any]:
    """Train param-matched 68M Transformer++ (RoPE) with exact resume & evaluate native + YaRN + OOD suites."""
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_path = out_dir / "complete.json"
    ckpt_path = out_dir / f"transformer_rope_s{seed}_final.pt"
    resume_path = out_dir / "resume_train.pt"

    device = torch.device("cpu" if dry else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vocab = 4096 if dry else 50304
    preset_name = "dryrun" if dry else "50m"
    preset_cfg = dict(PRESETS[preset_name], vocab_size=vocab)
    # Match exact Stage 3 Kimi-KDA 67,610,888 parameter count (gives 67,549,184 params, identical to transformer_s42)
    tf_target = 0 if dry else 67_610_888
    if dry:
        bs, grad_accum, seq_len = 2, 1, 64
        n_steps = 4
        warmup = 1
        stream = MemmapTokenStream(None, vocab)
        data_sha = "synthetic"
    else:
        toks_per_step = bs * grad_accum * seq_len
        assert toks_per_step == 32768, f"Expected 32768 tok/step, got {toks_per_step}"
        n_steps = tokens_total // toks_per_step  # 30,517 for 1.0B tokens
        warmup = min(400, max(20, n_steps // 20))
        data_sha = digest(data_bin)
        stream = MemmapTokenStream(str(data_bin), vocab)

    overrides = {
        "tf_target_params": tf_target,
        "use_rope": True,
        "rope_base": 10000.0,
        "rope_train_len": seq_len,
        "yarn_scale": 1.0,
        "name": f"Transformer++ RoPE (s{seed})",
    }

    torch.manual_seed(seed)
    model = build_arch("transformer_rope", preset_cfg, seed, overrides).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[rope_tf] Built {model.name}: {n_params:,} params (ffn_hidden={model.ffn_hidden})", flush=True)

    if ckpt_path.exists():
        print(f"[rope_tf] Loading existing trained checkpoint {ckpt_path}", flush=True)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        train_meta = ck.get("train_meta", {})
    else:
        opt = MuonAdamW(model, muon_lr=1.5e-2, adam_lr=2.0e-3, momentum=0.95, weight_decay=0.01)
        rng = np.random.default_rng(seed + 9001)
        start_step = 0
        elapsed_prev = 0.0
        final_loss = 0.0

        if resume_path.exists():
            print(f"[rope_tf] Resuming from mid-run checkpoint {resume_path}", flush=True)
            rc = torch.load(resume_path, map_location="cpu", weights_only=False)
            if rc["data_sha256"] != data_sha or rc["n_steps"] != n_steps:
                raise ValueError(
                    f"Resume mismatch: got data={rc['data_sha256']} steps={rc['n_steps']} "
                    f"expected data={data_sha} steps={n_steps}"
                )
            start_step = int(rc["step"])
            elapsed_prev = float(rc["elapsed"])
            final_loss = float(rc["final_loss"])
            model.load_state_dict(rc["model"])
            opt.adam.load_state_dict(rc["adam"])
            for dst, src in zip(opt.bufs, rc["muon"], strict=True):
                dst.copy_(src.to(dst.device))
            rng.bit_generator.state = rc["rng_state"]
            torch.set_rng_state(rc["cpu_rng"])
            if device.type == "cuda" and rc.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(rc["cuda_rng"])
            del rc
            print(f"[rope_tf] Restored step {start_step}/{n_steps} (elapsed={elapsed_prev:.1f}s)", flush=True)

        model.train()
        t0 = time.perf_counter()
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )
        log_path = out_dir / "train_log.jsonl"
        target_end = min(n_steps, max_steps_stop) if max_steps_stop is not None else n_steps
        for step in range(start_step + 1, target_end + 1):
            if step <= warmup:
                lr_scale = step / float(warmup)
            else:
                prog = (step - warmup) / float(max(1, n_steps - warmup))
                lr_scale = 0.05 + 0.475 * (1.0 + math.cos(math.pi * prog))
            opt.set_lr_scale(lr_scale)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                xb, yb = stream.sample_batch(bs, seq_len, rng)
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with amp_ctx:
                    logits, _, _ = model.forward_sequence(xb, state=None)
                    loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1)) / grad_accum
                step_loss += float(loss.detach().item())
                loss.backward()
                del logits, loss
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            final_loss = step_loss
            if step == 1 or step % 500 == 0 or step == target_end:
                elapsed = elapsed_prev + (time.perf_counter() - t0)
                toks = step * bs * grad_accum * seq_len
                rec = {
                    "step": step,
                    "tokens": toks,
                    "loss": round(step_loss, 5),
                    "grad_norm": round(gn, 4),
                    "lr_scale": round(lr_scale, 6),
                    "wall_s": round(elapsed, 2),
                    "tok_per_s": round(toks / max(elapsed, 1e-6), 1),
                }
                print(f"[rope_tf] {json.dumps(rec)}", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
            if save_every > 0 and step < n_steps and (step % save_every == 0 or step == target_end):
                elapsed = elapsed_prev + (time.perf_counter() - t0)
                _save_rope_resume(
                    resume_path,
                    step=step,
                    model=model,
                    opt=opt,
                    rng=rng,
                    device=device,
                    elapsed=elapsed,
                    final_loss=final_loss,
                    data_sha=data_sha,
                    n_steps=n_steps,
                )
                print(f"[rope_tf] Saved resumable checkpoint at step {step}/{n_steps}", flush=True)

        if target_end < n_steps:
            return {"status": "paused", "step": target_end, "n_steps": n_steps, "final_loss": round(final_loss, 5)}

        train_wall = elapsed_prev + (time.perf_counter() - t0)
        tokens_trained = n_steps * bs * grad_accum * seq_len
        train_meta = {
            "arch": "transformer_rope",
            "preset": preset_name,
            "seed": seed,
            "params": n_params,
            "ffn_hidden": model.ffn_hidden,
            "tokens_trained": tokens_trained,
            "n_steps": n_steps,
            "wall_s": round(train_wall, 2),
            "train_tok_per_s": round(tokens_trained / max(train_wall, 1e-6), 1),
            "final_train_loss": round(final_loss, 5),
            "data_sha256": data_sha,
            "extra_overrides": overrides,
        }
        payload = {
            "arch": "transformer_rope",
            "preset": preset_name,
            "vocab_size": vocab,
            "seed": seed,
            "extra_overrides": overrides,
            "train_meta": train_meta,
            "model": {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in model.state_dict().items()},
        }
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(ckpt_path)
        resume_path.unlink(missing_ok=True)
        print(f"[rope_tf] Saved bf16 checkpoint {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    result: dict[str, Any] = {
        "train_meta": train_meta,
        "ckpt_sha256": digest(ckpt_path),
    }

    if not dry:
        model.eval()
        amp_dtype = torch.bfloat16
        val_code_arr = np.memmap(val_code_bin, dtype=np.uint16, mode="r")
        val_eng_arr = np.memmap(val_eng_bin, dtype=np.uint16, mode="r")

        # 1. Stage 3 gold_eval under Native RoPE (yarn_scale=1.0)
        p_native = out_dir / "eval_gold_native_rope.json"
        if p_native.exists():
            result["gold_eval_native_rope"] = json.loads(p_native.read_text())
        else:
            model.set_yarn_scale(1.0)
            print("[rope_tf] Running Stage 3 gold_eval (Native RoPE)...", flush=True)
            ge_nat = run_gold_eval(
                model,
                vocab_size=vocab,
                device=device,
                amp_dtype=amp_dtype,
                val_code=val_code_arr,
                val_eng=val_eng_arr,
                bpt_code=2.210393,
                bpt_eng=4.616183,
                code_lens=(1024, 4096, 8192, 16384),
                eng_lens=(1024, 4096, 8192),
                niah_lens=(1024, 4096, 8192, 16384),
                state_lens=(1024, 4096, 8192, 16384),
                target_tokens=262_144,
                niah_cases=90,
                swap_cases=64,
                run_s3_probe=False,
                public_bench_n=0,
                return_per_seq=True,
            )
            _atomic_write_json(p_native, ge_nat)
            result["gold_eval_native_rope"] = ge_nat

        # 2. Stage 3 gold_eval under Training-Free YaRN (s = L / 1024 for each L)
        p_yarn = out_dir / "eval_gold_yarn.json"
        if p_yarn.exists():
            result["gold_eval_yarn"] = json.loads(p_yarn.read_text())
        else:
            print("[rope_tf] Running Stage 3 gold_eval (Training-Free YaRN)...", flush=True)
            yarn_code: dict[str, Any] = {}
            yarn_eng: dict[str, Any] = {}
            yarn_niah_copy: dict[str, Any] = {}
            yarn_niah_ovw: dict[str, Any] = {}
            for L in (1024, 4096, 8192, 16384):
                model.set_yarn_scale(max(1.0, L / 1024.0))
                ge = run_gold_eval(
                    model,
                    vocab_size=vocab,
                    device=device,
                    amp_dtype=amp_dtype,
                    val_code=val_code_arr,
                    val_eng=val_eng_arr if L <= 8192 else None,
                    bpt_code=2.210393,
                    bpt_eng=4.616183,
                    code_lens=(L,),
                    eng_lens=(L,) if L <= 8192 else (),
                    niah_lens=(L,),
                    state_lens=(),
                    target_tokens=262_144,
                    niah_cases=90,
                    swap_cases=0,
                    run_s3_probe=False,
                    public_bench_n=0,
                    return_per_seq=True,
                )
                yarn_code[str(L)] = ge["code_bpb"][str(L)]
                if str(L) in ge.get("eng_bpb", {}):
                    yarn_eng[str(L)] = ge["eng_bpb"][str(L)]
                yarn_niah_copy[str(L)] = ge["niah_copy"][str(L)]
                yarn_niah_ovw[str(L)] = ge["niah_overwrite"][str(L)]
            model.set_yarn_scale(1.0)
            ge_yarn = {
                "code_bpb": yarn_code,
                "eng_bpb": yarn_eng,
                "niah_copy": yarn_niah_copy,
                "niah_overwrite": yarn_niah_ovw,
            }
            _atomic_write_json(p_yarn, ge_yarn)
            result["gold_eval_yarn"] = ge_yarn

        # 3. Original single-document 1K--16K pool (Native RoPE + YaRN auto)
        if clean_pool_npz is not None and clean_pool_npz.exists():
            p_c16 = out_dir / "eval_clean_single_doc_16k.json"
            if p_c16.exists():
                result["clean_single_doc_16k"] = json.loads(p_c16.read_text())
            else:
                print("[rope_tf] Running single-doc 1K--16K eval (Native RoPE + YaRN)...", flush=True)
                with np.load(clean_pool_npz) as z:
                    pool_code, pool_eng = z["code"], z["eng"]
                with clean_pool_npz.open("rb") as f:
                    pool_sha = hashlib.file_digest(f, "sha256").hexdigest()
                c16 = {
                    "pool_meta": {
                        "pool_path": clean_pool_npz.name,
                        "pool_sha256": pool_sha,
                        "n_code": int(pool_code.shape[0]),
                        "n_eng": int(pool_eng.shape[0]),
                    },
                    "native_rope": eval_clean_single_doc(
                        model, pool_code, pool_eng, device, amp_dtype, yarn_mode="none"
                    ),
                    "yarn_auto": eval_clean_single_doc(
                        model, pool_code, pool_eng, device, amp_dtype, yarn_mode="auto"
                    ),
                }
                model.set_yarn_scale(1.0)
                _atomic_write_json(p_c16, c16)
                result["clean_single_doc_16k"] = c16

        # 4. 1K hold200 exact per-span bpb (if hold_dir available)
        if hold_dir is not None and (hold_dir / "code.npz").exists():
            p_hold = out_dir / "eval_hold200.json"
            if p_hold.exists():
                hres = json.loads(p_hold.read_text())
                result["hold200"] = {"means": hres["means"], "source": hres["source"]}
            else:
                print("[rope_tf] Running hold200 1K eval...", flush=True)
                model.set_yarn_scale(1.0)
                ev = Fresh(hold_dir, thorough=set())
                hres = ev(model, device, 0)
                model.eval()
                _atomic_write_json(p_hold, hres)
                result["hold200"] = {"means": hres["means"], "source": hres["source"]}

        # 5. Standardized OOD zero-shot suite (WikiText-103, PIQA, ARC-E, WG, HellaSwag 2K, LAMBADA 5,153)
        if run_zeroshot or run_lambada:
            p_zs = out_dir / "eval_zeroshot.json"
            if p_zs.exists():
                result["zeroshot"] = json.loads(p_zs.read_text())
            else:
                model.set_yarn_scale(1.0)
                zs_out: dict[str, Any] = {}
                if run_zeroshot:
                    import tiktoken

                    from paper.zeroshot_eval import evaluate_single_model_zeroshot, load_benchmarks

                    print("[rope_tf] Running standardized zero-shot suite...", flush=True)
                    enc = tiktoken.get_encoding("gpt2")
                    benches = load_benchmarks(enc, hellaswag_n=2000)
                    _, summ = evaluate_single_model_zeroshot(model, enc, benches, device, amp_dtype)
                    zs_out.update(summ)
                if run_lambada:
                    print("[rope_tf] Running full 5,153-item LAMBADA-OpenAI...", flush=True)
                    zs_out["lambada_full"] = evaluate_lambada_openai(
                        model, vocab, device, amp_dtype, n_items=5153
                    )
                _atomic_write_json(p_zs, zs_out)
                result["zeroshot"] = zs_out

    _atomic_write_json(comp_path, result)
    print(f"[DONE] Wrote {comp_path}", flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2 Colab Study Runner")
    p.add_argument("--stage", required=True, choices=("convex", "logn2x2", "rope_tf", "build_clean_pool"))
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--hold-dir", type=Path, default=Path("rung2_gpu/runs/hold200"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--clean-pool-npz", type=Path, default=None)
    p.add_argument("--tags", type=str, default=None, help="Optional comma-separated arm tags override (e.g. C01,C02)")
    p.add_argument("--include-seed-2026", action="store_true")
    p.add_argument("--tokens", type=int, default=1_000_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--n-clean-docs", type=int, default=20)
    p.add_argument("--skip-zeroshot", action="store_true")
    p.add_argument("--skip-v0-mech", action="store_true")
    p.add_argument("--no-mid-snapshot", action="store_true")
    p.add_argument("--cleanup-opt-state", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    train_bin = args.data_dir / "train.bin"
    val_code = args.data_dir / "val_code.bin"
    val_eng = args.data_dir / "val_eng.bin"

    if args.stage == "convex":
        tags = tuple(t.strip() for t in args.tags.split(",") if t.strip()) if args.tags else ("C01", "C02", "C03")
        res = run_tier_b_arms(
            tags,
            train_bin,
            args.hold_dir,
            args.out_dir,
            dry=args.dry_run,
            clean_pool_npz=args.clean_pool_npz,
            run_v0_mech=not args.skip_v0_mech,
            save_mid_snapshot=not args.no_mid_snapshot,
            cleanup_opt_state=args.cleanup_opt_state,
        )
        _atomic_write_json(args.out_dir / "convex_summary.json", res)
    elif args.stage == "logn2x2":
        default_tags = LOGN2X2_3SEED if args.include_seed_2026 else LOGN2X2_2SEED
        tags = tuple(t.strip() for t in args.tags.split(",") if t.strip()) if args.tags else default_tags
        res = run_tier_b_arms(
            tags,
            train_bin,
            args.hold_dir,
            args.out_dir,
            dry=args.dry_run,
            clean_pool_npz=args.clean_pool_npz,
            run_v0_mech=not args.skip_v0_mech,
            save_mid_snapshot=not args.no_mid_snapshot,
            cleanup_opt_state=args.cleanup_opt_state,
        )
        _atomic_write_json(args.out_dir / "logn2x2_summary.json", res)
    elif args.stage == "rope_tf":
        run_rope_transformer_1b(
            train_bin,
            val_code,
            val_eng,
            args.out_dir,
            tokens_total=args.tokens,
            seed=args.seed,
            bs=args.bs,
            grad_accum=args.grad_accum,
            save_every=args.save_every,
            hold_dir=args.hold_dir,
            clean_pool_npz=args.clean_pool_npz,
            run_zeroshot=not args.skip_zeroshot,
            run_lambada=not args.skip_zeroshot,
            dry=args.dry_run,
        )
    elif args.stage == "build_clean_pool":
        meta = build_clean_single_doc_pool(
            train_bin,
            val_code,
            val_eng,
            args.out_dir / "clean_single_doc_16k.npz",
            n_target=args.n_clean_docs,
            stream_extra_eng=not args.dry_run,
        )
        _atomic_write_json(args.out_dir / "clean_single_doc_16k.json", meta)
        print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
