"""Zero-Waste Rung-2 Multi-Horizon Evaluation Suite (`rung2_gpu/eval_suite.py`).

Loads any checkpoint saved by `rung2_gpu/train_cuda.py` (`ckpt_step*.pt`) and evaluates:
  1. Held-out `val_bpb` (exact bits-per-byte using `bytes_per_tok` from `meta.json`),
     `val_nll`, and `val_ppl` across multiple context lengths (`--eval-lens`):
       - Mac MPS/CPU default: `256,1024,2048,4096`
       - NVIDIA H100/CUDA default: `2048,8192,16384,32768`
  2. Exact inference throughput (`prefill_tok_per_s` and single-stream `decode_tok_per_s`
     at context length `L`) with strict device synchronization.
  3. Exact persistent state / KV-cache memory (`state_kv_kb`, `state_kv_mb`) per sequence
     and peak accelerator memory (`peak_device_mem_mb`) at every context length.
  4. Writes a structured JSON report to `<out_dir>/eval_report.json`.

Example:
  python3 rung2_gpu/eval_suite.py --ckpt runs/nexus_90m/ckpt_step15000.pt \
      --data-dir /data/starcoder_py --out-dir runs/nexus_90m
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

# Ensure repository root is importable regardless of invocation style
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rung2_gpu.train_cuda import PRESETS, build_arch


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _estimate_state_bytes(state: Any) -> int:
    """Exact byte size of all unique PyTorch tensors inside an arbitrary state structure."""
    seen: set[int] = set()

    def _walk(obj: Any) -> int:
        if obj is None:
            return 0
        if isinstance(obj, torch.Tensor):
            oid = id(obj)
            if oid in seen:
                return 0
            seen.add(oid)
            return int(obj.numel() * obj.element_size())
        if isinstance(obj, dict):
            return sum(_walk(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(_walk(x) for x in obj)
        return 0

    return _walk(state)


def _get_peak_device_mem_mb(device: torch.device) -> Optional[float]:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
    return None


def _load_checkpoint_model(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError(f"Unsupported checkpoint format in {ckpt_path}; expected dict saved by train_cuda.py")

    arch = str(ck["arch"])
    preset = str(ck["preset"])
    step = int(ck.get("step", 0))
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}' in checkpoint {ckpt_path}")

    preset_cfg = dict(PRESETS[preset])
    sd = ck["model"]
    # Infer exact vocab_size from checkpoint weights in case a custom vocab was trained
    if "tok_emb.weight" in sd:
        preset_cfg["vocab_size"] = int(sd["tok_emb.weight"].shape[0])

    extra_overrides = ck.get("extra_overrides") if isinstance(ck.get("extra_overrides"), dict) else None
    model = build_arch(arch, preset_cfg, seed=0, extra_overrides=extra_overrides)
    model.load_state_dict(sd)
    model = model.to(device)
    model.eval()

    info = {
        "ckpt_path": str(ckpt_path.resolve()),
        "arch": arch,
        "preset": preset,
        "step": step,
        "params": int(model.count_parameters()),
        "vocab_size": int(preset_cfg["vocab_size"]),
        "preset_cfg": preset_cfg,
    }
    return model, info


def _load_val_memmap(val_bin: Path, vocab_size: int) -> np.memmap:
    if not val_bin.exists():
        raise FileNotFoundError(f"Validation binary not found: {val_bin}")
    dtype = np.uint16 if vocab_size <= 65535 else np.int32
    return np.memmap(val_bin, dtype=dtype, mode="r")


def _select_eval_starts(val_len: int, seq_len: int, n_seqs: int) -> list[int]:
    max_start = val_len - seq_len - 1
    if max_start <= 0:
        return []
    # Cap n_seqs to the number of non-overlapping or distinct starts available
    effective_n = max(1, min(n_seqs, max_start))
    if effective_n == 1:
        return [0]
    stride = max(1, max_start // effective_n)
    return [(i * stride) % max_start for i in range(effective_n)]


@torch.no_grad()
def evaluate_horizon(
    model: torch.nn.Module,
    val_arr: np.memmap,
    seq_len: int,
    bytes_per_tok: float,
    device: torch.device,
    use_bf16: bool,
    n_seqs: int,
    bs: int,
    decode_steps: int,
    warmup: bool = True,
) -> dict[str, Any]:
    val_len = int(len(val_arr))
    if val_len < seq_len + 2:
        return {
            "seq_len": seq_len,
            "status": "skipped",
            "reason": f"val.bin length ({val_len:,}) < seq_len + 2 ({seq_len + 2:,})",
        }

    # Cap batch size for long horizons to prevent unnecessary activation OOMs
    eff_bs = 1 if seq_len >= 2048 else max(1, min(bs, n_seqs))
    starts = _select_eval_starts(val_len, seq_len, n_seqs)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )

    _clear_device_cache(device)

    # Warmup pass (untimed) with matching batch size so CUDA/MPS kernels stabilize before timing
    if warmup:
        w_np = np.stack([val_arr[0:seq_len] for _ in range(eff_bs)]).astype(np.int64)
        w_x = torch.from_numpy(w_np).to(device)
        with amp_ctx:
            _, w_st, _ = model.forward_sequence(w_x, state=None)
        del w_x, w_st
        _sync_device(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_nll = 0.0
    total_toks = 0
    prefill_time_s = 0.0
    state_bytes_per_seq = 0
    decode_seed_state = None
    decode_seed_tok: Optional[torch.Tensor] = None

    for i in range(0, len(starts), eff_bs):
        batch_starts = starts[i : i + eff_bs]
        cur_bs = len(batch_starts)
        xb_np = np.stack([val_arr[s : s + seq_len] for s in batch_starts]).astype(np.int64)
        yb_np = np.stack([val_arr[s + 1 : s + seq_len + 1] for s in batch_starts]).astype(np.int64)
        xb = torch.from_numpy(xb_np).to(device)
        yb = torch.from_numpy(yb_np).to(device)

        _sync_device(device)
        t0 = time.perf_counter()
        with amp_ctx:
            logits, st, _ = model.forward_sequence(xb, state=None)
        _sync_device(device)
        prefill_time_s += time.perf_counter() - t0

        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_toks += int(xb.numel())

        if i == 0:
            state_bytes_per_seq = _estimate_state_bytes(st) // cur_bs
        if cur_bs == 1 and decode_seed_state is None and decode_steps > 0:
            decode_seed_state = st
            decode_seed_tok = yb[:, -1].clone()
        else:
            del st
        del logits, xb, yb

    # Single-stream (bs=1) autoregressive decode benchmark at context length L
    decode_tok_per_s: Optional[float] = None
    peak_state_bytes = state_bytes_per_seq
    if decode_steps > 0:
        if decode_seed_state is None:
            # Obtain exact bs=1 state at length L (also measures exact bs=1 state bytes)
            s0 = starts[0]
            x1 = torch.from_numpy(np.asarray(val_arr[s0 : s0 + seq_len], dtype=np.int64)).unsqueeze(0).to(device)
            decode_seed_tok = torch.tensor([int(val_arr[s0 + seq_len])], dtype=torch.long, device=device)
            with amp_ctx:
                _, decode_seed_state, _ = model.forward_sequence(x1, state=None)
            state_bytes_per_seq = _estimate_state_bytes(decode_seed_state)
            del x1

        cur_tok = decode_seed_tok
        cur_state = decode_seed_state
        if warmup:
            with amp_ctx:
                w_lg, cur_state, _ = model.step(cur_tok, cur_state)
                cur_tok = w_lg.argmax(dim=-1)
            _sync_device(device)
        _sync_device(device)
        td0 = time.perf_counter()
        with amp_ctx:
            for _ in range(decode_steps):
                step_logits, cur_state, _ = model.step(cur_tok, cur_state)
                cur_tok = step_logits.argmax(dim=-1)
        _sync_device(device)
        decode_elapsed_s = time.perf_counter() - td0
        decode_tok_per_s = decode_steps / max(decode_elapsed_s, 1e-6)
        peak_state_bytes = max(state_bytes_per_seq, _estimate_state_bytes(cur_state))
        del cur_state, decode_seed_state

    peak_device_mem_mb = _get_peak_device_mem_mb(device)
    val_nll = total_nll / max(total_toks, 1)
    val_bpb = (val_nll / math.log(2.0)) / bytes_per_tok
    val_ppl = math.exp(min(val_nll, 50.0))
    prefill_tok_per_s = total_toks / max(prefill_time_s, 1e-6)

    return {
        "seq_len": seq_len,
        "status": "ok",
        "n_seqs": len(starts),
        "batch_size": eff_bs,
        "eval_tokens": total_toks,
        "val_nll": round(val_nll, 6),
        "val_ppl": round(val_ppl, 4),
        "val_bpb": round(val_bpb, 6),
        "prefill_tok_per_s": round(prefill_tok_per_s, 1),
        "decode_steps": decode_steps,
        "decode_tok_per_s": round(decode_tok_per_s, 1) if decode_tok_per_s is not None else None,
        "state_kv_bytes": int(state_bytes_per_seq),
        "state_kv_kb": round(state_bytes_per_seq / 1024.0, 2),
        "state_kv_mb": round(state_bytes_per_seq / (1024.0 * 1024.0), 4),
        "peak_state_kv_kb": round(peak_state_bytes / 1024.0, 2),
        "peak_state_kv_mb": round(peak_state_bytes / (1024.0 * 1024.0), 4),
        "peak_device_mem_mb": round(peak_device_mem_mb, 2) if peak_device_mem_mb is not None else None,
    }


def parse_args() -> argparse.Namespace:
    default_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    p = argparse.ArgumentParser(description="Rung-2 Multi-Horizon Checkpoint Evaluation Suite")
    p.add_argument("--ckpt", required=True, help="Path to checkpoint saved by train_cuda.py (ckpt_step*.pt)")
    p.add_argument("--data-dir", default=None, help="Directory containing val.bin and meta.json")
    p.add_argument("--val-bin", default=None, help="Explicit path to held-out val.bin (overrides --data-dir)")
    p.add_argument("--meta", default=None, help="Explicit path to meta.json (default: sibling of val.bin)")
    p.add_argument(
        "--eval-lens",
        default=None,
        help="Comma-separated context lengths (default: 2048,8192,16384,32768 on CUDA; 256,1024,2048,4096 on MPS/CPU)",
    )
    p.add_argument("--n-seqs", type=int, default=8, help="Evaluation sequences per context length (default: 8)")
    p.add_argument("--bs", type=int, default=2, help="Evaluation batch size for L < 2048 (default: 2; L>=2048 uses bs=1)")
    p.add_argument("--decode-steps", type=int, default=16, help="Autoregressive decode steps after prefill (0 to skip)")
    p.add_argument("--no-warmup", action="store_true", help="Skip untimed warmup pass before each horizon")
    p.add_argument("--device", default=default_dev, help=f"Compute device (default: {default_dev})")
    p.add_argument("--out-dir", default=None, help="Output directory for eval_report.json (default: checkpoint directory)")
    p.add_argument("--hard-eval", action="store_true", help="Also run non-saturated 4-pillar hard_eval_suite (4K BPE models)")
    p.add_argument("--hard-adapt-steps", type=int, default=100, help="Few-shot adaptation steps for --hard-eval (default: 100)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    val_bin = Path(args.val_bin) if args.val_bin else (Path(args.data_dir) / "val.bin" if args.data_dir else None)
    if val_bin is None:
        raise ValueError("Provide --data-dir <dir> or --val-bin <path>")

    meta_path = Path(args.meta) if args.meta else (val_bin.parent / "meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found at {meta_path}; pass --meta explicitly")
    meta = json.loads(meta_path.read_text())

    bytes_per_tok = float(meta["bytes_per_tok"])
    if not (math.isfinite(bytes_per_tok) and bytes_per_tok > 0.0):
        raise ValueError(f"Invalid bytes_per_tok={bytes_per_tok} in {meta_path}")

    device = torch.device(args.device)
    use_bf16 = device.type == "cuda"

    if args.eval_lens:
        eval_lens = [int(x.strip()) for x in args.eval_lens.split(",") if x.strip()]
    elif device.type == "cuda":
        eval_lens = [2048, 8192, 16384, 32768]
    else:
        eval_lens = [256, 1024, 2048, 4096]

    model, ckpt_info = _load_checkpoint_model(ckpt_path, device)
    meta_vocab = int(meta["vocab_size"])
    if meta_vocab != ckpt_info["vocab_size"]:
        raise ValueError(
            f"Vocab mismatch: checkpoint vocab_size={ckpt_info['vocab_size']} vs meta.json vocab_size={meta_vocab}"
        )

    val_arr = _load_val_memmap(val_bin, meta_vocab)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[eval_suite] arch={ckpt_info['arch']} preset={ckpt_info['preset']} step={ckpt_info['step']} "
        f"params={ckpt_info['params']:,} device={device} bf16={use_bf16} "
        f"val_tokens={len(val_arr):,} bytes/tok={bytes_per_tok:.4f}"
    )
    print(f"  {'L':>6} | {'val_bpb':>8} | {'val_nll':>8} | {'prefill tok/s':>13} | {'decode tok/s':>12} | {'state/KV':>14}")
    print("  " + "-" * 74)

    t_start = time.perf_counter()
    horizons: list[dict[str, Any]] = []
    for L in eval_lens:
        res = evaluate_horizon(
            model=model,
            val_arr=val_arr,
            seq_len=L,
            bytes_per_tok=bytes_per_tok,
            device=device,
            use_bf16=use_bf16,
            n_seqs=args.n_seqs,
            bs=args.bs,
            decode_steps=args.decode_steps,
            warmup=not args.no_warmup,
        )
        horizons.append(res)
        if res["status"] == "ok":
            mem_str = f"{res['state_kv_mb']:.2f} MB" if res["state_kv_mb"] >= 1.0 else f"{res['state_kv_kb']:.1f} KB"
            dec_str = f"{res['decode_tok_per_s']:12.1f}" if res["decode_tok_per_s"] is not None else f"{'n/a':>12}"
            print(
                f"  {L:6d} | {res['val_bpb']:8.4f} | {res['val_nll']:8.4f} | "
                f"{res['prefill_tok_per_s']:13.1f} | {dec_str} | {mem_str:>14}"
            )
        else:
            print(f"  {L:6d} | SKIPPED ({res['reason']})")

    hard_eval_results: Optional[dict[str, Any]] = None
    if args.hard_eval:
        if meta_vocab != 4096:
            print(f"[eval_suite] Skipping --hard-eval (requires 4096 local BPE vocab, got {meta_vocab})")
        else:
            from rung1.bpe_tokenizer import FastByteBPE
            from rung15.archive.hard_eval_suite import run_hard_eval_for_model

            tok = FastByteBPE.train_or_load(4096)
            print(f"[eval_suite] Running 4-pillar non-saturated hard_eval_suite (adapt_steps={args.hard_adapt_steps})...")
            hard_eval_results = run_hard_eval_for_model(
                model=model, tok=tok, device=device, adapt_steps=args.hard_adapt_steps
            )
            print(f"[eval_suite] Hard Eval Summary: {json.dumps(hard_eval_results)}")

    total_wall_s = time.perf_counter() - t_start
    report = {
        "checkpoint": ckpt_info,
        "dataset": {
            "val_bin": str(val_bin.resolve()),
            "meta_path": str(meta_path.resolve()),
            "val_tokens": int(len(val_arr)),
            "vocab_size": meta_vocab,
            "bytes_per_tok": bytes_per_tok,
            "tokenizer": meta.get("tokenizer"),
            "source": meta.get("source"),
        },
        "eval_config": {
            "device": str(device),
            "bf16": use_bf16,
            "eval_lens": eval_lens,
            "n_seqs": args.n_seqs,
            "bs": args.bs,
            "decode_steps": args.decode_steps,
            "hard_eval": bool(args.hard_eval),
        },
        "horizons": horizons,
        "hard_eval": hard_eval_results,
        "eval_wall_s": round(total_wall_s, 2),
    }

    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[eval_suite] Saved structured report -> {report_path} ({total_wall_s:.2f}s)")


if __name__ == "__main__":
    main()
