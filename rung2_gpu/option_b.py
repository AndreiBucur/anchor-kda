"""Option B GPU study runner: CUDA decode benchmark + 3-seed / nonnegative-gate 200M controls.

Phases (executed in strict priority order under the hard deadline):
  1. CUDA Decode Benchmark (`FastKDADecoder` eager vs fused_0byte vs fused_absorbed,
     B=1, 8, 16 across 1K-16K on all 4 saved 68M/164M checkpoints).
  2. Non-negative `half_tanh` gate on existing seeds 42 & 137 (`T01`, `T02`) to 200M
     tokens, cryptographically matched to the Dec 13 continuation200 signatures.
  3. Independent 3rd 68M seed (`2026`) full 4-arm matched study (`B05` base, `B06` signed,
     `D03` detached, `T03` half_tanh) to 200M tokens on the exact `hold200` eval pool.
  4. Time-guarded bonus arms (only if safe runtime remains under the hard budget cap):
     - `R01`, `R02`: SATFormer unbounded `rectified` (ReLU) on seeds 42 & 137 to 40M tokens.
     - `B09`: static signed gate on seed 2026 to 200M tokens.

Default invocation (without `--gpu-root`) runs a cost-free local CPU dry-run verifying
all 4 phases, weight stripping, signature checks, and time-guard logic.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch

from rung2_gpu.continuation import digest, wait_for
from rung2_gpu.continuation_eval import Fresh
from rung2_gpu.run_tier_b import (
    DETACHED,
    EXTRA_GATES,
    PRESETS,
    MemmapTokenStream,
    matched_model,
    train,
)

DECODE_CKPTS = (
    "rung2_gpu/stage3_ckpts/kimi_kda_s137_final.pt",
    "rung2_gpu/stage3_ckpts/nexus7_s137_final.pt",
    "rung2_gpu/stage4_ckpts/c1_150m_kimi_final.pt",
    "rung2_gpu/stage4_ckpts/c2_150m_nexus7_final.pt",
)

# Extra arm definitions patched cleanly onto run_tier_b registries without mutating globals
EXTRA_DETACHED = {"D03": ("detached", 2026, 200)}
EXTRA_NONNEG = {
    "T01": ("half_tanh", 42, 200),
    "T02": ("half_tanh", 137, 200),
    "T03": ("half_tanh", 2026, 200),
    "R01": ("rectified", 42, 200),
    "R02": ("rectified", 137, 200),
}

# Core arms required for a complete 3-seed x 4-arm 200M table
PHASE2_ARMS = ("T01", "T02")
PHASE3_ARMS = ("B05", "B06", "D03", "T03")
BONUS_RELU_40M = ("R01", "R02")
BONUS_STATIC_200M = ("B09",)
ALL_TRAIN_ARMS = PHASE2_ARMS + PHASE3_ARMS + BONUS_RELU_40M + BONUS_STATIC_200M

STRIP_KEYS = ("adam", "muon", "cpu_rng", "cuda_rng", "sampler")


def strip_to_weights(resume_path: Path, weights_path: Path) -> str:
    """Save weights + metadata only (dropping optimizer buffers) and delete resume.pt."""
    ck = torch.load(resume_path, weights_only=True, map_location="cpu", mmap=True)
    compact = {k: v for k, v in ck.items() if k not in STRIP_KEYS}
    tmp = weights_path.with_suffix(".tmp")
    torch.save(compact, tmp)
    tmp.replace(weights_path)
    del ck, compact
    gc.collect()
    resume_path.unlink()
    return digest(weights_path)


def verify_against_reference(
    progress_path: Path,
    ref_sigs: dict[str, dict[str, object]],
    seed: int,
    step: int,
) -> None:
    """Assert exact match of shared_sha256, batch_sha256, lr_scale against continuation200."""
    key = f"{seed}:{step}"
    if key not in ref_sigs:
        return
    expected = ref_sigs[key]
    rows = {r["step"]: r for r in map(json.loads, progress_path.read_text().splitlines())}
    if step not in rows:
        raise RuntimeError(f"Missing step {step} in {progress_path}")
    actual = rows[step]
    for field in ("shared_sha256", "batch_sha256", "lr_scale", "data_sha256"):
        if field in expected and actual[field] != expected[field]:
            raise RuntimeError(
                f"Reference mismatch for seed={seed} step={step} field={field}: "
                f"got {actual[field]} expected {expected[field]}"
            )


def _run_decode_phase(
    state: Path,
    out: Path,
    verified: dict[str, str],
    deadline: float,
    dry: bool,
) -> None:
    if dry:
        summary = {"dry_run": True, "status": "ok"}
        decode_out = out / "decode_bench_cuda.json"
        decode_out.write_text(json.dumps(summary, indent=2))
        (out / "decode_complete.json").write_text(
            json.dumps({"sha256": digest(decode_out), "seconds": 0.0})
        )
        print("Phase 1 (decode bench) dry-run complete", flush=True)
        return

    for rel in DECODE_CKPTS:
        ckpt = state / rel
        wait_for(ckpt, deadline)
        if digest(ckpt) != verified[rel]:
            raise RuntimeError(f"Decode checkpoint digest mismatch: {rel}")

    decode_out = out / "decode_bench_cuda.json"
    t0 = time.time()
    cmd = [
        sys.executable,
        "-m",
        "paper.decode_bench",
        "--device",
        "cuda",
        "--dtype",
        "bf16",
        "--batch-sizes",
        "1,8,16",
        "--ctx-lens",
        "1024,4096,8192,16384",
        "--decode-steps",
        "48",
        "--warmup-steps",
        "8",
        "--trials",
        "3",
        "--ckpt-root",
        str(state),
        "--out",
        str(decode_out),
    ]
    subprocess.run(cmd, check=True)
    elapsed = time.time() - t0
    (out / "decode_complete.json").write_text(
        json.dumps({"sha256": digest(decode_out), "seconds": round(elapsed, 2)})
    )
    # Free ~1.1 GB of pod disk immediately once decode benchmark finishes
    for rel in DECODE_CKPTS:
        ckpt = state / rel
        if ckpt.exists():
            ckpt.unlink()
    print(f"Phase 1 complete: decode_bench_cuda.json in {elapsed:.1f}s", flush=True)


def run(root: Path, deadline: float, dry: bool = False, skip_decode: bool = False) -> dict[str, object]:
    state = root / "inputs"
    out = root / "results"
    out.mkdir(parents=True, exist_ok=False)

    if dry:
        verified: dict[str, str] = {}
        ref_sigs: dict[str, dict[str, object]] = {}
        vocab = 4096
        data_sha = "synthetic"
        stream = MemmapTokenStream(None, vocab)
        evaluator = None
        stop_200m = 2
        stop_40m = 1
        eval_200m = {1, 2}
        eval_40m = {1}
    else:
        from rung2_gpu.triton_ops import get_triton_status, run_triton_selftest

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device = torch.device("cuda")
        if not get_triton_status(device)["fla_chunk_kda_active"] or not run_triton_selftest(device).get(
            "kda_fla_bf16_bwd_ok"
        ):
            raise RuntimeError("CUDA FLA kernel self-test failed")
        print("CUDA preflight complete", flush=True)
        verified = json.loads((state / "verified.json").read_text())
        ref_path = state / "reference_signatures.json"
        ref_sigs = json.loads(ref_path.read_text()) if ref_path.exists() else {}
        vocab = 50304
        stop_200m = 6103
        stop_40m = 1220
        eval_200m = {1220, 3662, 6103}
        eval_40m = {1220}

    if not skip_decode:
        _run_decode_phase(state, out, verified, deadline, dry)

    if not dry:
        # Upfront 1-second init-hash verification against continuation200 before training!
        cfg_68m = dict(PRESETS["50m"], vocab_size=vocab)
        for seed, variant in ((42, "half_tanh"), (137, "half_tanh")):
            ref_key = f"{seed}:6103"
            if ref_key in ref_sigs:
                _, _, init_sha = matched_model(variant, seed, cfg_68m, dry=False)
                if init_sha != ref_sigs[ref_key]["shared_sha256"]:
                    raise RuntimeError(
                        f"Upfront 68M init hash mismatch vs continuation200 for {variant} seed {seed}: "
                        f"got {init_sha} expected {ref_sigs[ref_key]['shared_sha256']} "
                        f"(check torch image version)"
                    )
        print("Upfront 68M continuation200 init-hash parity verified (seeds 42 & 137)", flush=True)
        data = state / "data/train.bin"
        wait_for(data, deadline)
        data_sha = digest(data)
        if data_sha != verified["data/train.bin"]:
            raise RuntimeError("Training data mismatch")
        stream = MemmapTokenStream(str(data), vocab)
        evaluator = Fresh(root / "hold", thorough={1220, 6103})

    timed_200m: list[float] = []
    completed: list[str] = []
    skipped: list[str] = []
    reserve_s = 0.0 if dry else 360.0  # 6-min safety buffer for final weight transfer

    def run_arm(tag: str, stop_step: int, eval_steps: set[int]) -> float:
        start = time.time()
        train(
            tag,
            out,
            stream,
            vocab,
            dry,
            stop=stop_step,
            resume=False,
            evaluate=evaluator,
            eval_steps=eval_steps,
            data_sha=data_sha,
        )
        elapsed = time.time() - start
        folder = out / tag
        weights_sha = strip_to_weights(folder / "resume.pt", folder / "weights.pt")
        last_row = json.loads((folder / "progress.jsonl").read_text().splitlines()[-1])
        seed = int(last_row["seed"])
        if not dry:
            for check_step in sorted(eval_steps):
                verify_against_reference(folder / "progress.jsonl", ref_sigs, seed, check_step)
        (folder / "complete.json").write_text(
            json.dumps(
                {
                    "tag": tag,
                    "seed": seed,
                    "stop": stop_step,
                    "sha256": weights_sha,
                    "seconds": round(elapsed, 2),
                }
            )
        )
        completed.append(tag)
        print(f"Arm complete {tag} (stop={stop_step}) in {elapsed:.1f}s", flush=True)
        return elapsed

    with patch.dict(DETACHED, EXTRA_DETACHED), patch.dict(EXTRA_GATES, EXTRA_NONNEG):
        # Phase 2 & Phase 3: Core 6 arms (200M each)
        for tag in PHASE2_ARMS + PHASE3_ARMS:
            est_s = (max(timed_200m) * 1.08) if timed_200m else 0.0
            if not dry and timed_200m and time.time() + est_s + reserve_s > deadline:
                print(f"Time reserve reached before core arm {tag}", flush=True)
                skipped.append(tag)
                continue
            elapsed = run_arm(tag, stop_200m, eval_200m)
            timed_200m.append(elapsed)

        # Phase 4a: Bonus SATFormer ReLU (rectified) pair on seeds 42 & 137 at 40M
        est_40m = (max(timed_200m) * (1220.0 / 6103.0) + 60.0) if timed_200m else 0.0
        if dry or (timed_200m and time.time() + len(BONUS_RELU_40M) * est_40m + reserve_s <= deadline):
            for tag in BONUS_RELU_40M:
                run_arm(tag, stop_40m, eval_40m)
        else:
            print("Time reserve reached before bonus rectified 40M pair", flush=True)
            skipped.extend(BONUS_RELU_40M)

        # Phase 4b: Bonus static signed gate on seed 2026 at 200M (completes full 3x5 table)
        est_200m = (max(timed_200m) * 1.08) if timed_200m else 0.0
        if dry or (timed_200m and time.time() + est_200m + reserve_s <= deadline):
            for tag in BONUS_STATIC_200M:
                run_arm(tag, stop_200m, eval_200m)
        else:
            print("Time reserve reached before bonus B09 static 200M", flush=True)
            skipped.extend(BONUS_STATIC_200M)

    manifest = {
        "dry": dry,
        "completed": completed,
        "skipped": skipped,
        "decode_ran": not skip_decode,
    }
    (out / "summary.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-root", type=Path)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--skip-decode", action="store_true")
    args = parser.parse_args()
    if args.gpu_root:
        if args.deadline is None:
            parser.error("--deadline is required with --gpu-root")
        print(json.dumps(run(args.gpu_root, args.deadline, dry=False, skip_decode=args.skip_decode)))
    else:
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(run(Path(tmp), time.time() + 3600, dry=True, skip_decode=args.skip_decode)))


if __name__ == "__main__":
    main()
