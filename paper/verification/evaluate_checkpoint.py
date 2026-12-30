"""Score a local matched-study checkpoint without changing the historical reports.

Run inside an exported reviewer workspace. Supports both archived weight-only
files and the public launcher's full training checkpoints.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from experiments.training import PRESETS, matched_model
from paper.clean_long_eval import eval_clean_single_doc
from paper.level1_eval import SWLA_CONDITIONS, eval_niah_with_vectors


def load(path, device, expected=None):
    """Hash the uncompressed bytes independently of any metadata in the file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    with tempfile.TemporaryFile() if path.suffix == ".zst" else path.open("rb") as src:
        if path.suffix == ".zst":
            subprocess.run(["zstd", "-qdc", "--", str(path.resolve())], stdout=src, check=True)
            src.seek(0)
        sha = hashlib.file_digest(src, "sha256").hexdigest()
        if expected and sha != expected:
            raise ValueError("Checkpoint SHA-256 mismatch")
        src.seek(0)
        ck = torch.load(src, map_location="cpu", weights_only=True)
    name = ck["variant"]
    if name not in (
        "base",
        "detached",
        "signed",
        "static",
        "half_tanh",
        "convex",
        "logn",
        "signed_logn",
    ):
        raise ValueError(f"Unsupported study arm {name}")
    model, _, _ = matched_model(name, ck["seed"], dict(PRESETS["50m"], vocab_size=50304), False)
    model.load_state_dict(ck["model"], strict=True)
    meta = {
        k: ck.get(k)
        for k in (
            "tag",
            "variant",
            "seed",
            "step",
            "initial_rule",
            "inputs",
            "shared_sha256",
            "batch_sha256",
        )
    }
    meta["sha256"] = sha
    return model.eval().to(device), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sha256", help="Expected digest of the uncompressed checkpoint")
    parser.add_argument(
        "--pool", type=Path, help="Also score the original validation-only 16K panel"
    )
    parser.add_argument("--retrieval", action="store_true", help="Score all four NIAH conditions")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not (args.retrieval or args.pool):
        parser.error("Choose --retrieval and/or --pool")
    if args.out.exists():
        parser.exit(1, f"Output file already exists: {args.out}\n")
    if args.pool:
        if not args.pool.is_file():
            parser.exit(1, f"Validation pool not found: {args.pool}\n")
        workspace = Path(__file__).resolve().parents[1]
        manifest = json.loads(
            (workspace / "output/revision-b028f95/validation_only.json").read_text()
        )
        with args.pool.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha != manifest["pool_sha256"]:
            parser.exit(1, "Validation pool differs from the original panel\n")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(1, "CUDA requested (--device cuda) but no CUDA device is available.\n")
    if not args.checkpoint.is_file():
        parser.exit(1, f"Checkpoint not found: {args.checkpoint}\n")
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else None
    try:
        model, meta = load(args.checkpoint, device, args.sha256)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    meta.update(
        protocol="independent",
        device=str(device),
        amp_dtype=str(dtype),
        torch_version=str(torch.__version__),
    )
    result = {"meta": meta}
    if args.pool:
        meta["pool_sha256"] = sha
        with np.load(args.pool) as pool:
            result["context"] = {
                mode: eval_clean_single_doc(
                    model, pool["code"], pool["eng"], device, dtype, logn_mode=mode
                )
                for mode in ("native", "ssmax_1.0")
            }
    if args.retrieval:
        result["retrieval"] = {
            name: eval_niah_with_vectors(model, 50304, device, dtype, use_swla=swla, logn_mode=mode)
            for name, swla, mode in SWLA_CONDITIONS
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
