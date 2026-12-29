"""One matched training arm or a 153-update intervention from its snapshot."""

import argparse
import hashlib
import json
import shutil
import tomllib
from pathlib import Path

import torch

from anchor_kda.cuda import get_triton_status, run_triton_selftest

from .backbone import MemmapTokenStream
from .evaluate import Fresh
from .training import train

HERE = Path(__file__).resolve().parent
RECIPE = tomllib.loads((HERE / "configs/matched.toml").read_text())
ARMS = {k: v for k, v in RECIPE.items() if isinstance(v, dict)}


def run(args):
    arm = ARMS[args.variant]
    tag = arm["tags"][RECIPE["seeds"].index(args.seed)]
    stop = RECIPE["stop"]
    if args.switch:
        if args.variant not in ("detached", "signed") or not args.snapshot:
            raise ValueError("A switch requires a Signed or Detached snapshot")
        if args.seed == 2026 or (args.variant == "signed") != (args.switch == "off"):
            raise ValueError(
                "Table 2 uses seeds 42/137, Signed → off or Detached → on/direction/strength"
            )
        stop = args.snapshot + 153
    plan = dict(tag=tag, variant=args.variant, seed=args.seed, stop=stop, switch=args.switch)
    print(json.dumps(plan))
    if args.dry_run:
        return
    if (
        not torch.cuda.is_available()
        or not get_triton_status(torch.device("cuda"))["fla_chunk_kda_active"]
    ):
        raise RuntimeError("The matched study requires CUDA and FLA KDA")
    if not run_triton_selftest(torch.device("cuda")).get("kda_fla_bf16_bwd_ok"):
        raise RuntimeError("FLA KDA backward preflight failed")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = args.data / "data/train.bin"
    with data.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    reference = json.loads((HERE.parent / "paper/results/overlap_audit_exact.json").read_text())[
        "meta"
    ]
    if digest != reference["train_bin_sha256"]:
        raise ValueError("Training stream differs from the paper")
    for domain, expected in reference["hold200_sha256"].items():
        if (
            hashlib.sha256((args.data / "hold200" / (domain + ".npz")).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(f"{domain} holdout differs from the paper")
    evaluator = Fresh(args.data / "hold200")
    stream = MemmapTokenStream(str(data), 50304)
    root = args.out
    if args.switch:
        source = root / tag / f"snapshot{args.snapshot}.pt"
        if not source.is_file():
            raise FileNotFoundError(source)
        root = root / f"switch_{args.snapshot}_{args.switch}"
        (root / tag).mkdir(parents=True)
        shutil.copyfile(source, root / tag / "resume.pt")
    root.mkdir(exist_ok=True, parents=True)
    train(
        tag,
        root,
        stream,
        50304,
        False,
        stop=stop,
        data_sha=digest,
        evaluate=evaluator,
        eval_steps={stop} if args.switch else set(RECIPE["evaluation_steps"]),
        snapshots=() if args.switch else tuple(RECIPE["snapshots"]),
        resume=bool(args.switch),
        branch=args.switch,
        arm=(arm["variant"], args.seed, 200),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=ARMS, default="signed")
    parser.add_argument("--seed", type=int, choices=RECIPE["seeds"], default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/matched"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--snapshot", type=int, choices=RECIPE["snapshots"])
    parser.add_argument("--switch", choices=("on", "off", "direction", "strength"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true", help="Print the resolved plan only")
    action.add_argument("--train", action="store_true", help="Train on the local CUDA device")
    args = parser.parse_args()
    if bool(args.snapshot) != bool(args.switch):
        parser.error("--snapshot and --switch must be used together")
    run(args)


if __name__ == "__main__":
    main()
