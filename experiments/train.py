"""One matched training arm or a 153-update intervention from its snapshot."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import torch

from anchor_kda.cuda import get_triton_status, run_triton_selftest

from .backbone import MemmapTokenStream
from .evaluate import Fresh
from .training import ARMS, RECIPE, _check_resume_fields, train

HERE = Path(__file__).resolve().parent


def verify_inputs(data_root, reference, allow_different):
    def sha(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    train_hash = sha(data_root / "data/train.bin")
    pools = {d: sha(data_root / "hold200" / f"{d}.npz") for d in ("code", "eng")}
    matches = train_hash == reference["train_bin_sha256"] and pools == reference["hold200_sha256"]
    if not matches:
        if not allow_different:
            raise ValueError("Training stream or validation pools differ from the paper")
        warnings.warn(
            "Independent run with different inputs. Exclude from paper replay.", RuntimeWarning
        )
    return dict(train_bin_sha256=train_hash, hold200_sha256=pools, paper_data_match=matches)


# Appendix B and exploratory pilot controls are separate from the six Table 1 arms.
APPENDIX = {
    "logn": dict(variant="logn", tags=["B13", "B14", "B15"]),
    "signed_logn": dict(variant="signed_logn", tags=["B16", "B17", "B18"]),
    "relu": dict(variant="rectified", tags=["R01", "R02"]),
}


def run(args):
    arm = (ARMS | APPENDIX)[args.variant]
    if args.variant == "relu" and (args.seed == 2026 or args.full_schedule):
        raise ValueError("ReLU controls used seeds 42 and 137 at 40M tokens")
    tag = arm["tags"][RECIPE["seeds"].index(args.seed)]
    stop = 30517 if args.full_schedule else RECIPE["stop"]
    if args.variant == "relu":
        stop = 1220
    if args.initial_rule and args.variant != "detached":
        raise ValueError("Use Detached as the source of a from-scratch intervention")
    if args.switch:
        if args.variant not in ("signed", "detached") or not args.snapshot:
            raise ValueError("Switches require a Signed or Detached snapshot")
        if (args.variant, args.switch) in {("signed", "on"), ("detached", "off")}:
            raise ValueError("Select an intervention that changes the backward rule")
        stop = args.snapshot + 153
    published = (
        not args.initial_rule
        and not args.full_schedule
        and (
            not args.switch
            or (
                args.seed != 2026
                and (
                    (args.variant == "detached" and args.switch in ("direction", "strength", "on"))
                    or args.switch == "off"
                )
            )
        )
    )
    plan = dict(
        tag=tag,
        variant=args.variant,
        seed=args.seed,
        stop=stop,
        switch=args.switch,
        initial_rule=args.initial_rule,
        published_design=published,
        snapshot=args.snapshot,
        resume=str(args.resume) if args.resume else None,
    )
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
    root = args.out
    control = None
    source = args.resume
    if args.initial_rule:
        root = root / f"from_start_{args.initial_rule}"
    if args.switch:
        source = root / tag / f"snapshot{args.snapshot}.pt"
        log = root / tag / "progress.jsonl"
        if not log.is_file():
            raise FileNotFoundError(log)
        control = {r["step"]: r for r in map(json.loads, log.read_text().splitlines())}
        if not {args.snapshot + 1, stop}.issubset(control):
            raise ValueError("Complete the uninterrupted arm including both control records first")
        root = root / f"switch_{args.snapshot}_{args.switch}"
    if source:
        if not source.is_file():
            raise FileNotFoundError(source)
        # Validate full checkpoint fields before hashing multi-GB inputs or creating output dirs.
        _check_resume_fields(torch.load(source, map_location="cpu", weights_only=True), False)
    if (root / tag).exists():
        raise FileExistsError(
            f"Use a fresh output directory to preserve previous runs: {root / tag}"
        )
    data = args.data / "data/train.bin"
    reference = json.loads((HERE.parent / "paper/results/overlap_audit_exact.json").read_text())[
        "meta"
    ]
    inputs = verify_inputs(args.data, reference, args.allow_different_data)
    evaluator = Fresh(args.data / "hold200", thorough=() if args.switch else RECIPE["thorough"])
    stream = MemmapTokenStream(str(data), 50304)
    root.mkdir(exist_ok=True, parents=True)
    train(
        tag,
        root,
        stream,
        50304,
        False,
        stop=stop,
        data_sha=inputs["train_bin_sha256"],
        inputs=inputs,
        checkpoint=source,
        expected_step=args.snapshot,
        initial_rule=args.initial_rule,
        control=control,
        evaluate=evaluator,
        eval_steps={stop} if args.switch else set(RECIPE["evaluation_steps"]) | {stop},
        snapshots=() if args.switch else tuple(s for s in RECIPE["snapshots"] if s < stop),
        resume=source is not None,
        branch=args.switch,
        arm=(arm["variant"], args.seed, 1000 if args.full_schedule else 200),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=ARMS | APPENDIX, default="signed")
    parser.add_argument("--seed", type=int, choices=RECIPE["seeds"], default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/matched"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--snapshot", type=int, choices=RECIPE["snapshots"])
    interventions = ("direction", "strength", "per_token", "per_head")
    parser.add_argument("--switch", choices=("on", "off", *interventions))
    parser.add_argument(
        "--initial-rule", choices=interventions, help="Exploratory rule from step one"
    )
    parser.add_argument(
        "--resume", type=Path, help="Resume a main-arm snapshot into a new output directory"
    )
    parser.add_argument("--full-schedule", action="store_true", help="Continue through 1B tokens")
    parser.add_argument(
        "--allow-different-data", action="store_true", help="Label unmatched inputs as independent"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true", help="Print the resolved plan only")
    action.add_argument("--train", action="store_true", help="Train on the local CUDA device")
    args = parser.parse_args()
    if bool(args.snapshot) != bool(args.switch):
        parser.error("--snapshot and --switch must be used together")
    if args.switch and (args.resume or args.initial_rule or args.full_schedule):
        parser.error("--switch uses its own snapshot and 153-update horizon")
    try:
        run(args)
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
