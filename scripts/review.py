"""Recreate the historical relative paths without changing any frozen file."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


def check_hashes(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum failed for {name}")


def same_summary(a, b):
    """Allow only floating-point roundoff from different SciPy builds."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_summary(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-12)
    return a == b


def stage(work):
    check_hashes(PAPER)
    # Compare every exported audit record against the original full manifest.
    historical = {
        name: sha
        for sha, name in (
            line.split() for line in (PAPER / "audits/original.sha256").read_text().splitlines()
        )
    }
    for path in (PAPER / "audits/original").iterdir():
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.name not in historical:
            raise ValueError(f"Unexpected file in audits/original: {path.name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != historical[path.name]:
            raise ValueError(f"Original audit mismatch: {path.name}")
    ignore = shutil.ignore_patterns("__pycache__", ".DS_Store", ".pytest_cache")
    for origin, target in [
        ("verification", "paper"),
        ("figures", "paper/figures"),
        ("archive_probes", "paper/archive_probes"),
        ("results/scaling", "rung2_gpu"),
        ("audits/original", "output/audit-6533737"),
        ("audits/revision-b028f95", "output/revision-b028f95"),
    ]:
        shutil.copytree(PAPER / origin, work / target, ignore=ignore)
    for pattern in ("anchor_kda.*", "references.bib", "results/*.json"):
        for src in PAPER.glob(pattern):
            shutil.copyfile(src, work / "paper" / src.name)
    shutil.copyfile(ROOT / "LICENSE", work / "LICENSE")
    shutil.copyfile(ROOT / "benchmarks/decode.py", work / "paper/decode_bench.py")
    # Only the historical reviewer workspace has these import names.
    for path, exports in {
        "fast_decode": "anchor_kda.decode import FastKDADecoder, _rms_norm",
        "rung1/baselines_2026/gated_deltanet": "anchor_kda.core import RMSNorm",
        "rung15/fast_ops": "anchor_kda.ops import fast_causal_conv4, fast_chunkwise_deltanet",
        "rung15/sota_2026_models": "anchor_kda.kda import fast_chunkwise_kda",
        "rung2_gpu/eval_suite": "experiments.checkpoint import _load_checkpoint_model",
        "rung2_gpu/peer_models": "anchor_kda.peers import gdn_chunk",
    }.items():
        target = work / (path + ".py")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("from " + exports + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "test", "build", "export", "plot"])
    parser.add_argument("--destination", type=Path, help="New directory for export")
    parser.add_argument(
        "--checkpoints", type=Path, help="External root containing rung2_gpu/stage*_ckpts"
    )
    args = parser.parse_args()
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.getenv("PYTHONPATH")))),
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    if args.action == "export":
        if not args.destination:
            parser.error("Specify --destination")
        if args.destination.exists():
            parser.exit(1, f"Destination already exists: {args.destination}\n")
        args.destination.mkdir(parents=True)
        stage(args.destination)
        # The revision note links to the repository layout, not this temporary layout.
        note = args.destination / "output/revision-b028f95/README.md"
        public = "https://github.com/AndreiBucur/anchor-kda/blob/main/"
        note.write_text(
            note.read_text()
            .replace("../original/", "../audit-6533737/")
            .replace("../../results/", "../../paper/")
            .replace("../../../tests/", public + "tests/")
            .replace("../../README.md#audit-history", public + "paper/README.md#audit-history")
        )
        for folder in ("anchor_kda", "experiments", "benchmarks"):
            shutil.copytree(
                ROOT / folder,
                args.destination / folder,
                ignore=shutil.ignore_patterns("__pycache__", "*.pt", ".DS_Store"),
            )
        return
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage(work)

        def run(*cmd):
            subprocess.run([sys.executable, *cmd], cwd=work, env=env, check=True)

        if args.action == "test":
            run("-m", "pytest", "-q", "paper/tests")
        elif args.action == "build":
            run("paper/package_review.py")
            dist = ROOT / "dist"
            dist.mkdir(exist_ok=True)
            for name in ["paper/arxiv_anchor_kda.tar.gz", "output/anchor_kda_review.zip"]:
                shutil.copyfile(work / name, dist / Path(name).name)
            shutil.copyfile(work / "paper/anchor_kda.pdf", PAPER / "anchor_kda.pdf")
            print("Built paper/anchor_kda.pdf and both archives in dist/")
        elif args.action == "plot":
            run("paper/trajectory.py", "--plot")
            shutil.copyfile(work / "paper/figures/trajectory.png", PAPER / "figures/trajectory.png")
        else:
            if args.checkpoints:
                if not args.checkpoints.is_dir():
                    parser.exit(1, f"Checkpoints root not found: {args.checkpoints}\n")
                for stage_id in (3, 4, 5):
                    path = Path(f"rung2_gpu/stage{stage_id}_ckpts")
                    src = args.checkpoints / path
                    if not src.is_dir():
                        parser.exit(1, f"Missing checkpoint directory: {src}\n")
                    (work / path).symlink_to(src.resolve(strict=True))
            run("paper/verify_tables.py", *(["--require-checkpoints"] if args.checkpoints else []))
            for program in [
                "lint_paper",
                "trajectory",
                "audit_tier_a",
                "overlap_audit",
                "v0_mechanism_200m",
                "factorial_2x2_200m",
                "convex_200m",
                "rope_tf_1b",
                "level1_eval",
                "paired_controls",
            ]:
                if program == "lint_paper":
                    flags = ["--check-pdf"]
                elif program == "audit_tier_a":
                    flags = []
                else:
                    flags = ["--verify"]
                run("-m", "paper." + program, *flags)
            run("-c", "from paper.kda_evidence import evidence; evidence()")
            run("-c", "import paper.tier_a_causal_suite")
            run(
                "-c",
                "from paper.archive_probes.transfer_results import load_results; load_results()",
            )
            result = subprocess.check_output(
                [sys.executable, "output/audit-6533737/aggregate.py"], cwd=work, env=env
            )
            expected = json.loads((work / "output/audit-6533737/aggregate.json").read_text())
            if not same_summary(json.loads(result), expected):
                raise ValueError("Historical aggregate differs from saved record")
            print("Paper checks passed. No training or checkpoint scoring performed.")


if __name__ == "__main__":
    main()
