"""Small offline audit package. Include scores, protocols and a stdlib-only verifier."""

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OUTPUT = HERE.parents[1] / "output"
PARENT_DOCS = frozenset({"FEEDBACK_PRIOR_WORK"})
SCORES = (
    "replay_content_0",
    "replay_content_1",
    "replay_content_summary",
    "replay_0",
    "replay_1",
    "replay_2",
    "replay_3",
    "replay_summary",
    "repair_age_0",
    "repair_age_1",
    "repair_age_2",
    "repair_age_3",
    "repair_age_summary",
    "repair_intact_0",
    "repair_intact_1",
    "repair_practice",
    "repair_new_intact_0",
    "repair_new_intact_1",
    "repair_new_practice",
    "repair_0",
    "repair_1",
    "repair_new_0",
    "repair_new_1",
    "repair_summary",
    "repair_new_summary",
    "steer_repeat_0",
    "steer_repeat_1",
    "steer_repeat_summary",
    "steer_0",
    "steer_1",
    "steer_summary",
    "choice_scores",
    "choice_time",
    "choice_summary",
    "choice_time_summary",
    "codebook1_0",
    "codebook1_1",
    "codebook_check",
    "codebook0_0",
    "codebook0_1",
    "codebook_summary",
    "reuse_0",
    "reuse_1",
    "steady_0",
    "steady_1",
    "local_0",
    "local_1",
    "current_0",
    "current_1",
    "current_summary",
    "depth_scores",
    "taps_scores",
    "route_confirm",
    "route_screen",
    "route_manifest",
    "reuse_summary",
    "steady_summary",
    "local_summary",
    "tap_weights",
    "reuse_code",
    "reuse_eng",
    "clip_0",
    "clip_1",
    "route_summary",
)
PROTOCOLS = (
    "REPLAY_CONTENT",
    "REPLAY_DESIGN",
    "REPLAY_RESULTS",
    "REPLAY_TABLES",
    "REPAIR_AGE_DESIGN",
    "REPAIR_AGE_RESULTS",
    "REPAIR_AGE_TABLES",
    "REPAIR_DESIGN",
    "REPAIR_PRACTICE",
    "FEEDBACK_PRIOR_WORK",
    "REPAIR_SPECIFICITY",
    "REPAIR_RESULTS",
    "REPAIR_TABLES",
    "STEER_DESIGN",
    "STEER_REPEAT",
    "STEER_CONTROL",
    "STEER_RESULTS",
    "STEER_TABLES",
    "CHOICE_DESIGN",
    "CHOICE_TIME",
    "CHOICE_RESULTS",
    "CHOICE_TABLES",
    "CODEBOOK_RESULTS",
    "CODEBOOK_DESIGN",
    "ROUTE_DESIGN",
    "ROUTE_CONFIRM",
    "ROUTE_DISTANCE",
    "REUSE_DESIGN",
    "STEADY_DESIGN",
    "LOCAL_DESIGN",
    "CURRENT_CHECK",
    "DEPTH_DESIGN",
    "TAPS_DESIGN",
)
README = """# Offline audit of shared-value experiments

Extract this directory and run `python3 verify_feedback.py` with Python 3.10 or later. No third-party libraries, checkpoint downloads, credentials or GPU are needed. Read the included PDF for study context and the protocols for the order of the tests.

The verifier uses the per-window results to recompute the primary paired training differences and 95% Student intervals, mean layer and source effects after removing archive overlaps, top-choice transitions and loss curvature at both training checkpoints, and selected integrity checks. It compares those values to archived summaries. It does not retrain models, regenerate scores, independently validate checkpoint identities or reproduce the document bootstrap. SHA256SUMS detects accidental changes after packaging. It is not a trusted signature.

The training studies use six initial dropout conditions, a separate confirmation with three conditions, and an exploratory source study paired to the first study. The first and third have the same seed IDs. The current-only follow-up reuses the second panel. The frozen codebook study reuses the known small-model references. The steering study uses two groups of eight additional starts, one per small evaluation panel. The repair study replays eight steering teachers and fits eight new teachers. Each supplies six paired repairs and two matched controls trained with both inputs present. The controls replay the same teachers. The training-time follow-up continues the second group from 240 to 960 steps. It contributes no independent new starts. The verifier pairs sites and ages within a start. The replay study uses the same eight saved trajectories and compares adapters trained on different training batches. The checker verifies the paired differences, common batch digests across ages and the exploratory comparison of how all eight frozen models predict the same texts. Exact training overlap counts are aggregated from the saved indicators. The checker cannot rescan the training streams. The 68M tests reuse two training starts. The 40M and 200M checkpoints are from the same training trajectories.

The package contains score arrays, inference and training metadata, hashed source IDs, protocol notes, a manuscript and a standalone checker. No training corpus, model weights, raw validation text or cloud credentials are included. The project keeps full scoring, training and analysis code separately.
"""


def source_path(name: str) -> Path:
    stem = Path(name).stem
    if name == "verify_feedback.py" or (name.endswith(".md") and stem in PARENT_DOCS):
        return PAPER / name
    return HERE / name


def build(out: Path | str | None = None) -> Path:
    path = OUTPUT / "feedback_review.zip" if out is None else Path(out)
    payload = {
        "verify_feedback.py": source_path("verify_feedback.py").read_bytes(),
        **{
            name: source_path(name).read_bytes()
            for name in ([s + ".json" for s in SCORES] + [s + ".md" for s in PROTOCOLS])
        },
    }
    payload["README.md"] = README.encode()
    pdf = OUTPUT / "pdf/feedback_and_value_reuse_expanded.pdf"
    payload[pdf.name] = pdf.read_bytes()
    payload["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(payload.items())
    ).encode()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        staged = tmp_dir / path.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as z:
            for name, value in payload.items():
                z.writestr(name, value)
        extract_dir = tmp_dir / "extracted"
        with ZipFile(staged) as z:
            bad = z.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupt archive entry: {bad}")
            z.extractall(extract_dir)
        subprocess.run(
            [sys.executable, "-I", "-S", "verify_feedback.py"],
            cwd=extract_dir,
            check=True,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(staged.read_bytes())
    print(path, path.stat().st_size)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build and offline-verify the archived companion review package."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT / "feedback_review.zip",
        help="Destination zip path (default: output/feedback_review.zip).",
    )
    args = parser.parse_args(argv)
    build(args.out)


if __name__ == "__main__":
    main()
