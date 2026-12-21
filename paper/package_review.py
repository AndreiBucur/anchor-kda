"""Build the Paper 1 source archive and a small offline reviewer package."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
SOURCE = ("anchor_kda.tex", "figures/trajectory.png")
# Explicit allowlist. Exclude training data, weights, lab notes, and unrelated experiments.
REVIEW = [
    "LICENSE",
    "output/audit-6533737/filtered.json", "output/audit-6533737/report.json",
    *("rung2_gpu/" + name + "_results.json" for name in (
        "stage2_ablation", "stage2_nohh", "stage3_chinchilla", "stage4_scaling", "stage5_qwen_anchor")),
    *("paper/" + name for name in (
        *SOURCE, "anchor_kda.pdf", "verify_tables.py", "table_rows.py", "tier_tables.py",
        "revision_rows.py", "trajectory.py", "audit_tier_a.py", "tier_a_causal_suite.py")),
    *("paper/" + name + ".json" for name in (
        "trajectory", "overlap_audit_exact", "option_b_results", "continuation_results",
        "factorial_2x2_200m", "convex_200m", "v0_mechanism_200m", "tier_a_results",
        "clean_single_doc_68m_164m", "clean_validation_16k", "preflight_slices",
        "lambada_groups", "rope_tf_1b", "zeroshot_eval", "swla_niah", "swla_niah_200m_signed",
        "decode_bench_cuda", "decode_bench_cuda_v2")),
]
GUIDE = """# AnchorKDA review materials

Start with [the paper](paper/anchor_kda.pdf). Pages 1–3 cover the matched training
experiment, pages 4–5 test alternative interpretations and page 6 discusses scope.
The appendix preserves the earlier bundled experiments and decode measurements.

Run these from this directory with Python 3.11+, NumPy and SciPy installed.

    python3 paper/verify_tables.py
    python3 paper/trajectory.py --verify
    python3 paper/audit_tier_a.py

The checks compare 18 tables and selected text with the supplied results, recompute
the learning curves from window scores and verify Tier A arrays. The expected
checkpoint count here is 0/5. Training data and model weights are external.
To redraw Figure 1, install Matplotlib and run python3 paper/trajectory.py --plot.

The LAMBADA item masks use zero-based indices in the order of the stored hit vectors.
The seven newline cases and two duplicate entries are retained in the reported scores.
All uncertainty intervals based on resampled documents or items are conditional
on the trained checkpoints. The evidence package supports numerical checks only.
Full implementation at https://github.com/AndreiBucur/anchor-kda
"""


def build():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        source = work / "arxiv_anchor_kda.tar.gz"
        with tarfile.open(source, "w:gz") as archive:
            for name in SOURCE:
                archive.add(PAPER / name, arcname=name, recursive=False)
        # A fresh build cannot silently pick up stale figures or auxiliary files.
        src = work / "source"
        with tarfile.open(source) as archive:
            archive.extractall(src, filter="data")
        subprocess.run(["tectonic", "anchor_kda.tex"], cwd=src, check=True)
        review = work / "anchor_kda_review.zip"
        with zipfile.ZipFile(review, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("README.md", GUIDE)
            hashes = []
            for name in REVIEW:
                data = (src / "anchor_kda.pdf" if name == "paper/anchor_kda.pdf" else ROOT / name).read_bytes()
                archive.writestr(name, data)
                hashes.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
            archive.writestr("SHA256SUMS", "".join(hashes))
        check = work / "review"
        with zipfile.ZipFile(review) as archive:
            archive.extractall(check)
        for args in (["verify_tables.py"], ["trajectory.py", "--verify"], ["audit_tier_a.py"]):
            subprocess.run([sys.executable, "-B", "paper/" + args[0], *args[1:]], cwd=check, check=True)
        (ROOT / "output").mkdir(exist_ok=True)
        for path, dest in ((src / "anchor_kda.pdf", PAPER), (source, PAPER), (review, ROOT / "output")):
            target = dest / path.name
            target.write_bytes(path.read_bytes())
            print(target)


if __name__ == "__main__":
    build()
