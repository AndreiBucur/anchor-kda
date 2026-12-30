"""Build the Paper 1 source archive and a small offline reviewer package."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
SOURCE = ("anchor_kda.tex", "references.bib", "figures/trajectory.png", "figures/mechanism.pdf", "figures/direction.pdf")
# Explicit allowlist. Exclude training data, weights, lab notes, and unrelated experiments.
REVIEW = [
    "LICENSE",
    "output/audit-6533737/filtered.json", "output/audit-6533737/report.json",
    *("rung2_gpu/" + name + "_results.json" for name in (
        "stage2_ablation", "stage2_nohh", "stage3_chinchilla", "stage4_scaling", "stage5_qwen_anchor")),
    *("paper/" + name for name in (
        *SOURCE, "anchor_kda.pdf", "feedback.py", "verify_tables.py", "lint_paper.py", "table_rows.py", "tier_tables.py",
        "revision_rows.py", "trajectory.py", "audit_tier_a.py", "tier_a_causal_suite.py")),
    *("paper/" + name + ".json" for name in (
        "trajectory", "switch_logs", "gradient_update_probe", "overlap_audit_exact", "option_b_results", "continuation_results",
        "factorial_2x2_200m", "convex_200m", "v0_mechanism_200m", "tier_a_results",
        "clean_single_doc_68m_164m", "clean_validation_16k", "preflight_slices",
        "lambada_groups", "rope_tf_1b", "zeroshot_eval", "swla_niah", "swla_niah_200m_signed",
        "decode_bench_cuda", "decode_bench_cuda_v2")),
]
GUIDE = """# AnchorKDA review materials

Start with [the paper](paper/anchor_kda.pdf). Pages 1–8 cover the matched training
experiment, alternative interpretations, scope, and disclosures, followed by
references and appendices preserving the earlier bundled runs and decode checks.

Run these from this directory with Python 3.11.4+, NumPy and SciPy installed.

    python3 paper/verify_tables.py
    python3 paper/lint_paper.py
    python3 paper/trajectory.py --verify
    python3 paper/audit_tier_a.py

The checks compare 18 tables and selected text with the supplied results, enforce
BibTeX/disclosure/abstract quality rules, recompute the learning curves from
window scores, and verify Tier A arrays. The expected checkpoint count here is
0/5. Training data and model weights are external.
To redraw Figure 1, install Matplotlib and run python3 paper/trajectory.py --plot.

The LAMBADA item masks use zero-based indices in the order of the stored hit vectors.
The seven newline cases and two duplicate entries are retained in the reported scores.
All uncertainty intervals based on resampled documents or items are conditional
on the trained checkpoints. The evidence package supports numerical checks only.
Code is licensed under Apache 2.0. The paper, figures and experiment logs are
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
Full implementation at https://github.com/AndreiBucur/anchor-kda
"""


def _clean_tarinfo(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def build():
    import shutil
    sys.path.insert(0, str(ROOT))
    from paper import lint_paper

    tectonic = shutil.which("tectonic") or (
        "/opt/homebrew/bin/tectonic" if Path("/opt/homebrew/bin/tectonic").exists() else "tectonic"
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        # First compile in a clean directory to produce anchor_kda.bbl and audit logs.
        stage = work / "stage"
        stage.mkdir()
        for name in SOURCE:
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((PAPER / name).read_bytes())
        subprocess.run([tectonic, "--keep-intermediates", "--keep-logs", "anchor_kda.tex"], cwd=stage, check=True)
        build_errors = lint_paper.check_build_logs(
            (stage / "anchor_kda.log").read_text(encoding="utf-8", errors="replace"),
            (stage / "anchor_kda.blg").read_text(encoding="utf-8", errors="replace"),
            (stage / "anchor_kda.bbl").read_text(encoding="utf-8", errors="replace"),
        )
        if build_errors:
            raise RuntimeError("LaTeX/BibTeX build errors:\n  - " + "\n  - ".join(build_errors))

        # Package source + compiled .bbl (required by arXiv for BibTeX submissions).
        source = work / "arxiv_anchor_kda.tar.gz"
        with tarfile.open(source, "w:gz") as archive:
            for name in SOURCE:
                archive.add(PAPER / name, arcname=name, recursive=False, filter=_clean_tarinfo)
            archive.add(stage / "anchor_kda.bbl", arcname="anchor_kda.bbl", recursive=False, filter=_clean_tarinfo)

        # A fresh build from the tarball cannot silently pick up stale figures or auxiliary files.
        src = work / "source"
        with tarfile.open(source) as archive:
            archive.extractall(src, filter="data")
        subprocess.run([tectonic, "anchor_kda.tex"], cwd=src, check=True)
        pdf_errors = lint_paper.check_pdf(src / "anchor_kda.pdf", require_extractor=True)
        if pdf_errors:
            raise RuntimeError("PDF audit errors:\n  - " + "\n  - ".join(pdf_errors))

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
        check.mkdir()
        check_root = check.resolve()
        with zipfile.ZipFile(review) as archive:
            for member in archive.infolist():
                target = (check_root / member.filename).resolve()
                if not target.is_relative_to(check_root):
                    raise ValueError(f"Unsafe zip member path: {member.filename}")
            archive.extractall(check_root)
        for args in (
            ["verify_tables.py"],
            ["lint_paper.py", "--check-pdf"],
            ["trajectory.py", "--verify"],
            ["audit_tier_a.py"],
        ):
            subprocess.run([sys.executable, "-B", "-O", "paper/" + args[0], *args[1:]], cwd=check, check=True)
        (ROOT / "output").mkdir(exist_ok=True)
        for path, dest in ((src / "anchor_kda.pdf", PAPER), (source, PAPER), (review, ROOT / "output")):
            target = dest / path.name
            target.write_bytes(path.read_bytes())
            print(target)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    build()


if __name__ == "__main__":
    main()
