"""Tests for the archived companion offline review package and Markdown references."""

import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from paper.archive_probes import reviewer_package

ARCHIVE_DIR = Path(__file__).resolve().parents[1] / "paper" / "archive_probes"
PAPER_DIR = ARCHIVE_DIR.parent


def test_reviewer_package_build_and_offline_verify(tmp_path):
    zip_path = reviewer_package.build(tmp_path / "feedback_review.zip")
    assert zip_path.exists()

    expected = {
        "verify_feedback.py",
        "README.md",
        "SHA256SUMS",
        "feedback_and_value_reuse_expanded.pdf",
        *{f"{s}.json" for s in reviewer_package.SCORES},
        *{f"{s}.md" for s in reviewer_package.PROTOCOLS},
    }
    extract_dir = tmp_path / "offline"
    with ZipFile(zip_path) as zf:
        assert zf.testzip() is None
        assert set(zf.namelist()) == expected
        assert (
            zf.read("FEEDBACK_PRIOR_WORK.md")
            == (PAPER_DIR / "FEEDBACK_PRIOR_WORK.md").read_bytes()
        )
        zf.extractall(extract_dir)

    res = subprocess.run(
        [sys.executable, "-I", "-S", "verify_feedback.py"],
        cwd=extract_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Selected score comparisons verified." in res.stdout

    # Confirm SHA256SUMS detects tampering in the extracted package.
    prior_work = extract_dir / "FEEDBACK_PRIOR_WORK.md"
    prior_work.write_bytes(prior_work.read_bytes() + b"\n")
    tampered = subprocess.run(
        [sys.executable, "-I", "-S", "verify_feedback.py"],
        cwd=extract_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tampered.returncode != 0


def test_reviewer_package_cli_script_out(tmp_path):
    out_zip = tmp_path / "nested" / "review.zip"
    subprocess.run(
        [
            sys.executable,
            str(ARCHIVE_DIR / "reviewer_package.py"),
            "--out",
            str(out_zip),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_zip.exists()
    with ZipFile(out_zip) as zf:
        assert zf.testzip() is None
        assert "FEEDBACK_PRIOR_WORK.md" in zf.namelist()


def test_archive_markdown_links_and_commands():
    archived_modules = {
        p.stem for p in ARCHIVE_DIR.glob("*.py") if p.name != "__init__.py"
    }
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    stale_mod_re = re.compile(r"\bpaper\.([a-zA-Z0-9_]+)\b")
    stale_paths = (
        "paper/reviewer_package.py",
        "paper/REUSE_TABLES.md",
        "paper/ROUTE_TABLES.md",
        "python3 -m paper.MODULE",
    )

    for md in sorted(ARCHIVE_DIR.glob("*.md")):
        text = md.read_text()
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "#")):
                continue
            resolved = (md.parent / target.split("#", 1)[0]).resolve()
            assert resolved.exists(), f"Broken link in {md.name}: {target}"
        for stale in stale_paths:
            assert stale not in text, f"Stale path {stale!r} in {md.name}"
        for mod in stale_mod_re.findall(text):
            assert mod not in archived_modules, (
                f"Stale module reference paper.{mod} in {md.name}; "
                f"expected paper.archive_probes.{mod}"
            )
