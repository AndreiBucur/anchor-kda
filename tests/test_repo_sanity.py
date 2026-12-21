"""Repository integrity, link hygiene, frozen-audit SHA-256, and package import checks."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")

PRIMARY_DOCS = (
    "README.md",
    "EXPLAINER.md",
    "AGENTS.md",
    "program.md",
    "output/README.md",
    "output/revision-b028f95/README.md",
    "paper/README.md",
    "paper/KDA_EVIDENCE.md",
    "paper/RESULTS_200M.md",
    "paper/CONTINUATION_200M.md",
    "paper/PILOT_40M.md",
    "paper/PREFLIGHT.md",
    "paper/FEEDBACK_PRIOR_WORK.md",
    "lab/README.md",
    "lab/TIMELINE.md",
    "lab/PROGRESS.md",
    "lab/knowledge.md",
    "rung1/README.md",
    "rung1/REPORT.md",
    "rung15/README.md",
    "rung15/archive/README.md",
    "rung2_gpu/README.md",
    "rung2_gpu/TIER_B.md",
    "islands/README.md",
)


def test_frozen_audit_sha256sums() -> None:
    audit_dir = ROOT / "output" / "audit-6533737"
    manifest = audit_dir / "SHA256SUMS"
    lines = [line.strip() for line in manifest.read_text().splitlines() if line.strip()]
    assert len(lines) == 25
    for line in lines:
        expected_sha, rel_name = line.split(None, 1)
        target = audit_dir / rel_name
        assert target.exists(), f"Missing frozen audit file: {rel_name}"
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Frozen audit hash mismatch for {rel_name}"


def test_tier_a_source_sha256_preserved() -> None:
    results = json.loads((ROOT / "paper" / "tier_a_results.json").read_text())
    source = ROOT / "paper" / "tier_a_causal_suite.py"
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    assert actual == results["tier_a_causal_suite.py_sha256"]


def test_paper_figures_only_contains_current_figure() -> None:
    fig_dir = ROOT / "paper" / "figures"
    files = sorted(p.name for p in fig_dir.iterdir() if p.is_file())
    assert files == ["trajectory.png"], f"Unexpected files in paper/figures/: {files}"
    assert not (ROOT / "paper" / "make_figures.py").exists()


def test_markdown_links_resolve_across_primary_docs() -> None:
    broken: list[str] = []
    for rel in PRIMARY_DOCS:
        doc = ROOT / rel
        assert doc.exists(), f"Expected documentation file missing: {rel}"
        text = doc.read_text()
        for href in LINK_RE.findall(text):
            if href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_part = href.split("#", 1)[0].strip()
            if not target_part:
                continue
            resolved = (doc.parent / target_part).resolve()
            if not resolved.exists():
                broken.append(f"{rel} -> {href}")
    assert not broken, "Broken internal Markdown links:\n" + "\n".join(broken)


def test_core_package_and_evaluator_imports() -> None:
    for mod in (
        "anchor_kda",
        "fast_decode",
        "paper.level1_eval",
        "paper.tier_a_causal_suite",
        "rung15.test_muon_ablation",
        "rung2_gpu.eval_tier_b",
        "rung2_gpu.run_tier_b",
        "rung2_gpu.train_cuda",
    ):
        assert importlib.import_module(mod) is not None


def test_muon_import_is_decoupled_from_archived_m1_scripts() -> None:
    code = (
        "import sys; "
        "from rung15.test_muon_ablation import MuonAdamW; "
        "assert 'rung15.archive.ablation_nexus42' not in sys.modules; "
        "assert 'rung1.test6_mps_convergence' not in sys.modules; "
        "assert 'rung1.test3_real_python' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
