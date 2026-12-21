"""Verify lab ledger path resolution, pareto regeneration, and lab doc links."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

from lab.runner import (
    LEDGER_PATH,
    PARETO_PATH,
    ROOT,
    regenerate_pareto_md,
    resolve_ledger_path,
)

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def test_resolve_ledger_path_handles_direct_relocated_and_missing(tmp_path: Path) -> None:
    (tmp_path / "paper" / "archive_probes").mkdir(parents=True)
    (tmp_path / "rung2_gpu").mkdir()
    (tmp_path / "paper" / "RESULTS_200M.md").write_text("ok\n")
    (tmp_path / "paper" / "archive_probes" / "TRANSFER_RESULTS.md").write_text("ok\n")
    (tmp_path / "rung2_gpu" / "TIER_B.md").write_text("ok\n")

    assert resolve_ledger_path("paper/RESULTS_200M.md", root=tmp_path) == Path(
        "paper/RESULTS_200M.md"
    )
    assert resolve_ledger_path("paper/TRANSFER_RESULTS.md", root=tmp_path) == Path(
        "paper/archive_probes/TRANSFER_RESULTS.md"
    )
    assert resolve_ledger_path("paper/archive_probes/TRANSFER_RESULTS.md", root=tmp_path) == Path(
        "paper/archive_probes/TRANSFER_RESULTS.md"
    )
    assert resolve_ledger_path("rung2_gpu/TIER_B.md", root=tmp_path) == Path(
        "rung2_gpu/TIER_B.md"
    )
    assert resolve_ledger_path("paper/DOES_NOT_EXIST.md", root=tmp_path) == Path(
        "paper/DOES_NOT_EXIST.md"
    )


def test_all_historical_ledger_paths_resolve() -> None:
    rows = [json.loads(line) for line in LEDGER_PATH.read_text().splitlines() if line.strip()]
    assert rows

    relocated_artifacts = 0
    for row in rows:
        for key in ("artifact", "scores_path", "control_path"):
            if key not in row:
                continue
            raw = Path(row[key])
            resolved = resolve_ledger_path(raw)
            assert (ROOT / resolved).exists(), f"Unresolved {key} in tag={row.get('tag')}: {raw}"
            if key == "artifact" and resolved != raw:
                relocated_artifacts += 1
                assert resolved.parts[:2] == ("paper", "archive_probes")

    assert relocated_artifacts > 0


def test_regenerate_pareto_md_resolves_relocated_links_and_matches_committed(
    tmp_path: Path,
) -> None:
    out_path = tmp_path / "pareto.md"
    regenerate_pareto_md(ledger_path=LEDGER_PATH, pareto_path=out_path, root=ROOT)

    generated = out_path.read_text()
    assert generated == PARETO_PATH.read_text()

    links = [href for href in LINK_RE.findall(generated) if not href.startswith("http")]
    assert links
    for href in links:
        target = (PARETO_PATH.parent / href).resolve()
        assert target.exists(), f"Broken pareto.md link: {href}"


def test_lab_readme_and_timeline_links_and_module_paths() -> None:
    for doc_name in ("README.md", "TIMELINE.md"):
        doc = ROOT / "lab" / doc_name
        text = doc.read_text()
        for href in LINK_RE.findall(text):
            if href.startswith(("http://", "https://", "#")):
                continue
            target_part = href.split("#", 1)[0]
            if not target_part:
                continue
            target = (doc.parent / target_part).resolve()
            assert target.exists(), f"Broken link in lab/{doc_name}: {href}"

    timeline_text = (ROOT / "lab" / "TIMELINE.md").read_text()
    assert "paper.repair_age." not in timeline_text
    assert "`paper.archive_probes.repair_age.load_checkpoint`" in timeline_text
    assert "`python3 -m paper.archive_probes.reviewer_package`" in timeline_text

    repair_age = importlib.import_module("paper.archive_probes.repair_age")
    assert callable(repair_age.load_checkpoint)

    marker = re.search(r"<!-- ledger-through: (\S+) -->", timeline_text)
    assert marker is not None
    tags = {
        json.loads(line)["tag"]
        for line in LEDGER_PATH.read_text().splitlines()
        if line.strip()
    }
    assert marker.group(1) in tags
