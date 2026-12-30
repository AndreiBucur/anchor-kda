"""Public API, matched initialization and release-facing invariants."""

import json
import re
from pathlib import Path

import pytest
import torch

from anchor_kda import PAPER_PRESETS, create_model
from anchor_kda.minimal import example
from experiments.train import ARMS
from experiments.training import matched_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("variant", list(ARMS))
def test_public_preset_matches_training(variant, monkeypatch):
    cfg = dict(vocab_size=128, d_model=64, n_layers=4, n_heads=4, d_k=16, d_v=16, chunk_size=64)
    monkeypatch.setitem(PAPER_PRESETS, "tiny", cfg)
    model = create_model("tiny", variant, 42)
    reference, _, _ = matched_model(ARMS[variant]["variant"], 42, cfg, False)
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    assert model.detach_v0 == reference.detach_v0
    tokens = torch.arange(16)[None, :]
    with torch.no_grad():
        logits = model(tokens)[0]
        torch.testing.assert_close(logits, reference.forward_sequence(tokens)[0], rtol=0, atol=0)
        tokens[:, 8:] += 1
        torch.testing.assert_close(logits[:, :8], model(tokens)[0][:, :8], rtol=0, atol=0)


def test_minimal_example():
    signed, detached = example(False), example(True)
    torch.testing.assert_close(signed[0], detached[0])
    torch.testing.assert_close(signed[2], detached[2])
    torch.testing.assert_close(signed[1] - detached[1], torch.full_like(signed[1], -0.5))


def _markdown_anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)$", line)
        if not m:
            continue
        slug = re.sub(r"[^\w\s-]", "", m.group(1).strip().lower())
        slug = re.sub(r"\s+", "-", slug)
        idx = counts.get(slug, 0)
        counts[slug] = idx + 1
        anchors.add(slug if idx == 0 else f"{slug}-{idx}")
    return anchors


def test_document_links():
    for path in ROOT.rglob("*.md"):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        for href in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if href.startswith(("http://", "https://", "mailto:")):
                continue
            target_part, _, fragment = href.partition("#")
            target = (path.parent / target_part) if target_part else path
            assert target.exists(), (path, href)
            if fragment and target.is_file() and target.suffix == ".md":
                assert fragment in _markdown_anchors(target.read_text()), (path, href)


def test_l4_benchmark_matches_trials():
    report = (ROOT / "benchmarks/BENCHMARK_L4.md").read_text().replace(",", "")
    pairs = json.loads((ROOT / "paper/results/decode_bench_cuda_v2.json").read_text())["pairs"]
    for label, pair in pairs.items():
        for role, record in pair.items():
            modes = record["by_batch"]["16"]["16384"]
            eager, fast = modes["eager"], modes["fused_absorbed"]
            hits = fast["validation_timed_dtype"]["argmax_matches"]
            row = (
                f"| {label.split()[0]} {role.title()} | {eager['median_tok_per_s']:.2f} | "
                f"{fast['median_tok_per_s']:.2f} | {eager['steady_decode_peak_allocated_cuda_mib']:.1f} | "
                f"{fast['steady_decode_peak_allocated_cuda_mib']:.1f} | {hits}/128 |"
            )
            assert row in report


@pytest.mark.parametrize(
    "arch", ["kda", "mla", "qwen_gdn", "anchor_gdn", "nexus7_kda", "tf_pp", "anchor"]
)
@torch.no_grad()
def test_stateful_forward(arch):
    from experiments.backbone import build_arch, PRESETS
    from anchor_kda import AnchorKDA, ArchConfig

    cfg = dict(PRESETS["dryrun"], vocab_size=128)
    model = (
        AnchorKDA(ArchConfig(vocab_size=128, d_model=128, extra=cfg))
        if arch == "anchor"
        else build_arch(arch, cfg, 42)
    )
    model.eval()
    x = torch.arange(34).view(2, 17)
    full = model(x)[0]
    _, state, _ = model(x[:, :8])
    second, state, info = model(x[:, 8:], state=state)
    assert state["pos"] == 17 and info["compute_steps"] == 1
    torch.testing.assert_close(second, full[:, 8:], atol=2e-5, rtol=2e-5)


def test_kda_mixed_dtype():
    from anchor_kda.kda import fast_chunkwise_kda

    q = torch.randn(1, 2, 16, 8)
    v = torch.randn_like(q).bfloat16()
    result = fast_chunkwise_kda(q, q, v, q.sigmoid(), q[..., 0].sigmoid(), v.new_zeros(1, 2, 8, 8))
    assert all(t.dtype == v.dtype for t in result)


def test_exported_audit_links(tmp_path):
    import subprocess
    import sys

    destination = tmp_path / "review"
    subprocess.run(
        [sys.executable, "scripts/review.py", "export", "--destination", destination],
        cwd=ROOT,
        check=True,
    )
    note = destination / "output/revision-b028f95/README.md"
    for href in re.findall(r"\]\(([^):]+)\)", note.read_text()):
        assert (note.parent / href.split("#")[0]).is_file(), href


def test_exported_evaluator_uses_its_own_manifest(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    from scripts.review import stage

    workspace = tmp_path / "review"
    workspace.mkdir()
    stage(workspace)
    monkeypatch.setenv("PYTHONPATH", str(workspace) + os.pathsep + str(ROOT))
    (tmp_path / "wrong.npz").write_bytes(b"not the validation panel")
    result = subprocess.run(
        [sys.executable, "-m", "paper.evaluate_checkpoint", "--checkpoint", "unused.pt",
         "--pool", "wrong.npz", "--out", "out.json"],
        cwd=tmp_path, check=False, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Validation pool differs" in result.stderr, result.stderr
    assert not (tmp_path / "out.json").exists()
