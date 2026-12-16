"""Local MacBook preflight tests for Option B (zero cloud cost)."""

from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path

import pytest
import torch

from fast_decode import FastKDADecoder
from paper.decode_bench import _make_state_at_len, _time_horizon_interleaved
from rung2_gpu.option_b import (
    ALL_TRAIN_ARMS,
    STRIP_KEYS,
    digest,
    run,
    verify_against_reference,
)
from rung2_gpu.run_tier_b import PRESETS, matched_model
from rung2_gpu.secure_option_b import CONT200, REPO, _reference_signatures, preflight


def test_68m_matched_init_all_variants_and_reference_sigs():
    """Verify exact 68M shared_sha256 parity across all Option B variants on seeds 42, 137, 2026."""
    cfg = dict(PRESETS["50m"], vocab_size=50304)
    published = json.loads((REPO / "paper/option_b_results.json").read_text())["meta"]["seed_signatures_step6103"]
    for seed in (42, 137, 2026):
        pub_entry = published[str(seed)]
        assert len(pub_entry["shared_sha256"]) == 64
        assert len(pub_entry["batch_sha256"]) == 64

    if (CONT200 / "B02/progress.jsonl").is_file() and (CONT200 / "B04/progress.jsonl").is_file():
        sigs = _reference_signatures()
        for seed in (42, 137):
            for step in (1220, 3662, 6103):
                entry = sigs[f"{seed}:{step}"]
                assert len(entry["shared_sha256"]) == 64
                assert len(entry["batch_sha256"]) == 64
            assert sigs[f"{seed}:6103"]["shared_sha256"] == published[str(seed)]["shared_sha256"]

    for seed in (42, 137):
        shas = {
            variant: matched_model(variant, seed, cfg, dry=False)[2]
            for variant in ("base", "signed", "half_tanh", "rectified")
        }
        assert len(set(shas.values())) == 1, f"Seed {seed} init mismatch: {shas}"

    # Verify seed 2026 shares identical initialization across all 5 Option B arms
    shas_2026 = {
        variant: matched_model(variant, 2026, cfg, dry=False)[2]
        for variant in ("base", "signed", "detached", "half_tanh", "static")
    }
    assert len(set(shas_2026.values())) == 1, f"Seed 2026 init mismatch: {shas_2026}"


def test_option_b_full_dry_run(tmp_path: Path):
    """Run all 4 Option B phases end-to-end on synthetic CPU data."""
    manifest = run(tmp_path, deadline=time.time() + 600, dry=True)
    assert manifest["dry"] is True
    assert manifest["decode_ran"] is True
    assert manifest["skipped"] == []
    assert tuple(manifest["completed"]) == ALL_TRAIN_ARMS

    results = tmp_path / "results"
    assert (results / "decode_bench_cuda.json").is_file()
    assert (results / "decode_complete.json").is_file()

    # Every arm must have compact weights.pt (no optimizer state) and no leftover resume.pt
    s2026_sigs = set()
    for tag in ALL_TRAIN_ARMS:
        folder = results / tag
        assert not (folder / "resume.pt").exists()
        weights = folder / "weights.pt"
        assert weights.is_file()
        meta = json.loads((folder / "complete.json").read_text())
        assert digest(weights) == meta["sha256"]
        ck = torch.load(weights, weights_only=True, map_location="cpu")
        for forbidden in STRIP_KEYS:
            assert forbidden not in ck
        if meta["seed"] == 2026:
            last = json.loads((folder / "progress.jsonl").read_text().splitlines()[-1])
            s2026_sigs.add((last["shared_sha256"], last["batch_sha256"], last["lr_scale"]))

    # All five seed-2026 arms (B05, B06, D03, T03, B09) must share identical init/batches/LR
    assert len(s2026_sigs) == 1


def test_verify_against_reference_catches_mismatch(tmp_path: Path):
    progress = tmp_path / "progress.jsonl"
    row = {
        "step": 6103,
        "shared_sha256": "aaa",
        "batch_sha256": "bbb",
        "lr_scale": 0.918,
        "data_sha256": "ccc",
    }
    progress.write_text(json.dumps(row) + "\n")
    good = {"42:6103": {k: row[k] for k in ("shared_sha256", "batch_sha256", "lr_scale", "data_sha256")}}
    verify_against_reference(progress, good, 42, 6103)

    bad = {"42:6103": {**good["42:6103"], "batch_sha256": "WRONG"}}
    with pytest.raises(RuntimeError, match="Reference mismatch"):
        verify_against_reference(progress, bad, 42, 6103)


def test_batched_decode_bench_parity_and_timing():
    """Verify batched (B=4) state expansion, parity, and timing harness."""
    cfg = dict(PRESETS["dryrun"], vocab_size=256)
    model, _, _ = matched_model("signed_logn", 42, cfg, dry=True)
    model.eval()
    prompt = torch.randint(0, 256, (1, 16), dtype=torch.long)
    with torch.no_grad():
        _, base_st, _ = model.forward_sequence(prompt)

    # Check exact B=4 parity between model.step and FastKDADecoder (both modes)
    for absorb in (False, True):
        st_ref = _make_state_at_len(model, base_st, 32, batch_size=4)
        dec = FastKDADecoder(model, max_seq_len=64, absorb_mla=absorb)
        st_fast = dec.init_state_from_prefill(st_ref)
        toks = torch.randint(0, 256, (4,), dtype=torch.long)
        with torch.no_grad():
            lg_ref, _, _ = model.step(toks, st_ref)
            lg_fast, _ = dec.step(toks, st_fast)
        assert (lg_ref - lg_fast).abs().max().item() < 1e-4
        assert torch.equal(lg_ref.argmax(dim=-1), lg_fast.argmax(dim=-1))

    # Check timing helper at B=4 returns expected aggregate tok/s keys
    res = _time_horizon_interleaved(
        model,
        base_st,
        ctx_len=32,
        modes=("eager", "fused_0byte", "fused_absorbed"),
        device=torch.device("cpu"),
        decode_steps=3,
        warmup_steps=1,
        n_trials=2,
        seed_tok=torch.tensor([7], dtype=torch.long),
        batch_size=4,
    )
    for mode in ("eager", "fused_0byte", "fused_absorbed"):
        assert res[mode]["median_tok_per_s"] > 0
        assert res[mode]["median_step_tok_per_s"] > 0
        assert abs(res[mode]["median_tok_per_s"] - 4 * res[mode]["median_step_tok_per_s"]) < 0.2


def test_secure_option_b_preflight_archive(tmp_path: Path):
    """Build real source.tgz via preflight and verify all embedded files & hashes."""
    if not (CONT200 / "B02/progress.jsonl").is_file():
        pytest.skip("Local continuation200 artifacts not present")
    tgz = tmp_path / "source.tgz"
    with tarfile.open(tgz, "w:gz") as archive:
        for folder in ("bench", "rung1", "rung15", "rung2_gpu"):
            for src in (REPO / folder).rglob("*.py"):
                if "runs" not in src.parts:
                    archive.add(src, src.relative_to(REPO))
        archive.add(REPO / "anchor_kda.py", "anchor_kda.py")
        info = preflight(archive)

    assert info["n_ref_signatures"] == 6
    assert len(info["verified_keys"]) == 5
    with tarfile.open(tgz, "r:gz") as archive:
        names = set(archive.getnames())
    for required in (
        "fast_decode.py",
        "paper/__init__.py",
        "paper/decode_bench.py",
        "rung2_gpu/option_b.py",
        "pilot/inputs/verified.json",
        "pilot/inputs/reference_signatures.json",
        "pilot/hold/code.npz",
        "pilot/hold/eng.npz",
    ):
        assert required in names, f"Missing {required} in source.tgz"
