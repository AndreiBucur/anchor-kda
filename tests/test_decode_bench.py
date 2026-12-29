"""Regression tests for the synthetic decode protocol. No checkpoints required."""

import hashlib
import json
import sys
import weakref

import pytest
import torch

from anchor_kda import create_anchor_kda
from benchmarks import decode as bench

MODES = ("eager", "fused_0byte", "fused_absorbed")


def _model(vocab_size=128):
    return create_anchor_kda(
        "20m",
        seed=42,
        chunk_size=16,
        overrides={
            "vocab_size": vocab_size,
            "d_model": 32,
            "n_layers": 4,
            "n_heads": 2,
            "d_k": 16,
            "d_v": 16,
        },
    ).eval()


@pytest.mark.parametrize("mode", MODES)
@torch.no_grad()
def test_original_cache_released_before_steady_peak(monkeypatch, mode):
    """Simulate CUDA counters around real CPU steps and observe the tiled cache."""
    model = _model()
    base = bench._prefill(model, torch.arange(8).view(1, -1))
    original = bench._make_state_at_len
    cache = []

    def tracked(*args):
        state = original(*args)
        cache.append(weakref.ref(state["layers"][model.block_types.index("mla")]))
        return state

    resets = []
    monkeypatch.setattr(bench, "_make_state_at_len", tracked)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda device: resets.append(bool(cache and cache[0]() is not None)),
    )
    # An expensive conversion must affect the whole run but never the timed peak.
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda device: 900 if len(resets) == 3 else 123
    )
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 1000)
    shared = {"base_prefill": {"allocated_bytes": 222, "reserved_bytes": 1100}}
    row = bench._run_trial(
        model, base, 16, mode, torch.device("cuda"), 2, 1, torch.tensor([4, 4]), shared
    )
    assert resets == [False, False, True, mode == "eager", False]
    assert len(cache) == 1 and cache[0]() is None
    peaks = row["cuda_peaks"]
    assert peaks["cache_conversion"]["allocated_bytes"] == 900
    assert peaks["steady_decode"] == {"allocated_bytes": 123, "reserved_bytes": 1000}
    assert peaks["synthetic_run"] == {"allocated_bytes": 900, "reserved_bytes": 1100}
    assert list(shared) == ["base_prefill"]


@torch.no_grad()
def test_timed_precision_validation_and_cache_payload():
    model = _model().to(torch.bfloat16)
    base = bench._prefill(model, torch.arange(8).view(1, -1))
    result = bench._time_horizon_interleaved(
        model,
        base,
        16,
        MODES,
        torch.device("cpu"),
        decode_steps=3,
        warmup_steps=1,
        n_trials=1,
        seed_tok=torch.tensor([3]),
        batch_size=2,
    )
    sizes = {}
    for mode, entry in result.items():
        check = entry["validation_timed_dtype"]
        assert check["rows"] == 16 and check["steps"] == 8
        assert len(check["argmax"]) == 2 and len(check["argmax"][0]) == 8
        assert len(check["synthetic_next_token_nll_nats"][0]) == 7
        assert min(map(min, check["kl_eager_to_mode_nats"])) >= -1e-12
        if mode == "eager":
            assert check["argmax_matches"] == 16 and check["max_abs_logit_diff"] == 0
        (row,) = entry["trials"]
        assert "cuda_peaks" not in row
        assert entry["median_tok_per_s"] == round(6 / row["elapsed_s"], 2)
        sizes[mode] = row["active_state_bytes"]
        assert (row["state_capacity_bytes"] > sizes[mode]) == (mode != "eager")
    assert sizes["eager"] == sizes["fused_0byte"]
    # One MLA layer, two heads, two rows, 20 active tokens, two bytes per scalar.
    assert sizes["fused_absorbed"] - sizes["eager"] == 2 * 2 * 20 * 2


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 0.0, 7.0])
@torch.no_grad()
def test_invalid_intermediate_timed_row_fails(monkeypatch, value):
    model = _model()
    base = bench._prefill(model, torch.arange(8).view(1, -1))
    step = model.step

    def corrupt(token, state):
        logits, new_state, aux = step(token, state)
        if state["pos"] == 10:
            logits[1].fill_(value)
        return logits, new_state, aux

    monkeypatch.setattr(model, "step", corrupt)
    with pytest.raises(ValueError, match="eager steady_decode"):
        bench._run_trial(
            model, base, 8, "eager", torch.device("cpu"), 3, 1, torch.tensor([1, 1]), {}
        )


def test_cli_synthetic_report_and_no_overwrite(tmp_path, monkeypatch):
    ckpt = tmp_path / "weights"
    ckpt.write_bytes(b"fixture")
    out = tmp_path / "result.json"
    monkeypatch.setattr(
        bench, "CHECKPOINT_PAIRS", [{"scale": "tiny", "kimi": ckpt.name, "anchor": ckpt.name}]
    )
    monkeypatch.setattr(
        bench, "_load_checkpoint_model", lambda path, device: (_model(50304), {"params": 0})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "decode_bench",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--ckpt-root",
            str(tmp_path),
            "--out",
            str(out),
            "--ctx-lens",
            "8",
            "--warmup-steps",
            "0",
            "--decode-steps",
            "1",
            "--trials",
            "1",
        ],
    )
    bench.main()
    before = out.read_bytes()
    report = json.loads(before)
    assert report["meta"]["protocol"] == "synthetic_decode_v2"
    assert report["meta"]["prefill_length"] == 8
    for role in report["pairs"]["tiny"].values():
        assert role["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
        assert role["by_batch"]["1"]["8"]["eager"]["trials"][0]["elapsed_s"] > 0
    with pytest.raises(SystemExit):
        bench.main()
    assert out.read_bytes() == before


def test_validation_rejects_wrong_precision_and_flat_prefill(monkeypatch):
    model = _model()
    tokens = torch.arange(8).view(1, -1)
    base = bench._prefill(model, tokens)
    step = model.step

    def wrong_dtype(token, state):
        logits, new_state, aux = step(token, state)
        return logits.double(), new_state, aux

    monkeypatch.setattr(model, "step", wrong_dtype)
    with pytest.raises(ValueError, match="Unexpected logits"):
        bench._validate_modes(model, base, 8, MODES, tokens)
    monkeypatch.setattr(model, "forward_sequence", lambda x: (torch.zeros(1, 8, 128), base, {}))
    with pytest.raises(ValueError, match="prefill"):
        bench._prefill(model, tokens)
