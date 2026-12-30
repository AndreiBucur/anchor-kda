import subprocess
import sys
import json

import pytest
import torch

from paper.feedback import verify_switches
from paper.evaluate_checkpoint import load
from paper import verify_tables as audit


@pytest.mark.parametrize("key,value", [("clip_fraction", 0.1), ("batch_sha256", "invalid")])
def test_bad_intervention_log(key, value):
    logs = audit._load("paper/switch_logs.json")
    logs["switch_5950_direction_D02"]["intervals"][-1][key] = value
    with pytest.raises(ValueError):
        verify_switches(logs, audit._load("paper/continuation_results.json"))


def test_audit_survives_optimization(tmp_path):
    payload = audit._load("paper/tier_a_results.json")
    payload["tier_a_causal_suite.py_sha256"] = "0" * 64
    bad = tmp_path / "test.json"
    bad.write_text(json.dumps(payload))
    res = subprocess.run(
        [sys.executable, "-O", "paper/audit_tier_a.py", str(bad)],
        cwd=audit.REPO,
        capture_output=True,
        text=True,
    )
    assert res.returncode and "sha256" in res.stderr
    assert "Verified 316" not in res.stdout


def test_independent_checkpoint_rejects_bad_hash(tmp_path):
    ck = tmp_path / "weights.pt"
    torch.save({"source_decompressed_sha256": "a" * 64}, ck)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load(ck, torch.device("cpu"), expected="a" * 64)


def test_primary_uncertainty_is_verified():
    tex = (audit.REPO / "paper/anchor_kda.tex").read_text()
    with pytest.raises(ValueError, match="Main 200M"):
        audit.verify_paper(tex.replace("-0.01783", "-0.01784", 1))


def test_a4_entropy_and_rope_lambada_mutations_caught(tmp_path):
    from paper import audit_tier_a, rope_tf_1b

    tier = audit._load("paper/tier_a_results.json")
    first_model = next(iter(tier["a2_a4_a5"]["models"].values()))
    first_layer = next(iter(first_model["a4_attention_entropy"]["full"].values()))
    first_pos = next(iter(first_layer.values()))
    first_pos["mean_entropy"] = -1.0
    with pytest.raises(ValueError, match="mean_entropy"):
        audit_tier_a.verify(tier)

    rope = audit._load("paper/rope_tf_1b.json")
    rope["zeroshot"]["lambada_full"]["word_ppl"] = 99999.0
    bad = tmp_path / "rope.json"
    bad.write_text(json.dumps(rope))
    with pytest.raises(ValueError, match="word_ppl"):
        rope_tf_1b.verify(bad)
