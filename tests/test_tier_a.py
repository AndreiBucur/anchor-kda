import numpy as np
import pytest
import torch

from anchor_kda import AnchorKDA, AnchorGDN, create_anchor_kda, create_anchor_gdn
from bench.protocol import ArchConfig
from paper.tier_a_causal_suite import forward_instrumented, _mcnemar_exact, _slope_mask


@pytest.mark.parametrize("factory", [create_anchor_kda, create_anchor_gdn])
def test_shared_initialization(factory):
    before = torch.random.get_rng_state()
    base = factory(seed=137, overrides={"use_gated_v0": False}).state_dict()
    variant = factory(seed=137).state_dict()
    assert torch.equal(before, torch.random.get_rng_state())
    assert base.keys() < variant.keys()
    for name in base:
        assert torch.equal(base[name], variant[name]), name


@pytest.mark.parametrize("cls", [AnchorKDA, AnchorGDN])
def test_causal_interventions(cls):
    torch.manual_seed(7)
    model = cls(ArchConfig(vocab_size=128, d_model=64, extra={
        "n_layers": 4, "n_heads": 2, "d_k": 32, "d_v": 32, "kda_chunk_size": 16,
        "logn_ref_len": 32,
    })).eval()
    with torch.no_grad():
        for blk in model.blocks:
            if hasattr(blk, "gates_proj_v0"):
                blk.gates_proj_v0.weight.normal_(std=0.1)
            if hasattr(blk, "logn_alpha"):
                blk.logn_alpha.flatten()[0] = -0.3
    x = torch.randint(0, 128, (1, 64))
    changed = x.clone()
    changed[:, 43:] = (changed[:, 43:] + 1) % 128
    def score(tokens, **kwargs):
        return forward_instrumented(model, tokens, logn_ref_len=32, **kwargs)
    _, trace = score(torch.flip(x, [1]), collect_v0_cal=True, collect_v0_geom=True)
    donor = {i: {"donor": g} for i, g in trace["v0_cal_raw"].items()}
    assert donor
    for row in trace["v0_geom"].values():
        assert row["energy_ratio"] == pytest.approx(1 + row["cross_term"] + row["injection_energy"], abs=1e-5)
    normal, _ = score(x)
    torch.testing.assert_close(normal, model.forward_sequence(x, state=None)[0], atol=1e-5, rtol=1e-5)
    for mode in ("delay1", "delay8", "delay32", "past32", "donor"):
        a, _ = score(x, v0_mode=mode, v0_cal=donor)
        b, _ = score(changed, v0_mode=mode, v0_cal=donor)
        torch.testing.assert_close(a[:, :43], b[:, :43], atol=1e-6, rtol=0)
        assert not torch.equal(a, normal)
    extrap, _ = score(x, logn_mode="extrap_one")
    assert torch.equal(normal[:, :32], extrap[:, :32])
    assert not torch.equal(normal[:, 32:], extrap[:, 32:])
    masks = _slope_mask(model)
    assert sum(int(m.sum()) for m in masks.values()) == 1
    for mode in ("clip_neg", "neg_one", "random_one", "ssmax_1.0"):
        assert not torch.equal(score(x, logn_mode=mode, slope_mask=masks)[0], normal)


def test_mcnemar():
    for a, b, p in [(301, 152, 2.27e-12), (336, 181, 8.88e-12), (0, 0, 1.)]:
        hits = np.arange(a+b) < a
        assert _mcnemar_exact(hits, ~hits)["mcnemar_p"] == pytest.approx(p, rel=.003, abs=0)


def test_table_check_catches_transposition():
    from pathlib import Path
    from paper.tier_tables import refresh
    import json
    here = Path(__file__).resolve().parents[1] / "paper"
    data = json.loads((here / "tier_a_results.json").read_text())
    tex = (here / "anchor_kda.tex").read_text()
    assert refresh(tex, data) == tex
    first = tex.index("Code & Kimi with transplanted slopes")
    end = tex.index("\n", first)
    parts = tex[first:end].split(" & ")
    parts[3], parts[4] = parts[4], parts[3]
    corrupted = tex[:first] + " & ".join(parts) + tex[end:]
    assert corrupted != tex and refresh(corrupted, data) == tex


def test_dry_runs_isolate_existing_paths(tmp_path):
    import argparse
    from rung2_gpu.dry_run import isolate_outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="paper/tier_a_results.json")
    parser.add_argument("--data-dir", default="real-cache")
    parser.add_argument("--ckpt-dir", default="real-checkpoints")
    args = parser.parse_args(["--data-dir", str(tmp_path), "--ckpt-dir", str(tmp_path/"new")])
    isolate_outputs(args, parser)
    assert args.data_dir != str(tmp_path)
    assert args.out_json != "paper/tier_a_results.json"
    assert args.ckpt_dir == str(tmp_path/"new")
