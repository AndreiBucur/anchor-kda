"""Small checks for the exploratory checkpoint probes, independent of stored weights."""
import numpy as np
import torch

from paper.preflight_gates import factorial
from paper.preflight_gradient import split_gradient
from paper.preflight_prefix import contrasts, samples
from paper.preflight_slices import exposed_targets, word_groups
from paper.preflight_swap import order_effects
from rung2_gpu.run_tier_b import matched_model, PRESETS
import tiktoken


def test_repeated_whole_word():
    groups = word_groups(["Alice knows alice", "Malice knows Alice", "Alice, meet Alice"],
                         tiktoken.get_encoding("gpt2"))
    assert groups["repeated"].tolist() == [True, False, True]


def test_boundary_before_and_inside_target():
    # Short input is indices 3..6, scored targets are indices 6 and 7.
    for boundary, count in [(0, 2), (1, 2), (2, 0), (3, 0), (5, 0), (6, 0), (7, 1)]:
        tokens = [1] * 8
        tokens[boundary] = 99
        assert exposed_targets(tokens, 99, short=4, targets=2) == count


def test_gate_changes_exactly_one_factor():
    g = torch.tensor([[-.1, .2], [.4, -.7]])
    signs = torch.tensor([[1.], [-1.]])
    rms = torch.tensor([[.3], [.5]])
    traces = factorial(g, signs, rms)
    torch.testing.assert_close(traces["fixed_sign"].abs(), g.abs())
    torch.testing.assert_close(traces["fixed_sign"].sign(), signs.expand_as(g))
    torch.testing.assert_close(traces["fixed_magnitude"].sign(), g.sign())
    torch.testing.assert_close(traces["fixed_magnitude"].abs(), rms.expand_as(g))
    torch.testing.assert_close(traces["both_fixed"], signs*rms)


def test_same_targets_reciprocal_donors():
    class Encoder:
        eot_token = 99
        @staticmethod
        def decode_bytes(ids):
            return bytes(ids)
    stream = [0]*4096 + [99] + [1]*4097 + [99] + [2]*5000 + [99] + [3]*5000
    data = {"eng_spans": [{"tokens": stream[:6900]}, {"tokens": stream[6900:]}]}
    offsets, real, donor = samples(data, "eng", Encoder())
    assert len(offsets) == 2
    for i,sp in enumerate(donor):
        assert sp["tokens"][:3072] == real[1-i]["tokens"][:3072]
        assert sp["tokens"][3072:] == real[i]["tokens"][3072:]
        assert sp["target_bytes"] == 512
    d = contrasts(dict(short=[3, 5], real=[2, 4], donor=[6, 8]))
    np.testing.assert_equal(d["donor_minus_real"], d["donor_minus_short"] - d["real_minus_short"])


def test_swapped_margin_orientation():
    data = dict(indices_and_positions=[[0,1,2], [1,2,1]], pairs={"mini": {}},
                models={"anchor_mini": {"original_and_swap_margin": [[2,-2], [-1,1]]},
                        "kimi_mini": {"original_and_swap_margin": [[0,0], [0,0]]}})
    scores = order_effects(data)["mini"]
    assert scores["all"]["half_change"]["mean"] == .5
    assert scores["answer_earlier"]["joint_preference_pp"]["mean"] == 100
    assert scores["answer_later"]["joint_preference_pp"]["mean"] == 0


def test_gradient_split_when_gate_opens():
    model, _, _ = matched_model("signed", 42, PRESETS["dryrun"], dry=True)
    ids = torch.arange(33)
    closed = split_gradient(model, ids, verify=True)
    assert closed["direct_norm"] == 0
    assert closed["ordinary_norm"] > 0
    with torch.no_grad():
        for blk in model.blocks:
            if hasattr(blk, "gates_proj_v0"):
                blk.gates_proj_v0.bias.fill_(.25)
    opened = split_gradient(model, ids, verify=True)
    assert opened["direct_norm"] > 0
    assert opened["ordinary_norm"] > 0
