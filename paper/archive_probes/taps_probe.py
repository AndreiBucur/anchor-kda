"""Intervene on local convolution taps of the reused first value only."""

import gc
import json
import time
from unittest.mock import patch

import numpy as np
import tiktoken
import torch

from paper.archive_probes.route_probe import HERE, TAGS, digest, load_model, loss, panel
from rung15.fast_ops import fast_causal_conv4

PLAN = HERE / "TAPS_DESIGN.md"
PATH = HERE / "taps_scores.json"
MODES = ("current", "past", "short_current", "short_past")


def equalize(source, current, past):
    changes = [x - source for x in (current, past)]
    lengths = [d.norm(dim=-1, keepdim=True) for d in changes]
    radius = torch.minimum(*lengths)
    edited = [
        source + d * (radius / r.clamp_min(1e-12)) for d, r in zip(changes, lengths)
    ]
    torch.testing.assert_close(
        (edited[0] - source).norm(dim=-1),
        (edited[1] - source).norm(dim=-1),
        atol=2e-6,
        rtol=2e-5,
    )
    return edited


def rebuild(first, x, state):
    assert not first.use_x0_skip and not torch.count_nonzero(state[1])
    qkv = first.qkv_proj(first.norm1(x))
    b, t, _ = x.shape

    def select(mask):
        w = first.conv_w * mask
        out, _ = fast_causal_conv4(qkv, state[1], w, first.conv_b)
        return (
            out[..., -first.v_total :]
            .view(b, t, first.n_heads, first.d_v)
            .transpose(1, 2)
        )

    cur = qkv.new_tensor([0.0, 0.0, 0.0, 1.0])
    return select(1.0), select(cur), select(1.0 - cur)


def edit(first, mode, energy):
    original = first.forward_parallel

    def changed(x, state, **kw):
        hidden, new, source = original(x, state, **kw)
        check, current, past = rebuild(first, x, state)
        assert torch.equal(check, source)
        if mode.startswith("short_"):
            current, past = equalize(source, current, past)
        value = current if mode.endswith("current") else past
        energy.append(
            torch.stack(
                [
                    (source - value).square().sum((1, 2, 3)),
                    source.square().sum((1, 2, 3)),
                ],
                1,
            )
        )
        return hidden, new, value

    return patch.object(first, "forward_parallel", changed)


@torch.inference_mode()
def measure(tag, ref, x, sizes):
    model, meta = load_model(200, tag)
    assert model.block_types[0] == "kda" and meta["sha"] == ref["sha"]
    for b, t in zip(model.blocks, model.block_types):
        if t == "kda":
            b.chunk_size = 8
    for d, offset in (("code", 0), ("eng", 48)):
        sl = slice(offset, offset + 4)
        np.testing.assert_allclose(
            (loss(model, x[sl]) / sizes[sl]).numpy(),
            ref["scores"]["1.0"][d][:4],
            rtol=0,
            atol=1e-8,
        )
    scores = {}
    energy = {}
    for mode in MODES:
        readings = []
        with edit(model.blocks[0], mode, readings):
            y = torch.cat([loss(model, b) for b in x.split(4)]) / sizes
        scores[mode] = {d: a.tolist() for d, a in zip(("code", "eng"), y.chunk(2))}
        energy[mode] = torch.cat(readings).tolist()
        print(tag, mode, flush=True)
    return dict(**meta, scores=scores, energy=energy)


def run():
    torch.set_num_threads(4)
    dev = panel("screen")
    enc = tiktoken.get_encoding("gpt2")
    x = torch.tensor(np.concatenate([dev["code"], dev["eng"]]), dtype=torch.long)
    sizes = torch.tensor([len(enc.decode_bytes(r[1:].tolist())) for r in x])
    path = HERE / "route_screen.json"
    old = json.loads(path.read_text())
    assert old["data"] == {k: digest(v) for k, v in dev.items()}
    sig = {
        "torch": str(torch.__version__),
        "plan": digest(PLAN.read_bytes()),
        "reference": digest(path.read_bytes()),
    }
    out = json.loads(PATH.read_text()) if PATH.exists() else dict(**sig, runs={})
    assert all(out[k] == v for k, v in sig.items())
    for tag in TAGS:
        if tag in out["runs"]:
            continue
        start = time.monotonic()
        result = measure(tag, old["runs"]["200_" + tag], x, sizes)
        out["runs"][tag] = dict(**result, seconds=time.monotonic() - start)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, allow_nan=False) + "\n")
        tmp.replace(PATH)
        print(tag, out["runs"][tag]["seconds"], flush=True)
        gc.collect()


if __name__ == "__main__":
    run()
