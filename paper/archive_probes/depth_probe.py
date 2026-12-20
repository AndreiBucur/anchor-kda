"""Ablate disjoint groups of recipients using fixed, verified 200M models."""

import gc
import json
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import numpy as np
import tiktoken
import torch

from paper.archive_probes.route_probe import HERE, TAGS, digest, load_model, loss, panel

PLAN = HERE / "DEPTH_DESIGN.md"
PATH = HERE / "depth_scores.json"
CUTS = {
    "early": (1, 2, 3, 4),
    "late": (5, 6, 7, 8),
    "odd": (1, 3, 5, 7),
    "even": (2, 4, 6, 8),
}


def without_source(fn):
    def forward(*args, **kw):
        assert kw["v0"] is not None
        kw["v0"] = torch.zeros_like(kw["v0"])
        return fn(*args, **kw)

    return forward


@contextmanager
def cut(blocks, indices):
    assert set(indices) <= set(range(1, len(blocks)))
    with ExitStack() as stack:
        for i in indices:
            b = blocks[i]
            stack.enter_context(
                patch.object(b, "forward_parallel", without_source(b.forward_parallel))
            )
        yield


@torch.inference_mode()
def measure(tag, ref, x, sizes):
    model, meta = load_model(200, tag)
    assert meta["sha"] == ref["sha"]
    blocks = [b for b, t in zip(model.blocks, model.block_types) if t == "kda"]
    assert len(blocks) == 9
    for b in blocks:
        b.chunk_size = 8
    for s, idx in (("1.0", ()), ("0.0", range(1, 9))):
        with cut(blocks, idx):
            for d, offset in (("code", 0), ("eng", 96)):
                sl = slice(offset, offset + 4)
                y = loss(model, x[sl]) / sizes[sl]
                np.testing.assert_allclose(
                    y.numpy(), ref["scores"][s][d][:4], rtol=0, atol=1e-8
                )
    scores = {}
    for name, ids in CUTS.items():
        with cut(blocks, ids):
            y = torch.cat([loss(model, b) for b in x.split(4)]) / sizes
        assert torch.isfinite(y).all()
        scores[name] = {d: v.tolist() for d, v in zip(("code", "eng"), y.chunk(2))}
        print(tag, name, flush=True)
    return dict(**meta, scores=scores)


def run():
    torch.set_num_threads(4)
    dev = panel("confirm")
    enc = tiktoken.get_encoding("gpt2")
    x = torch.tensor(np.concatenate([dev["code"], dev["eng"]]), dtype=torch.long)
    sizes = torch.tensor([len(enc.decode_bytes(r[1:].tolist())) for r in x])
    path = HERE / "route_confirm.json"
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
