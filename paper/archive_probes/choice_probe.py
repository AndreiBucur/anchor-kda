"""Measure choice changes and separate log-loss curvature from the logit path."""

import gc
import json
import math
import sys
import time

import numpy as np
import tiktoken
import torch
from torch.nn.functional import cross_entropy

from paper.archive_probes.route_probe import HERE, TAGS, digest, intervene, load_model, panel

PLAN = HERE / "CHOICE_DESIGN.md"
PATH = HERE / "choice_scores.json"
REF = HERE / "route_confirm.json"
GROUPS = ("retained", "lost", "gained", "same_wrong", "changed_wrong")


def bits(z, y):
    return cross_entropy(z.flatten(0, 1), y.flatten(), reduction="none").reshape_as(
        y
    ).double() / math.log(2)


def statistics(z1, zh, z0, y, sizes):
    l1, lh, l0 = [bits(z, y) for z in (z1, zh, z0)]
    mid = bits((z1 + z0) * 0.5, y)
    first, final = [z.max(-1) for z in (z1, z0)]
    a, b = first.indices, final.indices
    h = zh.argmax(-1)
    right = a == y
    now = b == y
    groups = (
        right & now,
        right & ~now,
        ~right & now,
        ~right & ~now & (a == b),
        ~right & ~now & (a != b),
    )
    assert torch.all(torch.stack(groups).sum(0) == 1)

    def rate(x):
        return x.double().mean(1)

    def bpb(x):
        return x.sum(1) / sizes

    v = {
        "intact": bpb(l1),
        "half": bpb(lh),
        "cut": bpb(l0),
        "mid": bpb(mid),
        "acc1": rate(right),
        "acch": rate(h == y),
        "acc0": rate(now),
        "flip": rate(a != b),
        "half_flip": rate(a != h),
    }
    for k, g in zip(GROUPS, groups, strict=True):
        v[k] = rate(g)
        v[k + "_loss"] = bpb((l0 - l1) * g)
    for name, z, mx in (("before", z1, first), ("after", z0, final)):
        conf = (mx.values - z.logsumexp(-1)).exp().double()
        v["same_" + name] = rate(conf * groups[3])
    assert all(torch.isfinite(t).all() for t in v.values())
    torch.testing.assert_close(
        sum(v[k + "_loss"] for k in GROUPS), v["cut"] - v["intact"]
    )
    assert torch.all((v["intact"] + v["cut"]) / 2 - v["mid"] >= -1e-5)
    return {k: x.tolist() for k, x in v.items()}


@torch.inference_mode()
def measure(tag, ref, x, sizes, age=200):
    model, meta = load_model(age, tag)
    assert meta["sha"] == ref["sha"]
    for b, t in zip(model.blocks, model.block_types):
        if t == "kda":
            b.chunk_size = 8
    out = {}
    for start in range(0, len(x), 4):
        b = x[start : start + 4]
        logits = []
        for s in (1.0, 0.5, 0.0):
            with intervene(model.blocks[0], s):
                logits.append(model.forward_sequence(b[:, :-1])[0])
        v = statistics(*logits, b[:, 1:], sizes[start : start + 4])
        del logits
        for key, scale in (("intact", "1.0"), ("half", "0.5"), ("cut", "0.0")):
            saved = ref["scores"][scale]
            np.testing.assert_allclose(
                v[key],
                (saved["code"] + saved["eng"])[start : start + 4],
                rtol=0,
                atol=1e-6,
            )
        for k, r in v.items():
            out.setdefault(k, []).extend(r)
        if (start + 4) % 48 == 0:
            print(tag, start + 4, flush=True)
    return dict(**meta, scores=out)


def run(screen=False):
    plan, path, reference, name = (
        (
            HERE / "CHOICE_TIME.md",
            HERE / "choice_time.json",
            HERE / "route_screen.json",
            "screen",
        )
        if screen
        else (PLAN, PATH, REF, "confirm")
    )
    torch.set_num_threads(4)
    dev = panel(name)
    enc = tiktoken.get_encoding("gpt2")
    x = torch.tensor(np.concatenate([dev["code"], dev["eng"]]), dtype=torch.long)
    sizes = torch.tensor([len(enc.decode_bytes(r[1:].tolist())) for r in x])
    old = json.loads(reference.read_text())
    assert old["data"] == {k: digest(v) for k, v in dev.items()}
    sig = {
        "torch": str(torch.__version__),
        "plan": digest(plan.read_bytes()),
        "reference": digest(reference.read_bytes()),
        "bytes": sizes.tolist(),
    }
    out = json.loads(path.read_text()) if path.exists() else dict(**sig, runs={})
    assert all(out[k] == v for k, v in sig.items())
    for age, tag in [(a, t) for a in ((40, 200) if screen else (200,)) for t in TAGS]:
        key = f"{age}_{tag}" if screen else tag
        if key in out["runs"]:
            continue
        start = time.monotonic()
        result = measure(tag, old["runs"][f"{age}_{tag}"], x, sizes, age)
        out["runs"][key] = dict(**result, seconds=time.monotonic() - start)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, allow_nan=False) + "\n")
        tmp.replace(path)
        print(tag, out["runs"][key]["seconds"], flush=True)
        gc.collect()


if __name__ == "__main__":
    run("--screen" in sys.argv)
