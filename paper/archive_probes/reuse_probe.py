"""Small KDA-MLA hybrid transfer and shared-source dropout experiment."""

import argparse
import json
import math
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from paper.archive_probes.reuse_data import HERE, digest, inputs
from paper.archive_probes.route_probe import intervene
from rung2_gpu.run_tier_b import matched_model
from rung15.test_muon_ablation import MuonAdamW

SEEDS = (2039, 2081, 2143, 2203, 2281, 2347, 2417, 2503)
ARMS = ("base", "detached", "signed", "missing", "blocked_missing", "steady")
CFG = {
    "vocab_size": 256,
    "d_model": 96,
    "n_layers": 4,
    "n_heads": 4,
    "d_k": 24,
    "d_v": 24,
    "chunk_size": 8,
}
STEPS, BATCH = 240, 2
PLAN = HERE / "REUSE_DESIGN.md"


def make(arm, seed):
    if arm not in ARMS:
        raise ValueError(arm)
    kind = (
        "base"
        if arm == "base"
        else ("detached" if arm in ("detached", "blocked_missing") else "signed")
    )
    model, _, sha = matched_model(kind, seed, CFG, True)
    assert model.block_types == ["kda", "kda", "mla", "kda"]
    for b, t in zip(model.blocks, model.block_types):
        if t == "kda":
            b.chunk_size = 8
    return model, sha


def draw(pool, seed):
    starts = np.random.default_rng(20261213 + seed).integers(
        len(pool) - 128, size=(STEPS, BATCH, 1)
    )
    return torch.tensor(pool[starts + np.arange(129)], dtype=torch.long)


def masks(seed):
    a = np.ones(STEPS * BATCH, dtype=np.float32)
    a[: len(a) // 4] = 0
    np.random.default_rng(628311 + seed).shuffle(a)
    return torch.from_numpy(a.reshape(STEPS, BATCH, 1, 1, 1))


def schedule(arm, seed):
    x = masks(seed)
    if arm in ("missing", "blocked_missing"):
        return x
    return torch.full_like(x, {"steady": 0.75, "base": 0.0}.get(arm, 1.0))


def scales(arm):
    if arm == "base":
        return (1.0,)
    return (1.0, 0.5, 0.0, 0.75) if arm == "steady" else (1.0, 0.5, 0.0)


def predict(model, b):
    return model.forward_sequence(b[:, :-1])[0]


def losses(model, b):
    return cross_entropy(
        predict(model, b).flatten(0, 1), b[:, 1:].reshape(-1), reduction="none"
    ).reshape(len(b), -1)


@torch.inference_mode()
def evaluate(model, dev, arm):
    model.eval()
    scores = {}
    for s in scales(arm):
        with intervene(model.blocks[0], s):
            vals = torch.cat(
                [losses(model, b).double().mean(1) for b in dev.split(8)]
            ) / math.log(2)
        assert torch.isfinite(vals).all()
        scores[str(s)] = {d: a.tolist() for d, a in zip(("code", "eng"), vals.chunk(2))}
    return scores


def fit(seed, arm, x, dev, reference, model_factory=make):
    start = time.monotonic()
    model, sha = model_factory(arm, seed)
    assert sha == reference[0]
    multipliers = schedule(arm, seed)
    with torch.no_grad(), intervene(model.blocks[0], multipliers[0]):
        assert torch.equal(predict(model, x[0]), reference[1])
    opt = MuonAdamW(model, muon_lr=0.015, adam_lr=0.002)
    history = []
    for step, (batch, scale) in enumerate(zip(x, multipliers, strict=True), 1):
        opt.set_lr_scale(
            min(1.0, step / 32)
            * (0.25 + 0.375 * (1 + math.cos(math.pi * step / STEPS)))
        )
        opt.zero_grad(set_to_none=True)
        with intervene(model.blocks[0], scale):
            loss = losses(model, batch).mean()
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        history.append((loss.item(), norm.item()))
    scores = evaluate(model, dev, arm)
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "init": sha,
        "batches": digest(x.numpy()),
        "mask": digest(multipliers.numpy()),
        "train": history,
        "scores": scores,
        "seconds": time.monotonic() - start,
    }


def run(worker, output):
    torch.set_num_threads(3)
    pool, panel = inputs()
    dev = torch.tensor(np.concatenate([panel["code"], panel["eng"]]), dtype=torch.long)
    sig = {
        "torch": str(torch.__version__),
        "plan": digest(PLAN.read_bytes()),
        "cfg": CFG,
        "train": digest(pool),
        "data": {d: digest(a) for d, a in panel.items()},
        "worker": worker,
        "steps": STEPS,
        "batch": BATCH,
    }
    out = dict(**sig, runs={})
    if output.exists():
        out = json.loads(output.read_text())
        assert all(out[k] == v for k, v in sig.items())
    for seed in SEEDS[worker::2]:
        group = out["runs"].setdefault(str(seed), {})
        x = draw(pool, seed)
        m, sha = make("base", seed)
        with torch.no_grad():
            reference = (sha, predict(m, x[0]))
        del m
        for arm in ARMS:
            if arm in group:
                continue
            row = fit(seed, arm, x, dev, reference)
            group[arm] = row
            assert row["train"][0][0] == group["base"]["train"][0][0]
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, allow_nan=False) + "\n")
            tmp.replace(output)
            print(seed, arm, round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker", type=int, choices=(0, 1))
    p.add_argument("--out", type=type(HERE))
    args = p.parse_args()
    run(args.worker, args.out or HERE / f"reuse_{args.worker}.json")
