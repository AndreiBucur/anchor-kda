"""Reproduce the second repair panel and continue the exact optimizer trajectory."""

import json
import math
import sys
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from paper.archive_probes.depth_probe import cut
from paper.archive_probes.repair_probe import FRESH, SITE, config, divergence, fit, targets
from paper.archive_probes.reuse_probe import BATCH, CFG, HERE, STEPS, digest, draw, make, predict
from paper.archive_probes.steer_probe import CUTS, objective, recipients
from paper.archive_probes.transfer_probe import CACHE
from rung15.test_muon_ablation import MuonAdamW

PLAN = HERE / "REPAIR_AGE_DESIGN.md"
END = 960
SAVED = CACHE / "repair_age"
METHODS = ("matrix", "labels", "ordinary")
OTHER = {"early": "late", "late": "early"}


def stream(pool, seed):
    starts = np.random.default_rng(20261213 + seed).integers(
        len(pool) - 128, size=(END, BATCH, 1)
    )
    x = torch.tensor(pool[starts + np.arange(129)], dtype=torch.long)
    assert torch.equal(x[:STEPS], draw(pool, seed))
    return x


def rate(step):
    return min(1.0, step / 32) * (
        0.25 + 0.375 * (1 + math.cos(math.pi * min(step, STEPS) / STEPS))
    )


@torch.inference_mode()
def reference(model, dev):
    logits = {}
    for mode, ids in CUTS.items():
        with cut(recipients(model), ids):
            logits[mode] = torch.cat([predict(model, b) for b in dev.split(8)])
    return logits


@torch.inference_mode()
def metrics(z, dev, original):
    y = dev[:, 1:]
    nll = cross_entropy(z.flatten(0, 1), y.reshape(-1), reduction="none").reshape_as(y)
    kl = divergence(z.double(), original.double().softmax(-1))
    choice = z.argmax(-1)
    return {
        "loss": (nll.double().mean(1) / math.log(2)).tolist(),
        "accuracy": (choice == y).double().mean(1).tolist(),
        "flips": (choice != original.argmax(-1)).double().mean(1).tolist(),
        "kl": (kl.mean(1) / math.log(2)).tolist(),
    }


@torch.inference_mode()
def evaluate(model, dev, ref, site=None):
    out = {}
    for mode, ids in CUTS.items():
        if site is None:
            z = ref[mode]
        else:
            with cut(recipients(model), ids):
                z = torch.cat([predict(model, b) for b in dev.split(8)])
            if SITE[site] in ids:
                assert torch.equal(z, ref[mode])
                continue
        out[mode] = metrics(z, dev, ref["intact"])
    return out


def checkpoint(seed, step, model):
    SAVED.mkdir(exist_ok=True, parents=True)
    file = SAVED / f"{seed}_{step}.pt"
    torch.save(
        {"model": model.state_dict(), "seed": seed, "step": step, "cfg": CFG}, file
    )
    return digest(file.read_bytes())


def load_checkpoint(seed, step):
    """Load an unmodified CPU teacher from the local cache after checking its digest."""
    if step not in (STEPS, END) or seed not in FRESH:
        raise ValueError("Unknown repair checkpoint")
    archive = json.loads(
        (HERE / f"repair_age_{FRESH.index(seed) % 4}.json").read_text()
    )
    sha = archive["runs"][str(seed)]["teacher"]["files"][str(step)]
    path = SAVED / f"{seed}_{step}.pt"
    if digest(path.read_bytes()) != sha:
        raise ValueError("Checkpoint does not match the recorded SHA-256")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["seed"], saved["step"], saved["cfg"]) != (seed, step, CFG):
        raise ValueError("Unexpected checkpoint metadata")
    with torch.random.fork_rng(devices=[]):
        model, _ = make("signed", seed)
    model.load_state_dict(saved["model"])
    return model.eval().requires_grad_(False)


def run_seed(seed, pool, dev, old):
    t = time.monotonic()
    x = stream(pool, seed)
    model, sha = make("signed", seed)
    assert sha == old["init"] and digest(x[:STEPS].numpy()) == old["batches"]
    opt = MuonAdamW(model, muon_lr=0.015, adam_lr=0.002)
    history = []
    files = {}
    for step, b in enumerate(x, 1):
        opt.set_lr_scale(rate(step))
        opt.zero_grad(set_to_none=True)
        loss, nll, g = objective(model, b, "full")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        history.append([nll.item(), norm.item(), g[1].item(), g[2].item()])
        if step == STEPS:
            assert history == old["train"]
            model.eval()
            scores = evaluate(model, dev, reference(model, dev))
            for k in CUTS:
                assert all(
                    scores[k][m] == old["scores"][k][m] for m in ("loss", "accuracy")
                )
            files[str(step)] = checkpoint(seed, step, model)
            print(seed, "exact step 240", round(time.monotonic() - t, 1), flush=True)
            model.train()
    model.requires_grad_(False).eval()
    files[str(END)] = checkpoint(seed, END, model)
    ref = reference(model, dev)
    scores = evaluate(model, dev, ref)
    teacher = {
        "scores": scores,
        "train": history,
        "init": sha,
        "batches": digest(x.numpy()),
        "repair_batches": digest(x[:64].numpy()),
        "files": files,
        "seconds": time.monotonic() - t,
    }
    print(seed, "continued", round(teacher["seconds"], 1), flush=True)
    out = {"teacher": teacher}
    soft = targets(model, x)
    for site in SITE:
        for method in METHODS:
            t = time.monotonic()
            adapted, history = fit(
                model,
                x,
                soft,
                site,
                "matrix" if method == "matrix" else "labels",
                intact=method == "ordinary",
            )
            scores = evaluate(adapted, dev, ref, site)
            out[site + "_" + method] = {
                "train": history,
                "scores": scores,
                "seconds": time.monotonic() - t,
            }
            print(seed, site, method, round(time.monotonic() - t, 1), flush=True)
    return out


def run(worker):
    assert worker in range(4)
    torch.set_num_threads(1)
    pool, panel = config(True)[2]()
    dev = torch.tensor(np.concatenate([panel["code"], panel["eng"]]), dtype=torch.long)
    source = HERE / f"repair_new_{worker % 2}.json"
    old = json.loads(source.read_text())
    assert old["pool"] == digest(pool) and old["data"] == {
        k: digest(x) for k, x in panel.items()
    }
    assert old["torch"] == str(torch.__version__) and old["cfg"] == CFG
    path = HERE / f"repair_age_{worker}.json"
    sig = {
        "worker": worker,
        "torch": old["torch"],
        "pool": old["pool"],
        "data": old["data"],
        "plan": digest(PLAN.read_bytes()),
        "control": digest(source.read_bytes()),
        "steps": END,
        "cfg": CFG,
    }
    data = json.loads(path.read_text()) if path.exists() else dict(**sig, runs={})
    assert all(data[k] == v for k, v in sig.items())
    for seed in FRESH[worker::4]:
        if str(seed) in data["runs"]:
            continue
        data["runs"][str(seed)] = run_seed(
            seed, pool, dev, old["runs"][str(seed)]["teacher"]
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
        tmp.replace(path)


if __name__ == "__main__":
    run(int(sys.argv[1]))
