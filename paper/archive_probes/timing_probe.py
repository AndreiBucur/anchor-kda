"""Predeclared small feedback timing experiment. See TIMING_DESIGN.md."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from paper.archive_probes.timing_data import N, OUT
from paper.archive_probes.transfer_probe import (Probe, data, evaluate, forward_loss, digest, mean,
                                  model_hash, BS, LENGTH, CACHE)
from rung15.test_muon_ablation import MuonAdamW

STEPS = 360
SEEDS = (71, 223, 419, 683, 919, 1237)
FULL = ("base","detached","signed","direction","early_direction","adaptive")
LATE = ("late_full","late_direction","late_strength")
HERE = Path(__file__).parent


def aligned(raw, decisions):
    """Use a direction-only correction when direct and ordinary gradients agree."""
    if not raw.requires_grad:
        return raw
    reused = raw.clone()
    state = {}
    def capture(g):
        state["direct"] = g.detach()
    def steer(total):
        direct = state.pop("direct")
        ordinary = total - direct
        accept = (ordinary * direct).sum().item() > 0
        decisions.append(accept)
        if accept:
            return total * (ordinary.norm() / total.norm().clamp_min(1e-20))
        return ordinary
    reused.register_hook(capture)
    raw.register_hook(steer)
    return reused


class TimingProbe(Probe):
    def first_value(self, v):
        if self.mode == "adaptive":
            return aligned(v, self.decisions)
        return super().first_value(v)


def inputs():
    pool = data()[0]
    train_bytes = pool.tobytes()
    dev, sig = {}, {"pool":digest(pool)}
    for d in ("code","eng"):
        a = np.load(OUT/f"{d}.npy")
        meta = json.loads((OUT/f"{d}.json").read_text())
        old = json.loads((CACHE/"hold200"/f"{d}.json").read_text())
        assert len(set(meta["ids"])) == N and not set(meta["ids"]) & set(old["long_keys"]+old["packed_keys"])
        assert digest(a) == meta["sha256"] and a.shape == (N,LENGTH+1)
        windows = {w.tobytes() for w in a}
        assert len(windows) == N and not any(w in train_bytes for w in windows)
        dev[d] = torch.tensor(a,dtype=torch.long)
        sig[d] = digest(a)
        sig[d+"_ids"] = digest(json.dumps(meta["ids"]).encode())
    return pool,dev,sig


def draw(pool, seed, steps=STEPS):
    rng = np.random.default_rng(20261213+seed)
    starts = rng.integers(len(pool)-LENGTH, size=(steps,BS,1))
    return torch.tensor(pool[starts+np.arange(LENGTH+1)],dtype=torch.long)


def mode(arm,step,third):
    if arm == "early_direction":
        return "direction" if step<=third else "detached"
    return {"late_full":"signed", "late_direction":"direction", "late_strength":"strength"}.get(arm,arm)


def run_arm(arm,seed,train,dev,source=None,*,factory=TimingProbe):
    steps = len(train)
    assert steps%3 == 0
    third = steps//3
    start = 2*third if source is not None else 0
    torch.manual_seed(seed)
    model = factory("gdn",mode(arm,start+1,third))
    model.decisions = []
    init = model_hash(model)
    opt = MuonAdamW(model,muon_lr=.015,adam_lr=.002)
    if source is not None:
        model.load_state_dict(source[0])
        opt.adam.load_state_dict(copy.deepcopy(source[1]))
        for dst,src in zip(opt.bufs,source[2],strict=True):
            dst.copy_(src)
    weight = model.blocks[0].qkv_proj.weight
    log = dict(start=start, init=init, params=sum(p.numel() for p in model.parameters()),
               batches=digest(train[start:].numpy()), periods=[])
    snapshot = None
    t0 = time.monotonic()
    for step in range(start+1,steps+1):
        if (step-1)%third == 0:
            norms, clipped = [], 0
            model.decisions.clear()
        model.mode = mode(arm,step,third)
        opt.set_lr_scale(min(1.,step/32)*(.25+.375*(1+math.cos(math.pi*step/steps))))
        opt.zero_grad(set_to_none=True)
        loss = forward_loss(model,train[step-1]).mean()
        if step==1:
            log["initial"] = loss.item()
        if step==2*third+1:
            log["switch"] = loss.item()
            log["tail"] = digest(train[step-1:].numpy())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        clipped += int(norm>1.)
        before = weight.detach().clone()
        opt.step()
        norms.append((weight.detach()-before).norm().item())
        if step%third==0:
            log["periods"].append(dict(end=step,clipped=clipped,update_norm=float(np.mean(norms)),
                                       active=sum(model.decisions) if arm=="adaptive" else None))
            if arm=="adaptive":
                assert len(model.decisions)==third
        if arm=="detached" and step==2*third:
            snapshot = copy.deepcopy((model.state_dict(),opt.adam.state_dict(),opt.bufs))
    log["seconds"] = time.monotonic()-t0
    log["scores"] = evaluate(model,dev)
    log["final"] = mean(log["scores"])
    return log,snapshot


def run(worker, output):
    torch.set_num_threads(3)
    if output.exists():
        raise FileExistsError(output)
    pool,dev,sig = inputs()
    results = dict(worker=worker,torch=str(torch.__version__),steps=STEPS,bs=BS,length=LENGTH,
                   data=sig,design=digest((HERE/"TIMING_DESIGN.md").read_bytes()),runs={})
    for seed in SEEDS[worker::2]:
        train = draw(pool,seed)
        group = results["runs"][str(seed)] = {}
        snapshot = None
        for arm in FULL+LATE:
            row,state = run_arm(arm,seed,train,dev,snapshot if arm in LATE else None)
            if state is not None:
                snapshot = state
            group[arm] = row
            assert row["init"] == group["base"]["init"]
            assert row["tail"] == group["base"]["tail"]
            if arm in LATE:
                assert row["switch"] == group["detached"]["switch"]
            else:
                assert row["initial"] == group["base"]["initial"]
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(results,allow_nan=False)+"\n")
            tmp.replace(output)
            print(seed,arm,round(row["seconds"],2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worker",type=int,choices=(0,1))
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    run(args.worker,args.out or HERE/f"timing_{args.worker}.json")
