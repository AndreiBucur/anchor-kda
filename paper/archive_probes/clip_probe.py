"""Cross clipping with three identical-input feedback arms on the scalar model."""
import argparse
import json
import math
from pathlib import Path
import torch
from torch.nn.functional import cosine_similarity

from paper.archive_probes.decay_probe import DecayProbe, STEPS, BATCH, LENGTH, draw, HERE
from paper.archive_probes.transfer_probe import data, digest, model_hash, evaluate, forward_loss, mean, D
from paper.archive_probes.route_data import panel
from rung15.test_muon_ablation import MuonAdamW

SEEDS = (157,307,593,827,1151,1543)
ARMS = ("base","detached","signed")
RULES = ("clip","free")
DESIGN = HERE/"ROUTE_DESIGN.md"


def model_for(seed,arm):
    torch.manual_seed(seed)
    # Allocate gates before the decay projections in every arm so the
    # latter consume the same RNG stream. Drop the unused gates in base.
    m = DecayProbe("scalar","signed" if arm=="base" else arm)
    if arm=="base":
        del m.gates
        m.mode = "base"
    return m


def train(seed,arm,rule,x,dev):
    m = model_for(seed,arm)
    opt = MuonAdamW(m,muon_lr=.015,adam_lr=.002)
    record = dict(init=model_hash(m),params=sum(p.numel() for p in m.parameters()),
                  batches=digest(x.numpy()))
    weight = m.blocks[0].qkv_proj.weight
    updates, norms = [], []
    for step,b in enumerate(x,1):
        opt.set_lr_scale(min(1.,step/32)*(.25+.375*(1+math.cos(math.pi*step/len(x)))))
        opt.zero_grad(set_to_none=True)
        loss = forward_loss(m,b).mean()
        if step==1:
            record["initial"] = loss.item()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(),1. if rule=="clip" else math.inf,
                                              error_if_nonfinite=True)
        norms.append(norm.item())
        before = weight.detach()[-D:].clone()
        opt.step()
        updates.append((weight.detach()[-D:]-before).flatten())
    record["preclip"] = norms
    record["scores"] = evaluate(m,dev)
    record["final"] = mean(record["scores"])
    return record,torch.stack(updates)


def setup():
    pool = data()[0]
    dev = {d:torch.tensor(x,dtype=torch.long) for d,x in panel("clip").items()}
    return pool,dev,dict(train=digest(pool),**{d:digest(x.numpy()) for d,x in dev.items()})


def run(worker,path):
    torch.set_num_threads(3)
    pool,dev,sig = setup()
    result = dict(torch=str(torch.__version__),data=sig,steps=STEPS,length=LENGTH,batch=BATCH,
                  design=digest(DESIGN.read_bytes()),runs={})
    if path.exists():
        previous=json.loads(path.read_text())
        assert all(previous[k]==v for k,v in result.items() if k!="runs")
        result=previous
    for seed in SEEDS[worker::2]:
        group = result["runs"].setdefault(str(seed),{})
        x = draw(pool,seed)
        with torch.no_grad():
            reference = model_for(seed,"base")
            predictions = reference(x[0,:,:-1])
            for mode in ARMS[1:]:
                candidate = model_for(seed,mode)
                assert model_hash(reference)==model_hash(candidate)
                assert torch.equal(predictions,candidate(x[0,:,:-1]))
        for arm in ARMS:
            pair = group.setdefault(arm,{})
            if "cosine" in pair:
                continue
            for rule in RULES:
                row,updates = train(seed,arm,rule,x,dev)
                if rule in pair:
                    assert row==pair[rule]
                pair[rule] = row
                assert all(row[k]==group["base"]["clip"][k] for k in ("batches","init","initial"))
                if rule=="clip":
                    saved = updates
                else:
                    pair["cosine"] = cosine_similarity(updates,saved,dim=1).tolist()
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
                tmp.replace(path)
                print(seed,arm,rule,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("worker",type=int,choices=[0,1])
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    run(args.worker,args.out or HERE/f"clip_{args.worker}.json")
