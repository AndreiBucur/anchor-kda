"""One-factor comparison of scalar and channel-wise decay under matched feedback."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from paper.archive_probes.timing_probe import TimingProbe, inputs, run_arm, LATE, HERE
from paper.archive_probes.transfer_probe import D, H, LENGTH, digest
from rung15.sota_2026_models import fast_chunkwise_kda
import numpy as np

STEPS, BATCH = 240, 2
SEEDS = (103,281,509,761,997,1429)
FAMILIES = ("scalar","channel")
ARMS = ("detached","signed")+LATE
DESIGN = HERE/"DECAY_DESIGN.md"


def log_decay(b,h,resolution):
    raw = b.gates_proj_a(h).unflatten(-1,(H,D//H))
    log_r = -b.A_log.clamp(-10.,4.).exp()[:,None]*F.softplus(raw+b.dt_bias[:,None])
    # Clip each candidate to the chunk kernel's numerical range before pooling.
    log_r = log_r.clamp(-9.2,-1.1e-6)
    if resolution=="scalar":
        log_r = log_r.mean(-1,keepdim=True).expand_as(log_r)
    elif resolution!="channel":
        raise ValueError(resolution)
    return log_r.transpose(1,2)


class DecayProbe(TimingProbe):
    def __init__(self,resolution,mode):
        super().__init__("gdn",mode)
        self.resolution = resolution
        for b in self.blocks:
            b.gates_proj_a = nn.Linear(D,D,bias=False)

    def recurrent(self,b,h,q,k,v,beta,state):
        alpha = log_decay(b,h,self.resolution).exp()
        return fast_chunkwise_kda(q,k,v,alpha,beta,state,chunk_size=8)[0]


def draw(pool,seed):
    starts = np.random.default_rng(20261213+seed).integers(len(pool)-LENGTH,size=(STEPS,BATCH,1))
    return torch.tensor(pool[starts+np.arange(LENGTH+1)],dtype=torch.long)


def run(worker,output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(3)
    pool,dev,sig = inputs()
    study = dict(worker=worker,torch=str(torch.__version__),data=sig,steps=STEPS,batch=BATCH,
                 length=LENGTH,design=digest(DESIGN.read_bytes()),runs={})
    for seed in SEEDS[worker::2]:
        train = draw(pool,seed)
        pair = study["runs"][str(seed)] = {}
        for family in FAMILIES:
            group = pair[family] = {}
            snapshot = None
            def factory(_,mode):
                return DecayProbe(family,mode)
            for arm in ARMS:
                row,state = run_arm(arm,seed,train,dev,snapshot if arm in LATE else None,
                                    factory=factory)
                if state is not None:
                    snapshot = state
                group[arm] = row
                shared = pair["scalar"]["detached"]
                assert all(row[k]==shared[k] for k in ("params","init","tail"))
                if arm in LATE:
                    assert row["switch"]==group["detached"]["switch"]
                    assert row["batches"]==shared["tail"]
                else:
                    assert row["initial"]==group["detached"]["initial"]
                    assert row["batches"]==shared["batches"]
                tmp = output.with_suffix(".tmp")
                tmp.write_text(json.dumps(study,allow_nan=False)+"\n")
                tmp.replace(output)
                print(seed,family,arm,round(row["seconds"],2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worker",type=int,choices=(0,1))
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    run(args.worker,args.out or HERE/f"decay_{args.worker}.json")
