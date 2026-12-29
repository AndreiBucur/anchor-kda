"""Small matched byte-LM test of first-value gradient routing on two new families."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import tiktoken
import torch
from torch import nn
from torch.nn import functional as F

from anchor_kda.core import RMSNorm
from anchor_kda.ops import fast_causal_conv4
from experiments.gradient_controls import gradient_split
from anchor_kda.peers import GatedAttnBlock, QwenGDNBlock, gdn_chunk

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT/"rung2_gpu/runs"
SEEDS = (42, 137, 2026)
ARMS = ("base", "backward", "signed", "detached", "half_tanh")
SWITCHES = ("restore", "direction", "strength")
LENGTH, BS, STEPS, FORK = 128, 4, 288, 192
D, H, LAYERS = 96, 4, 4


def digest(a):
    return hashlib.sha256(a).hexdigest()


def data(data_root=None):
    enc = tiktoken.get_encoding("gpt2")
    def raw(tokens):
        return enc.decode_bytes(tokens.tolist()).replace(b"<|endoftext|>",b"\n\n")
    # Deterministic slices spread over the full training cache, independent of validation.
    train_dir = data_root if data_root else CACHE/"pilot40"
    hold_dir = data_root if data_root else CACHE
    src=np.memmap(train_dir/"data/train.bin",mode="r",dtype=np.uint16)
    starts=np.linspace(0,len(src)-32768,64,dtype=int)
    pool=np.frombuffer(b"\n\n".join(raw(src[i:i+32768]) for i in starts),dtype=np.uint8)
    dev={}
    for domain in ("code","eng"):
        file=hold_dir/"hold200"/f"{domain}.npz"
        if not (digest(file.read_bytes())==json.loads(file.with_suffix(".json").read_text())["sha256"]):
            raise ValueError('Check failed: digest(file.read_bytes())==json.loads(file.with_suffix(".json").read_text())["sha256"]')
        with np.load(file) as saved:
            # One equal-length byte window per packed example.
            dev[domain]=torch.tensor(np.stack([np.frombuffer(raw(x)[:LENGTH+1],np.uint8)
                                               for x in saved["packed"]]),dtype=torch.long)
    return pool,dev


def batches(pool,seed):
    starts=np.random.default_rng(20261213+seed).integers(len(pool)-LENGTH,size=(STEPS,BS,1))
    return torch.tensor(pool[starts+np.arange(LENGTH+1)],dtype=torch.long)


class Probe(nn.Module):
    def __init__(self,family,mode):
        super().__init__()
        self.family=family
        self.mode=mode
        self.emb=nn.Embedding(256,D)
        nn.init.normal_(self.emb.weight,std=.02)
        if family=="transformer":
            self.pos=nn.Parameter(torch.randn(LENGTH,D)*.01)
            self.blocks=nn.ModuleList(GatedAttnBlock(D,H,use_output_gate=False) for _ in range(LAYERS))
        elif family=="gdn":
            self.blocks=nn.ModuleList(QwenGDNBlock(D,H,D//H,D//H,chunk_size=16) for _ in range(LAYERS))
        else:
            raise ValueError(family)
        self.norm=RMSNorm(D)
        if mode not in ("base","backward"):
            self.gates=nn.ModuleList(nn.Linear(D,H) for _ in range(LAYERS-1))
            for g in self.gates:
                nn.init.zeros_(g.weight)
                nn.init.zeros_(g.bias)

    def mix(self,i,h,v,source):
        if self.mode=="base":
            return v
        if self.mode=="backward":
            if not self.training or not torch.is_grad_enabled():
                return v
            # This term is zero in the forward pass. Sign and scale are determined
            # by per-token, per-head value alignment with no trainable parameters.
            coeff=F.cosine_similarity(v.detach(),source.detach(),dim=-1,eps=1e-6)[...,None]
            return v+coeff*(source-source.detach())
        g=torch.tanh(self.gates[i-1](h)).transpose(1,2).unsqueeze(-1)
        if self.mode=="half_tanh":
            g=g.clamp_min(0.)
        return v+g*source

    def first_value(self,v):
        if self.mode=="detached":
            return v.detach()
        if self.mode in ("direction","strength","backward"):
            how="direction" if self.mode=="backward" else self.mode
            return gradient_split(v,how)
        return v

    def recurrent(self,b,h,q,k,v,beta,state):
        return gdn_chunk(q,k,v,b._log_decay(h).transpose(1,2),beta,state,b.chunk_size)[0]

    def forward(self,ids):
        n,t=ids.shape
        x=self.emb(ids)
        if self.family=="transformer":
            x=x+self.pos[:t]
        source=None
        for i,b in enumerate(self.blocks):
            h=b.norm1(x)
            if self.family=="transformer":
                q,k,v=b._qkv(h)
            else:
                state,buf=b.init_state(n,x.device)
                qkv,_=fast_causal_conv4(b.qkv_proj(h),buf,b.conv_w,b.conv_b)
                q,k,v=(u.view(n,t,H,D//H).transpose(1,2) for u in qkv.chunk(3,dim=-1))
                q,k=F.normalize(q,dim=-1,eps=1e-6),F.normalize(k,dim=-1,eps=1e-6)
            if i==0:
                source=self.first_value(v)
            else:
                v=self.mix(i,h,v,source)
            if self.family=="transformer":
                o=F.scaled_dot_product_attention(q,k,v,is_causal=True)
                x=b._finish(x,h,o.transpose(1,2).reshape(n,t,D))
            else:
                beta=torch.sigmoid(b.gates_proj_beta(h)).transpose(1,2)
                o=self.recurrent(b,h,q,k,v,beta,state)
                o=b.head_norm(o).transpose(1,2).reshape(n,t,D)*F.silu(b.g_out(h).clamp(-10.,10.))
                x=x+b.out_proj(o)
                h2=b.norm2(x)
                x=x+b.w_down(F.silu(b.w_gate(h2))*b.w_up(h2))
        return F.linear(self.norm(x),self.emb.weight)


def forward_loss(model,b):
    return F.cross_entropy(model(b[:,:-1]).reshape(-1,256),b[:,1:].reshape(-1),reduction="none").view(len(b),-1)


@torch.no_grad()
def evaluate(model,dev):
    model.eval()
    out={}
    for d,seq in dev.items():
        scores=torch.cat([forward_loss(model,b).mean(1) for b in seq.split(16)])/math.log(2)
        if not (torch.isfinite(scores).all()):
            raise ValueError('Check failed: torch.isfinite(scores).all()')
        out[d]=scores.tolist()
    model.train()
    return out


def mean(scores):
    return float(np.mean([np.mean(val) for val in scores.values()]))


def model_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        if not k.startswith("gates."):
            h.update(k.encode())
            h.update(v.numpy().tobytes())
    return h.hexdigest()


def train(family,arm,seed,inputs,dev,steps=STEPS,source=None,muon=False):
    torch.manual_seed(seed)
    model=Probe(family,arm)
    shared=model_hash(model)
    if muon:
        from experiments.optimizer import MuonAdamW
        opt=MuonAdamW(model,muon_lr=.015,adam_lr=.002)
    else:
        opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.95),weight_decay=.01)
    adam=opt.adam if muon else opt
    start=0
    if source is not None:
        start=FORK
        model.load_state_dict(source[0])
        adam.load_state_dict(copy.deepcopy(source[1]))
        if muon:
            for dest,src in zip(opt.bufs,source[2],strict=True):
                dest.copy_(src)
    saved=None
    log={"init":shared,"params":sum(p.numel() for p in model.parameters()),"start":start,"checkpoints":{}}
    t0=time.monotonic()
    elapsed=0.
    clipped=0
    for step in range(start+1,steps+1):
        scale=min(1.,step/32)*(.25+.75*.5*(1+math.cos(math.pi*step/STEPS)))
        if muon:
            opt.set_lr_scale(scale)
        else:
            for pg in opt.param_groups:
                pg["lr"]=.003*min(1.,step/32)*(.25+.75*.5*(1+math.cos(math.pi*step/STEPS)))
        opt.zero_grad(set_to_none=True)
        loss=forward_loss(model,inputs[step-1]).mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        clipped+=int(norm>1.)
        opt.step()
        if step==start+1:
            log["initial_loss"]=loss.item()
        if arm=="detached" and step==FORK:
            saved=copy.deepcopy((model.state_dict(),adam.state_dict(),opt.bufs if muon else []))
        if step==FORK+1:
            log["fork_loss"]=loss.item()
        if step in (80,FORK,steps):
            elapsed+=time.monotonic()-t0
            log["checkpoints"][str(step)]=evaluate(model,dev)
            t0=time.monotonic()
    log.update(seconds=elapsed,clipped=clipped,final=mean(log["checkpoints"][str(steps)]))
    return log,saved


def run(output,smoke=False,muon=False,data_root=None):
    torch.set_num_threads(3)
    pool,dev=data(data_root)
    data_id={"train":digest(pool),**{d:digest(t.numpy()) for d,t in dev.items()}}
    result=dict(torch=str(torch.__version__),device="cpu",steps=STEPS,fork=FORK,batch_size=BS,
                length=LENGTH,optimizer="MuonAdamW" if muon else "AdamW",data=data_id,runs={})
    if output.exists():
        raise FileExistsError(output)
    for seed in SEEDS[:1] if smoke else SEEDS:
        inputs=batches(pool,seed)
        for family in ("transformer","gdn"):
            tag=f"{family}_{seed}"
            rows=result["runs"][tag]={}
            snapshot=None
            arms=("base","signed","detached") if muon else ARMS
            for arm in (arms[:2] if smoke else arms+SWITCHES):
                row,state=train(family,arm,seed,inputs,dev if not smoke else {k:v[:16] for k,v in dev.items()},
                                steps=12 if smoke else STEPS,source=snapshot if arm in SWITCHES else None,muon=muon)
                if state:
                    snapshot=state
                row["batch_hash"]=digest(inputs.numpy())
                rows[arm]=row
                if not (row["init"]==rows["base"]["init"]):
                    raise ValueError('Check failed: row["init"]==rows["base"]["init"]')
                ref="restore" if arm in SWITCHES else "base"
                if not (row["initial_loss"]==rows[ref]["initial_loss"]):
                    raise ValueError('Check failed: row["initial_loss"]==rows[ref]["initial_loss"]')
                if arm in SWITCHES:
                    if not (row["fork_loss"]==rows["detached"]["fork_loss"]):
                        raise ValueError('Check failed: row["fork_loss"]==rows["detached"]["fork_loss"]')
                print(tag,arm,round(row["final"],6),round(row["seconds"],2),flush=True)
                tmp=output.with_suffix(".tmp")
                tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
                tmp.replace(output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path(__file__).with_suffix(".json"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--muon",action="store_true")
    p.add_argument("--data-root",type=Path,help="Directory containing data/train.bin and hold200")
    args=p.parse_args()
    run(args.out,args.smoke,args.muon,args.data_root)
