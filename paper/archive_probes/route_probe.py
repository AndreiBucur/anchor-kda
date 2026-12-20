"""Intervene on the shared first value after the first block has finished."""
import argparse
from contextlib import contextmanager
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np
import tiktoken
import torch
from torch.nn.functional import cross_entropy

from paper.archive_probes.route_data import panel
from paper.archive_probes.transfer_probe import CACHE, digest
from rung2_gpu.run_tier_b import matched_model, PRESETS
from rung2_gpu.continuation import SIGNED, DETACHED, digest as file_sha

HERE = Path(__file__).parent
TAGS = SIGNED + DETACHED
SCALES = {"distance":(1.,"angular","radial"),"screen":(1.,0.,.5),"confirm":(1.,0.,.5,"direction","norm")}
PLANS = {"distance":"ROUTE_DISTANCE.md","screen":"ROUTE_DESIGN.md","confirm":"ROUTE_CONFIRM.md"}


def expected(age,tag):
    if age==40:
        return json.loads((HERE.parent/"pilot_results.json").read_text())["digests"][tag+"/resume.pt"]
    assert age==200
    return json.loads((HERE.parent/"continuation_results.json").read_text())["checkpoint_sha256"][tag]


def load_model(age,tag):
    sha = expected(age,tag)
    if age==40:
        path = CACHE/"pilot40"/tag/"resume.pt"
        assert file_sha(path)==sha
        ck = torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    else:
        path = CACHE/"continuation200/results"/tag/"resume.pt.zst"
        h = hashlib.sha256()
        with io.BytesIO() as data:
            with subprocess.Popen(["zstd","-qdc",str(path)],stdout=subprocess.PIPE) as p:
                while buf:=p.stdout.read(4<<20):
                    h.update(buf)
                    data.write(buf)
                assert p.wait()==0 and h.hexdigest()==sha
            data.seek(0)
            ck = torch.load(data,map_location="cpu",weights_only=True)
    assert ck["tag"]==tag and ck["step"]=={40:1220,200:6103}[age]
    assert ck["variant"]==("signed" if tag in SIGNED else "detached")
    assert ck["seed"]==(42,137)[TAGS.index(tag)%2]
    meta = {k:ck[k] for k in ("seed","step","variant","batch_sha256","shared_sha256","tokens")}
    state = ck["model"]
    del ck
    model,overrides,_ = matched_model(meta["variant"],meta["seed"],dict(PRESETS["50m"],vocab_size=50304),False)
    model.load_state_dict(state,strict=True)
    assert model.detach_v0==(tag in DETACHED) and overrides["use_gated_v0"]
    return model.eval(),dict(meta,sha=sha,params=sum(p.numel() for p in model.parameters()))


def intervene(first,scale):
    original=first.forward_parallel
    def changed(*args,**kwargs):
        hidden,state,source=original(*args,**kwargs)
        return hidden,state,source*scale
    return patch.object(first,"forward_parallel",changed)


def matched_edits(raw,mixed):
    """Match chord and radial distances from mixed toward raw per head and token."""
    m,r=mixed.double(),raw.double()
    a,b=(z.norm(dim=-1,keepdim=True) for z in (m,r))
    u,v=m/a.clamp_min(1e-12),r/b.clamp_min(1e-12)
    tangent=v-(u*v).sum(-1,keepdim=True)*u
    length=tangent.norm(dim=-1,keepdim=True)
    dist=torch.minimum((a-b).abs(),a*(u-v).norm(dim=-1,keepdim=True))
    valid=(a>1e-12)&(b>1e-12)&(length>1e-9)
    dist=torch.where(valid,dist,0.)
    cos=1-.5*(dist/a.clamp_min(1e-12)).square()
    sin=(1-cos.square()).clamp_min(0.).sqrt()
    angle=(cos*m+a*sin*tangent/length.clamp_min(1e-12)).to(mixed.dtype)
    radius=(m+u*dist*(b-a).sign()).to(mixed.dtype)
    for z in (angle,radius):
        torch.testing.assert_close((z.double()-m).norm(dim=-1,keepdim=True)/a.clamp_min(1e-12),
                                   dist/a.clamp_min(1e-12),atol=2e-6,rtol=0.)
    return angle,radius


def combine(raw,mixed,mode):
    """Choose direction and norm per token and head, before the delta update."""
    if mode=="raw":
        return raw
    if mode not in ("direction","norm"):
        raise ValueError(mode)
    v,w=(mixed,raw) if mode=="direction" else (raw,mixed)
    return v*(w.norm(dim=-1,keepdim=True)/v.norm(dim=-1,keepdim=True).clamp_min(1e-12))


@contextmanager
def geometry(blocks,mode):
    # The KDA module calls the convolution immediately before value mixing.
    # Record the last channels and substitute only the v input to its kernel.
    import rung15.nexus7_kda as kda
    conv,kernel=kda.fast_causal_conv4,kda.fast_chunkwise_kda
    pending=[]
    count=0
    def capture(*args,**kwargs):
        result=conv(*args,**kwargs)
        assert not pending
        pending.append(result[0])
        return result
    def replace(q,k,v,*args,**kwargs):
        nonlocal count
        n,h,t,d=v.shape
        raw=pending.pop()[...,-h*d:].view(n,t,h,d).transpose(1,2)
        if mode in ("angular","radial"):
            if count%len(blocks)==len(blocks)-1:
                v=matched_edits(raw,v)[int(mode=="radial")]
        elif count%len(blocks):
            v=combine(raw,v,mode)
        else:
            assert torch.equal(raw,v)
        count+=1
        return kernel(q,k,v,*args,**kwargs)
    with patch.object(kda,"fast_causal_conv4",capture),patch.object(kda,"fast_chunkwise_kda",replace):
        yield
    assert count>0 and count%len(blocks)==0 and not pending


def loss(model,x):
    logits=model.forward_sequence(x[:,:-1])[0]
    nll=cross_entropy(logits.flatten(0,1),x[:,1:].reshape(-1),reduction="none")
    return nll.view(len(x),-1).double().sum(1)/math.log(2)


@torch.inference_mode()
def score(model,x,sizes,scales):
    blocks=[b for b,t in zip(model.blocks,model.block_types) if t=="kda"]
    orig=loss(model,x[:1])
    for b in blocks:
        b.chunk_size=8
    with intervene(blocks[0],1.):
        ref=loss(model,x[:1])
    torch.testing.assert_close(ref,orig,rtol=2e-5,atol=1e-4)
    assert torch.equal(ref,loss(model,x[:1]))
    scores={}
    if "direction" in scales:
        with geometry(blocks,"raw"):
            raw=loss(model,x[:1])
        with intervene(blocks[0],0.):
            assert torch.equal(raw,loss(model,x[:1]))
    for scale in scales:
        with (geometry(blocks,scale) if isinstance(scale,str) else intervene(blocks[0],scale)):
            vals=torch.cat([loss(model,b) for b in x.split(4)])/sizes
        assert torch.isfinite(vals).all()
        scores[str(scale)]={d:a.tolist() for d,a in zip(("code","eng"),vals.chunk(2))}
        print(scale,round(vals.mean().item(),6),flush=True)
    return dict(scores=scores,recipients=len(blocks)-1,parity_bpb=float(abs(orig-ref).item()/sizes[0]))


def run(name,ages):
    torch.set_num_threads(4)
    dev=panel("screen" if name=="distance" else name)
    x=torch.tensor(np.concatenate([dev["code"],dev["eng"]]),dtype=torch.long)
    enc=tiktoken.get_encoding("gpt2")
    sizes=torch.tensor([len(enc.decode_bytes(r[1:].tolist())) for r in x])
    plan=digest((HERE/PLANS[name]).read_bytes())
    path=HERE/f"route_{name}.json"
    out=dict(data={k:digest(v) for k,v in dev.items()},design=plan,torch=str(torch.__version__),runs={})
    if path.exists():
        prev=json.loads(path.read_text())
        assert all(prev[k]==out[k] for k in out if k!="runs")
        out=prev
    for age in ages:
        for tag in TAGS:
            key=f"{age}_{tag}"
            if key in out["runs"]:
                continue
            start=time.monotonic()
            print(key,flush=True)
            model,info=load_model(age,tag)
            result=score(model,x,sizes,SCALES[name])
            out["runs"][key]=dict(info,**result,seconds=time.monotonic()-start)
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(out,allow_nan=False)+"\n")
            tmp.replace(path)
            del model
            gc.collect()
            print(round(time.monotonic()-start,1),"seconds",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=SCALES)
    name=p.parse_args().panel
    run(name,[200,40] if name!="confirm" else [200])
