"""One-microbatch counterfactual at pilot weights. Never applies an optimizer step."""
import gc
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rung15.test_muon_ablation import MuonAdamW, zeropower_via_newtonschulz5
from rung2_gpu.run_tier_b import matched_model, PRESETS
from rung2_gpu.continuation import SIGNED, DETACHED, digest, switch

PILOT=Path("rung2_gpu/runs/pilot40")
MODES=("off","on","direction","strength")


def delta(x,y):
    return float((x-y).norm()/y.norm())


def probe(tag, train, hashes):
    ckpt=PILOT/tag/"resume.pt"
    assert digest(ckpt)==hashes[tag+"/resume.pt"]
    ck=torch.load(ckpt,map_location="cpu",weights_only=True,mmap=True)
    model,overrides,_=matched_model(ck["variant"],ck["seed"],dict(PRESETS["50m"],vocab_size=50304),False)
    # This CPU diagnostic uses archived tensors, never locally regenerated random weights.
    assert overrides==ck["extra_overrides"]
    pilot=json.loads(Path(__file__).with_name("pilot_results.json").read_text())
    assert pilot["runs"][tag]["logs"][-1]["shared_sha256"]==ck["shared_sha256"]
    assert pilot["digests"][tag+"/resume.pt"]==hashes[tag+"/resume.pt"]
    model.load_state_dict(ck["model"])
    model.eval()
    first=next(b for b,t in zip(model.blocks,model.block_types) if t=="kda")
    original=first.forward_parallel
    w=first.qkv_proj.weight
    opt=MuonAdamW(model,muon_lr=.015,adam_lr=.002,momentum=.95,weight_decay=.01)
    p=next(i for i,v in enumerate(opt.muon_params) if v is w)
    buf=ck["muon"][p]
    del opt
    model.requires_grad_(False)
    w.requires_grad_(True)
    rng=np.random.default_rng(20261213)
    rows=[]
    for start in rng.integers(len(train)-129,size=8):
        batch=torch.tensor(train[start:start+129].astype(np.int64))
        grads,updates={},{}
        losses=[]
        norms=[]
        for mode in MODES:
            first.forward_parallel=original
            switch(model,mode,norms)
            logits=model.forward_sequence(batch[None,:-1])[0][0]
            loss=F.cross_entropy(logits,batch[1:])
            g,=torch.autograd.grad(loss,(w,))
            losses.append(loss.item())
            grads[mode]=g
            # One diagnostic gradient + saved Muon momentum, before weight decay or clipping.
            updates[mode]=zeropower_via_newtonschulz5(g+.95*(.95*buf+g))
            del g,logits,loss
        assert len(set(losses))==1 and len(norms)==2
        np.testing.assert_allclose(norms[0][2],norms[0][0],rtol=1e-5)
        np.testing.assert_allclose(norms[1][2],norms[1][1],rtol=1e-5)
        row=dict(offset=int(start),loss=losses[0],total_over_ordinary=norms[0][1]/norms[0][0])
        for kind,m in (("gradient",grads),("muon",updates)):
            for mode in MODES[1:]:
                row[kind+"_"+mode]=delta(m[mode],m["off"])
        rows.append(row)
    medians={k:float(np.median([r[k] for r in rows])) for k in rows[0] if k!="offset"}
    return dict(checkpoint=hashes[tag+"/resume.pt"],medians=medians,spans=rows)


if __name__=="__main__":
    torch.set_num_threads(2)
    hashes=json.loads((PILOT/"verified.json").read_text())
    data=PILOT/"data/train.bin"
    assert digest(data)==hashes["data/train.bin"]
    train=np.memmap(data,mode="r",dtype=np.uint16)
    out={}
    for tag in SIGNED+DETACHED:
        out[tag]=probe(tag,train,hashes)
        print(tag,out[tag]["medians"],flush=True)
        gc.collect()
    Path(__file__).with_suffix(".json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
