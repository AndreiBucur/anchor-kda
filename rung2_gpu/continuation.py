"""Run predeclared 40M to 200M matched continuations and short gradient probes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from rung2_gpu.run_tier_b import train, MemmapTokenStream, EXTRA_GATES
from rung2_gpu.continuation_eval import Fresh

# Pair seeds before secondary comparisons. Each pair gets the same batch stream.
ORDER = ("B01","B02","B03","B04","D01","D02","B07","B08")
MAIN = (1220,1373,2441,3662,4882,5950,6103)
SIGNED = ("B02","B04")
DETACHED = ("D01","D02")


def gradient_split(raw, mode, stats=None):
    """Retain the forward value and rescale the first KDA value activation's gradient."""
    if not raw.requires_grad:
        return raw
    reused = raw.clone()
    state = {}
    def capture(g):
        state["direct"] = g.detach()
    def steer(g):
        total = g.float()
        ordinary = total - state.pop("direct").float()
        normal_norm, total_norm = ordinary.norm(), total.norm()
        if mode == "direction":
            changed = total * (normal_norm / total_norm.clamp_min(1e-20))
        elif mode == "strength":
            changed = ordinary * (total_norm / normal_norm.clamp_min(1e-20))
        else:
            raise ValueError(mode)
        if stats is not None:
            stats.append((normal_norm.item(),total_norm.item(),changed.norm().item()))
        return changed.to(g.dtype)
    reused.register_hook(capture)
    raw.register_hook(steer)
    return reused


def switch(model, mode, stats=None):
    if mode not in ("on","off","direction","strength"):
        raise ValueError(mode)
    model.detach_v0 = mode == "off"
    if mode in ("direction","strength"):
        first = next(b for b,t in zip(model.blocks,model.block_types) if t=="kda")
        original = first.forward_parallel
        def routed(*args, **kwargs):
            x, state, raw = original(*args, **kwargs)
            return x, state, gradient_split(raw, mode, stats)
        first.forward_parallel = routed


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def wait_for(path, end):
    while not path.exists():
        if time.time()>end:
            raise TimeoutError(f"Upload missing {path.name}")
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--deadline",type=float,required=True)
    args = parser.parse_args()
    root = args.root
    state = root/"inputs"
    out = root/"results"
    out.mkdir(exist_ok=False)
    from rung2_gpu.triton_ops import get_triton_status, run_triton_selftest
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    if not get_triton_status(device)["fla_chunk_kda_active"] or not run_triton_selftest(device).get("kda_fla_bf16_bwd_ok"):
        raise RuntimeError("CUDA FLA kernel self-test failed")
    print("CUDA preflight complete",flush=True)
    verified = json.loads((state/"verified.json").read_text())
    data = state/"data/train.bin"
    wait_for(data,args.deadline)
    data_sha = digest(data)
    if data_sha != verified["data/train.bin"]:
        raise RuntimeError("Training data mismatch")
    stream = MemmapTokenStream(str(data),50304)
    evaluator = Fresh(root/"hold",thorough={1220,3662,6103})
    quick = Fresh(root/"hold")
    timed = []
    for tag in ORDER:
        source = state/tag/"resume.pt"
        wait_for(source,args.deadline)
        if digest(source)!=verified[tag+"/resume.pt"]:
            raise RuntimeError("Input checkpoint mismatch")
        dest = out/tag
        dest.mkdir()
        os.link(source,dest/"resume.pt")
        def original(model, device, step):
            if step!=1220:
                raise ValueError("Unexpected pilot checkpoint")
            dev = evaluator(model,device,step)
            (dest/f"dev{step}.json").write_text(json.dumps(dev,allow_nan=False))
        start=time.time()
        train(tag,out,stream,50304,False,stop=6103,resume=True,evaluate=evaluator,
              eval_steps=set(MAIN[1:]),data_sha=data_sha,inspect_start=original,
              snapshots=(5950,) if tag in SIGNED+DETACHED else ())
        timed.append(time.time()-start)
        (dest/"complete.json").write_text(json.dumps(dict(sha256=digest(dest/"resume.pt"),seconds=timed[-1])))
        print("Main complete",tag,timed[-1],flush=True)

    # Guard entire blocks of both seeds. No selection by observed loss.
    import numpy as np
    reserve = 300
    for start_step,mode,tags in [
        (1220,"on",DETACHED),(1220,"off",SIGNED),(5950,"on",DETACHED),(5950,"off",SIGNED),
        (1220,"direction",DETACHED),(1220,"strength",DETACHED),
        (5950,"direction",DETACHED),(5950,"strength",DETACHED)]:
        cost_s = (max(timed)*153/4883+43)*len(tags)
        if time.time()+cost_s+reserve>args.deadline:
            print("Time reserve reached before",start_step,mode,flush=True)
            break
        for tag in tags:
            folder = out/f"switch_{start_step}_{mode}"
            (folder/tag).mkdir(parents=True)
            origin = state/tag/"resume.pt" if start_step==1220 else out/tag/"snapshot5950.pt"
            os.link(origin,folder/tag/"resume.pt")
            end_step=start_step+153
            train(tag,folder,stream,50304,False,stop=end_step,resume=True,evaluate=quick,
                  eval_steps={end_step},data_sha=data_sha,branch=mode)
            # Same source, step, data order and LR as the untouched continuation.
            def rows(path):
                return {r["step"]:r for r in map(json.loads,path.read_text().splitlines())}
            control = rows(out/tag/"progress.jsonl")
            treatment = rows(folder/tag/"progress.jsonl")
            for key in ("shared_sha256","batch_sha256","lr_scale","data_sha256"):
                if treatment[end_step][key] != control[end_step][key]:
                    raise RuntimeError(f"Unmatched {key}")
            if start_step==1220:
                np.testing.assert_allclose(treatment[start_step+1]["loss"],control[start_step+1]["loss"],atol=2e-4,rtol=0)
            (folder/tag/"resume.pt").unlink()
            print("Probe complete",start_step,mode,tag,flush=True)

    # Cheap matched 40M controls only if both seeds fit. Preserve scores and manifests.
    for prefix in ("T","R"):
        tags=[k for k in EXTRA_GATES if k.startswith(prefix)]
        if time.time()+len(tags)*(max(timed)*1220/4883+75)+reserve>args.deadline:
            print("No remaining paired gate budget for",prefix,flush=True)
            break
        for tag in tags:
            folder=out/"gates"
            folder.mkdir(exist_ok=True)
            train(tag,folder,stream,50304,False,evaluate=evaluator,eval_steps={1220},
                  data_sha=data_sha,stop=1220)
            source=SIGNED[int(tag[-1])-1]
            ck=torch.load(state/source/"resume.pt",weights_only=True,map_location="cpu",mmap=True)
            row=json.loads((folder/tag/"progress.jsonl").read_text().splitlines()[-1])
            for key in ("seed","shared_sha256","batch_sha256","lr_scale","data_sha256"):
                if ck[key]!=row[key]:
                    raise RuntimeError(f"Gate comparison mismatch in {key}")
            del ck
            print("Matched extra gate",tag,flush=True)


if __name__=="__main__":
    main()
