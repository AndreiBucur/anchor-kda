"""Audit raw scores, summarize matched seeds, and resample held-out documents."""
import json
from statistics import mean
import numpy as np
from paper.archive_probes.clip_probe import ARMS, RULES, SEEDS, DESIGN, STEPS, BATCH, LENGTH
from paper.archive_probes.route_probe import HERE, PLANS, SCALES, SIGNED, DETACHED, expected
from paper.archive_probes.route_data import SIZES
from paper.archive_probes.timing_results import estimate
from paper.archive_probes.transfer_probe import digest

DOMAINS=("code","eng")


def array(scores,n):
    x=np.array([scores[d] for d in DOMAINS])
    assert x.shape==(2,n) and np.isfinite(x).all() and (x>0).all()
    return x


def clip_results():
    rows={}
    for i in range(2):
        part=json.loads((HERE/f"clip_{i}.json").read_text())
        assert part["design"]==digest(DESIGN.read_bytes())
        assert (part["steps"],part["batch"],part["length"])==(STEPS,BATCH,LENGTH)
        assert set(part["runs"])==set(map(str,SEEDS[i::2]))
        if i==0:
            sig=part["data"]
        assert part["data"]==sig
        rows.update(part["runs"])
    losses={}
    norms=[]
    cos=[]
    for seed in SEEDS:
        group=rows[str(seed)]
        base=group["base"]["clip"]
        for arm in ARMS:
            pair=group[arm]
            assert len(pair["cosine"])==STEPS
            cos.append(pair["cosine"])
            for rule in RULES:
                row=pair[rule]
                assert row["params"]==(548976 if arm=="base" else 550140)
                assert all(row[k]==base[k] for k in ("batches","init","initial"))
                x=array(row["scores"],SIZES["clip"])
                assert abs(row["final"]-x.mean())<1e-10
                losses[seed,arm,rule]=x.mean(1)
                assert len(row["preclip"])==STEPS and np.isfinite(row["preclip"]).all()
                if rule=="clip":
                    norms.append(row["preclip"])
    for k in ("init","batches"):
        assert len({g["base"]["clip"][k] for g in rows.values()})==len(SEEDS)
    def report(x):
        return {key:estimate(v.tolist()) for key,v in zip(("both",*DOMAINS),(x.mean(1),*x.T))}
    out={}
    fb=[]
    for rule in RULES:
        v={a:np.stack([losses[s,a,rule] for s in SEEDS]) for a in ARMS}
        fb.append(v["detached"]-v["signed"])
        out[rule]=dict(means={a:float(x.mean()) for a,x in v.items()},feedback=report(fb[-1]),
                       full_vs_base=report(v["base"]-v["signed"]),blocked_vs_base=report(v["base"]-v["detached"]))
    out["interaction"]=report(fb[1]-fb[0])
    out["clipped_fraction"]=float((np.array(norms)>1).mean())
    assert np.isfinite(cos).all()
    out["cosine"]=[float(np.mean(np.array(cos)[:,a:b])) for a,b in [(0,1),(1,80),(80,240)]]
    return out


def paired(x,keep=None):
    # x is [seed, domain, document]. Keep training pairs fixed in each draw.
    assert x.ndim==3 and x.shape[:2]==(2,2)
    rng=np.random.default_rng(20261213)
    draws=np.zeros((3,10000))
    means=[]
    for j in range(2):
        v=x[:,j] if keep is None else x[:,j,keep[j]]
        means.append(v.mean(1))
        n=v.shape[1]
        ids=rng.integers(n,size=(10000,n))
        draws[:2]+=v[:,ids].mean(2)/2
    x=np.stack(means,axis=1)
    draws[2]=draws[:2].mean(0)
    out={}
    for k,a,b in zip(("42","137","mean"),(*x,x.mean(0)),draws):
        lo,hi=np.quantile(b,[.025,.975])
        out[k]=dict(avg=float(a.mean()),lo=float(lo),hi=float(hi),code=float(a[0]),eng=float(a[1]))
    return out


def route_results(panel,age,filtered=False):
    data=json.loads((HERE/f"route_{panel}.json").read_text())
    manifest=json.loads((HERE/"route_manifest.json").read_text())
    assert data["design"]==digest((HERE/PLANS[panel]).read_bytes())
    study=panel
    if panel=="distance":
        panel="screen"
        original=json.loads((HERE/"route_screen.json").read_text())["runs"]
    for d in DOMAINS:
        assert data["data"][d]==manifest["manifest"][panel+"_"+d]["sha256"]
    start=0 if panel=="screen" else 2*SIZES["screen"]
    n=SIZES[panel]
    keep=~np.isin(np.arange(start,start+2*n).reshape(2,n),manifest["matches"])
    def contrast(x):
        return paired(x,keep if filtered else None)
    rows=data["runs"]
    scores={}
    for a,tags in (("full",SIGNED),("blocked",DETACHED)):
        pair=[rows[f"{age}_{t}"] for t in tags]
        for tag,r in zip(tags,pair):
            if study=="distance":
                assert r["scores"]["1.0"]==original[f"{age}_{tag}"]["scores"]["1.0"]
            assert r["sha"]==expected(age,tag) and r["parity_bpb"]<1e-4
            assert r["recipients"]==8 and r["params"]==67643720
            ref=rows[f"{age}_{SIGNED[tags.index(tag)]}"]
            assert all(r[k]==ref[k] for k in ("seed","shared_sha256","batch_sha256","tokens","step"))
        scores[a]={s:np.stack([array(r["scores"][str(s)],SIZES[panel]) for r in pair]) for s in SCALES[study]}
    full,blocked=scores.values()
    out={}
    for s in SCALES[study]:
        f=full[s]-full[1.]
        b=blocked[s]-blocked[1.]
        out[str(s)]=dict(full=contrast(full[s]),blocked=contrast(blocked[s]),benefit=contrast(blocked[s]-full[s]),
                         full_cost=contrast(f),blocked_cost=contrast(b),excess=contrast(f-b))
    if study=="distance":
        f=full["angular"]-full["radial"]
        b=blocked["angular"]-blocked["radial"]
        out["matched"]=dict(full_gap=contrast(f),blocked_gap=contrast(b),gap_difference=contrast(f-b))
    if "direction" in full:
        f=full["norm"]-full["direction"]
        b=blocked["norm"]-blocked["direction"]
        out["geometry"]=dict(full_gap=contrast(f),blocked_gap=contrast(b),gap_difference=contrast(f-b))
    return out


if __name__=="__main__":
    result={"clip":clip_results()}
    for name in SCALES:
        for age in ([200,40] if name!="confirm" else [200]):
            result[f"{name}_{age}"]=route_results(name,age)
            result[f"{name}_{age}_clean"]=route_results(name,age,True)
    (HERE/"route_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
