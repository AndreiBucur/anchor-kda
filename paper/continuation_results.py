"""Audit the recorded 200M experiment and compute paired effects, keeping seeds separate."""
import argparse
import json
from pathlib import Path
import numpy as np

from rung2_gpu.continuation import ORDER, MAIN, SIGNED
from rung2_gpu.continuation_eval import Fresh
from rung2_gpu.run_tier_b import plan,DETACHED

DOMAINS=("code","eng")
FIELDS=("seed","shared_sha256","batch_sha256","lr_scale","data_sha256")


def read(path):
    return json.loads(path.read_text())


def logs(path):
    rows=[json.loads(line) for line in (path/"progress.jsonl").read_text().splitlines()]
    assert len(set(r["step"] for r in rows))==len(rows)
    assert np.isfinite([(r["loss"],r["grad_norm"]) for r in rows]).all()
    return {r["step"]:r for r in rows}


def metrics(path,step,sets):
    row=read(path/f"dev{step}.json")
    result={}
    for domain in DOMAINS:
        assert row["source"][domain]==sets[domain][-1]
        scores={k:np.asarray(v) for k,v in row["per_span_bpb"][domain].items()}
        assert len(scores["packed"])==256
        for mode,values in scores.items():
            assert np.isfinite(values).all()
            np.testing.assert_allclose(values.mean(),row["means"][domain][mode],rtol=1e-10)
        values=result[domain]=dict(packed=scores["packed"].mean())
        if "real" in scores:
            unrelated=(scores["donor1"]+scores["donor2"])/2
            far=row["distant"][domain]
            np.testing.assert_array_equal(far["counts"],sets[domain][3].sum(1))
            tokens=sum(far["counts"])
            values.update(interference=(unrelated-scores["shifted"]).mean(),
                          relevant=(unrelated-scores["real"]).mean(),
                          length=(scores["real"]-scores["short"]).mean(),
                          distant_nats=((sum(far["donor1"])+sum(far["donor2"]))/2-sum(far["real"]))/tokens)
    result["primary"]=float(np.mean([result[d]["packed"] for d in DOMAINS]))
    return result


def compare(a,b):
    return {d: {k:float(v-b[d][k]) for k,v in a[d].items()} for d in DOMAINS} | {
        "primary":a["primary"]-b["primary"]}


def paired_intervals(path_a,path_b,step=6103):
    """Fixed-checkpoint sensitivity. Resample whole donor groups and contiguous packed blocks."""
    a,b=[read(path/f"dev{step}.json") for path in (path_a,path_b)]
    rng=np.random.default_rng(20261213)
    draws={}
    def interval(x):
        return np.quantile(x,[.025,.975]).tolist()
    result={}
    for d in DOMAINS:
        assert a["source"][d]==b["source"][d]
        x,y=[z["per_span_bpb"][d] for z in (a,b)]
        delta={k:np.subtract(x[k],y[k]) for k in x}
        packed=delta["packed"].reshape(-1,8).mean(1)
        draws[d]=packed[rng.integers(len(packed),size=(10000,len(packed)))].mean(1)
        r=result[d]={"packed":interval(draws[d])}
        if "real" in delta:
            index=rng.integers(16,size=(10000,16))
            donor=(delta["donor1"]+delta["donor2"])/2
            for key,vals in (("interference",donor-delta["shifted"]),("relevant",donor-delta["real"]),
                             ("length",delta["real"]-delta["short"])):
                r[key]=interval(vals.reshape(-1,4).mean(1)[index].mean(1))
            p,q=[z["distant"][d] for z in (a,b)]
            assert p["order"]==q["order"] and p["counts"]==q["counts"]
            def distant(z):
                return np.add(z["donor1"],z["donor2"])/2-np.array(z["real"])
            totals=(distant(p)-distant(q)).reshape(-1,4).sum(1)[index].sum(1)
            counts=np.asarray(p["counts"]).reshape(-1,4).sum(1)[index].sum(1)
            r["distant_nats"]=interval(totals/counts)
    result["primary"]=interval((draws["code"]+draws["eng"])/2)
    return result


def audit(root,hold):
    results=root/"results"
    sets=Fresh(hold).pools
    confirmed=read(root/"verified.json")
    pilot=read(Path(__file__).with_name("pilot_results.json"))["runs"]
    rows={}
    report=dict(main={},effects={},intervals={},switches={},optional={},direct_contrasts={},
                checkpoint_sha256=confirmed,holdout_sha256={k:v[-1] for k,v in sets.items()},
                cleanup=read(root/"cleanup.json"))
    assert report["cleanup"]["absent"] and report["cleanup"]["estimated_usd"]<6
    for tag in ORDER:
        folder=results/tag
        assert confirmed[tag]==read(folder/"complete.json")["sha256"]
        assert (folder/"resume.pt.zst").is_file()
        orig=pilot[tag]["logs"][-1]
        current=rows[tag]=logs(folder)
        name,seed,_=(plan()|DETACHED)[tag]
        assert max(current)==6103 and current[6103]["tokens"]==199983104
        for r in current.values():
            assert r["variant"]==name and r["seed"]==seed and r["resumed_from"]==1220 and not r["branch"]
            assert r["data_sha256"]==orig["data_sha256"] and r["shared_sha256"]==orig["shared_sha256"]
        scores=report["main"][tag]={step:metrics(folder,step,sets) for step in MAIN}
        for step in MAIN[1:]:
            for domain in DOMAINS:
                assert scores[step][domain]["packed"]==current[step]["dev"][domain]["packed"]
    for tags in (("B01","B02","B07","D01"),("B03","B04","B08","D02")):
        base,signed,static,detached=tags
        for tag in tags[1:]:
            for step,row in rows[base].items():
                assert all(row[k]==rows[tag][step][k] for k in FIELDS)
        for tag in (base,static,detached):
            report["intervals"][signed+"-"+tag]=paired_intervals(results/signed,results/tag)
            report["effects"][signed+"-"+tag]={
                step:compare(report["main"][signed][step],report["main"][tag][step]) for step in MAIN}
    for path in sorted(results.glob("switch_*")):
        _,start,mode=path.name.split("_")
        end=int(start)+153
        for tag in (SIGNED if mode=="off" else ("D01","D02")):
            branch=logs(path/tag)
            assert all(branch[end][k]==rows[tag][end][k] for k in FIELDS)
            assert branch[end]["branch"]==mode and branch[end]["resumed_from"]==int(start)
            s=metrics(path/tag,end,sets)
            control=report["main"][tag][end]
            report["switches"][path.name+"_"+tag]=compare(s,control)
            report["intervals"][path.name+"_"+tag]=paired_intervals(path/tag,results/tag,end)
    for start in (1220,5950):
        for tag in ("D01","D02"):
            def copy(mode):
                return results/f"switch_{start}_{mode}"/tag
            first=[]
            for mode in ("direction","strength","on"):
                if copy(mode).exists():
                    first.append(logs(copy(mode))[start+1]["loss"])
            if len(first)>1:
                assert max(first)-min(first)<2e-4
            for other in ("strength","on"):
                if copy("direction").exists() and copy(other).exists():
                    key=f"{start}_{tag}_direction_minus_{other}"
                    report["direct_contrasts"][key]=compare(metrics(copy("direction"),start+153,sets),
                                                           metrics(copy(other),start+153,sets))
                    report["intervals"][key]=paired_intervals(copy("direction"),copy(other),start+153)
    for path in sorted((results/"gates").glob("*")):
        tag=SIGNED[int(path.name[-1])-1]
        row=logs(path)[1220]
        assert all(row[k]==pilot[tag]["logs"][-1][k] for k in FIELDS)
        report["optional"][path.name+"-"+tag]=compare(metrics(path,1220,sets),report["main"][tag][1220])
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--hold",type=Path,default=Path("rung2_gpu/runs/hold200"))
    args=p.parse_args()
    output=audit(args.root,args.hold)
    Path(__file__).with_suffix(".json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    for tag,values in output["effects"].items():
        print(tag,{step:round(v["primary"],6) for step,v in values.items()})
