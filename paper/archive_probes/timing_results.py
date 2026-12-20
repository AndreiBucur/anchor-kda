"""Recompute the registered seed-level contrasts and verify both result shards."""
import argparse
import json
import math
from statistics import mean, stdev
from scipy.stats import t
from paper.archive_probes.timing_probe import (HERE, SEEDS, STEPS, BS, LENGTH, FULL, LATE, N,
                                 digest, draw, inputs, TimingProbe, model_hash, torch)

ARMS = FULL + LATE
KEY = "late_direction"
LABELS = {
    "base":"Original", "detached":"Blocked", "signed":"Always full",
    "direction":"Always direction", "early_direction":"Early direction",
    "late_full":"Late full", "late_direction":"Late direction",
    "late_strength":"Late strength", "adaptive":"Adaptive direction",
}
CHECKS = (
    (KEY,"base"), (KEY,"detached"), (KEY,"direction"), (KEY,"early_direction"),
    (KEY,"late_strength"), (KEY,"late_full"), ("late_full","signed"),
    ("late_strength","detached"), ("signed","detached"), ("signed","base"),
    ("adaptive","base"), ("adaptive","detached"), ("adaptive","direction"),
    ("adaptive",KEY), ("detached","base"),
)


def check(ok, where):
    if not ok:
        raise ValueError(f"Timing audit failed at {where}")


def audit(results, pool=None):
    check(set(results)==set(SEEDS), "seeds")
    initializations, batches = set(),set()
    for seed,rows in results.items():
        check(set(rows)==set(ARMS), f"arms for {seed}")
        base = rows["base"]
        initializations.add(base["init"])
        batches.add(base["batches"])
        if pool is not None:
            x = draw(pool, seed)
            check(base["batches"]==digest(x.numpy()), "rebuilt batches")
            check(base["tail"]==digest(x[2*STEPS//3:].numpy()), "rebuilt suffix")
            torch.manual_seed(seed)
            check(base["init"]==model_hash(TimingProbe("gdn","base")), "rebuilt weights")
        for arm,row in rows.items():
            tag = f"{seed}/{arm}"
            late = arm in LATE
            check(row["params"]==(513648 if arm=="base" else 514812), tag+" parameters")
            check(row["start"]==(2*STEPS//3 if late else 0), tag+" start")
            check(row["init"]==base["init"] and row["tail"]==base["tail"], tag+" pairing")
            if late:
                check(row["switch"]==rows["detached"]["switch"] and row["batches"]==base["tail"],
                      tag+" state")
            else:
                check(row["initial"]==base["initial"] and row["batches"]==base["batches"],
                      tag+" initialization")
            check([p["end"] for p in row["periods"]]==list(range(row["start"]+STEPS//3,STEPS+1,STEPS//3)),
                  tag+" periods")
            for p in row["periods"]:
                check(0<=p["clipped"]<=STEPS//3 and math.isfinite(p["update_norm"])
                      and p["update_norm"]>0, tag+" updates")
                check((0<=p["active"]<=STEPS//3) if arm=="adaptive" else p["active"] is None,
                      tag+" activation")
            scores = row["scores"]
            check(set(scores)=={"code","eng"}, tag+" domains")
            for v in scores.values():
                check(len(v)==N and all(math.isfinite(x) and x>=0 for x in v), tag+" scores")
            row["domains"] = {k:mean(v) for k,v in scores.items()}
            value = mean(row["domains"].values())
            check(abs(value-row["final"])<1e-10, tag+" endpoint")
            row["final"] = value
    check(len(initializations)==len(batches)==len(SEEDS),"seed independence")


def load(check_inputs=False):
    results = {}
    meta = None
    for worker in (0,1):
        shard = json.loads((HERE/f"timing_{worker}.json").read_text())
        check(shard.pop("worker")==worker,"worker")
        runs = {int(k):v for k,v in shard.pop("runs").items()}
        check(set(runs)==set(SEEDS[worker::2]),"assignment")
        check(meta is None or meta==shard, "matching metadata")
        meta = shard
        results.update(runs)
    check([meta[k] for k in ("steps","bs","length")]==[STEPS,BS,LENGTH],"schedule")
    check(meta["design"]==digest((HERE/"TIMING_DESIGN.md").read_bytes()),"design")
    pool = None
    if check_inputs:
        pool,_,sig = inputs()
        check(sig==meta["data"],"reconstructed inputs")
    audit(results,pool)
    return {s:results[s] for s in SEEDS}


def estimate(xs):
    m = mean(xs)
    half = float(t.ppf(.975,len(xs)-1))*stdev(xs)/math.sqrt(len(xs))
    return dict(avg=m,lo=m-half,hi=m+half,wins=sum(x>0 for x in xs),seeds=xs)


def contrast(runs, a, b):
    delta = [g[b]["final"]-g[a]["final"] for g in runs.values()]
    values = estimate(delta)
    for d in ("code","eng"):
        values[d] = mean(g[b]["domains"][d]-g[a]["domains"][d] for g in runs.values())
    values["relative_pct"] = 100*values["avg"]/mean(g[b]["final"] for g in runs.values())
    return values


def summary(runs):
    return {a+"_vs_"+b:contrast(runs,a,b) for a,b in CHECKS}


def tables(runs):
    print("## Endpoint by schedule\n")
    print("| Schedule | Loss | Python | English | Clipped in last third | Mean final-third QKV update norm |")
    print("|---|---:|---:|---:|---:|---:|")
    for a in ARMS:
        rows = [r[a] for r in runs.values()]
        values = [mean(r["final"] for r in rows)]
        values += [mean(r["domains"][d] for r in rows) for d in ("code","eng")]
        frac = mean(r["periods"][-1]["clipped"] for r in rows)/(STEPS//3)
        norm = mean(r["periods"][-1]["update_norm"] for r in rows)
        print(f"| {LABELS[a]} | "+" | ".join(f"{n:.6f}" for n in values)+f" | {frac:.1%} | {norm:.6f} |")
    rates = [mean(g["adaptive"]["periods"][i]["active"] for g in runs.values())/(STEPS//3) for i in range(3)]
    print("\nAdaptive feedback was active on "+", ".join(f"{x:.1%}" for x in rates)+
          " of steps in the first, middle and last thirds respectively.\n")
    print("### Optimization during the two matched windows\n")
    print("| Active window | Clipped steps | Mean QKV update norm |")
    print("|---|---:|---:|")
    for arm,j in (("early_direction",0),("late_direction",-1)):
        periods = [g[arm]["periods"][j] for g in runs.values()]
        frac = mean(p["clipped"] for p in periods)/(STEPS//3)
        norm = mean(p["update_norm"] for p in periods)
        print(f"| {LABELS[arm]} | {frac:.1%} | {norm:.6f} |")
    print("\nThese diagnostics include the optimizer's normal update. They do not measure "
          "the size of the extra contribution in isolation.\n")
    print("## Paired improvements in bits per byte\n")
    print("Positive differences favor the first schedule. Intervals use the paired differences across seeds.\n")
    print("| Treatment vs control | Mean | 95% interval | Wins | Python | English |")
    print("|---|---:|---:|---:|---:|---:|")
    for a,b in CHECKS:
        x = contrast(runs,a,b)
        print(f"| {LABELS[a]} vs {LABELS[b]} | {x['avg']:+.6f} | [{x['lo']:+.6f}, {x['hi']:+.6f}] "
              f"| {x['wins']}/{len(runs)} | {x['code']:+.6f} | {x['eng']:+.6f} |")
    print("\n## Individual paired differences\n")
    print("| Treatment vs control | "+" | ".join(map(str,runs))+" |")
    print("|---|"+"---:|"*len(runs))
    for a,b in CHECKS:
        deltas = contrast(runs,a,b)["seeds"]
        print(f"| {LABELS[a]} vs {LABELS[b]} | "+" | ".join(f"{x:+.6f}" for x in deltas)+" |")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-inputs",action="store_true")
    parser.add_argument("--json",action="store_true")
    args = parser.parse_args()
    results = load(args.check_inputs)
    if args.json:
        print(json.dumps(summary(results),indent=2,allow_nan=False))
    else:
        tables(results)
