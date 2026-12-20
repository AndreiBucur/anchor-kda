"""Audit the matched decay studies and estimate within-seed interactions."""
import argparse
import json
from statistics import mean

from paper.archive_probes.decay_probe import (SEEDS, ARMS, FAMILIES, STEPS, BATCH, LENGTH, DESIGN,
                               DecayProbe, HERE, digest, draw, inputs, torch)
from paper.archive_probes.transfer_probe import model_hash
from paper.archive_probes.timing_results import estimate, check, contrast

PAIRS = (("late_full","detached"), ("late_direction","detached"),
         ("late_strength","detached"), ("late_direction","late_strength"),
         ("signed","detached"))
NAMES = dict(detached="Blocked",signed="Always full",late_direction="Late direction",
             late_strength="Late strength",late_full="Late full")


def load(rebuild=False):
    runs = {}
    if rebuild:
        pool,_,sig = inputs()
    metadata = None
    for worker in (0,1):
        block = json.loads((HERE/f"decay_{worker}.json").read_text())
        check(block.pop("worker")==worker,"worker")
        groups = block.pop("runs")
        check(set(map(int,groups))==set(SEEDS[worker::2]),"seed assignment")
        check(metadata is None or block==metadata,"study metadata")
        metadata = block
        check(block["design"]==digest(DESIGN.read_bytes()),"design")
        check((block["steps"],block["length"],block["batch"])==(STEPS,LENGTH,BATCH),"steps")
        if rebuild:
            check(block["data"]==sig,"data")
        for key,pair in groups.items():
            seed = int(key)
            check(set(pair)==set(FAMILIES),"pair")
            ref = pair["scalar"]["detached"]
            if rebuild:
                x = draw(pool,seed).numpy()
                check(ref["batches"]==digest(x) and ref["tail"]==digest(x[160:]),"batch reconstruction")
                torch.manual_seed(seed)
                check(ref["init"]==model_hash(DecayProbe("scalar","detached")),"weights")
            for family,rows in pair.items():
                check(set(rows)==set(ARMS),"arms")
                for arm,row in rows.items():
                    label = f"{seed}/{family}/{arm}"
                    late = arm.startswith("late_")
                    check(row["params"]==550140 and row["init"]==ref["init"],label+" init")
                    check(row["start"]==(160 if late else 0),label+" start")
                    check(row["tail"]==ref["tail"] and row["batches"]==ref["tail" if late else "batches"],
                          label+" batches")
                    field = "switch" if late else "initial"
                    check(row[field]==rows["detached"][field],label+" first loss")
                    check([p["end"] for p in row["periods"]]==([240] if late else [80,160,240]),
                          label+" periods")
                    check(all(0<=p["clipped"]<=80 and 0<p["update_norm"]<float("inf")
                              for p in row["periods"]),label+" updates")
                    scores = row["scores"]
                    check(set(scores)=={"code","eng"} and all(len(v)==256 and
                          all(0<=x<float("inf") for x in v) for v in scores.values()),label+" spans")
                    row["domains"] = {k:mean(v) for k,v in scores.items()}
                    m = mean(row["domains"].values())
                    check(abs(m-row["final"])<1e-10,label+" loss")
                    row["final"] = m
            runs[seed] = pair
    for k in ("init","batches"):
        check(len({g["scalar"]["detached"][k] for g in runs.values()})==len(SEEDS),"seed diversity")
    return {f:{s:runs[s][f] for s in SEEDS} for f in FAMILIES}


def interaction(scalar,channel):
    out = estimate([b-a for a,b in zip(scalar["seeds"],channel["seeds"],strict=True)])
    for d in ("code","eng"):
        out[d] = channel[d]-scalar[d]
    return out


def effects(runs):
    output = {}
    for a,b in PAIRS:
        rows = {f:contrast(runs[f],a,b) for f in FAMILIES}
        rows["difference"] = interaction(**rows)
        output[f"{a}_vs_{b}"] = rows
    return output


def tables(runs):
    print("## Matched treatment effects\n")
    print("Positive values favor the first feedback rule. For the difference row, positive means "
          "a larger benefit under channel decay. All changes are in bits per byte.\n")
    print("| Treatment vs control | Decay | Mean | Paired 95% interval | Positive | Python | English |")
    print("|---|---|---:|---:|---:|---:|---:|")
    data = effects(runs)
    for (a,b),rows in zip(PAIRS,data.values(),strict=True):
        for kind,x in rows.items():
            print(f"| {NAMES[a]} vs {NAMES[b]} | {kind} | {x['avg']:+.6f} | "
                  f"[{x['lo']:+.6f}, {x['hi']:+.6f}] | {x['wins']}/6 | "
                  f"{x['code']:+.6f} | {x['eng']:+.6f} |")
    print("\n## Individual paired differences between channel and scalar effects\n")
    print("| Comparison | "+" | ".join(map(str,SEEDS))+" |")
    print("|---|"+"---:|"*len(SEEDS))
    for (a,b),rows in zip(PAIRS,data.values(),strict=True):
        print(f"| {NAMES[a]} vs {NAMES[b]} | "+" | ".join(f"{d:+.6f}" for d in rows["difference"]["seeds"])+" |")
    print("\n## Endpoint and final 80 updates\n")
    print("| Decay | Feedback | Loss | Python | English | Clipped | Mean QKV weight update norm |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for f in FAMILIES:
        for a in ARMS:
            rows = [g[a] for g in runs[f].values()]
            values = [mean(r["final"] for r in rows)] + [mean(r["domains"][d] for r in rows)
                                                          for d in ("code","eng")]
            clip = mean(r["periods"][-1]["clipped"] for r in rows)/80
            update = mean(r["periods"][-1]["update_norm"] for r in rows)
            print(f"| {f} | {NAMES[a]} | "+" | ".join(f"{x:.6f}" for x in values)+f" | {clip:.1%} | {update:.6f} |")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-inputs",action="store_true")
    parser.add_argument("--json",action="store_true")
    args = parser.parse_args()
    runs = load(args.check_inputs)
    if args.json:
        print(json.dumps(effects(runs),indent=2,allow_nan=False))
    else:
        tables(runs)
