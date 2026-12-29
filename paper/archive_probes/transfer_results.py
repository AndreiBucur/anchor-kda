"""Audit the two small transfer studies and reproduce their Markdown tables."""
from pathlib import Path
import argparse
import json
import math
from statistics import mean

HERE = Path(__file__).resolve().parent
SEEDS = (42, 137, 2026)
FAMILIES = ("transformer", "gdn")
BRANCHES = ("restore", "direction", "strength")
CORE = ("base", "signed", "detached")
EXTRA = ("half_tanh", "backward")
FILES = {"AdamW": "transfer_probe.json", "MuonAdamW": "transfer_muon.json"}
COMPARISONS = (
    ("signed", "detached"), ("signed", "base"), ("detached", "base"),
    ("restore", "detached"), ("direction", "detached"), ("strength", "detached"),
    ("direction", "strength"), ("direction", "restore"),
    ("signed", "half_tanh"), ("half_tanh", "base"), ("backward", "base"),
)


def require(ok, label):
    if not ok:
        raise ValueError(f"Transfer audit failed at {label}")


def audit(results):
    """Check all paired runs, including their raw per-window evaluation losses."""
    ref = results["AdamW"]
    hashes = {}
    inits = {}
    require(set(results) == set(FILES), "optimizer set")
    for opt, study in results.items():
        require(study["optimizer"] == opt and study["device"] == "cpu", opt)
        require(study["data"] == ref["data"] and study["torch"] == ref["torch"], "inputs")
        require([study[k] for k in ("steps", "fork", "batch_size", "length")] ==
                [288, 192, 4, 128], "schedule")
        groups = study["runs"]
        require(set(groups) == {f"{f}_{s}" for f in FAMILIES for s in SEEDS}, "groups")
        for group, rows in groups.items():
            family, seed = group.split("_")
            arms = CORE + BRANCHES + (EXTRA if opt == "AdamW" else ("backward",))
            require(set(rows) == set(arms), group)
            for name, row in rows.items():
                label = f"{opt}/{group}/{name}"
                branch = name in BRANCHES
                require(row["start"] == (192 if branch else 0), label+" start")
                require(hashes.setdefault(seed, row["batch_hash"]) == row["batch_hash"], label+" batch")
                require(inits.setdefault(group, row["init"]) == row["init"], label+" weights")
                first = rows["detached"]["fork_loss"] if branch else ref["runs"][group]["base"]["initial_loss"]
                require(row["initial_loss"] == first and math.isfinite(first), label+" initial loss")
                if branch:
                    require(row["fork_loss"] == first, label+" branch loss")
                params = 480288 if family == "transformer" else 513648
                require(row["params"] == params + (0 if name in ("base","backward") else 1164),
                        label+" parameter count")
                checkpoints = row["checkpoints"]
                require(set(checkpoints) == ({"288"} if branch else {"80","192","288"}), label+" steps")
                for step, scores in checkpoints.items():
                    require(set(scores) == {"code", "eng"}, label+" domains")
                    for values in scores.values():
                        require(len(values) == 256 and all(math.isfinite(x) and x >= 0 for x in values),
                                label+" step "+step)
                endpoint = mean(mean(v) for v in checkpoints["288"].values())
                require(abs(endpoint-row["final"]) < 1e-10, label+" score")
    require(len(set(hashes.values())) == 3 and len(set(inits.values())) == 6, "seed diversity")


def load_results():
    results = {opt: json.loads((HERE/file).read_text()) for opt, file in FILES.items()}
    extra = json.loads((HERE/"transfer_followup.json").read_text())
    main = results["MuonAdamW"]
    followup_rows = extra.pop("runs")
    require(extra == {k:v for k,v in main.items() if k != "runs"}, "follow-up schedule")
    require(set(followup_rows) == set(main["runs"]), "follow-up groups")
    for group, rows in followup_rows.items():
        require(set(rows) == {"backward"} and "backward" not in main["runs"][group],
                group+" follow-up")
        main["runs"][group].update(rows)
    audit(results)
    return results


def check_inputs(results, data_root=None):
    """Reconstruct signatures from the local data caches and fresh parameters."""
    import torch
    from paper.archive_probes.transfer_probe import Probe, batches, data, digest, model_hash

    pool, dev = data(data_root)
    signatures = {"train": digest(pool), **{d: digest(t.numpy()) for d, t in dev.items()}}
    study = results["AdamW"]
    require(study["data"] == signatures, "reconstructed input digests")
    for seed in SEEDS:
        batch_hash = digest(batches(pool, seed).numpy())
        for family in FAMILIES:
            row = study["runs"][f"{family}_{seed}"]["base"]
            require(batch_hash == row["batch_hash"], "reconstructed byte batches")
            torch.manual_seed(seed)
            require(model_hash(Probe(family, "base")) == row["init"], "reconstructed weights")


def contrast(study, family, treatment, control, domain=None):
    def score(row):
        return row["final"] if domain is None else mean(row["checkpoints"]["288"][domain])
    pairs = [study["runs"][f"{family}_{s}"] for s in SEEDS]
    return [score(pair[control])-score(pair[treatment]) for pair in pairs]


def tables(results):
    for opt, study in results.items():
        for family in FAMILIES:
            label = "Transformer" if family == "transformer" else "Gated DeltaNet"
            print(f"\n### {label} with {opt}\n")
            rows = [study["runs"][f"{family}_{s}"] for s in SEEDS]
            print("| Arm | Mean bpb | 42 | 137 | 2026 | Mean steps clipped |")
            print("|---|---:|---:|---:|---:|---:|")
            for arm in rows[0]:
                scores = [r[arm]["final"] for r in rows]
                clipped = mean(r[arm]["clipped"] for r in rows)
                print(f"| {arm} | {mean(scores):.6f} | " + " | ".join(f"{s:.6f}" for s in scores)
                      + f" | {clipped:.1f} / {288-rows[0][arm]['start']} |")
            print("\n| Treatment vs control | Mean Δ | Wins | 42 | 137 | 2026 | Python Δ | English Δ |")
            print("|---|---:|---:|---:|---:|---:|---:|---:|")
            for a,b in COMPARISONS:
                if a not in rows[0] or b not in rows[0]:
                    continue
                delta = contrast(study, family, a, b)
                domains = [mean(contrast(study, family, a, b, d)) for d in ("code","eng")]
                print(f"| {a} vs {b} | {mean(delta):+.6f} | {sum(x>0 for x in delta)}/3 | "
                      + " | ".join(f"{v:+.6f}" for v in delta+domains)+" |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-inputs", action="store_true", help="rebuild hashes using local caches")
    parser.add_argument("--data-root", type=Path, help="Directory containing data/train.bin and hold200")
    args = parser.parse_args()
    if args.data_root and not args.check_inputs:
        parser.error("--data-root requires --check-inputs")
    results = load_results()
    if args.check_inputs:
        check_inputs(results, args.data_root)
    tables(results)
