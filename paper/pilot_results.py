"""Verify matched prefixes before reporting per-seed development results."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rung2_gpu.run_tier_b import PILOT, DETACHED, plan, BATCH_TOKENS

STEPS = (400, 610, 1220)
DOMAINS = ("code", "eng")


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(root):
    verified = read(root/"verified.json")
    data = read(root/"data/meta.json")
    manifest = read(root/"dev_manifest.json")
    assert data["train_tokens"] >= 10**9
    for part in ("train", "val_code", "val_eng"):
        rel = f"data/{part}.bin"
        assert sha(root/rel) == verified[rel]
        if part != "train":
            assert manifest[part[4:]]["sha256"] == verified[rel]
    results = dict(data=data, dev=manifest, digests=verified, runs={}, contrasts={})
    signatures = {}
    for tag in PILOT:
        variant, seed, _ = (plan() | DETACHED)[tag]
        path = root/tag
        assert sha(path/"resume.pt") == verified[tag+"/resume.pt"]
        ck = torch.load(path/"resume.pt",map_location="cpu",weights_only=True,mmap=True)
        assert ck["tag"] == tag and ck["variant"] == variant and ck["seed"] == seed
        assert ck["step"] == 1220 and ck["tokens"] == 1220 * BATCH_TOKENS and not ck["dry_run"]
        assert ck["extra_overrides"]["detach_v0"] == (variant == "detached")
        assert ck["muon"] and ck["adam"]["state"] and ck["sampler"] and ck["cuda_rng"].numel()
        logs = [json.loads(x) for x in (path/"progress.jsonl").read_text().splitlines()]
        assert logs[-1]["step"] == 1220
        assert all(ck[k] == logs[-1][k] for k in ("data_sha256","shared_sha256","batch_sha256","loss","dev"))
        assert all(np.isfinite([x["loss"],x["grad_norm"]]).all() for x in logs)
        sig = [(x["step"], x["shared_sha256"], x["batch_sha256"], x["lr_scale"]) for x in logs]
        assert signatures.setdefault(seed,sig) == sig
        assert all(x["data_sha256"] == verified["data/train.bin"] for x in logs)
        row = results["runs"][tag] = dict(seed=seed,variant=variant,steps={},logs=logs)
        del ck
        for step in STEPS:
            dev = read(path/f"dev{step}.json")
            logged = next(x["dev"] for x in logs if x["step"]==step)
            assert logged == dev["means"]
            for domain in DOMAINS:
                scores = dev["per_span_bpb"][domain]
                for mode in ("packed","short","real","donor","shifted"):
                    values = scores[mode]
                    assert len(values)==(64 if mode=="packed" else len(manifest[domain]["offsets"]))
                    assert np.isfinite(values).all()
                    np.testing.assert_allclose(np.mean(values),logged[domain][mode],rtol=1e-10)
            dev["packed_bpb"] = float(np.mean([logged[d]["packed"] for d in DOMAINS]))
            row["steps"][step] = dev
    for seed in sorted(signatures):
        runs = {v["variant"]:v["steps"] for v in results["runs"].values() if v["seed"]==seed}
        comparisons = results["contrasts"][seed] = {}
        for variant in ("base","static","detached"):
            changes = comparisons["signed_minus_"+variant] = {}
            for step in STEPS:
                a,b = (runs[name][step] for name in ("signed",variant))
                delta = changes[step] = dict(packed_bpb=a["packed_bpb"]-b["packed_bpb"])
                for domain in DOMAINS:
                    x,y = (row["means"][domain] for row in (a,b))
                    diff = {k:x[k]-y[k] for k in x}
                    delta[domain] = dict(packed=diff["packed"], real_minus_short=diff["real"]-diff["short"],
                                         donor_minus_shifted=diff["donor"]-diff["shifted"],
                                         donor_minus_real=diff["donor"]-diff["real"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    result = verify(args.root)
    result["cleanup"] = read(args.root/"cleanup.json")
    assert result["cleanup"]["absent"]
    Path(__file__).with_name("pilot_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for tag,row in result["runs"].items():
        print(tag,row["variant"],row["seed"],[round(x["packed_bpb"],6) for x in row["steps"].values()])
