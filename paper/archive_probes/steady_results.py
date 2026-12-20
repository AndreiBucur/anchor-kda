"""Confirm the fixed 0.75 rule separately from the discovery starts."""

import json

import numpy as np

from paper.archive_probes.reuse_data import N
from paper.archive_probes.reuse_probe import (
    BATCH,
    CFG,
    HERE,
    STEPS,
    digest,
    draw,
    make,
    scales,
    schedule,
)
from paper.archive_probes.reuse_results import array, by_seed
from paper.archive_probes.steady_probe import ARMS, PLAN, SEEDS, setup


def analyze(v):
    f = v["signed"]
    s = v["steady"]
    b = v["base"]["1.0"]
    x = {
        "ordinary_cost": s["0.75"] - f["1.0"],
        "cut_saving": f["0.0"] - s["0.0"],
        "ordinary_vs_base": b - s["0.75"],
        "cut_vs_base": b - s["0.0"],
        "full_vs_base": b - f["1.0"],
        "penalty_change": (f["0.0"] - f["1.0"]) - (s["0.0"] - s["0.75"]),
        "half_saving": f["0.5"] - s["0.5"],
    }
    out = {k: by_seed(r) for k, r in x.items()}
    for a in v:
        out[a] = {s: by_seed(y) for s, y in v[a].items()}
    out["resilient"] = (
        out["ordinary_cost"]["both"]["hi"] < 0.010
        and out["cut_saving"]["both"]["lo"] > 0
    )
    out["upgrade"] = (
        out["ordinary_cost"]["both"]["hi"] < 0
        and out["ordinary_vs_base"]["both"]["lo"] > 0
    )
    return out


def confirm(rebuild=False):
    if rebuild:
        pool, dev = setup()
    old = json.loads((HERE / "route_manifest.json").read_text())["manifest"]
    for d in ("code", "eng"):
        new = json.loads((HERE / f"reuse_{d}.json").read_text())
        assert not set(old["clip_" + d]["ids"]) & set(new["ids"])
    rows = {}
    for i in (0, 1):
        obj = json.loads((HERE / f"steady_{i}.json").read_text())
        assert obj["plan"] == digest(PLAN.read_bytes()) and obj["cfg"] == CFG
        assert (obj["steps"], obj["batch"], obj["worker"]) == (STEPS, BATCH, i)
        assert obj["data"] == {k: old["clip_" + k]["sha256"] for k in ("code", "eng")}
        assert (
            obj["train"] == json.loads((HERE / f"reuse_{i}.json").read_text())["train"]
        )
        assert set(obj["runs"]) == set(map(str, SEEDS[i::2]))
        if rebuild:
            assert digest(pool) == obj["train"] and obj["data"] == {
                k: digest(x) for k, x in dev.items()
            }
        rows.update(obj["runs"])
    vals = {a: {str(z): [] for z in scales(a)} for a in ARMS}
    for seed in SEEDS:
        group = rows[str(seed)]
        assert set(group) == set(ARMS)
        base = group["base"]
        if rebuild:
            assert base["init"] == make("base", seed)[1]
            assert base["batches"] == digest(draw(pool, seed).numpy())
        for a, row in group.items():
            assert row["params"] == (519828 if a == "base" else 520604)
            assert all(row[k] == base[k] for k in ("init", "batches"))
            assert row["train"][0][0] == base["train"][0][0]
            assert row["mask"] == digest(schedule(a, seed).numpy())
            assert (
                np.shape(row["train"]) == (STEPS, 2) and np.isfinite(row["train"]).all()
            )
            assert set(row["scores"]) == set(vals[a])
            for s, z in row["scores"].items():
                vals[a][s].append(array(z, N).mean(1))
    for k in ("init", "batches"):
        assert len({g["base"][k] for g in rows.values()}) == 8
    return analyze(
        {a: {s: np.stack(y) for s, y in row.items()} for a, row in vals.items()}
    )


if __name__ == "__main__":
    import sys

    result = confirm("--rebuild" in sys.argv)
    (HERE / "steady_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for k, q in result.items():
        if k not in ARMS:
            print(k, q["both"] if isinstance(q, dict) else q)
