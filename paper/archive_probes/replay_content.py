"""Cross-score fixed training blocks with every intact teacher of matching age."""

import json
import sys
import time
from statistics import mean

import torch

from paper.archive_probes.repair_age import load_checkpoint, stream
from paper.archive_probes.replay_probe import BLOCKS, FRESH, HERE, block, config, digest, score

PLAN = HERE / "REPLAY_CONTENT.md"


def windows(b):
    return [bytes(row) for row in b.flatten(0, 1).to(torch.uint8).numpy()]


def run(worker):
    assert worker in (0, 1)
    torch.set_num_threads(1)
    pool = config(True)[2]()[0]
    x = {seed: stream(pool, seed) for seed in FRESH}
    path = HERE / f"replay_content_{worker}.json"
    sig = {
        "worker": worker,
        "plan": digest(PLAN.read_bytes()),
        "pool": digest(pool),
        "torch": str(torch.__version__),
    }
    data = json.loads(path.read_text()) if path.exists() else {**sig, "runs": {}}
    assert all(data[k] == v for k, v in sig.items())
    for seed in FRESH[worker::2]:
        group = data["runs"].setdefault(str(seed), {})
        for step in (960, 240):
            if str(step) in group:
                continue
            t = time.monotonic()
            teacher = load_checkpoint(seed, step)
            seen = set(windows(x[seed][:step]))
            rows = {}
            for end in BLOCKS[step]:
                parts = [block(x[s], step, end) for s in FRESH]
                vals = score(teacher, torch.cat(parts).flatten(0, 1), "intact")
                rows[str(end)] = {
                    str(s): {
                        "loss": vals[j * 128 : (j + 1) * 128],
                        "matches": sum(w in seen for w in windows(parts[j])),
                        "batch_sha": digest(parts[j].numpy()),
                    }
                    for j, s in enumerate(FRESH)
                }
            group[str(step)] = {"blocks": rows, "seconds": time.monotonic() - t}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
            tmp.replace(path)
            print(seed, step, round(time.monotonic() - t, 1), flush=True)


def comparison(rows, step, end, seeds):
    def get(model, source):
        return rows[str(model)][str(step)]["blocks"][str(end)][str(source)]

    own = mean(mean(get(s, s)["loss"]) for s in seeds)
    peers = [get(m, s) for s in seeds for m in seeds if m != s]
    other = mean(mean(g["loss"]) for g in peers)
    return {
        "own": own,
        "peer": other,
        "advantage": other - own,
        "matches": sum(g["matches"] for g in peers),
        "total": sum(len(g["loss"]) for g in peers),
    }


def summarize():
    rows = {}
    for i in range(2):
        data = json.loads((HERE / f"replay_content_{i}.json").read_text())
        assert data["plan"] == digest(PLAN.read_bytes()) and data["worker"] == i
        assert set(data["runs"]) == set(map(str, FRESH[i::2]))
        rows.update(data["runs"])
    for j, s in enumerate(FRESH):
        source = json.loads((HERE / f"replay_{j % 4}.json").read_text())
        assert source["pool"] == data["pool"] and source["torch"] == data["torch"]
        for step, ends in BLOCKS.items():
            for end in ends:
                orig = source["runs"][str(s)][str(step)][str(end)]
                for m in FRESH:
                    record = rows[str(m)][str(step)]["blocks"][str(end)][str(s)]
                    assert (
                        record["batch_sha"] == orig["batch_sha"]
                        and len(record["loss"]) == 128
                    )
                    assert 0 <= record["matches"] <= 128
                    if m == s:
                        assert (
                            record["loss"] == orig["before"]["intact"]
                            and record["matches"] == 128
                        )

    def compute(seeds):
        r = {
            f"{step}_{end}": comparison(rows, step, end, seeds)
            for step, ends in BLOCKS.items()
            for end in ends
        }
        for key, a, b in [
            ("recent", "960_960", "960_64"),
            ("earlier", "240_240", "240_64"),
            ("fixed", "960_240", "960_64"),
            ("fade", "earlier", "fixed"),
        ]:
            r[key] = {k: r[a][k] - r[b][k] for k in ("own", "peer", "advantage")}
        return r

    all_rows = compute(FRESH)
    loo = [compute(FRESH[:i] + FRESH[i + 1 :]) for i in range(8)]
    for key, r in all_rows.items():
        r["without_one"] = [q[key]["advantage"] for q in loo]
    return all_rows


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(int(sys.argv[1]))
    else:
        summary = summarize()
        (HERE / "replay_content_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        for key, r in summary.items():
            print(
                key,
                *[round(r[k], 6) for k in ("own", "peer", "advantage")],
                round(min(r["without_one"]), 6),
                round(max(r["without_one"]), 6),
                r.get("matches"),
            )
