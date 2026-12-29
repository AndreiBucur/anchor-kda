"""Extract only the logged scientific fields needed to audit Table 2."""

import argparse
import hashlib
import json
from pathlib import Path


def extract(root):
    def read(path, start):
        blob = path.read_bytes()
        rows = [r for r in map(json.loads, blob.splitlines()) if start < r["step"] <= start + 153]
        keys = (
            "step",
            "clip_fraction",
            "batch_sha256",
            "shared_sha256",
            "lr_scale",
            "data_sha256",
            "loss",
        )
        return {
            "log_sha256": hashlib.sha256(blob).hexdigest(),
            "intervals": [{k: r[k] for k in keys} for r in rows],
            "packed": {d: rows[-1]["dev"][d]["packed"] for d in ("code", "eng")},
        }

    logs = {}
    for start in (1220, 5950):
        for mode in ("direction", "strength", "on", "off"):
            for tag in ("B02", "B04") if mode == "off" else ("D01", "D02"):
                run = f"switch_{start}_{mode}"
                logs[f"{run}_{tag}"] = read(root / run / tag / "progress.jsonl", start)
                logs[f"control_{start}_{tag}"] = read(root / tag / "progress.jsonl", start)
    return logs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Directory containing the continuation and switch logs")
    print(json.dumps(extract(p.parse_args().root), indent=2, sort_keys=True, allow_nan=False))
