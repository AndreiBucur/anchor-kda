"""Replay training batches from the private archive. No model or GPU required.
Run from repo root with the archive path as the only argument. Needs ~3 GB RAM.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from rescan import exact


def main(root):
    audit = json.loads(Path(__file__).with_name("report.json").read_text())
    refs = json.loads(Path("paper/option_b_results.json").read_text())["meta"][
        "seed_signatures_step6103"
    ]

    def checked(rel):
        with (root / rel).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != audit["sha256"][rel]:
                raise ValueError(f"Unexpected input {rel}")
        return root / rel

    train = np.memmap(checked("runs/pilot40/data/train.bin"), dtype=np.uint16, mode="r")
    single = np.load(checked("clean_single_doc_16k.npz"))
    panels = {}
    for domain in ("code", "eng"):
        panels["hold_" + domain] = np.load(checked(f"runs/hold200/{domain}.npz"))[
            "packed"
        ]
        panels["single_" + domain] = single[domain]
    query = np.concatenate([x.ravel() for x in panels.values()]).astype(np.uint16)
    sentinel = 65535
    if np.max(query) >= sentinel:
        raise ValueError("Sentinel overlaps vocabulary")
    stream = np.empty((6103 * 4, 8, 1026), dtype=np.uint16)
    stream[:, :, -1] = sentinel  # No match can span sampled training sequences.
    result = {}
    for seed, ref in refs.items():
        rng = np.random.default_rng(2026 + int(seed))
        starts = rng.integers(0, len(train) - 1026, size=stream.shape[:2])
        digest = hashlib.sha256()
        for i in range(0, len(stream), 128):
            src = starts[i : i + 128, :, None] + np.arange(1025)
            chunk = train[src]
            stream[i : i + len(chunk), :, :-1] = chunk
            # run_tier_b.next_batch hashes 8 x 1024 inputs, then the 8 last targets.
            for batch in chunk.astype(np.int64):
                digest.update(batch[:, :-1].tobytes())
                digest.update(batch[:, -1].tobytes())
        if digest.hexdigest() != ref["batch_sha256"]:
            raise ValueError(f"Wrong stream for {seed}")
        hits = exact(stream.ravel(), query)
        record = result[seed] = {"batch_sha256": digest.hexdigest()}
        for name, rows in panels.items():
            windows = hits[: rows.size].reshape(rows.shape)[:, :-128]
            hits = hits[rows.size :]
            record[name] = {}
            for key, subset in [
                ("full_hits", windows),
                ("target_hits", windows[:, -384:]),
            ]:
                ids = np.flatnonzero((subset >= 0).any(1)).tolist()
                if not set(ids).issubset(audit["panels"][name][key]):
                    raise ValueError(f"Impossible match in {name}")
                record[name][key] = ids
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
