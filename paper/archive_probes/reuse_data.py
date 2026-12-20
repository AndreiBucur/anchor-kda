"""Fresh central byte windows after all previous validation panels."""

import json
import sys
from pathlib import Path

import numpy as np
import tiktoken

from paper.archive_probes.transfer_probe import CACHE, data, digest

HERE = Path(__file__).parent
OUT = CACHE / "reuse"
N = 256


def exclusions(domain):
    old = json.loads((CACHE / "hold200" / f"{domain}.json").read_text())
    ids = set(
        old["long_keys"]
        + old["packed_keys"]
        + json.loads((CACHE / "timing" / f"{domain}.json").read_text())["ids"]
    )
    route = json.loads((HERE / "route_manifest.json").read_text())["manifest"]
    for p in ("clip", "screen", "confirm"):
        ids.update(route[p + "_" + domain]["ids"])
    return old, ids


def build(domain):
    from datasets import load_dataset

    from rung2_gpu.run_plan1_58m import _is_val_hash

    old, prior = exclusions(domain)
    enc = tiktoken.get_encoding("gpt2")
    prefix = np.fromfile(CACHE / "pilot40/data" / f"val_{domain}.bin", dtype=np.uint16)
    assert digest(prefix) == old["source_validation_sha256"]
    rows = load_dataset(old["dataset"], old["config"], split="train", streaming=True)
    names = (
        ("repo_name", "path", "content") if domain == "code" else ("id", "url", "text")
    )
    training = data()[0].tobytes()
    seen, contents, windows = set(), set(), set()
    samples, ids = [], []
    offset = 0
    for row in rows:
        identity = row.get(names[0]) or row.get(names[1])
        txt = row.get(names[2]) or ""
        if len(txt) < 120 or not identity or not _is_val_hash(str(identity)):
            continue
        key = digest(str(identity).encode())
        raw = txt.encode()
        sha = digest(raw)
        if offset < len(prefix):
            seq = enc.encode_ordinary(txt) + [enc.eot_token]
            assert np.array_equal(seq, prefix[offset : offset + len(seq)])
            offset += len(seq)
        elif prior:
            prior.discard(key)
        elif key not in seen and sha not in contents and len(raw) >= 129:
            start = (len(raw) - 129) // 2
            span = raw[start : start + 129]
            if span not in windows and span not in training:
                samples.append(np.frombuffer(span, dtype=np.uint8))
                ids.append(key)
                windows.add(span)
                if len(ids) == N:
                    break
        seen.add(key)
        contents.add(sha)
    assert len(ids) == N and not prior and offset == len(prefix)
    OUT.mkdir(exist_ok=True)
    x = np.stack(samples)
    np.save(OUT / f"{domain}.npy", x)
    meta = {
        "dataset": old["dataset"],
        "prefix_tokens": offset,
        "ids": ids,
        "sha256": digest(x),
    }
    (HERE / f"reuse_{domain}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(domain, len(ids), digest(x), flush=True)


def inputs():
    pool = data()[0]
    training = pool.tobytes()
    ids, windows = set(), set()
    panels = {}
    for d in ("code", "eng"):
        mat = np.load(OUT / f"{d}.npy")
        meta = json.loads((HERE / f"reuse_{d}.json").read_text())
        assert digest(mat) == meta["sha256"] and mat.shape == (N, 129)
        assert not set(meta["ids"]) & exclusions(d)[1]
        ids.update(meta["ids"])
        windows.update(row.tobytes() for row in mat)
        panels[d] = mat
    assert len(ids) == len(windows) == N * 2 and not any(w in training for w in windows)
    return pool, panels


if __name__ == "__main__":
    build(sys.argv[1])
