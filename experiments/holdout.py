"""Build unfitted evaluation pools after verifying the entire pilot validation prefix."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tiktoken

from experiments.data import _is_val_hash

DOMAINS = ("code", "eng")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def select(rows, domain, prefix, enc, n_packed=256, n_long=64):
    names = ("repo_name", "path", "content") if domain == "code" else ("id", "url", "text")
    seen, content = set(), set()
    offset = 0
    packed, long, packed_ids, long_ids = [], [], [], []
    for row in rows:
        identity = row.get(names[0]) or row.get(names[1])
        txt = row.get(names[2]) or ""
        if len(txt) < 120 or not identity or not _is_val_hash(str(identity)):
            continue
        key = sha(str(identity).encode("utf-8", errors="ignore"))
        tokens = enc.encode_ordinary(txt)
        txt_sha = sha(txt.encode("utf-8", errors="ignore"))
        if offset < len(prefix):
            seq = tokens + [enc.eot_token]
            if not np.array_equal(prefix[offset : offset + len(seq)], seq):
                raise ValueError(f"{domain} stream differs at {offset}")
            offset += len(seq)
            seen.add(key)
            content.add(txt_sha)
            continue
        if key in seen or txt_sha in content:
            continue
        if len(tokens) >= 4097 and len(long) < n_long:
            long.append(tokens[:4097])
            long_ids.append(key)
        elif len(packed) < n_packed * 1025:
            packed.extend(tokens + [enc.eot_token])
            packed_ids.append(key)
        else:
            continue
        seen.add(key)
        content.add(txt_sha)
        if len(long) == n_long and len(packed) >= n_packed * 1025:
            break
    if offset != len(prefix) or len(long) != n_long or len(packed) < n_packed * 1025:
        raise ValueError("Incomplete evaluation data")
    if set(long_ids).intersection(packed_ids):
        raise ValueError("Document identity shared between evaluation pools")
    return (
        np.asarray(packed[: n_packed * 1025], dtype=np.uint16).reshape(n_packed, 1025),
        np.asarray(long, dtype=np.uint16),
        dict(
            packed_keys=packed_ids,
            long_keys=long_ids,
            source_validation_sha256=sha(prefix.tobytes()),
        ),
    )


def build(pilot, out, domain):
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    name, cfg = (
        ("codeparrot/codeparrot-clean", None)
        if domain == "code"
        else ("HuggingFaceFW/fineweb-edu", "sample-10BT")
    )
    metadata = json.loads((pilot / "data/meta.json").read_text())
    revision = (metadata.get("revisions") or {}).get(domain)
    # Verify local validation prefix before initiating any remote dataset stream.
    prefix = np.fromfile(pilot / "data" / f"val_{domain}.bin", dtype=np.uint16)
    expected_sha = json.loads((pilot / "verified.json").read_text())[f"data/val_{domain}.bin"]
    if sha(prefix.tobytes()) != expected_sha:
        raise ValueError(f"Local data/val_{domain}.bin SHA-256 differs from verified.json")
    ds = load_dataset(name, cfg, split="train", streaming=True, revision=revision)
    print(domain, "Verifying pilot stream and collecting new IDs", flush=True)
    packed, docs, manifest = select(ds, domain, prefix, enc)
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"{domain}.npz"
    tmp_npz = out / f".{domain}.tmp.npz"
    with tmp_npz.open("wb") as fh:
        np.savez(fh, packed=packed, docs=docs)
    tmp_npz.replace(path)
    manifest.update(
        sha256=sha(path.read_bytes()),
        dataset=name,
        revision=revision,
        config=cfg,
        packed_count=len(packed),
        doc_count=len(docs),
    )
    meta_path = out / f"{domain}.json"
    tmp_json = out / f".{domain}.json.tmp"
    tmp_json.write_text(json.dumps(manifest, indent=2))
    tmp_json.replace(meta_path)
    print(domain, packed.shape, docs.shape, manifest["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=DOMAINS, help="Domain split to construct (code or eng)")
    p.add_argument("--out", type=Path, default=Path("data/hold200"), help="Output holdout directory")
    p.add_argument("--pilot", type=Path, default=Path("data"), help="Pilot data directory")
    args = p.parse_args()
    try:
        build(args.pilot, args.out, args.domain)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        p.exit(1, f"Error: {exc}\n")
