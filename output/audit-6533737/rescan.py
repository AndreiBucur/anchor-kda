"""Exact 129-token sensitivity audit for the archived evaluation panels.

Run from the repository root with Python >=3.11, NumPy and a C compiler.
    python3 path/to/rescan.py --archive /path/to/anchor_kda_archive > report.json
The archive contains runs/, clean_single_doc_16k.npz, and phase2_colab/.
Also requires the local rung1/cache/tier_a_holdout.json. No training or inference.
Inputs are hashed before analysis. All indices are zero-based. A match means
present in the archive, not necessarily sampled in a model's training stream.
"""

import argparse
import ctypes as ct
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def exact(train, query):
    """Return earliest training offset for each start or -1."""
    if max(len(train), len(query)) >= 2**31:
        raise ValueError("This scanner requires fewer than 2^31 tokens per array")
    for x in (train, query):
        if x.ndim != 1 or x.dtype != np.uint16 or not x.flags.c_contiguous:
            raise ValueError("Expected a flat contiguous uint16 array")
    hits = np.full(len(query), -1, dtype=np.int32)
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "overlap.so"
        opt = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(
            [
                "cc",
                opt,
                "-fPIC",
                "-O3",
                str(Path(__file__).with_name("overlap129.c")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        scan = ct.CDLL(str(lib)).scan
        scan.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p]
        scan.restype = ct.c_int
        if scan(
            train.ctypes.data,
            len(train),
            query.ctypes.data,
            len(query),
            hits.ctypes.data,
        ):
            raise MemoryError("Unable to allocate query index")
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    root = args.archive
    paper = Path("paper")
    hashes = {}

    def checked(path, expected=None):
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if expected is not None and sha != expected:
            raise ValueError(f"{path.name} hash mismatch")
        key = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        hashes[key] = sha
        return path

    def read(path, expected=None):
        return json.loads(checked(path, expected).read_text())

    report = {"sha256": hashes, "width": 129, "stride": 1, "targets": 512, "panels": {}}
    old = read(paper / "overlap_audit.json")
    meta = old["meta"]
    pool = read(paper / "clean_single_doc_16k.json")
    mech = read(paper / "v0_mechanism_200m.json")["meta"]
    train = np.memmap(
        checked(root / "runs/pilot40/data/train.bin", meta["train_bin_sha256"]),
        dtype=np.uint16,
        mode="r",
    )
    report["training_archive_tokens"] = len(train)
    if pool["train_sha256"] != meta["train_bin_sha256"]:
        raise ValueError("Training references disagree")
    single = np.load(checked(root / "clean_single_doc_16k.npz", pool["pool_sha256"]))
    tier = read(Path("rung1/cache/tier_a_holdout.json"), meta["tier_a_holdout_sha256"])
    arrays = {}
    for d in ("code", "eng"):
        arrays["single_" + d] = single[d]
        arrays["hold_" + d] = np.load(
            checked(root / f"runs/hold200/{d}.npz", meta["hold200_sha256"][d])
        )["packed"]
        arrays["tier_" + d] = np.array([s["tokens"] for s in tier[d + "_spans"][:10]])

    query = np.concatenate([x.ravel() for x in arrays.values()]).astype(np.uint16)
    results = exact(train, query)
    for name, x in arrays.items():
        # Drop all query starts that straddle two rows.
        hits = results[: x.size].reshape(x.shape)[:, :-128]
        results = results[x.size :]
        for row, off in zip(*np.where(hits >= 0)):
            pos = hits[row, off]
            if not np.array_equal(x[row, off : off + 129], train[pos : pos + 129]):
                raise ValueError("Token verification failed")
        panel = report["panels"][name] = {
            "shape": list(x.shape),
            "eot_count": int((x == 50256).sum()),
            "matching_starts": int((hits >= 0).sum()),
            "full_hits": np.flatnonzero((hits >= 0).any(1)).tolist(),
            "target_hits": np.flatnonzero((hits[:, -384:] >= 0).any(1)).tolist(),
        }
        typ, dom = name.split("_")
        if typ == "single":
            panel["witnesses"] = []
            for row in panel["full_hits"]:
                offsets = np.flatnonzero(hits[row] >= 0)
                panel["witnesses"].append(
                    {
                        "row": row,
                        "first_query_start": int(offsets[0]),
                        "last_query_start": int(offsets[-1]),
                        "n_matches": len(offsets),
                        "train_start_for_first": int(hits[row, offsets[0]]),
                    }
                )
        else:
            sampled = np.flatnonzero((hits[:, -385::64] >= 0).any(1)).tolist()
            expected = (
                old["hold200_target_clean"][dom + "_hit_indices"]
                if typ == "hold"
                else old["tier_a_16k_target_clean"][dom]["hit_indices"]
            )
            if sampled != expected:
                raise ValueError("Prior sampled-target results do not reproduce")
            panel["additional_target_hits"] = sorted(
                set(panel["target_hits"]) - set(sampled)
            )
            if typ == "hold":
                panel["mechanism_hits"] = [
                    i
                    for i in mech["clean_" + dom + "_indices"]
                    if (hits[i, :-1] >= 0).any()
                ]
                if (
                    np.flatnonzero((hits[:, ::64] >= 0).any(1)).tolist()
                    != old["hold200_full_window_clean"][dom + "_hit_indices"]
                ):
                    raise ValueError(
                        "Prior sampled full-window results do not reproduce"
                    )

    from sensitivity import summarize

    report["sensitivity"] = summarize(report["panels"], root, paper, read)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
