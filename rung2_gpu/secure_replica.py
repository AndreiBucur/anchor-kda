"""Transfer the verified corpus, fixed validation panel and two final weight files."""

import io
import json
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import tiktoken

from rung2_gpu.continuation import digest
from rung2_gpu.replicate_feedback import TAGS
from rung2_gpu.secure_continuation import PILOT, REMOTE
from rung2_gpu.secure_continuation import START as CONTINUATION_START

START = (
    CONTINUATION_START.split("python3 -u -m rung2_gpu.continuation")[0]
    + """python3 -u -m rung2_gpu.replicate_feedback --gpu-root pilot
"""
)
TRAIN = PILOT / "data/train.bin"


def preflight(archive):
    from paper.archive_probes.route_data import panel

    manifest = json.loads(Path("paper/route_manifest.json").read_text())
    sha = digest(TRAIN)
    if (
        sha != manifest["train_sha256"]
        or sha != json.loads((PILOT / "verified.json").read_text())["data/train.bin"]
    ):
        raise ValueError("Training stream mismatch")
    x = panel("confirm")
    enc = tiktoken.get_encoding("gpt2")
    keep = ~np.isin(np.arange(96, 288).reshape(2, 96), manifest["matches"])
    payload = {}
    for i, d in enumerate(("code", "eng")):
        rows = x[d][keep[i]]
        assert rows.shape == ((85, 95)[i], 129)
        payload[d] = rows
        payload[d + "_bytes"] = np.array(
            [len(enc.decode_bytes(r[1:].tolist())) for r in rows]
        )
    import hashlib

    buf = io.BytesIO()
    np.savez(buf, **payload)
    raw = buf.getvalue()
    hashes = {"train.bin": sha, "panels.npz": hashlib.sha256(raw).hexdigest()}
    for name, value in (
        ("panels.npz", raw),
        ("hashes.json", json.dumps(hashes).encode()),
    ):
        entry = tarfile.TarInfo("pilot/" + name)
        entry.size = len(value)
        archive.addfile(entry, io.BytesIO(value))


def supervise(root, remote, output, remaining, start, hourly, deadline):
    pilot = f"{REMOTE}/pilot"
    with TRAIN.open("rb") as src:
        remote(
            f"cd {pilot} && cat > train.tmp && mv train.tmp train.bin", 900, stdin=src
        )
    remote(
        f"cd {REMOTE} && (nohup bash -c 'bash start.sh > train.log 2>&1; echo $? > exit_code' </dev/null >/dev/null 2>&1 &)"
    )
    checked = {}
    errors = 0
    while True:
        try:
            status = output(f"cd {REMOTE} && (cat exit_code 2>/dev/null || echo busy)")
            log = output(f"cd {REMOTE} && tail -n 900 train.log")
            (root / "train.log").write_text(log)
            if log:
                print(
                    round((time.time() - start) * hourly / 3600, 3),
                    log.splitlines()[-1][:120],
                    flush=True,
                )
            with (root / "metrics.tar").open("wb") as stream:
                remote(
                    f"cd {pilot} && find . -type f \\( -name '*.json*' -o -name packages.txt \\) -print0 | tar --null -T - -cf -",
                    stdout=stream,
                )
            with tarfile.open(root / "metrics.tar") as arch:
                arch.extractall(root, filter="data")
            for tag in TAGS:
                marker = root / tag / "complete.json"
                if tag in checked or not marker.is_file():
                    continue
                target = root / tag / "weights.pt"
                tmp = target.with_suffix(".partial")
                with tmp.open("wb") as dest:
                    remote(f"cat {pilot}/{tag}/weights.pt", 600, stdout=dest)
                sha = digest(tmp)
                if sha != json.loads(marker.read_text())["sha256"]:
                    raise ValueError("Bad weight transfer")
                tmp.replace(target)
                checked[tag] = sha
                (root / "verified.json").write_text(json.dumps(checked))
            if status != "busy":
                if status != "0" or set(checked) != set(TAGS):
                    raise RuntimeError("Incomplete replication")
                return
            errors = 0
            time.sleep(remaining(30))
        except subprocess.SubprocessError:
            errors += 1
            if errors > 3 or time.time() >= deadline:
                raise
            time.sleep(remaining(5))
