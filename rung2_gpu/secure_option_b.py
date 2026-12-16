"""Local preflight, parallel transfer, and monitoring for Option B on Secure Cloud.

Features:
  - Verifies all 4 saved checkpoints (68M & 164M), train.bin, and hold200 SHA-256 locally
    before renting any GPU.
  - Embeds reference_signatures.json from continuation200 so T01/T02/R01/R02 are
    cryptographically checked against B02/B04 on the pod.
  - Uploads the 4 decode checkpoints first (~1.1 GB) so Phase 1 (CUDA decode bench) starts
    immediately while train.bin (~1.9 GB) uploads in the background thread (zero idle GPU).
  - Pulls decode_bench_cuda.json, all JSON metrics/evals, and zstd-compressed weights-only
    checkpoints (~100 MB each; <1 GB total local disk footprint) with SHA-256 verification.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

from rung2_gpu.continuation import digest
from rung2_gpu.option_b import ALL_TRAIN_ARMS, DECODE_CKPTS, PHASE2_ARMS, PHASE3_ARMS
from rung2_gpu.secure_continuation import HOLD, PILOT, REMOTE
from rung2_gpu.secure_continuation import START as CONTINUATION_START

CONT200 = Path("rung2_gpu/runs/continuation200/results")
REPO = Path(__file__).resolve().parent.parent

START = (
    CONTINUATION_START.split("python3 -u -m rung2_gpu.continuation")[0]
    + """python3 -u -m rung2_gpu.option_b --gpu-root pilot --deadline "$1"
"""
)


def _reference_signatures() -> dict[str, dict[str, object]]:
    """Extract exact continuation200 signatures for seeds 42 (B02) & 137 (B04)."""
    sigs: dict[str, dict[str, object]] = {}
    for tag, seed in (("B02", 42), ("B04", 137)):
        p = CONT200 / tag / "progress.jsonl"
        if not p.is_file():
            raise RuntimeError(f"Missing continuation200 reference log: {p}")
        rows = {r["step"]: r for r in map(json.loads, p.read_text().splitlines())}
        for step in (1220, 3662, 6103):
            if step in rows:
                r = rows[step]
                sigs[f"{seed}:{step}"] = {
                    "shared_sha256": r["shared_sha256"],
                    "batch_sha256": r["batch_sha256"],
                    "lr_scale": r["lr_scale"],
                    "data_sha256": r["data_sha256"],
                }
    # Also read step 1220 from pilot40 if not present in continuation200 progress
    for tag, seed in (("B02", 42), ("B04", 137)):
        key = f"{seed}:1220"
        if key not in sigs:
            p40 = PILOT / tag / "progress.jsonl"
            if p40.is_file():
                rows = {r["step"]: r for r in map(json.loads, p40.read_text().splitlines())}
                if 1220 in rows:
                    r = rows[1220]
                    sigs[key] = {
                        "shared_sha256": r["shared_sha256"],
                        "batch_sha256": r["batch_sha256"],
                        "lr_scale": r["lr_scale"],
                        "data_sha256": r["data_sha256"],
                    }
    return sigs


def preflight(archive: tarfile.TarFile) -> dict[str, object]:
    """Verify all local inputs, add Option B extra files & hashes to source.tgz."""
    if not shutil.which("zstd"):
        raise RuntimeError("Lossless compression (zstd) required")

    # Add fast_decode.py and paper/decode_bench.py so Phase 1 runs cleanly on pod
    for rel in ("fast_decode.py", "paper/decode_bench.py"):
        p = REPO / rel
        if not p.is_file():
            raise RuntimeError(f"Missing required source file: {rel}")
        archive.add(p, rel)
    # Ensure paper is importable as a package on pod
    init_info = tarfile.TarInfo("paper/__init__.py")
    init_info.size = 0
    archive.addfile(init_info, io.BytesIO(b""))

    # Verify train.bin against pilot40/verified.json
    pilot_verified = json.loads((PILOT / "verified.json").read_text())
    train_bin = PILOT / "data/train.bin"
    train_sha = digest(train_bin)
    if train_sha != pilot_verified["data/train.bin"]:
        raise RuntimeError("Pilot train.bin digest mismatch")

    verified: dict[str, str] = {"data/train.bin": train_sha}

    # Verify all 4 decode checkpoints exist and hash them
    ckpt_bytes = 0
    for rel in DECODE_CKPTS:
        p = REPO / rel
        if not p.is_file():
            raise RuntimeError(f"Missing decode checkpoint: {rel}")
        verified[rel] = digest(p)
        ckpt_bytes += p.stat().st_size

    # Verify hold200 eval pools and embed into source.tgz
    for d in ("code", "eng"):
        f = HOLD / f"{d}.npz"
        if digest(f) != json.loads(f.with_suffix(".json").read_text())["sha256"]:
            raise RuntimeError(f"Holdout pool hash mismatch: {f}")
        for ext in (".npz", ".json"):
            archive.add(f.with_suffix(ext), f"pilot/hold/{d}{ext}")

    ref_sigs = _reference_signatures()
    for name, obj in (
        ("pilot/inputs/verified.json", verified),
        ("pilot/inputs/reference_signatures.json", ref_sigs),
    ):
        raw = json.dumps(obj, indent=2).encode("utf-8")
        info = tarfile.TarInfo(name)
        info.size = len(raw)
        archive.addfile(info, io.BytesIO(raw))

    return {
        "train_bin_mib": round(train_bin.stat().st_size / (1024 * 1024), 1),
        "decode_ckpts_mib": round(ckpt_bytes / (1024 * 1024), 1),
        "n_ref_signatures": len(ref_sigs),
        "verified_keys": sorted(verified.keys()),
    }


def supervise(root, remote, output, remaining, start, hourly, deadline):
    """Upload decode ckpts then train.bin in parallel; monitor and pull verified artifacts."""
    upload_plan = [(REPO / rel, f"{REMOTE}/pilot/inputs/{rel}") for rel in DECODE_CKPTS] + [
        (PILOT / "data/train.bin", f"{REMOTE}/pilot/inputs/data/train.bin")
    ]

    def upload():
        for local_path, dest in upload_plan:
            parent = dest.rsplit("/", 1)[0]
            for attempt in range(3):
                try:
                    with local_path.open("rb") as src:
                        remote(
                            f"mkdir -p {parent} && cat > {dest}.tmp && mv {dest}.tmp {dest}",
                            2400,
                            stdin=src,
                        )
                    break
                except subprocess.SubprocessError:
                    if attempt == 2:
                        raise
            print("Sent", local_path.name, flush=True)

    def pull_metrics():
        with (root / "metrics.tar").open("wb") as out_f:
            remote(
                f"cd {REMOTE}/pilot && find . -type f \\( -name '*.json*' -o -name 'packages.txt' \\) -print0 "
                "| tar --null -T - -cf -",
                stdout=out_f,
            )
        with tarfile.open(root / "metrics.tar") as arch:
            arch.extractall(root, filter="data")

    checked: dict[str, str] = {}

    def pull_decode():
        marker = root / "results/decode_complete.json"
        if "decode_bench_cuda.json" in checked or not marker.is_file():
            return
        expected = json.loads(marker.read_text())["sha256"]
        target = root / "results/decode_bench_cuda.json"
        if not target.is_file():
            return
        actual = digest(target)
        if actual != expected:
            raise RuntimeError("decode_bench_cuda.json checksum mismatch")
        checked["decode_bench_cuda.json"] = actual
        (root / "verified.json").write_text(json.dumps(checked, indent=2))
        print("Verified decode_bench_cuda.json", flush=True)

    def pull_weights(tag: str):
        folder = root / "results" / tag
        marker = folder / "complete.json"
        if tag in checked or not marker.is_file():
            return
        expected = json.loads(marker.read_text())["sha256"]
        path = folder / "weights.pt.zst"
        tmp = path.with_suffix(".partial")
        if shutil.disk_usage(root).free < 2_000_000_000:
            raise RuntimeError("Local disk reserve (2 GB) reached")
        with subprocess.Popen(
            ["zstd", "-1", "-q", "-f", "-o", str(tmp)], stdin=subprocess.PIPE
        ) as compress:
            remote(f"cat {REMOTE}/pilot/results/{tag}/weights.pt", 900, stdout=compress.stdin)
            compress.stdin.close()
            if compress.wait(timeout=remaining(60)):
                raise RuntimeError(f"zstd compression failed for {tag}")
        with subprocess.Popen(["zstd", "-dc", str(tmp)], stdout=subprocess.PIPE) as proc:
            actual = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
            if proc.wait(timeout=remaining(60)) or actual != expected:
                raise RuntimeError(f"Weight checksum verification failed for {tag}")
        tmp.replace(path)
        checked[tag] = expected
        (root / "verified.json").write_text(json.dumps(checked, indent=2))
        print("Verified weights", tag, flush=True)

    pool = ThreadPoolExecutor(1)
    sent = pool.submit(upload)
    failures = 0
    core_required = set(PHASE2_ARMS + PHASE3_ARMS)
    try:
        while True:
            try:
                if sent.done():
                    sent.result()
                status = output(f"cd {REMOTE} && (cat exit_code 2>/dev/null || echo busy)")
                log = output(f"cd {REMOTE} && tail -n 1800 train.log")
                (root / "train.log").write_text(log)
                if log:
                    print(
                        round((time.time() - start) * hourly / 3600, 3),
                        log.splitlines()[-1][:160],
                        flush=True,
                    )
                pull_metrics()
                pull_decode()
                for tag in ALL_TRAIN_ARMS:
                    pull_weights(tag)
                if status != "busy":
                    missing = core_required - set(checked)
                    if status != "0" or "decode_bench_cuda.json" not in checked or missing:
                        raise RuntimeError(
                            f"Incomplete Option B run (exit={status}, missing_core={sorted(missing)})"
                        )
                    return
                failures = 0
                time.sleep(remaining(45))
            except subprocess.SubprocessError:
                failures += 1
                if failures > 4:
                    raise
                time.sleep(remaining(5))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def reattach(root: Path, key_file: str) -> None:
    """Re-attach to an already-running Option B pod, pull verified artifacts, and terminate on finish."""
    from rung2_gpu import runpod_launch as rp

    key = rp._load_key(key_file)
    pod_meta = json.loads((root / "pod.json").read_text())
    ssh = json.loads((root / "ssh.json").read_text())
    pod_id = pod_meta["id"]
    hourly = float(pod_meta["hourly"])
    start = float(pod_meta["start"])
    # Parse UTC ISO stopAt to compute hard deadline matching secure_pilot
    import datetime as dt

    stop_dt = dt.datetime.fromisoformat(pod_meta["stop"].replace("Z", "+00:00"))
    deadline = stop_dt.timestamp() - 90.0

    def remaining(limit: float) -> float:
        rem = deadline - time.time()
        if rem <= 0:
            raise TimeoutError("Reattached pod reached hard stop deadline")
        return min(limit, rem)

    def remote(cmd: str, limit: float = 35.0, **kwargs):
        return subprocess.run(ssh + [cmd], check=True, timeout=remaining(limit), **kwargs)

    def output(cmd: str, limit: float = 35.0) -> str:
        return remote(cmd, limit, stdout=subprocess.PIPE, text=True).stdout.strip()

    checked: dict[str, str] = {}
    verified_path = root / "verified.json"
    if verified_path.is_file():
        checked = json.loads(verified_path.read_text())

    def pull_metrics():
        with (root / "metrics.tar").open("wb") as out_f:
            remote(
                f"cd {REMOTE}/pilot && find . -type f \\( -name '*.json*' -o -name 'packages.txt' \\) -print0 "
                "| tar --null -T - -cf -",
                120,
                stdout=out_f,
            )
        with tarfile.open(root / "metrics.tar") as arch:
            arch.extractall(root, filter="data")

    def pull_weights(tag: str):
        folder = root / "results" / tag
        marker = folder / "complete.json"
        if tag in checked or not marker.is_file():
            return
        expected = json.loads(marker.read_text())["sha256"]
        path = folder / "weights.pt.zst"
        tmp = path.with_suffix(".partial")
        if shutil.disk_usage(root).free < 2_000_000_000:
            raise RuntimeError("Local disk reserve (2 GB) reached")
        with subprocess.Popen(
            ["zstd", "-1", "-q", "-f", "-o", str(tmp)], stdin=subprocess.PIPE
        ) as compress:
            remote(f"cat {REMOTE}/pilot/results/{tag}/weights.pt", 900, stdout=compress.stdin)
            compress.stdin.close()
            if compress.wait(timeout=remaining(60)):
                raise RuntimeError(f"zstd compression failed for {tag}")
        with subprocess.Popen(["zstd", "-dc", str(tmp)], stdout=subprocess.PIPE) as proc:
            actual = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
            if proc.wait(timeout=remaining(60)) or actual != expected:
                raise RuntimeError(f"Weight checksum verification failed for {tag}")
        tmp.replace(path)
        checked[tag] = expected
        verified_path.write_text(json.dumps(checked, indent=2))
        print("Verified weights", tag, flush=True)

    print(f"Re-attached to pod {pod_id} (${hourly}/hr, stopAt={pod_meta['stop']})", flush=True)
    finished = False
    try:
        while True:
            try:
                status = output(f"cd {REMOTE} && (cat exit_code 2>/dev/null || echo busy)")
                log = output(f"cd {REMOTE} && tail -n 1800 train.log")
                (root / "train.log").write_text(log)
                if log:
                    print(
                        round((time.time() - start) * hourly / 3600, 3),
                        log.splitlines()[-1][:160],
                        flush=True,
                    )
                pull_metrics()
                for tag in ALL_TRAIN_ARMS:
                    pull_weights(tag)
                if status != "busy":
                    finished = True
                    core_required = set(PHASE2_ARMS + PHASE3_ARMS)
                    missing = core_required - set(checked)
                    print(
                        f"Remote exited with code={status}, verified={sorted(checked.keys())}, missing_core={sorted(missing)}",
                        flush=True,
                    )
                    if status != "0" or missing:
                        raise RuntimeError(f"Incomplete Option B run (exit={status}, missing_core={sorted(missing)})")
                    return
                time.sleep(remaining(45))
            except subprocess.SubprocessError as exc:
                # Tolerate transient Mac sleep / Wi-Fi drops without aborting or killing the pod
                print(f"[reattach] Transient SSH error (retrying in 15s): {exc}", flush=True)
                time.sleep(remaining(15))
    finally:
        if finished:
            print(f"Terminating finished pod {pod_id}...", flush=True)
            for _ in range(5):
                try:
                    rp._api("DELETE", f"/pods/{pod_id}", key)
                    break
                except Exception as exc:
                    print(f"[reattach] DELETE retry: {exc}", flush=True)
                    time.sleep(5)
            # Confirm removal
            for _ in range(12):
                pods = rp._api("GET", "/pods", key)
                ids = {p["id"] for p in (pods if isinstance(pods, list) else pods.get("pods", []))}
                if pod_id not in ids:
                    print(f"Confirmed pod {pod_id} terminated cleanly.", flush=True)
                    break
                time.sleep(5)


def main() -> None:
    """Zero-cost local preflight, or --reattach to monitor an active Option B pod."""
    import argparse
    import tempfile

    parser = argparse.ArgumentParser()
    parser.add_argument("--reattach", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--key-file")
    args = parser.parse_args()
    if args.reattach:
        if not args.root or not args.key_file:
            parser.error("--reattach requires --root and --key-file")
        reattach(args.root, args.key_file)
        return

    free_gib = shutil.disk_usage(REPO).free / (1024**3)
    ssh_pub = Path("~/.ssh/id_ed25519.pub").expanduser()
    if not ssh_pub.is_file():
        raise RuntimeError(f"Missing SSH public key: {ssh_pub}")
    with tempfile.TemporaryDirectory() as tmp:
        tgz = Path(tmp) / "source.tgz"
        with tarfile.open(tgz, "w:gz") as archive:
            for folder in ("bench", "rung1", "rung15", "rung2_gpu"):
                for src in (REPO / folder).rglob("*.py"):
                    if "runs" not in src.parts:
                        archive.add(src, src.relative_to(REPO))
            archive.add(REPO / "anchor_kda.py", "anchor_kda.py")
            info = preflight(archive)
        tgz_mib = round(tgz.stat().st_size / (1024 * 1024), 2)
    report = {
        "status": "PREFLIGHT_OK",
        "free_disk_gib": round(free_gib, 2),
        "source_tgz_mib": tgz_mib,
        "ssh_pubkey": str(ssh_pub),
        "zstd": shutil.which("zstd"),
        **info,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
