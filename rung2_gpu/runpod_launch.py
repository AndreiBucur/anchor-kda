"""Safe, budget-capped RunPod REST API v2 launcher for Rung-2 GPU runs.

Security & Budget Guarantees:
  - Reads the RunPod API key ONLY from a private local file (`--key-file`), never logs or prints it.
  - Enforces a hard USD budget cap (`--max-budget-usd`, default $5.00) with a 10% safety margin.
  - Always terminates the pod in a `finally` block (on completion, error, Ctrl-C, or budget timeout).
  - Provides `list` and `kill-all` subcommands for zero-cost inspection & instant emergency cleanup.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

API_BASE = "https://api.runpod.io/v2"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
BLACKWELL_IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
DEFAULT_GPU_PRICES = {
    "NVIDIA GeForce RTX 4090": 0.34,
    "NVIDIA GeForce RTX 5090": 0.69,
    "NVIDIA RTX 5000 Ada Generation": 0.49,
    "NVIDIA RTX 6000 Ada Generation": 0.74,
    "NVIDIA L40S": 0.79,
    "NVIDIA L4": 0.44,
    "NVIDIA RTX 4000 Ada Generation": 0.26,
    "NVIDIA GeForce RTX 3090": 0.22,
    "NVIDIA A40": 0.40,
    "NVIDIA RTX A6000": 0.49,
    "NVIDIA RTX A5000": 0.27,
    "NVIDIA A100 80GB PCIe": 1.90,
    "NVIDIA H100 80GB HBM3": 2.90,
}

# Perf-per-dollar GPU want-list: (gpu_id, cloud_type, max_hourly_usd, docker_image)
# Ordered by real dollars-to-accuracy: try cheap Community 4090/5090 first, then
# immediately fall back to zombie-free Secure 4090/5090 before slower Ada/A40 GPUs.
DEFAULT_WANT_LIST: list[tuple[str, str, float, str]] = [
    ("NVIDIA GeForce RTX 4090", "COMMUNITY", 0.55, DEFAULT_IMAGE),
    ("NVIDIA GeForce RTX 5090", "COMMUNITY", 0.80, BLACKWELL_IMAGE),
    ("NVIDIA GeForce RTX 4090", "SECURE", 0.90, DEFAULT_IMAGE),
    ("NVIDIA GeForce RTX 5090", "SECURE", 0.95, BLACKWELL_IMAGE),
    ("NVIDIA RTX 6000 Ada Generation", "COMMUNITY", 0.80, DEFAULT_IMAGE),
    ("NVIDIA L40S", "COMMUNITY", 0.80, DEFAULT_IMAGE),
    ("NVIDIA RTX 5000 Ada Generation", "COMMUNITY", 0.65, DEFAULT_IMAGE),
    ("NVIDIA L40S", "SECURE", 0.90, DEFAULT_IMAGE),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE", 0.90, DEFAULT_IMAGE),
    ("NVIDIA RTX 5000 Ada Generation", "SECURE", 0.85, DEFAULT_IMAGE),
    ("NVIDIA A40", "ALL", 0.65, DEFAULT_IMAGE),
    ("NVIDIA RTX A6000", "ALL", 0.75, DEFAULT_IMAGE),
    ("NVIDIA L4", "ALL", 0.55, DEFAULT_IMAGE),
    ("NVIDIA RTX 4000 Ada Generation", "ALL", 0.45, DEFAULT_IMAGE),
    ("NVIDIA RTX A5000", "ALL", 0.40, DEFAULT_IMAGE),
    ("NVIDIA GeForce RTX 3090", "ALL", 0.45, DEFAULT_IMAGE),
]


class ZombieHostError(RuntimeError):
    """Raised when a pod lands on a broken/zombie host (bad driver, NVML, or known-bad IP)."""

    def __init__(self, host: str, reason: str, repeated: bool = False) -> None:
        super().__init__(f"Zombie host {host}: {reason}")
        self.host = host
        self.reason = reason
        self.repeated = repeated


def _preflight_cuda_check(ssh_base: list[str], ip: str) -> None:
    """Fast 25s GPU/CUDA sanity check before uploading code or installing packages."""
    cmd = (
        "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader "
        "&& python3 -c \"import torch; assert torch.cuda.is_available(), 'torch.cuda.is_available() is False'\""
    )
    try:
        res = subprocess.run(
            ssh_base + [cmd],
            capture_output=True,
            text=True,
            timeout=25,
        )
    except subprocess.TimeoutExpired:
        raise ZombieHostError(ip, "pre-flight nvidia-smi/CUDA check timed out (>25s)") from None
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or f"rc={res.returncode}").strip().splitlines()
        msg = detail[-1][:200] if detail else f"rc={res.returncode}"
        raise ZombieHostError(ip, f"pre-flight CUDA check failed: {msg}")
    gpu_line = (res.stdout or "").strip().splitlines()[0] if (res.stdout or "").strip() else "OK"
    print(f"[runpod] Pre-flight CUDA OK on {ip}: {gpu_line}", flush=True)


def _load_key(key_file: str) -> str:
    p = Path(key_file).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Secret key file not found: {p}")
    key = p.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("RunPod API key file is empty.")
    return key


def _api(method: str, path: str, key: str, body: dict[str, Any] | None = None) -> Any:
    url = f"{API_BASE}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {key}",
        "User-Agent": "nexus-rung2-launcher/1.0",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"RunPod API {method} {path} failed ({e.code}): {err_body}") from None


def list_pods(key: str) -> list[dict[str, Any]]:
    res = _api("GET", "/pods", key)
    if isinstance(res, list):
        return res
    return res.get("pods", [])


def terminate_pod(key: str, pod_id: str) -> None:
    try:
        _api("DELETE", f"/pods/{pod_id}", key)
        print(f"[runpod] Terminated pod {pod_id}", flush=True)
    except Exception as e:
        print(f"[runpod] WARNING: failed to terminate pod {pod_id}: {e}", flush=True)


def wait_for_ssh(key: str, pod_id: str, timeout_s: int = 300) -> tuple[str, int]:
    t0 = time.time()
    printed_shape = False
    while time.time() - t0 < timeout_s:
        pod = _api("GET", f"/pods/{pod_id}", key)
        if isinstance(pod, dict) and "pod" in pod and isinstance(pod["pod"], dict):
            pod = pod["pod"]
        # 0) RunPod REST API v2: pod["ssh"]["direct"] -> {host, port}
        ssh_obj = pod.get("ssh") or {}
        if isinstance(ssh_obj, dict):
            direct = ssh_obj.get("direct") or {}
            if isinstance(direct, dict) and direct.get("host") and direct.get("port"):
                return str(direct["host"]), int(direct["port"])
        # 1) Modern RunPod v2: publicIp + portMappings {"22": 40180}
        ip = pod.get("publicIp")
        pm = pod.get("portMappings") or {}
        if ip and isinstance(pm, dict):
            for k in ("22", "22/tcp", 22):
                if k in pm and pm[k]:
                    return str(ip), int(pm[k])
        # 2) Legacy runtime.ports shape
        runtime = pod.get("runtime") or {}
        ports = runtime.get("ports") or pod.get("ports") or []
        for p in ports:
            if isinstance(p, dict) and str(p.get("privatePort")) == "22" and p.get("ip"):
                return str(p["ip"]), int(p["publicPort"])
        if ip and (pod.get("sshPort") or runtime.get("sshPort")):
            return str(ip), int(pod.get("sshPort") or runtime.get("sshPort"))
        elapsed = int(time.time() - t0)
        status = pod.get("desiredStatus") or pod.get("status") or "starting"
        if elapsed >= 20 and not printed_shape:
            print(f"[runpod] Pod JSON keys: {sorted(pod.keys())} | publicIp={ip} | portMappings={pm}", flush=True)
            printed_shape = True
        print(f"[runpod] Waiting for pod {pod_id} SSH ({status}, {elapsed}s)...", flush=True)
        time.sleep(5)
    raise TimeoutError(f"Pod {pod_id} did not expose SSH within {timeout_s}s")


def create_pod(
    key: str,
    gpu_id: str,
    name: str,
    image: str,
    disk_gb: int,
    cloud_type: str,
    pub_key_path: str,
    max_hourly_usd: float = 0.80,
) -> tuple[str, float]:
    pub_key = Path(pub_key_path).expanduser().read_text(encoding="utf-8").strip()
    payload: dict[str, Any] = {
        "name": name,
        "image": image,
        "gpu": {"id": gpu_id, "count": 1},
        "disk": disk_gb,
        "ports": ["22/tcp"],
        "env": {"PUBLIC_KEY": pub_key},
    }
    if cloud_type in ("COMMUNITY", "SECURE"):
        payload["cloud"] = cloud_type
    res = _api("POST", "/pods", key, payload)
    pod_id = res.get("id") or (res.get("pod") or {}).get("id")
    if not pod_id:
        raise RuntimeError(f"Unexpected create-pod response: {str(res)[:300]}")
    hourly = float(res.get("cost") or res.get("costPerHr") or DEFAULT_GPU_PRICES.get(gpu_id, 1.0))
    if hourly > max_hourly_usd:
        terminate_pod(key, str(pod_id))
        raise RuntimeError(
            f"Aborted: pod {pod_id} ({gpu_id}) costs ${hourly:.2f}/hr > --max-hourly-usd ${max_hourly_usd:.2f}/hr (terminated immediately)."
        )
    print(f"[runpod] Created pod {pod_id} ({gpu_id}, ${hourly:.2f}/hr <= ${max_hourly_usd:.2f}/hr cap)", flush=True)
    return str(pod_id), hourly


def run_remote(
    key: str,
    gpu_id: str,
    max_budget_usd: float,
    max_hourly_usd: float,
    remote_cmd: str,
    image: str,
    disk_gb: int,
    cloud_type: str,
    pub_key_path: str,
    sync_dir: str | None,
    include_cache: bool = False,
    upload_files: list[str] | None = None,
    pull_files: list[str] | None = None,
    bad_hosts: set[str] | None = None,
) -> int:
    pod_id: str | None = None
    ip: str | None = None
    port: int | None = None
    ran_remote_cmd = False

    def _handle_sig(_sig: int, _frame: Any) -> None:
        if pod_id:
            terminate_pod(key, pod_id)
        sys.exit(130)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        pod_id, hourly = create_pod(
            key=key,
            gpu_id=gpu_id,
            name="nexus-rung2-exp",
            image=image,
            disk_gb=disk_gb,
            cloud_type=cloud_type,
            pub_key_path=pub_key_path,
            max_hourly_usd=max_hourly_usd,
        )
        max_seconds = int((max_budget_usd / max(hourly, 0.05)) * 3600 * 0.90)
        print(
            f"[runpod] Hard budget cap: ${max_budget_usd:.2f} -> auto-terminate after {max_seconds}s ({max_seconds/60:.1f} min)",
            flush=True,
        )
        t_start = time.time()
        ip, port = wait_for_ssh(key, pod_id, timeout_s=min(300, max_seconds))
        print(f"[runpod] SSH ready: root@{ip} -p {port}", flush=True)
        if bad_hosts and ip in bad_hosts:
            raise ZombieHostError(ip, "re-assigned previously failed zombie host IP", repeated=True)
        time.sleep(5)

        ssh_base = [
            "ssh",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=6",
            "-p", str(port),
            f"root@{ip}",
        ]
        _preflight_cuda_check(ssh_base, ip)

        if sync_dir:
            print(f"[runpod] Syncing {sync_dir} -> /workspace/repo (via tar+ssh)...", flush=True)
            subprocess.run(ssh_base + ["mkdir -p /workspace/repo"], check=True)
            excludes = ["--exclude=.git", "--exclude=__pycache__", "--exclude=rung2_gpu/runs", "--exclude=rung2_gpu/stage3_ckpts", "--exclude=rung2_gpu/stage4_ckpts", "--exclude=rung2_gpu/stage5_ckpts"]
            if not include_cache:
                excludes += ["--exclude=rung1/cache", "--exclude=rung15/ckpts"]
            tar_proc = subprocess.Popen(
                ["tar", "czf", "-", *excludes, "-C", sync_dir, "."],
                stdout=subprocess.PIPE,
            )
            ssh_unpack = subprocess.run(
                ssh_base + ["tar xzf - -C /workspace/repo"],
                stdin=tar_proc.stdout,
                check=True,
            )
            tar_proc.wait()
            if tar_proc.returncode not in (0, 1):
                raise RuntimeError(f"tar exited with {tar_proc.returncode}")

        if upload_files:
            for rel in upload_files:
                local_src = Path(rel)
                if not local_src.exists():
                    raise FileNotFoundError(f"Upload file not found: {local_src}")
                remote_parent = str(Path("/workspace/repo") / Path(rel).parent)
                subprocess.run(ssh_base + [f"mkdir -p '{remote_parent}'"], check=True)
                print(f"[runpod] Uploading {rel} ({local_src.stat().st_size / (1024**2):.1f} MB)...", flush=True)
                subprocess.run(
                    [
                        "scp",
                        "-o", "StrictHostKeyChecking=no",
                        "-o", "UserKnownHostsFile=/dev/null",
                        "-P", str(port),
                        str(local_src),
                        f"root@{ip}:/workspace/repo/{rel}",
                    ],
                    check=True,
                    timeout=600,
                )
                print(f"[runpod] Uploaded {rel}", flush=True)

        remaining = max(30, int(max_seconds - (time.time() - t_start)))
        print(f"[runpod] Executing remote command (timeout={remaining}s)...", flush=True)
        ran_remote_cmd = True
        proc = subprocess.run(ssh_base + [remote_cmd], timeout=remaining)
        elapsed_hr = (time.time() - t_start) / 3600.0
        print(f"[runpod] Remote exit={proc.returncode}, est cost=${elapsed_hr * hourly:.3f}", flush=True)
        return proc.returncode
    finally:
        if ran_remote_cmd and ip and port and pull_files:
            for rel in pull_files:
                try:
                    local_dst = Path(rel)
                    local_dst.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        [
                            "scp",
                            "-o", "StrictHostKeyChecking=no",
                            "-o", "UserKnownHostsFile=/dev/null",
                            "-P", str(port),
                            f"root@{ip}:/workspace/repo/{rel}",
                            str(local_dst),
                        ],
                        check=True,
                        timeout=300,
                    )
                    print(f"[runpod] Pulled back {rel}", flush=True)
                except Exception as e:
                    print(f"[runpod] Could not pull {rel}: {e}", flush=True)
        if pod_id:
            terminate_pod(key, pod_id)


def run_queued(
    key: str,
    want_list: list[tuple[str, str, float, str]],
    tier_wait_min: float,
    poll_interval_s: int,
    max_budget_usd: float,
    max_hourly_usd: float,
    remote_cmd: str,
    disk_gb: int,
    pub_key_path: str,
    sync_dir: str | None,
    include_cache: bool = False,
    upload_files: list[str] | None = None,
    pull_files: list[str] | None = None,
    initial_tier_wait_min: float | None = None,
    start_full_pool: bool = False,
) -> int:
    """Expanding GPU pool queue: [GPU1] -> [GPU1, GPU2] -> [GPU1, GPU2, GPU3] -> ... ($0 while polling)."""
    bad_gpus: set[tuple[str, str]] = set()
    bad_hosts: set[str] = set()
    fast_fail_counts: dict[tuple[str, str], int] = {}
    start_idx = len(want_list) if start_full_pool else 1
    for tier_idx in range(start_idx, len(want_list) + 1):
        active_pool = [t for t in want_list[:tier_idx] if (t[0], t[1]) not in bad_gpus]
        if not active_pool:
            continue
        wait_min = initial_tier_wait_min if (tier_idx == 1 and initial_tier_wait_min is not None) else tier_wait_min
        deadline = time.time() + wait_min * 60.0
        pool_names = " -> ".join(f"{g} ({c})" for g, c, _, _ in active_pool)
        attempt = 0
        print(
            f"[queue] Stage {tier_idx}/{len(want_list)}: [{pool_names}] "
            f"— up to {wait_min:.0f} min ($0 while polling every {poll_interval_s}s)...",
            flush=True,
        )
        while True:
            attempt += 1
            launched_or_fatal = False
            for gpu_id, cloud_type, tier_cap, image in list(active_pool):
                gkey = (gpu_id, cloud_type)
                if gkey in bad_gpus:
                    continue
                eff_cap = min(max_hourly_usd, tier_cap)
                t_attempt = time.time()
                try:
                    rc = run_remote(
                        key=key,
                        gpu_id=gpu_id,
                        max_budget_usd=max_budget_usd,
                        max_hourly_usd=eff_cap,
                        remote_cmd=remote_cmd,
                        image=image,
                        disk_gb=disk_gb,
                        cloud_type=cloud_type,
                        pub_key_path=pub_key_path,
                        sync_dir=sync_dir,
                        include_cache=include_cache,
                        upload_files=upload_files,
                        pull_files=pull_files,
                        bad_hosts=bad_hosts,
                    )
                    if rc == 0:
                        return 0
                    elapsed = time.time() - t_attempt
                    if elapsed > 360:
                        print(f"[queue] Job exited rc={rc} after {elapsed:.0f}s on {gpu_id} ({cloud_type}); stopping.", flush=True)
                        return rc
                    fast_fail_counts[gkey] = fast_fail_counts.get(gkey, 0) + 1
                    if fast_fail_counts[gkey] >= 2:
                        print(
                            f"[queue] {gpu_id} ({cloud_type}) failed fast {fast_fail_counts[gkey]}x (likely zombie host) — skipping!",
                            flush=True,
                        )
                        bad_gpus.add(gkey)
                    else:
                        print(
                            f"[queue] Fast failure (rc={rc} in {elapsed:.0f}s) on {gpu_id} ({cloud_type}) — likely bad host; retrying once.",
                            flush=True,
                        )
                    launched_or_fatal = True
                    break
                except ZombieHostError as exc:
                    bad_hosts.add(exc.host)
                    fast_fail_counts[gkey] = fast_fail_counts.get(gkey, 0) + 1
                    if exc.repeated or fast_fail_counts[gkey] >= 2:
                        print(
                            f"[queue] {exc} — skipping {gpu_id} ({cloud_type}) immediately (known zombie pool)!",
                            flush=True,
                        )
                        bad_gpus.add(gkey)
                    else:
                        print(
                            f"[queue] {exc} — blacklisted IP {exc.host}; retrying {gpu_id} ({cloud_type}) once.",
                            flush=True,
                        )
                    launched_or_fatal = True
                    break
                except RuntimeError as exc:
                    msg = str(exc)
                    if "no longer any instances available" in msg.lower() or "400" in msg:
                        continue
                    if "costs $" in msg and "terminated immediately" in msg:
                        print(f"[queue] {msg} — skipping {gpu_id} ({cloud_type}) for this session.", flush=True)
                        bad_gpus.add(gkey)
                        continue
                    raise
                except TimeoutError as exc:
                    print(f"[queue] SSH boot timeout on {gpu_id} ({cloud_type}) ({exc}); skipping.", flush=True)
                    bad_gpus.add(gkey)
                    launched_or_fatal = True
                    break

            if all((g, c) in bad_gpus for g, c, _, _ in active_pool):
                print(f"[queue] All GPUs in Stage {tier_idx} marked unhealthy -> advancing immediately.", flush=True)
                break
            if launched_or_fatal:
                continue
            rem = deadline - time.time()
            if rem <= 0:
                print(f"[queue] Stage {tier_idx} reached {wait_min:.0f} min -> expanding pool to include next GPU.", flush=True)
                break
            wait_s = min(poll_interval_s, max(5, int(rem)))
            if attempt == 1 or attempt % 4 == 0:
                print(
                    f"[queue] Pool [{pool_names}] out of stock (attempt {attempt}, {rem/60:.1f} min left) -> retry in {wait_s}s ($0)",
                    flush=True,
                )
            time.sleep(wait_s)
    print("[queue] Exhausted all GPU tiers without launching.", flush=True)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Budget-capped RunPod v2 launcher")
    parser.add_argument("--key-file", required=True, help="Path to private RunPod API key file")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List active pods ($0)")
    sub.add_parser("kill-all", help="Immediately terminate all active pods")

    p_run = sub.add_parser("run", help="Launch pod, run command under hard budget cap, auto-terminate")
    p_run.add_argument("--gpu", default="NVIDIA GeForce RTX 4090")
    p_run.add_argument("--max-budget-usd", type=float, default=5.0)
    p_run.add_argument("--max-hourly-usd", type=float, default=0.80)
    p_run.add_argument("--image", default=DEFAULT_IMAGE)
    p_run.add_argument("--disk", type=int, default=50)
    p_run.add_argument("--cloud", default="COMMUNITY", choices=["COMMUNITY", "SECURE", "ALL"])
    p_run.add_argument("--pub-key", default="~/.ssh/id_ed25519.pub")
    p_run.add_argument("--sync-dir", default=".")
    p_run.add_argument("--include-cache", action="store_true")
    p_run.add_argument("--upload-file", action="append", default=[])
    p_run.add_argument("--pull-file", action="append", default=[])
    p_run.add_argument("--remote-cmd", required=True)

    p_q = sub.add_parser("queue", help="Wait for best-value GPU want-list (4090 -> 5090 -> 5000 Ada -> ...), $0 while waiting")
    p_q.add_argument("--tier-wait-min", type=float, default=20.0, help="Minutes to wait per GPU tier before expanding pool")
    p_q.add_argument("--initial-tier-wait-min", type=float, default=None, help="Optional shorter wait for Stage 1")
    p_q.add_argument("--immediate", action="store_true", help="Skip progressive tier waits and immediately sweep the full want-list")
    p_q.add_argument("--secure-only", action="store_true", help="Skip Community Cloud GPUs (zero zombie hosts; uses SECURE tiers only)")
    p_q.add_argument("--prefer-5090", action="store_true", help="Promote RTX 5090 ahead of RTX 4090 as Tier 1")
    p_q.add_argument("--skip-gpu", action="append", default=[], help="GPU name substring(s) to skip (e.g. '4090')")
    p_q.add_argument("--poll-interval-s", type=int, default=45, help="Seconds between $0 stock polls")
    p_q.add_argument("--max-budget-usd", type=float, default=2.0)
    p_q.add_argument("--max-hourly-usd", type=float, default=0.80)
    p_q.add_argument("--disk", type=int, default=30)
    p_q.add_argument("--pub-key", default="~/.ssh/id_ed25519.pub")
    p_q.add_argument("--sync-dir", default=".")
    p_q.add_argument("--include-cache", action="store_true")
    p_q.add_argument("--upload-file", action="append", default=[])
    p_q.add_argument("--pull-file", action="append", default=[])
    p_q.add_argument("--remote-cmd", required=True)

    args = parser.parse_args()
    key = _load_key(args.key_file)

    if args.cmd == "list":
        pods = list_pods(key)
        print(json.dumps(pods, indent=2))
    elif args.cmd == "kill-all":
        pods = list_pods(key)
        for p in pods:
            pid = p.get("id")
            if pid:
                terminate_pod(key, str(pid))
        print(f"[runpod] Killed {len(pods)} pod(s).")
    elif args.cmd == "run":
        rc = run_remote(
            key=key,
            gpu_id=args.gpu,
            max_budget_usd=args.max_budget_usd,
            max_hourly_usd=args.max_hourly_usd,
            remote_cmd=args.remote_cmd,
            image=args.image,
            disk_gb=args.disk,
            cloud_type=args.cloud,
            pub_key_path=args.pub_key,
            sync_dir=args.sync_dir,
            include_cache=args.include_cache,
            upload_files=args.upload_file,
            pull_files=args.pull_file,
        )
        sys.exit(rc)
    elif args.cmd == "queue":
        wl = [
            t for t in DEFAULT_WANT_LIST
            if (not args.secure_only or t[1] == "SECURE")
            and not any(s.lower() in f"{t[0]} ({t[1]})".lower() for s in args.skip_gpu)
        ]
        if args.prefer_5090:
            wl = sorted(wl, key=lambda t: (0 if "5090" in t[0] else 1))
        if args.immediate:
            # Start directly at the final combined pool by setting tier_idx = len(wl)
            wl_imm = wl
            rc = run_queued(
                key=key,
                want_list=wl_imm,
                tier_wait_min=args.tier_wait_min,
                initial_tier_wait_min=0.0,
                poll_interval_s=args.poll_interval_s,
                max_budget_usd=args.max_budget_usd,
                max_hourly_usd=args.max_hourly_usd,
                remote_cmd=args.remote_cmd,
                disk_gb=args.disk,
                pub_key_path=args.pub_key,
                sync_dir=args.sync_dir,
                include_cache=args.include_cache,
                upload_files=args.upload_file,
                pull_files=args.pull_file,
                start_full_pool=True,
            )
        else:
            rc = run_queued(
                key=key,
                want_list=wl,
                tier_wait_min=args.tier_wait_min,
                initial_tier_wait_min=args.initial_tier_wait_min,
                poll_interval_s=args.poll_interval_s,
                max_budget_usd=args.max_budget_usd,
                max_hourly_usd=args.max_hourly_usd,
                remote_cmd=args.remote_cmd,
                disk_gb=args.disk,
                pub_key_path=args.pub_key,
                sync_dir=args.sync_dir,
                include_cache=args.include_cache,
                upload_files=args.upload_file,
                pull_files=args.pull_file,
            )
        sys.exit(rc)


if __name__ == "__main__":
    main()
