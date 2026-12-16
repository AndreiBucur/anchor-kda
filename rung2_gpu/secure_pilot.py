"""One capped Secure Cloud pilot. Copy completed artifacts while training continues."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import tarfile
import time
import uuid

from rung2_gpu import runpod_launch as rp

REMOTE = "/workspace/repo"
TAGS = ("B01","B02","B07","D01","B03","B04","B08","D02")
START = """set -e
cd /workspace/repo
export PYTHONPATH=$PWD
export PYTHONHASHSEED=0
export HF_HUB_DISABLE_PROGRESS_BARS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python3 -m pip install -q flash-linear-attention datasets tiktoken einops scipy
python3 -m pip freeze > pilot/packages.txt
python3 -u -m rung2_gpu.run_tier_b --root pilot --pilot
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file",required=True)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--minutes",type=int)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--replication",action="store_true",help="Third feedback pair, max 120 minutes at $0.90/h")
    mode.add_argument("--continuation",action="store_true",help="Resume verified pilot prefixes with a $6 total cap")
    mode.add_argument("--option-b",action="store_true",help="CUDA decode bench + 3-seed/nonnegative 200M study ($6 cap)")
    args = parser.parse_args()
    ceiling = 120 if args.replication else (374 if args.continuation else (400 if args.option_b else 112))
    if args.minutes is None:
        args.minutes = ceiling
    if not 5<=args.minutes<=ceiling:
        parser.error("Outside the allowed rental duration")
    key = rp._load_key(args.key_file)
    root = args.root
    root.mkdir(exist_ok=False, parents=True)
    reserve=950_000_000 if args.replication else (6_050_000_000 if args.continuation else (2_500_000_000 if args.option_b else 8_500_000_000))
    if shutil.disk_usage(root).free < reserve:
        raise RuntimeError("Insufficient free space for artifacts")
    with tarfile.open(root/"source.tgz","w:gz") as archive:
        for folder in ("bench","rung1","rung15","rung2_gpu"):
            for src in Path(folder).rglob("*.py"):
                if "runs" not in src.parts:
                    archive.add(src)
        archive.add("anchor_kda.py")
        if args.replication:
            from rung2_gpu import secure_replica as extension
            extension.preflight(archive)
        elif args.continuation:
            from rung2_gpu import secure_continuation as extension
            extension.preflight(archive)
        elif args.option_b:
            from rung2_gpu import secure_option_b as extension
            extension.preflight(archive)
    (root/"start.sh").write_text(extension.START if (args.continuation or args.replication or args.option_b) else START)
    name = "anchor-pilot-"+uuid.uuid4().hex[:10]
    public = Path("~/.ssh/id_ed25519.pub").expanduser().read_text().strip()
    start = time.time()
    deadline = start + args.minutes*60 - 90
    stop = dt.datetime.fromtimestamp(start+args.minutes*60,dt.timezone.utc).isoformat(timespec="seconds")
    body = dict(name=name, cloud="SECURE",gpu=dict(id="NVIDIA GeForce RTX 4090",count=1,minCudaVersion="12.8"),
                image=rp.BLACKWELL_IMAGE, disk=40, ports=["22/tcp"],env={"PUBLIC_KEY":public},stopAt=stop)
    def remaining(limit):
        if time.time() >= deadline:
            raise TimeoutError("Pilot time cap")
        return min(limit, deadline-time.time())
    def cancel(*args):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,cancel)
    pod_id = None
    hourly = None
    try:
        pod = rp._api("POST","/pods",key,body)
        pod = pod.get("pod",pod)
        pod_id = pod["id"]
        hourly = float(pod["cost"])
        meta = dict(id=pod_id,name=name,cloud=pod["cloud"],hourly=hourly,start=start,stop=pod.get("stopAt"))
        (root/"pod.json").write_text(json.dumps(meta))
        print("Cloud, rate, automatic stop",meta["cloud"],hourly,meta["stop"],flush=True)
        if not (0 < hourly <= (.90 if (args.continuation or args.replication or args.option_b) else .95) and pod["cloud"]=="SECURE" and pod.get("stopAt")):
            raise RuntimeError("Price, cloud or stop time rejected")
        ip, port = rp.wait_for_ssh(key,pod_id,timeout_s=260)
        ssh=["ssh","-o","StrictHostKeyChecking=accept-new","-o",f"UserKnownHostsFile={root}/known_hosts",
             "-o","ConnectTimeout=12","-o","BatchMode=yes","-o","ServerAliveInterval=20","-o","ServerAliveCountMax=3",
             "-p",str(port),f"root@{ip}"]
        (root/"ssh.json").write_text(json.dumps(ssh))
        def remote(cmd,limit=35,**kwargs):
            return subprocess.run(ssh+[cmd],check=True,timeout=remaining(limit),**kwargs)
        def output(cmd,limit=35):
            return remote(cmd,limit,stdout=subprocess.PIPE,text=True).stdout.strip()
        for attempt in range(6):
            time.sleep(5)
            try:
                rp._preflight_cuda_check(ssh,ip)
                break
            except rp.ZombieHostError:
                if attempt==5:
                    raise
        with (root/"source.tgz").open("rb") as src:
            remote(f"mkdir -p {REMOTE}/pilot && cd {REMOTE} && tar xzf -",stdin=src)
        with (root/"start.sh").open("rb") as src:
            remote(f"cd {REMOTE} && cat > start.sh",stdin=src)
        if args.replication:
            extension.supervise(root,remote,output,remaining,start,hourly,deadline)
            return
        if args.continuation or args.option_b:
            remote(f"cd {REMOTE} && (nohup bash -c 'bash start.sh {int(deadline)} > train.log 2>&1; echo $? > exit_code' </dev/null >/dev/null 2>&1 &)")
            extension.supervise(root,remote,output,remaining,start,hourly,deadline)
            return
        remote(f"cd {REMOTE} && (nohup bash -c 'bash start.sh > train.log 2>&1; echo $? > exit_code' </dev/null >/dev/null 2>&1 &)")
        checked = {}
        def transfer(rel):
            if rel in checked:
                return
            path = root / rel
            path.parent.mkdir(exist_ok=True,parents=True)
            file = f"{REMOTE}/pilot/{rel}"
            digest = output(f"sha256sum {file}",120).split()[0]
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as stream:
                remote(f"cat {file}",1200,stdout=stream)
            with tmp.open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                    raise ValueError(f"Bad transfer {rel}")
            tmp.replace(path)
            checked[rel] = digest
            (root/"verified.json").write_text(json.dumps(checked,indent=2))
            print("Verified",rel,flush=True)
        last = ""
        errors = 0
        while True:
            try:
                summary = output(f"cd {REMOTE} && tail -n 1800 train.log")
                (root/"train.log").write_text(summary)
                line = summary.splitlines()[-1] if summary else ""
                if line != last:
                    print(round((time.time()-start)*hourly/3600,3),line[:420],flush=True)
                    last = line
                state = output(f"cd {REMOTE} && (cat exit_code 2>/dev/null || echo busy) && find pilot -name resume.pt")
                status,*files = state.splitlines()
                done = [tag for tag in TAGS if f"pilot/{tag}/resume.pt" in files]
                # Prioritize the small per-document scores and training logs.
                if done or status!="busy":
                    with (root/"metrics.tar").open("wb") as out:
                        remote(f"cd {REMOTE}/pilot && find . -type f \\( -name '*.json*' -o -name 'packages.txt' \\) -print0 | tar --null -T - -cf -",stdout=out)
                    with tarfile.open(root/"metrics.tar") as arch:
                        arch.extractall(root, filter="data")
                for tag in done:
                    transfer(tag+"/resume.pt")
                if status!="busy" and status!="0":
                    raise RuntimeError("Training exited with "+status)
                if '"[Data] Done' in summary or '[Data] Done in' in summary or done:
                    for part in ("val_code.bin","val_eng.bin","train.bin"):
                        transfer("data/"+part)
                if status=="0" and len(done)==8:
                    break
                if status=="0":
                    raise RuntimeError("Incomplete checkpoint set")
                errors = 0
                time.sleep(remaining(25))
            except (subprocess.SubprocessError, OSError) as exc:
                errors += 1
                if errors>4 or time.time()>=deadline:
                    raise
                print("Retry",type(exc).__name__,flush=True)
                time.sleep(5)
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        for i in range(6):
            try:
                if pod_id is None:
                    pod_id=next((x["id"] for x in rp.list_pods(key) if x["name"]==name),None)
                if pod_id:
                    rp.terminate_pod(key,pod_id)
                time.sleep(2)
                if not any(x["name"]==name for x in rp.list_pods(key)):
                    elapsed=time.time()-start
                    cost=elapsed*hourly/3600 if hourly else 0
                    (root/"cleanup.json").write_text(json.dumps(dict(elapsed_s=elapsed,estimated_usd=cost,absent=True)))
                    print("Confirmed absent. Estimated compute USD",round(cost,4),flush=True)
                    break
            except Exception as exc:
                print("Cleanup retry",type(exc).__name__,flush=True)
            time.sleep(3)
        else:
            raise RuntimeError("Unable to confirm removal")


if __name__=="__main__":
    main()
