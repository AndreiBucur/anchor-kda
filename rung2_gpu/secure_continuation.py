"""Local transfer and monitoring for the 200M Secure Cloud continuation."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

from rung2_gpu.continuation import ORDER, digest

PILOT = Path("rung2_gpu/runs/pilot40")
HOLD = Path("rung2_gpu/runs/hold200")
REMOTE = "/workspace/repo"
START = """set -e
cd /workspace/repo
export PYTHONPATH=$PWD
export PYTHONHASHSEED=0
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python3 -m pip install -q flash-linear-attention==0.6.1 fla-core==0.6.1 transformers==5.27.1 datasets==5.2.0 tiktoken==0.14.0 einops==0.8.2 scipy==1.17.1
python3 -m pip freeze > pilot/packages.txt
python3 -u -m rung2_gpu.continuation --root pilot --deadline "$1"
"""


def preflight(archive):
    if not shutil.which("zstd"):
        raise RuntimeError("Lossless compression required")
    verified = json.loads((PILOT/"verified.json").read_text())
    for name in ["data/train.bin"] + [f"{tag}/resume.pt" for tag in ORDER]:
        if digest(PILOT/name)!=verified[name]:
            raise RuntimeError("Pilot input changed: "+name)
    archive.add(PILOT/"verified.json","pilot/inputs/verified.json")
    for d in ("code","eng"):
        file = HOLD/f"{d}.npz"
        if digest(file)!=json.loads(file.with_suffix(".json").read_text())["sha256"]:
            raise RuntimeError("Holdout changed")
        for ext in (".npz",".json"):
            archive.add(file.with_suffix(ext),"pilot/hold/"+d+ext)


def supervise(root,remote,output,remaining,start,hourly,deadline):
    def upload():
        for rel in ["data/train.bin"]+[f"{tag}/resume.pt" for tag in ORDER]:
            dest=f"{REMOTE}/pilot/inputs/{rel}"
            for attempt in range(3):
                try:
                    with (PILOT/rel).open("rb") as src:
                        remote(f"mkdir -p {dest.rsplit('/',1)[0]} && cat > {dest}.tmp && mv {dest}.tmp {dest}",
                               2400,stdin=src)
                    break
                except subprocess.SubprocessError:
                    if attempt==2:
                        raise
            print("Sent",rel,flush=True)

    def metrics():
        with (root/"metrics.tar").open("wb") as out:
            remote(f"cd {REMOTE}/pilot && find . -type f \\( -name '*.json*' -o -name 'packages.txt' \\) -print0 | tar --null -T - -cf -",stdout=out)
        with tarfile.open(root/"metrics.tar") as arch:
            arch.extractall(root,filter="data")

    checked = {}
    def pull(tag):
        folder=root/"results"/tag
        if tag in checked or not (folder/"complete.json").exists():
            return
        expected=json.loads((folder/"complete.json").read_text())["sha256"]
        path=folder/"resume.pt.zst"
        tmp=path.with_suffix(".partial")
        if shutil.disk_usage(root).free < 1_600_000_000:
            raise RuntimeError("Local disk reserve reached")
        with subprocess.Popen(["zstd","-1","-q","-f","-o",str(tmp)],stdin=subprocess.PIPE) as compress:
            remote(f"cat {REMOTE}/pilot/results/{tag}/resume.pt",1400,stdout=compress.stdin)
            compress.stdin.close()
            if compress.wait(timeout=remaining(60)):
                raise RuntimeError("Compression failed")
        with subprocess.Popen(["zstd","-dc",str(tmp)],stdout=subprocess.PIPE) as proc:
            actual=hashlib.file_digest(proc.stdout,"sha256").hexdigest()
            if proc.wait(timeout=remaining(60)) or actual!=expected:
                raise RuntimeError("Checkpoint verification failed")
        tmp.replace(path)
        checked[tag]=expected
        (root/"verified.json").write_text(json.dumps(checked,indent=2))
        print("Verified",tag,flush=True)

    pool=ThreadPoolExecutor(1)
    sent=pool.submit(upload)
    failures=0
    try:
        while True:
            try:
                if sent.done():
                    sent.result()
                status=output(f"cd {REMOTE} && (cat exit_code 2>/dev/null || echo busy)")
                log=output(f"cd {REMOTE} && tail -n 1800 train.log")
                (root/"train.log").write_text(log)
                if log:
                    print(round((time.time()-start)*hourly/3600,3),log.splitlines()[-1][:160],flush=True)
                metrics()
                for tag in ORDER:
                    pull(tag)
                if status!="busy":
                    if status!="0" or len(checked)!=len(ORDER):
                        raise RuntimeError("Incomplete continuation, inspect training log")
                    return
                failures=0
                time.sleep(remaining(45))
            except subprocess.SubprocessError:
                failures+=1
                if failures>4:
                    raise
                time.sleep(remaining(5))
    finally:
        pool.shutdown(wait=False,cancel_futures=True)
