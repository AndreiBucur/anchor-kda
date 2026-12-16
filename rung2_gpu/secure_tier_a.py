"""One NVIDIA Secure Cloud evaluation. Only code, held-out data and five verified checkpoints leave the Mac."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from paper.tier_a_causal_suite import HOLDOUT_CACHE, REPO_ROOT, VERIFIED_CKPTS
from rung2_gpu import runpod_launch as rp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--gpu", choices=["4090", "5090"], default="4090")
    args = parser.parse_args()
    if Path.cwd() != REPO_ROOT:
        raise SystemExit("Run from project root")
    output = Path("rung2_gpu/runs/tier_a_cuda.json")
    if output.exists():
        raise FileExistsError(output)
    required = [HOLDOUT_CACHE, HOLDOUT_CACHE.with_name("tier_a_lambada.json")]
    if len(json.loads(required[1].read_text())) != 5153:
        raise ValueError("Incomplete LAMBADA split")
    data = json.loads(HOLDOUT_CACHE.read_text())
    for domain in ("code", "eng"):
        assert len(data[domain + "_spans"]) >= 20 and len(data[domain + "_cal"]) >= 6
    for path, digest in VERIFIED_CKPTS.values():
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(digest):
            raise ValueError(f"Incorrect checkpoint: {path.name}")
        required.append(path)
    key = rp._load_key(args.key_file)
    before = {pod["id"] for pod in rp.list_pods(key)}
    with tempfile.TemporaryDirectory() as tmp:
        for folder in ("bench", "rung1", "rung15", "rung2_gpu", "paper"):
            for src in Path(folder).rglob("*.py"):
                dst = Path(tmp) / src
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        shutil.copyfile("anchor_kda.py", Path(tmp) / "anchor_kda.py")
        command = (
            "cd /workspace/repo && mkdir -p rung2_gpu/runs && "
            "python3 -m pip install -q scipy tiktoken einops && "
            "python3 -u -m paper.tier_a_causal_suite --device cuda "
            f"--out-json {output}"
        )
        rc = rp.run_remote(
            key=key, gpu_id=f"NVIDIA GeForce RTX {args.gpu}", cloud_type="SECURE",
            image=rp.BLACKWELL_IMAGE, disk_gb=30, pub_key_path="~/.ssh/id_ed25519.pub",
            max_budget_usd=2., max_hourly_usd=.95, sync_dir=tmp, remote_cmd=command,
            upload_files=[str(p.relative_to(REPO_ROOT)) for p in required], pull_files=[str(output)],
        )
    print("New pod IDs still present after cleanup:", {p["id"] for p in rp.list_pods(key)} - before)
    if rc or not output.exists():
        raise SystemExit(rc or 1)
    payload = json.loads(output.read_text())
    assert payload["device"] == "cuda" and len(payload["a2_a4_a5"]["models"]) == 3
    assert payload["a6_lambada"]["n_items"] == 5153 and len(payload["a6_lambada"]["pairs"]) == 2


if __name__ == "__main__":
    main()
