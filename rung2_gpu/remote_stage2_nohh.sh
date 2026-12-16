#!/usr/bin/env bash
set -euo pipefail

cd /workspace/repo
export PYTHONPATH=/workspace/repo
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

python3 - <<'PY'
import torch
print("BASE_CUDA_OK:", torch.cuda.is_available(), torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE", flush=True)
assert torch.cuda.is_available(), "BASE CUDA NOT AVAILABLE"
PY

NEED_UPGRADE=0
python3 - <<'PY' || NEED_UPGRADE=1
import sys, torch
major, minor = (int(x) for x in torch.__version__.split(".")[:2])
sys.exit(0 if (major, minor) >= (2, 7) else 1)
PY

if [ "$NEED_UPGRADE" -eq 1 ]; then
  echo "[Setup] Upgrading torch -> 2.7.1+cu126 for flash-linear-attention..."
  pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
fi

python3 - <<'PY'
import torch
print("CUDA_OK:", torch.cuda.is_available(), torch.__version__, torch.cuda.get_device_name(0), flush=True)
assert torch.cuda.is_available(), "CUDA FAILED AFTER TORCH UPGRADE"
PY

pip install -q flash-linear-attention datasets tiktoken einops

python3 -u rung2_gpu/run_stage2_ablation.py \
  --preset 50m \
  --tokens-per-model 40000000 \
  --bs 8 \
  --grad-accum 4 \
  --seq-len 1024 \
  --eval-target-tokens 262144 \
  --niah-cases 12 \
  --s3-probe-steps 120 \
  --skip-peer-smoke \
  --only 08_nexus7_nohh \
  --out-json rung2_gpu/stage2_nohh_results.json
