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

python3 -u rung2_gpu/run_stage5_qwen_anchor.py \
  --preset 50m \
  --tokens 1000000000 \
  --bs 8 \
  --grad-accum 4 \
  --seq-len 1024 \
  --seed 42 \
  --muon-lr 1.5e-2 \
  --adam-lr 2.0e-3 \
  --hourly-usd 0.89 \
  --eval-target-tokens 262144 \
  --niah-cases 90 \
  --swap-cases 64 \
  --s3-probe-steps 150 \
  --s3-eval-n 256 \
  --public-bench-n 500
