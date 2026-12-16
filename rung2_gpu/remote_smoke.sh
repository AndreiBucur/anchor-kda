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
print("TORCH27_CUDA_OK:", torch.cuda.is_available(), torch.__version__, torch.cuda.get_device_name(0), flush=True)
assert torch.cuda.is_available(), "CUDA FAILED AFTER TORCH 2.7.1 UPGRADE"
PY

pip install -q flash-linear-attention datasets tiktoken einops

python3 -u rung2_gpu/triton_ops.py
python3 -u rung2_gpu/train_cuda.py \
  --arch nexus5_kda --preset 50m --steps 12 --bs 8 --grad-accum 1 --seq-len 1024 \
  --eval-every 12 --save-every 999 --require-triton --triton-selftest \
  --out-dir /tmp/smoke_kda

echo "SMOKE_TEST_100_PERCENT_PASSED"
