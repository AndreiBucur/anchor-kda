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

NEXUS7_VARIANT="${NEXUS7_VARIANT:-clean}"
TOKENS_PER_MODEL="${TOKENS_PER_MODEL:-1000000000}"
HOURLY_USD="${HOURLY_USD:-0.89}"

# Auto-pick microbatch size for 24GB (RTX 4090: bs=8 x ga=4) vs 32GB+ (RTX 5090: bs=16 x ga=2) -> identical 32,768 tok/step
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${VRAM_MB:-24000}" -ge 30000 ]; then
  BS=16
  GA=2
else
  BS=8
  GA=4
fi
echo "[Stage3 Setup] VRAM=${VRAM_MB}MiB -> bs=${BS} grad_accum=${GA} (32,768 tok/step) | variant=${NEXUS7_VARIANT} | tokens=${TOKENS_PER_MODEL}"

python3 -u rung2_gpu/run_stage3_chinchilla.py \
  --preset 50m \
  --nexus7-variant "$NEXUS7_VARIANT" \
  --tokens-per-model "$TOKENS_PER_MODEL" \
  --bs "$BS" \
  --grad-accum "$GA" \
  --seq-len 1024 \
  --hourly-usd "$HOURLY_USD" \
  --eval-target-tokens 262144 \
  --niah-cases 90 \
  --swap-cases 64 \
  --s3-probe-steps 150 \
  --s3-eval-n 256 \
  --public-bench-n 500
