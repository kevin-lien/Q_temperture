#!/usr/bin/env bash
# Run once the GPU driver works again. Shows both GPUs, writes the chosen one into .env,
# checks that PyTorch sees it, then benchmarks the fast RLPD / AWAC-r update paths.
# Usage: bash scripts/gpu_ready.sh [GPU_INDEX]   (default 0; pick a GPU nobody is using)
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
index="${1:-0}"

nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv
uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$index" | tr -d ' ')"
[[ "$uuid" == GPU-* ]] || { echo "Could not read the UUID of GPU $index" >&2; exit 1; }

# MUJOCO_EGL_DEVICE_ID only matters for --video; EGL numbering can differ from nvidia-smi.
sed -i "s#^SPRED_GPU_UUID=.*#SPRED_GPU_UUID=${uuid}#" .env
sed -i "s#^MUJOCO_EGL_DEVICE_ID=.*#MUJOCO_EGL_DEVICE_ID=${index}#" .env
echo "--- .env now uses:"; grep -E "^(SPRED_GPU_UUID|MUJOCO_EGL_DEVICE_ID)=" .env

set -a; source .env; set +a
"$SPRED_ENV_PREFIX/bin/python" -c "import torch; assert torch.cuda.is_available(); print('PyTorch sees', torch.cuda.get_device_name(0))"
"$SPRED_ENV_PREFIX/bin/python" -m repro.bench_rlpd --device cuda:0 --method all
