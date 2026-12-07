#!/usr/bin/env bash
# Single-GPU launcher for Experiment 1 (delayed Q-filter on FetchPush-v2).
# Defaults to --max-concurrent 4 independent serial (num_envs=1) workers on one GPU.
# Respects LAB_GPU_INDEX if set (selecting one GPU and matching EGL device);
# otherwise uses the single GPU configured in .env.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
gpu_override="${LAB_GPU_INDEX:-}"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"

if [[ -n "$gpu_override" ]]; then
  gpu_uuid="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$gpu_override" '$1==i{print $2}')"
  if [[ -z "$gpu_uuid" ]]; then
    echo "No physical GPU with index $gpu_override" >&2
    exit 2
  fi
  export SPRED_GPU_UUID="$gpu_uuid"
  export CUDA_VISIBLE_DEVICES="$gpu_uuid"
  export MUJOCO_EGL_DEVICE_ID="$gpu_override"
fi

export SPRED_TORCH_THREADS=1
mkdir -p "$WANDB_DIR"
exec "$SPRED_ENV_PREFIX/bin/python" experiments/exp1_delayed_qfilter.py "$@"
