#!/usr/bin/env bash
# Single-GPU launcher for Experiment 2 without the 20% fixed demo dataset.
# Runs 8 arms x 5 seeds = 40 serial (num_envs=1) runs, defaulting to --max-concurrent 8 on one GPU.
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

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SPRED_TORCH_THREADS=1
export MUJOCO_GL=egl SPRED_DEVICE=cuda:0 WANDB_MODE=online
mkdir -p "$WANDB_DIR"
exec "$SPRED_ENV_PREFIX/bin/python" experiments/exp2_nodemo.py "$@"
