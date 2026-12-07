#!/usr/bin/env bash
# Run several methods AT THE SAME TIME on one physical GPU (interface/short/pilot only).
#   bash scripts/train_concurrent.sh --gpu 0 --config configs/fetchpush.yaml --stage pilot \
#        --method all --run-root artifacts/s3/concurrent-gpu0-01 --video
# Everything after --gpu INDEX is passed to repro.launch_concurrent (see --help there).
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" != "--gpu" || -z "${2:-}" ]]; then
  echo "usage: $0 --gpu INDEX --config CONFIG --stage {interface,short,pilot} --run-root DIR [--method all|m1,m2] ..." >&2
  exit 2
fi
gpu_index="$2"; shift 2
project_override="${WANDB_PROJECT:-}"   # WANDB_PROJECT=... in front of the command beats .env
set -a
source "$repo_root/.env"
set +a
if [[ -n "$project_override" ]]; then export WANDB_PROJECT="$project_override"; fi
cd "$SPRED_REPO_ROOT"
gpu_uuid="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$gpu_index" '$1==i{print $2}')"
if [[ -z "$gpu_uuid" ]]; then echo "No physical GPU with index $gpu_index" >&2; exit 2; fi
# The EGL index is checked again against the verified UUID table in repro/runtime.py.
export SPRED_GPU_UUID="$gpu_uuid"
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export MUJOCO_EGL_DEVICE_ID="$gpu_index"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
mkdir -p "$WANDB_DIR"
exec "$SPRED_ENV_PREFIX/bin/python" -m repro.launch_concurrent "$@"
