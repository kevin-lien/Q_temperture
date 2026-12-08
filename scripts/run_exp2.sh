#!/usr/bin/env bash
# Experiment 2 (live teacher executes some training steps).
#   bash scripts/run_exp2.sh smoke GPU                  # tests + 20k steps of arm C
#   bash scripts/run_exp2.sh MODE GPU SEED NAME [extra repro.run_exp2 options]
# MODE: learner | random | hard | soft | yoked. Teacher: $EXP2_TEACHER (default teachers/medium.npz).
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-}"; gpu="${2:-}"
[[ "$mode" =~ ^(smoke|learner|random|hard|soft|yoked)$ && "$gpu" =~ ^[0-9]+$ ]] || { sed -n 2,5p "$0" >&2; exit 2; }
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader | tr -d ' ')"
[[ "$uuid" == GPU-* ]] || { echo "No GPU with index $gpu" >&2; exit 2; }
export SPRED_GPU_UUID="$uuid" CUDA_VISIBLE_DEVICES="$uuid" MUJOCO_EGL_DEVICE_ID="$gpu"
export MUJOCO_GL=egl SPRED_DEVICE=cuda:0 WANDB_MODE=online WANDB_PROJECT="${EXP2_WANDB_PROJECT:-spred-exp2}"
mkdir -p "$WANDB_DIR"
python="$SPRED_ENV_PREFIX/bin/python"
teacher="${EXP2_TEACHER:-teachers/medium.npz}"
if [[ "$mode" == smoke ]]; then
  "$python" -m unittest repro.test_teacher repro.test_execution
  "$python" -m repro.run_exp2 --mode hard --teacher "$teacher" --seed 1000 --stage short \
    --directory "$SPRED_OUTPUT_ROOT/smoke-exp2-$(date +%m%d-%H%M%S)"
  echo "SMOKE OK"
else
  seed="${3:?seed}"; name="${4:?name}"; shift 4
  "$python" -m repro.run_exp2 --mode "$mode" --teacher "$teacher" --seed "$seed" \
    --directory "$SPRED_OUTPUT_ROOT/$name" "$@"
fi
