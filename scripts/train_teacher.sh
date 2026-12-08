#!/usr/bin/env bash
# Train SPReD-E once and keep a teacher snapshot every 50k steps.
#   bash scripts/train_teacher.sh smoke 0     # tests + 20k steps + snapshot check (a few minutes)
#   bash scripts/train_teacher.sh full 0      # 1M steps
# Second argument: GPU index from nvidia-smi. Optional third: output name (default teacher-01).
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-}"; gpu="${2:-}"; name="${3:-teacher-01}"
[[ "$mode" == smoke || "$mode" == full ]] && [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "usage: $0 {smoke|full} GPU_INDEX [NAME]" >&2; exit 2; }
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader | tr -d ' ')"
[[ "$uuid" == GPU-* ]] || { echo "No GPU with index $gpu" >&2; exit 2; }
export SPRED_GPU_UUID="$uuid" CUDA_VISIBLE_DEVICES="$uuid" MUJOCO_EGL_DEVICE_ID="$gpu"
export MUJOCO_GL=egl SPRED_DEVICE=cuda:0 WANDB_MODE=online
mkdir -p "$WANDB_DIR"
python="$SPRED_ENV_PREFIX/bin/python"
if [[ "$mode" == smoke ]]; then
  out="$SPRED_OUTPUT_ROOT/smoke-$(date +%m%d-%H%M%S)"
  "$python" -m unittest repro.test_teacher
  SPRED_SNAPSHOT_EVERY=10000 "$python" -m repro.train_teacher --config configs/fetchpush.yaml --stage short --directory "$out"
  bash scripts/eval_teachers.sh --config configs/fetchpush.yaml --episodes 10 --out "$out/teacher-eval.json" "$out"/snapshots/*.npz
  echo "SMOKE OK"
else
  SPRED_SNAPSHOT_EVERY=50000 "$python" -m repro.train_teacher --config configs/fetchpush.yaml --stage pilot --directory "$SPRED_OUTPUT_ROOT/$name"
fi
