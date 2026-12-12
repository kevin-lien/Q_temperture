#!/usr/bin/env bash
# FetchPickAndPlace SPReD-E teacher (roadmap/roadmap_ibrl_compare_harder.md C1, steps H-S4/H-S5).
# Trains ONLY on GPU 1 (CLAUDE.md); snapshot evaluation and picking run on the CPU.
#
#   scripts/train_pickandplace_teacher.sh smoke          # 20k steps + snapshot + 10-episode CPU eval (minutes)
#   scripts/train_pickandplace_teacher.sh full [NAME]    # 1M steps, snapshot every 50k, then 100-episode CPU eval
#   scripts/train_pickandplace_teacher.sh eval [NAME]    # CPU: (re)evaluate NAME's snapshots, 100 episodes each
#   scripts/train_pickandplace_teacher.sh pick [NAME]    # CPU: ~50% -> teachers/pickandplace_medium.npz,
#                                                        #      ~20% -> teachers/pickandplace_weak.npz
# NAME defaults to pickandplace-teacher-01 (under /tmp2/kevinlien/Q_temperture/artifacts).
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GPU1_UUID="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
lab_gpu_index_env="${LAB_GPU_INDEX:-}"   # read before .env

mode="${1:-}"; name="${2:-pickandplace-teacher-01}"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
PY="$SPRED_ENV_PREFIX/bin/python"
CONFIG=configs/fetchpickandplace.yaml
export SPRED_OUTPUT_ROOT="/tmp2/kevinlien/Q_temperture/artifacts"
run_dir="$SPRED_OUTPUT_ROOT/$name"

evaluate() {  # CPU only (scripts/eval_teachers.sh hides the GPU)
  local dir="$1" episodes="$2"
  compgen -G "$dir/snapshots/*.npz" > /dev/null || { echo "No snapshots in $dir/snapshots" >&2; exit 2; }
  bash scripts/eval_teachers.sh --config "$CONFIG" --episodes "$episodes" --out "$dir/teacher-eval.json" "$dir"/snapshots/*.npz
}

case "$mode" in
  eval) evaluate "$run_dir" 100; exit 0 ;;
  pick) shift $(( $# >= 2 ? 2 : $# ))
        CUDA_VISIBLE_DEVICES="" exec "$PY" experiments/pick_teacher.py --eval "$run_dir/teacher-eval.json" "$@" ;;
  smoke|full) ;;
  *) echo "usage: $0 {smoke|full|eval|pick} [NAME]" >&2; exit 2 ;;
esac

if [[ "${SPRED_GPU_UUID:-}" != "$GPU1_UUID" ]]; then
  echo "Refusing: SPRED_GPU_UUID must be GPU 1 ($GPU1_UUID), got '${SPRED_GPU_UUID:-}'." >&2
  exit 2
fi
if [[ -n "$lab_gpu_index_env" && "$lab_gpu_index_env" != "1" ]]; then
  echo "Refusing: LAB_GPU_INDEX=$lab_gpu_index_env; only GPU 1 may be used." >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$GPU1_UUID" SPRED_GPU_UUID="$GPU1_UUID" MUJOCO_EGL_DEVICE_ID=1 SPRED_DEVICE=cuda:0
export MUJOCO_GL=egl
export WANDB_MODE="${PICKANDPLACE_WANDB_MODE:-offline}"
if [[ "$WANDB_MODE" == "offline" ]]; then export SPRED_WANDB_OFFLINE=1; fi   # repro/logging.py opt-in
export WANDB_PROJECT="${PICKANDPLACE_WANDB_PROJECT:-pickandplace-teacher}"
export WANDB_DIR="$SPRED_OUTPUT_ROOT/wandb"
mkdir -p "$WANDB_DIR"

if [[ "$mode" == smoke ]]; then
  run_dir="$SPRED_OUTPUT_ROOT/smoke-pickandplace-teacher-$(date +%m%d-%H%M%S)"
  SPRED_SNAPSHOT_EVERY=10000 "$PY" -m repro.train_teacher --config "$CONFIG" --stage short --directory "$run_dir" --share-gpu
  evaluate "$run_dir" 10
  echo "SMOKE OK: $run_dir"
else
  [[ ! -e "$run_dir" ]] || { echo "Refusing: $run_dir exists (pick another NAME)." >&2; exit 2; }
  SPRED_SNAPSHOT_EVERY=50000 "$PY" -m repro.train_teacher --config "$CONFIG" --stage pilot --directory "$run_dir" --share-gpu
  evaluate "$run_dir" 100
  echo "Next (CPU): scripts/train_pickandplace_teacher.sh pick $name"
fi
