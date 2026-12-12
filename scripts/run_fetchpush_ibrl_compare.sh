#!/usr/bin/env bash
# FetchPush: Exp 3 E1 reproduction + IBRL hard/soft (roadmap/roadmap_ibrl_compare.md Part B).
# Runs ONLY on GPU 1. Arms and workers come from experiments/exp3_adaptive.py (batch 5: E1, IH, IS),
# so E1 runs exactly the Exp 3 command.
#
#   scripts/run_fetchpush_ibrl_compare.sh test                 # CPU tests (GPU hidden)
#   scripts/run_fetchpush_ibrl_compare.sh --validate-only      # list the runs
#   scripts/run_fetchpush_ibrl_compare.sh --stage short --run-root <dir>   # smoke: 20k steps
#   scripts/run_fetchpush_ibrl_compare.sh                      # seed 0, 500k steps, 3 at once
#   scripts/run_fetchpush_ibrl_compare.sh results [--root <dir>] [--out <dir>]
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GPU1_UUID="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
lab_gpu_index_env="${LAB_GPU_INDEX:-}"   # read before .env, as scripts/run_exp3.sh does

set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
PY="$SPRED_ENV_PREFIX/bin/python"
OUT_DEFAULT="${FETCHPUSH_IBRL_ROOT:-/tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare}"

if [[ "${1:-}" == "test" ]]; then
  shift
  CUDA_VISIBLE_DEVICES="" SPRED_DEVICE=cpu exec "$PY" experiments/test_fetchpush_ibrl.py "$@"
fi
if [[ "${1:-}" == "results" ]]; then
  shift
  CUDA_VISIBLE_DEVICES="" exec "$PY" experiments/fetchpush_ibrl_compare_results.py --root "$OUT_DEFAULT" "$@"
fi

if [[ "${SPRED_GPU_UUID:-}" != "$GPU1_UUID" ]]; then
  echo "Refusing: SPRED_GPU_UUID must be GPU 1 ($GPU1_UUID), got '${SPRED_GPU_UUID:-}'." >&2
  exit 2
fi
if [[ -n "$lab_gpu_index_env" && "$lab_gpu_index_env" != "1" ]]; then
  echo "Refusing: LAB_GPU_INDEX=$lab_gpu_index_env; only GPU 1 may be used." >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="$GPU1_UUID" MUJOCO_EGL_DEVICE_ID=1 SPRED_DEVICE=cuda:0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SPRED_TORCH_THREADS=1
export MUJOCO_GL=egl
# W&B offline unless asked otherwise (.env has WANDB_MODE=online for other experiments).
export WANDB_MODE="${FETCHPUSH_WANDB_MODE:-offline}"
if [[ "$WANDB_MODE" == "offline" ]]; then export SPRED_WANDB_OFFLINE=1; fi   # repro/logging.py opt-in
export WANDB_PROJECT="${FETCHPUSH_WANDB_PROJECT:-fetchpush-ibrl-compare}"
export SPRED_OUTPUT_ROOT="/tmp2/kevinlien/Q_temperture/artifacts"
export WANDB_DIR="$SPRED_OUTPUT_ROOT/wandb"
mkdir -p "$WANDB_DIR"

args=("$@")
have_arms=0; have_root=0; have_seeds=0; have_conc=0
for a in "${args[@]}"; do
  case "$a" in
    --arms|--batch) have_arms=1 ;;
    --run-root) have_root=1 ;;
    --seeds) have_seeds=1 ;;
    --max-concurrent) have_conc=1 ;;
  esac
done
(( have_arms )) || args+=(--batch 5)
(( have_root )) || args+=(--run-root "$OUT_DEFAULT")
(( have_seeds )) || args+=(--seeds 0)
(( have_conc )) || args+=(--max-concurrent 3)
exec "$PY" experiments/exp3_adaptive.py --teacher teachers/medium.npz --allow-busy-gpu "${args[@]}"
