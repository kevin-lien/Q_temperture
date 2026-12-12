#!/usr/bin/env bash
# Fetch tasks: E1 vs IBRL hard/soft (roadmap/roadmap_ibrl_compare.md Part B, roadmap_ibrl_compare_harder.md).
# Runs ONLY on GPU 1. Arms and workers come from experiments/exp3_adaptive.py (default arms E1, IH, IS),
# so E1 runs exactly the Exp 3 command. The teacher picks the task, the run root and the results folder:
#   teachers/medium.npz              FetchPush, 54%    -> fetchpush-ibrl-compare        (Part B)
#   teachers/weak.npz                FetchPush, 18%    -> fetchpush-ibrl-compare-weak   (C2)
#   teachers/pickandplace_medium.npz FetchPickAndPlace -> pickandplace-ibrl-compare     (C1)
#
#   scripts/run_fetchpush_ibrl_compare.sh test                 # CPU tests (GPU hidden)
#   scripts/run_fetchpush_ibrl_compare.sh --validate-only      # list the runs
#   scripts/run_fetchpush_ibrl_compare.sh --stage short --run-root <dir>   # smoke: 20k steps
#   scripts/run_fetchpush_ibrl_compare.sh                      # seed 0, 500k steps, 3 at once
#   scripts/run_fetchpush_ibrl_compare.sh --teacher teachers/weak.npz --seeds 0,1,2 --max-concurrent 6   # C2
#   scripts/run_fetchpush_ibrl_compare.sh --arms IHB,ISB --seeds 0,1,2 --max-concurrent 6   # C3 (needs E1 s0-2)
#   scripts/run_fetchpush_ibrl_compare.sh results [--teacher <npz>] [--seeds 0,1,2]
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GPU1_UUID="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
lab_gpu_index_env="${LAB_GPU_INDEX:-}"   # read before .env, as scripts/run_exp3.sh does

set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
PY="$SPRED_ENV_PREFIX/bin/python"

if [[ "${1:-}" == "test" ]]; then
  shift
  CUDA_VISIBLE_DEVICES="" SPRED_DEVICE=cpu exec "$PY" experiments/test_fetchpush_ibrl.py "$@"
fi
sub=""
if [[ "${1:-}" == "results" ]]; then sub=results; shift; fi

# --teacher picks the task; everything else passes through.
teacher="teachers/medium.npz"
args=()
while (( $# )); do
  case "$1" in
    --teacher) teacher="${2:?--teacher needs a value}"; shift 2 ;;
    --teacher=*) teacher="${1#--teacher=}"; shift ;;
    *) args+=("$1"); shift ;;
  esac
done
case "$(basename "$teacher" .npz)" in
  medium) root_name=fetchpush-ibrl-compare; out_name=fetchpush; steps=500000; reference=exp3-medium
          title="FetchPush, medium teacher (54%)"; project=fetchpush-ibrl-compare ;;
  weak) root_name=fetchpush-ibrl-compare-weak; out_name=fetchpush_weak; steps=500000; reference=none
        title="FetchPush, weak teacher (18%)"; project=fetchpush-ibrl-compare ;;
  pickandplace_medium) root_name=pickandplace-ibrl-compare; out_name=pickandplace; steps=1000000; reference=none
                       title="FetchPickAndPlace, medium teacher"; project=pickandplace-ibrl-compare ;;
  *) echo "Unknown teacher '$teacher' (medium, weak or pickandplace_medium)." >&2; exit 2 ;;
esac
OUT_DEFAULT="${FETCHPUSH_IBRL_ROOT:-/tmp2/kevinlien/Q_temperture/artifacts/$root_name}"

if [[ "$sub" == "results" ]]; then
  have_root=0; have_out=0
  for a in "${args[@]}"; do
    case "$a" in --root) have_root=1 ;; --out) have_out=1 ;; esac
  done
  (( have_root )) || args+=(--root "$OUT_DEFAULT")
  (( have_out )) || args+=(--out "assets/ibrl_compare/$out_name")
  CUDA_VISIBLE_DEVICES="" exec "$PY" experiments/fetchpush_ibrl_compare_results.py \
    --steps "$steps" --reference "$reference" --title "$title" "${args[@]}"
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
export WANDB_PROJECT="${FETCHPUSH_WANDB_PROJECT:-$project}"
export SPRED_OUTPUT_ROOT="/tmp2/kevinlien/Q_temperture/artifacts"
export WANDB_DIR="$SPRED_OUTPUT_ROOT/wandb"
mkdir -p "$WANDB_DIR"

have_arms=0; have_root=0; have_seeds=0; have_conc=0
for a in "${args[@]}"; do
  case "$a" in
    --arms|--batch) have_arms=1 ;;
    --run-root) have_root=1 ;;
    --seeds) have_seeds=1 ;;
    --max-concurrent) have_conc=1 ;;
  esac
done
(( have_arms )) || args+=(--arms E1,IH,IS)
(( have_root )) || args+=(--run-root "$OUT_DEFAULT")
(( have_seeds )) || args+=(--seeds 0)
(( have_conc )) || args+=(--max-concurrent 3)
exec "$PY" experiments/exp3_adaptive.py --teacher "$teacher" --allow-busy-gpu "${args[@]}"
