#!/usr/bin/env bash
# Detached GPU-1 collection/training or GPU-hidden CPU rendering/replay.
# Usage: bash scripts/run_exp6_trajectory_video.sh {collect|collect-cpu|render|robot|train} RUN_NAME [python arguments]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/.env"
PY="${MANISKILL_PYTHON:?set MANISKILL_PYTHON in .env}"
GPU1="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"

worker=false
if [[ "${1:-}" == _worker ]]; then
    worker=true
    shift
fi
mode="${1:?Expected collect, collect-cpu, render, robot or train}"
name="${2:?Expected a fresh RUN_NAME}"
shift 2
[[ "$mode" == collect || "$mode" == collect-cpu || "$mode" == render || "$mode" == robot || "$mode" == train ]] || { echo 'Expected collect, collect-cpu, render, robot or train' >&2; exit 2; }
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Use letters, digits, underscore or dash in RUN_NAME' >&2; exit 2; }
job="$ROOT/runs/exp6-n150-visualization/$name"
mkdir -p "$job"

if ! $worker; then
    # A name identifies a single job, so logs/status can never overwrite an active job.
    mkdir "$job/.${mode}_claimed" || { echo 'Job name already used for this mode; choose a fresh name' >&2; exit 1; }
    setsid nohup taskset -c 0-9 bash "$0" _worker "$mode" "$name" "$@" \
        > "$job/${mode}.log" 2>&1 < /dev/null &
    printf '%s\n' "$!" > "$job/${mode}.pid"
    echo "Detached PID $!; log: $job/${mode}.log; status: $job/${mode}.status"
    exit 0
fi

status="$job/${mode}.status"
note() { printf '[%s] %s\n' "$(TZ=Asia/Taipei date '+%F %T %Z')" "$*" | tee -a "$status"; }
trap 'code=$?; if ((code)); then note "FAILED exit=$code"; fi' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
if [[ "$mode" == robot ]]; then
    note 'START actual robot scene GPUs=hidden CPU=0-9 Vulkan=lavapipe'
    "$PY" experiments/exp6_robot_video.py "$@"
    note 'DONE'
    exit 0
fi
if [[ "$mode" == render ]]; then
    note 'START render GPUs=hidden CPU=0-9'
    "$PY" experiments/exp6_trajectory_video.py render "$@"
    note 'DONE'
    exit 0
fi
note 'CPU_TESTS'
"$PY" -m pytest -q experiments/test_exp6_trajectory_video.py experiments/test_exp6_sac_lqbc.py

if [[ "$mode" == collect-cpu ]]; then
    note 'START collect-cpu GPUs=hidden CPU=0-9'
    "$PY" experiments/exp6_trajectory_video.py collect --out-dir "$job/raw" "$@" --device cpu
    note 'DONE'
    exit 0
fi

# No automatic fallback to another physical GPU, even if .env names a different GPU 1.
idx="$(nvidia-smi -i "$GPU1" --query-gpu=index --format=csv,noheader | tr -d ' ')"
[[ "$idx" == 1 ]] || { note 'REFUSED: required GPU UUID is not physical GPU 1'; exit 1; }
processes="$(nvidia-smi -i "$GPU1" --query-compute-apps=pid --format=csv,noheader)"
slots=0
for pid in $processes; do
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    owner="$(ps -o uid= -p "$pid" | tr -d ' ')"
    [[ "$owner" == "$(id -u)" ]] || { note "REFUSED: GPU 1 occupied by another user (PID $pid)"; exit 1; }
    slots=$((slots + 1))
done
(( slots < 3 )) || { note 'REFUSED: all three GPU-1 slots occupied; retry with a fresh name after a slot frees'; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU1" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
export MANISKILL_RENDER_BACKEND=cpu
note "START $mode GPU=$GPU1 CPU=0-9"
if [[ "$mode" == train ]]; then
    [[ ! -e "$job/train/run.json" ]] || { note 'REFUSED: training output already exists'; exit 1; }
    "$PY" experiments/exp6_sac_lqbc.py --arm soft_lqbc --teacher-tag n150 \
        --teacher teachers/exp5_demo_count/stackcube_n150.pt --seed 0 \
        --temperature 0.3 --lambda2 1.0 --max-steps 3000000 \
        --save-at-steps 1000000 1500000 2000000 3000000 \
        --wandb-group exp6-n150-trajectory-rerun --out-dir "$job/train" "$@"
else
    "$PY" experiments/exp6_trajectory_video.py collect --out-dir "$job/raw" "$@"
fi
note 'DONE'
