#!/usr/bin/env bash
# exp_MC_oracle: Twin-branch Monte Carlo Oracle test of Q-filter discrimination (StackCube-v1, n200).
# GPU 1 ONLY.
#
# Usage:
#   scripts/run_exp_mc_oracle.sh test        # CPU unit tests (GPU hidden)
#   scripts/run_exp_mc_oracle.sh train       # 2 seeds x 2M steps Soft Q-BC on n200 saving full ckpts (GPU 1)
#   scripts/run_exp_mc_oracle.sh eval        # MC oracle rollouts + plotting on all 8 ckpts (GPU 1)
#   scripts/run_exp_mc_oracle.sh plot        # re-plot from saved eval JSONs (CPU)
#   scripts/run_exp_mc_oracle.sh all         # detached train -> eval -> plot pipeline (GPU 1)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

set -a
# shellcheck disable=SC1091
source "${ROOT}/.env"
set +a

GPU1_LAB1011="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
GPU1_3080="GPU-55c00979-9658-3e7c-daa9-8289ef5fe362"
GPU1_USER3080="GPU-47502714-7697-fd8b-5049-e1d212ef36a7"
case "${SPRED_GPU_UUID:-}" in
    "${GPU1_LAB1011}"|"${GPU1_3080}"|"${GPU1_USER3080}") ;;
    *)
        echo "Refusing: SPRED_GPU_UUID in .env must be a known GPU 1. Got '${SPRED_GPU_UUID:-}'." >&2
        exit 1
        ;;
esac

PY="${MANISKILL_PYTHON:?set MANISKILL_PYTHON in .env}"
RUN_ROOT="${ROOT}/runs/tmp2/exp_MC_oracle"
OUT_DIR="${ROOT}/results/exp_MC_oracle"
TEACHER="${ROOT}/teachers/exp5_demo_count/stackcube_n200.pt"
CKPT_STEPS="250000,500000,1000000,2000000"
[[ -f "${TEACHER}" ]] || { echo "Teacher not found: ${TEACHER}" >&2; exit 1; }
mkdir -p "${RUN_ROOT}"

cpu_env() {
    export CUDA_VISIBLE_DEVICES=""
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
}

gpu_env() {
    export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
    export LAB_GPU_INDEX=1
    export MUJOCO_EGL_DEVICE_ID=1
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
    export MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export WANDB_MODE="${MANISKILL_WANDB_MODE:-online}"
    export WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}"
    export WANDB_DIR="${RUN_ROOT}/wandb"
    export WANDB_SILENT=true
    mkdir -p "${WANDB_DIR}"
}

note() { echo "[$(date '+%F %T')] $*" | tee -a "${RUN_ROOT}/status"; }

gpu1_check() {
    local idx
    idx="$(nvidia-smi -i "${SPRED_GPU_UUID}" --query-gpu=index --format=csv,noheader | tr -d ' ')"
    [[ "${idx}" == "1" ]] || { note "ERROR: GPU UUID ${SPRED_GPU_UUID} is index ${idx}, not 1"; return 1; }
    local me pid owner
    me="$(id -un)"
    for pid in $(nvidia-smi -i "${SPRED_GPU_UUID}" --query-compute-apps=pid --format=csv,noheader | tr -d ' '); do
        [[ -n "${pid}" ]] || continue
        owner="$(ps -o user= -p "${pid}" 2>/dev/null | tr -d ' ' || true)"
        [[ -z "${owner}" || "${owner}" == "${me}" ]] || { note "ERROR: GPU 1 used by ${owner} pid ${pid}"; return 1; }
    done
}

cmd="${1:-}"
shift || true

case "${cmd}" in
    test)
        cpu_env
        exec "${PY}" -m pytest -q experiments/test_exp_mc_oracle.py experiments/test_exp6_sac_lqbc.py "$@"
        ;;

    train)
        gpu_env
        gpu1_check
        TRAIN_DIR="${RUN_ROOT}/train"
        mkdir -p "${TRAIN_DIR}"
        note "Starting exp_MC_oracle training: soft_lqbc n200 seeds (0,1), 2M steps, full ckpts (${CKPT_STEPS})"
        pids=()
        for s in 0 1; do
            out="${TRAIN_DIR}/soft_lqbc_n200_s${s}"
            mkdir -p "${out}"
            taskset -c 0-9 "${PY}" "${ROOT}/experiments/exp6_sac_lqbc.py" \
                --arm soft_lqbc \
                --teacher "${TEACHER}" \
                --teacher-tag n200 \
                --seed "${s}" \
                --max-steps 2000000 \
                --temperature 0.3 \
                --lambda2 1.0 \
                --save-full-ckpts "${CKPT_STEPS}" \
                --out-dir "${out}" \
                --wandb-group "exp_MC_oracle-n200" > "${out}/train.log" 2>&1 &
            pids+=($!)
            sleep 10
        done
        rc=0
        for p in "${pids[@]}"; do wait "${p}" || rc=1; done
        (( rc == 0 )) && note "exp_MC_oracle training COMPLETE (2/2 seeds)." || { note "exp_MC_oracle training FAILED (rc=${rc})."; exit "${rc}"; }
        ;;

    eval)
        gpu_env
        gpu1_check
        note "Starting exp_MC_oracle MC rollouts (8 checkpoints x 512 probe states)..."
        taskset -c 0-9 "${PY}" "${ROOT}/experiments/exp_mc_oracle.py" \
            --ckpt-root "${RUN_ROOT}/train" \
            --eval-dir "${RUN_ROOT}/eval" \
            --out-dir "${OUT_DIR}" \
            --teacher "${TEACHER}" \
            --seeds "0,1" \
            --steps "${CKPT_STEPS}" 2>&1 | tee -a "${RUN_ROOT}/eval.log"
        note "exp_MC_oracle COMPLETE."
        ;;

    plot)
        cpu_env
        exec "${PY}" "${ROOT}/experiments/exp_mc_oracle.py" \
            --eval-dir "${RUN_ROOT}/eval" \
            --out-dir "${OUT_DIR}" \
            --plot-only
        ;;

    _all)
        bash "${ROOT}/scripts/run_exp_mc_oracle.sh" train
        bash "${ROOT}/scripts/run_exp_mc_oracle.sh" eval
        ;;

    all)
        setsid nohup taskset -c 0-9 bash "${ROOT}/scripts/run_exp_mc_oracle.sh" _all \
            >> "${RUN_ROOT}/pipeline.log" 2>&1 </dev/null &
        echo "Started exp_MC_oracle detached pipeline pid=$! status=${RUN_ROOT}/status"
        ;;

    *)
        echo "Usage: $0 {test|train|eval|plot|all|_all}" >&2
        exit 1
        ;;
esac
