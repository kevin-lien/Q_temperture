#!/usr/bin/env bash
# exp5 FetchPush (roadmap/exp5_bc_teacher_qfilter.md): BC teacher + expert demos preloaded into the replay.
# GPU 1 ONLY (lab-1011 or the 3080 Ti server; GPU 0 is never used). CPU pinned to cores 0-9.
#
#   scripts/exp5_fetch.sh test                         # CPU tests (GPU hidden)
#   scripts/exp5_fetch.sh plan --teacher bc50 [args]   # dry run: print the commands
#   scripts/exp5_fetch.sh run  --teacher bc50 [args]   # start detached; log runs/exp5-fetchpush/<teacher>.log
#   scripts/exp5_fetch.sh plot --teacher bc50 [--final] # figure + table (CPU; partial runs allowed without --final)
#
# args go to experiments/exp5_fetch.py: --arms e1,lqbc,ibrl_soft,jsrl_curriculum (+a0)  --seeds 0,1,2,3
#   --steps 1000000 (20000 for a smoke run)  --max-concurrent 10  --run-root DIR
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
# shellcheck disable=SC1091
source "${ROOT}/.env"
set +a
GPU1_LAB1011="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"   # lab-1011, RTX 4070 Ti
GPU1_3080="GPU-55c00979-9658-3e7c-daa9-8289ef5fe362"      # 3080 Ti server
cd "${ROOT}"
# This worktree's code and data, whatever SPRED_REPO_ROOT says in .env (the run manifest hashes this tree).
export SPRED_REPO_ROOT="${ROOT}" SPRED_DATA_ROOT="${ROOT}/Demonstrations"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SPRED_TORCH_THREADS=1
PY="${SPRED_ENV_PREFIX:?set SPRED_ENV_PREFIX in .env}/bin/python"
CPUS="${EXP5_CPUS:-0-9}"

cmd="${1:-}"; shift || true
case "${cmd}" in
    test)
        CUDA_VISIBLE_DEVICES="" SPRED_DEVICE=cpu exec taskset -c "${CPUS}" "${PY}" experiments/test_exp5_fetch.py "$@"
        ;;
    plot)
        CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg exec taskset -c "${CPUS}" "${PY}" experiments/exp5_fetch_results.py "$@"
        ;;
    plan|run)
        case "${SPRED_GPU_UUID:-}" in
            "${GPU1_LAB1011}"|"${GPU1_3080}") ;;
            *) echo "Refusing: SPRED_GPU_UUID in .env must be GPU 1 (${GPU1_LAB1011} or ${GPU1_3080})." >&2; exit 1 ;;
        esac
        if ! nvidia-smi -L | grep -q "${SPRED_GPU_UUID}"; then
            echo "Refusing: ${SPRED_GPU_UUID} is not on this machine (nvidia-smi -L)." >&2; exit 1
        fi
        # GPU 1 is physical index 1 on both machines (EGL device for MuJoCo; no videos are recorded).
        export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}" MUJOCO_EGL_DEVICE_ID=1 MUJOCO_GL=egl SPRED_DEVICE=cuda:0
        # Same W&B project as the other Fetch runs (.env); EXP5_WANDB_PROJECT overrides it. Run names start with "exp5 <teacher>".
        export WANDB_MODE=online WANDB_PROJECT="${EXP5_WANDB_PROJECT:-${WANDB_PROJECT:?set WANDB_PROJECT in .env}}"
        mkdir -p "${WANDB_DIR:?set WANDB_DIR in .env}" "${ROOT}/runs/exp5-fetchpush"
        if [[ "${cmd}" == plan ]]; then
            exec taskset -c "${CPUS}" "${PY}" experiments/exp5_fetch.py "$@"
        fi
        teacher="bc50"; prev=""
        for x in "$@"; do [[ "${prev}" == "--teacher" ]] && teacher="${x}"; prev="${x}"; done
        log="${ROOT}/runs/exp5-fetchpush/${teacher}.log"
        setsid nohup taskset -c "${CPUS}" "${PY}" experiments/exp5_fetch.py "$@" --run > "${log}" 2>&1 < /dev/null &
        echo "started (pid $!): tail -f ${log}"
        ;;
    *)
        sed -n '2,11p' "$0"; exit 2 ;;
esac
