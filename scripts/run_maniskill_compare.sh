#!/usr/bin/env bash
# IBRL / RLPD / EMA comparison on ManiSkill3 StackCube (roadmap/roadmap_ibrl_compare.md). GPU 1 ONLY.
#
#   scripts/run_maniskill_compare.sh test                 # CPU unit tests (GPU hidden)
#   scripts/run_maniskill_compare.sh demos N              # N official expert demos with state obs (GPU 1)
#   scripts/run_maniskill_compare.sh bc N                 # IBRL-recipe BC teacher on those demos (GPU 1)
#   (teacher / rollout: older RL-teacher path, not used by the demo-based comparison)
#   scripts/run_maniskill_compare.sh [launcher args]      # training launcher (GPU 1), e.g. --validate-only
#   scripts/run_maniskill_compare.sh results [args]       # tables + figures (CPU)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
# shellcheck disable=SC1091
source "${ROOT}/.env"
set +a

GPU1_UUID="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
GPU0_UUID="GPU-e210c744-ce0f-b76f-fb00-ef838c014d81"
# Lab machine (its GPUs are listed by nvidia-smi): GPU 1 only, GPU 0 is never used. Elsewhere: one of this
# machine's own GPUs (experiments/maniskill_compare.py checks the same rule).
local_gpus="$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null || true)"
if grep -q "${GPU0_UUID}\|${GPU1_UUID}" <<<"${local_gpus}"; then
    if [[ "${SPRED_GPU_UUID:-}" != "${GPU1_UUID}" ]]; then
        echo "Refusing: SPRED_GPU_UUID in .env must be GPU 1 (${GPU1_UUID}). GPU 0 is never used." >&2
        exit 1
    fi
elif ! grep -qx "${SPRED_GPU_UUID:-none}" <<<"${local_gpus}"; then
    echo "Refusing: SPRED_GPU_UUID '${SPRED_GPU_UUID:-}' is not a GPU of this machine." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
# SAPIEN's Vulkan would otherwise open a graphics context on EVERY GPU (incl. GPU 0). Load only the
# CPU Vulkan driver; ManiSkill renders on CPU (never needed for state obs), physics stays CUDA on GPU 1.
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
export MANISKILL_RENDER_BACKEND=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# W&B for these runs (overrides the FetchPush values in .env): offline unless MANISKILL_WANDB_MODE=online.
export WANDB_MODE="${MANISKILL_WANDB_MODE:-offline}"
export WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-maniskill-stackcube-ibrl-compare}"
export WANDB_DIR="${MANISKILL_OUTPUT_ROOT:?set MANISKILL_OUTPUT_ROOT in .env}/wandb"
mkdir -p "${WANDB_DIR}"
PY="${MANISKILL_PYTHON:?set MANISKILL_PYTHON in .env (scripts/setup_maniskill.sh)}"
cd "${ROOT}"

case "${1:-}" in
    test)
        shift
        CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
            exec "${PY}" -m pytest -q experiments/test_maniskill_exp2.py "$@"
        ;;
    demos)
        # demos N: ManiSkill's official StackCube-v1 'rl' demos -> first N successful episodes with state obs
        N="${2:?usage: demos N}"; shift 2
        D="${MANISKILL_OUTPUT_ROOT}/demos"
        [[ -f "${D}/StackCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5" ]] || \
            CUDA_VISIBLE_DEVICES="" "${PY}" -m mani_skill.utils.download_demo StackCube-v1 -o "${D}"
        exec "${PY}" experiments/maniskill_demos.py --traj "${D}/StackCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5" \
            --out "${D}/stackcube_rl_demos${N}.pt" --num-demos "${N}" --reward-mode "${MANISKILL_REWARD_MODE:-sparse}" "$@"
        ;;
    bc)
        # bc N: IBRL-recipe BC teacher on demos N -> teachers/bc_demosN.pt
        N="${2:?usage: bc N}"; shift 2
        exec "${PY}" experiments/maniskill_bc.py --demos "${MANISKILL_OUTPUT_ROOT}/demos/stackcube_rl_demos${N}.pt" \
            --out "${MANISKILL_OUTPUT_ROOT}/teachers/bc_demos${N}.pt" --reward-mode "${MANISKILL_REWARD_MODE:-sparse}" "$@"
        ;;
    teacher)
        # Train a StackCube TD3 teacher (Exp 2 recipe) and keep the checkpoint closest to --target-success.
        shift
        exec "${PY}" experiments/maniskill_teacher.py \
            --out-dir "$(dirname "${MANISKILL_TEACHER:?set MANISKILL_TEACHER in .env}")" \
            --tag "$(basename "${MANISKILL_TEACHER}" .pt)" "$@"
        ;;
    rollout)
        shift
        exec "${PY}" experiments/maniskill_teacher_rollout.py \
            --teacher "${MANISKILL_TEACHER:?set MANISKILL_TEACHER in .env}" \
            --out "${MANISKILL_OFFLINE_DATA:?set MANISKILL_OFFLINE_DATA in .env}" \
            --reward-mode "${MANISKILL_REWARD_MODE:-sparse}" --steps 1000000 "$@"
        ;;
    results)
        shift
        CUDA_VISIBLE_DEVICES="" exec "${PY}" experiments/maniskill_compare_results.py "$@"
        ;;
    *)
        exec "${PY}" experiments/maniskill_compare.py --reward-mode "${MANISKILL_REWARD_MODE:-sparse}" "$@"
        ;;
esac
