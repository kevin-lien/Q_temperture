#!/usr/bin/env bash
# IBRL / RLPD / EMA comparison on ManiSkill3 StackCube (roadmap/roadmap_ibrl_compare.md). GPU 1 ONLY.
#
#   scripts/run_maniskill_compare.sh test                 # CPU unit tests (GPU hidden)
#   scripts/run_maniskill_compare.sh rollout              # RLPD offline data: 1M teacher steps (GPU 1)
#   scripts/run_maniskill_compare.sh [launcher args]      # training launcher (GPU 1), e.g. --validate-only
#   scripts/run_maniskill_compare.sh results [args]       # tables + figures (CPU)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
# shellcheck disable=SC1091
source "${ROOT}/.env"
set +a

GPU1_UUID="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
if [[ "${SPRED_GPU_UUID:-}" != "${GPU1_UUID}" ]]; then
    echo "Refusing: SPRED_GPU_UUID in .env must be GPU 1 (${GPU1_UUID}). GPU 0 is never used." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="${GPU1_UUID}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${MANISKILL_PYTHON:?set MANISKILL_PYTHON in .env (scripts/setup_maniskill.sh)}"
cd "${ROOT}"

case "${1:-}" in
    test)
        shift
        CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
            exec "${PY}" -m pytest -q experiments/test_maniskill_exp2.py "$@"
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
