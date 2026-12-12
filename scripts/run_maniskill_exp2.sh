#!/usr/bin/env bash
# Paths come from .env (or the environment); defaults work from any clone:
#   ROOT              repo root (default: the folder containing this script's parent)
#   MANISKILL_PYTHON  python of the ManiSkill3 env (default: python on PATH)
#   SPRED_OUTPUT_ROOT where teachers/runs are written (default: $ROOT/artifacts)
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
if [[ -f "${ROOT}/.env" ]]; then
  set -a
  source "${ROOT}/.env"
  set +a
fi
MANISKILL_PYTHON="${MANISKILL_PYTHON:-python}"
export MANISKILL_PYTHON

export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

exec "${MANISKILL_PYTHON}" "${ROOT}/experiments/maniskill_exp2.py" "$@"
