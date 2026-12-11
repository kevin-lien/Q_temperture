#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ronaldou/Q_temperture"
set -a
source "${ROOT}/.env"
set +a

export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

exec /tmp2/ronaldou/Q_temperture/environments/maniskill3/bin/python \
    "${ROOT}/experiments/maniskill_exp2.py" "$@"
