#!/usr/bin/env bash
# Measure teacher snapshots on the CPU (no GPU learner, no training, no W&B).
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$SPRED_ENV_PREFIX/bin/python" -m repro.teacher "$@"
