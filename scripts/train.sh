#!/usr/bin/env bash
# One entry point; hyperparameters live in the required task YAML.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
# JAX learners (RLPD, AWAC-r): allocate GPU memory on demand (no 75% preallocation)
# and use deterministic XLA GPU kernels so exact checkpoint resume stays possible.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
mkdir -p "$WANDB_DIR"
exec "$SPRED_ENV_PREFIX/bin/python" -m repro.launch "$@"
