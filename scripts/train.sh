#!/usr/bin/env bash
# One entry point; hyperparameters live in the required task YAML.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
mkdir -p "$WANDB_DIR"
exec "$SPRED_ENV_PREFIX/bin/python" -m repro.launch "$@"
