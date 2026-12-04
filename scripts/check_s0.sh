#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
mkdir -p "$SPRED_OUTPUT_ROOT/s0" "$WANDB_DIR"
exec "$SPRED_ENV_PREFIX/bin/python" -m repro.checks env \
  --env FetchPush-v2 --episodes 2 \
  --video "$SPRED_OUTPUT_ROOT/s0/random-policy.mp4" \
  --out "$SPRED_OUTPUT_ROOT/s0/env-smoke.json" "$@"
