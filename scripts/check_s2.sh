#!/usr/bin/env bash
# Full S2 acceptance: semantic tests + five 1k interfaces + exact resume + W&B readback.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
mkdir -p "$SPRED_OUTPUT_ROOT/s2"
"$SPRED_ENV_PREFIX/bin/python" -m repro.test_s2
"$SPRED_ENV_PREFIX/bin/python" -m repro.accept_s2 --run-interface "$@"
