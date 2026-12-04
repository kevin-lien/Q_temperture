#!/usr/bin/env bash
# S3 orchestration/audit. All actual training uses scripts/train.sh.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
exec "$SPRED_ENV_PREFIX/bin/python" -u -m repro.s3 "$@"
