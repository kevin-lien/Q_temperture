#!/usr/bin/env bash
# Rebuild the locked S0 runtime. No RL training is started.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
if [[ "$SPRED_RUNTIME" != "uv" ]]; then
  echo "S0 setup expects SPRED_RUNTIME=uv; see repro/README.md." >&2
  exit 1
fi
if [[ ! -e "$SPRED_ENV_PREFIX" ]]; then
  uv python install --no-bin 3.8.20
  uv venv --python 3.8.20 --seed "$SPRED_ENV_PREFIX"
fi
"$SPRED_ENV_PREFIX/bin/python" -c \
  'import sys; assert sys.version_info[:3] == (3, 8, 20), sys.version'
uv pip sync --python "$SPRED_ENV_PREFIX/bin/python" --require-hashes \
  --torch-backend cu121 --extra-index-url https://pypi.nvidia.com \
  --find-links https://storage.googleapis.com/jax-releases/jax_cuda_releases.html \
  repro/requirements.lock.txt
uv pip check --python "$SPRED_ENV_PREFIX/bin/python"
