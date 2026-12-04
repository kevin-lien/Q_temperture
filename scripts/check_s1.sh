#!/usr/bin/env bash
# S1 data/config validation only; does not train any agent.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
refresh_bank=false
if [[ "${1:-}" == "--refresh-eval-bank" ]]; then
  refresh_bank=true
  shift
fi
if [[ "$#" -ne 0 ]]; then
  echo "Usage: bash scripts/check_s1.sh [--refresh-eval-bank]" >&2
  exit 2
fi
mkdir -p "$SPRED_OUTPUT_ROOT/s1"
"$SPRED_ENV_PREFIX/bin/python" -m repro.checks data \
  --path "$SPRED_DATA_ROOT/Main/FetchPush-v2.pkl" --env FetchPush-v2 \
  --out repro/data-manifest.json
if [[ ! -f repro/eval-bank.json || "$refresh_bank" == true ]]; then
  "$SPRED_ENV_PREFIX/bin/python" -m repro.checks eval-bank \
    --config configs/fetchpush.yaml --out repro/eval-bank.json
fi
"$SPRED_ENV_PREFIX/bin/python" -m repro.checks protocol \
  --config configs/fetchpush.yaml --protocol repro/protocol.yaml \
  --out "$SPRED_OUTPUT_ROOT/s1/protocol-audit.json"
