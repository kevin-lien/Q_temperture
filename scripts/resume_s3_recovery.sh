#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
source "$repo_root/.env"
set +a
cd "$SPRED_REPO_ROOT"
if bash scripts/train.sh --config configs/fetchpush.yaml --stage pilot --method rlpd \
  --run-root "$SPRED_OUTPUT_ROOT/s3/pilot/s3-main-reconstruction-v1" \
  --resume "$SPRED_OUTPUT_ROOT/s3/pilot/s3-main-reconstruction-v1/rlpd-seed1001/checkpoints/latest.pt" --video \
  >> "$SPRED_OUTPUT_ROOT/s3/logs/pilot-recovery.log" 2>&1; then
  bash scripts/check_s3.sh report --config configs/fetchpush.yaml \
    >> "$SPRED_OUTPUT_ROOT/s3/recovery-report.log" 2>&1
  echo 0 > "$SPRED_OUTPUT_ROOT/s3/recovery-job.exit"
else
  code=$?
  echo "$code" > "$SPRED_OUTPUT_ROOT/s3/recovery-job.exit"
  exit "$code"
fi
