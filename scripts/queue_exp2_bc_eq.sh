#!/usr/bin/env bash
# Run Live Q-filter BC with equal weights (lambda1 = lambda2 = 1.0) on FetchPush-v2 (no fixed demos)
# for both teacher levels:
#   1. teachers/medium.npz (54% teacher), seeds 0..4, 1M steps (K=5 on GPU 1)
#   2. teachers/weak.npz   (18% teacher), seeds 0..4, 1M steps (K=5 on GPU 1)
set -euo pipefail
cd /home/ronaldou/Q_temperture

MED_ROOT="/tmp2/ronaldou/Q_temperture/artifacts/exp2-nodemo-bc-eq-medium"
WEAK_ROOT="/tmp2/ronaldou/Q_temperture/artifacts/exp2-nodemo-bc-eq-weak"
mkdir -p "$MED_ROOT" "$WEAK_ROOT"

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Batch 1/2: medium teacher (54%), bc_eq (lambda1=lambda2=1.0), seeds 0..4, 1M steps (K=5 on GPU 1)..."
LAB_GPU_INDEX=1 bash scripts/run_exp2_nodemo.sh \
  --teacher teachers/medium.npz \
  --arms bc_eq \
  --seeds 0,1,2,3,4 \
  --run-root "$MED_ROOT" \
  --max-concurrent 5 \
  > "$MED_ROOT/launcher.log" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Batch 1/2 COMPLETE (medium teacher, 5 seeds)."
sleep 5

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Batch 2/2: weak teacher (18%), bc_eq (lambda1=lambda2=1.0), seeds 0..4, 1M steps (K=5 on GPU 1)..."
LAB_GPU_INDEX=1 bash scripts/run_exp2_nodemo.sh \
  --teacher teachers/weak.npz \
  --arms bc_eq \
  --seeds 0,1,2,3,4 \
  --run-root "$WEAK_ROOT" \
  --max-concurrent 5 \
  > "$WEAK_ROOT/launcher.log" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Batch 2/2 COMPLETE (weak teacher, 5 seeds). ALL 10 RUNS FINISHED."
