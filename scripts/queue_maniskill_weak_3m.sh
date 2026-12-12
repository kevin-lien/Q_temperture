#!/usr/bin/env bash
# Pipeline:
#   1. Train & verify a ~18% weak StackCube-v1 teacher (teacher_18pct.pt) on GPU 1.
#   2. Launch ManiSkill3 StackCube-v1 sparse-reward Exp 2 with teacher_18pct.pt:
#      6 arms (rand30, rand50, rand70, soft, hard, bc) x 5 seeds (0..4) x 3M steps (K=2 on GPU 1).
set -euo pipefail
# Paths: set ROOT / MANISKILL_PYTHON / SPRED_OUTPUT_ROOT in .env or the environment.
ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  source "$ROOT/.env"
  set +a
fi
OUT_ROOT="${SPRED_OUTPUT_ROOT:-$ROOT/artifacts}"

export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

MS_PY="${MANISKILL_PYTHON:-python}"
TEACHER_DIR="${OUT_ROOT}/maniskill-stackcube/teachers"
TEACHER_PT="${TEACHER_DIR}/teacher_18pct.pt"
RUN_ROOT="${OUT_ROOT}/maniskill-stackcube/exp2-nodemo-sparse-weak-3m"
mkdir -p "$TEACHER_DIR" "$RUN_ROOT"

if [[ ! -f "$TEACHER_PT" ]]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Step 1/2: Training ~18% weak StackCube-v1 teacher -> $TEACHER_PT"
  "$MS_PY" "$ROOT/experiments/maniskill_teacher.py" \
    --seed 42 \
    --target-success 0.18 \
    --stop-after-success 0.22 \
    --min-candidate-success 0.10 \
    --max-candidate-success 0.28 \
    --eval-every 25000 \
    --out-dir "$TEACHER_DIR" \
    --tag teacher_18pct \
    > "${TEACHER_DIR}/teacher_18pct.log" 2>&1
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Step 1/2 COMPLETE: $TEACHER_PT ready."
  cat "${TEACHER_DIR}/teacher_18pct.json" || true
else
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Step 1/2 SKIP: $TEACHER_PT already exists."
fi

sleep 5
echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Step 2/2: Launching StackCube-v1 sparse Exp 2 (6 arms x 5 seeds x 3M steps, K=2 on GPU 1)..."
bash "$ROOT/scripts/run_maniskill_exp2.sh" \
  --teacher "$TEACHER_PT" \
  --reward-mode sparse \
  --arms rand30,rand50,rand70,soft,hard,bc \
  --seeds 0,1,2,3,4 \
  --max-steps 3000000 \
  --max-concurrent 2 \
  --run-root "$RUN_ROOT" \
  --wandb-group maniskill-stackcube-exp2-nodemo-sparse-weak-3m \
  > "${RUN_ROOT}/launcher.log" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Step 2/2 COMPLETE: All 30 StackCube weak-teacher runs finished."
