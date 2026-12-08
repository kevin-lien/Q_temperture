#!/usr/bin/env bash
# Experiment 2, second batch (after scripts/exp2_serial_batch.sh has finished):
#   bc      learner executes, Q-filtered BC on live teacher answers
#   hardbc  Q chooses who executes, plus the same BC
#   yoked   random execution with the teacher fraction of the same-seed hard run
# Three arms x five seeds = 15 runs, same setting as the first batch.
#   nohup bash scripts/exp2_followup_batch.sh > ~/exp2f.log 2>&1 &
set -uo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SPRED_TORCH_THREADS=1
export EXP2_WANDB_PROJECT="${EXP2_WANDB_PROJECT:-spred-exp2-serial}" LOGS="${LOGS:-$HOME/exp2f}"
export EXP2_TEACHER="${EXP2_TEACHER:-teachers/medium.npz}"
OUT="$(set -a; source .env; echo "$SPRED_OUTPUT_ROOT")"
PY="$(set -a; source .env; echo "$SPRED_ENV_PREFIX/bin/python")"
mkdir -p "$LOGS"
for seed in 0 1 2 3 4; do
  grep -q '"status": "completed"' "$OUT/s1-hard-$seed/run.json" 2>/dev/null ||
    { echo "s1-hard-$seed is not finished, nothing started"; exit 1; }
done
(set -a; source .env; set +a; "$PY" -m unittest repro.test_execution) > "$LOGS/tests.log" 2>&1 || { echo "Tests FAILED, nothing started: $LOGS/tests.log"; exit 1; }
echo "$(date +%H:%M) tests OK"
one() {  # GPU mode seed name label [options]
  local gpu=$1 mode=$2 seed=$3 name=$4 label=$5 status; shift 5
  echo "$(date +%H:%M) start $name (GPU $gpu)"
  if bash scripts/run_exp2.sh "$mode" "$gpu" "$seed" "$name" \
      --share-gpu --label "$label" "$@" > "$LOGS/$name.log" 2>&1; then status=OK; else status=FAILED; fi
  echo "$(date +%H:%M) $status $name"
  [[ $status == OK ]]
}
bc=(--config configs/exp2/serial-imitate.yaml --imitate)
check="check-$(date +%m%d-%H%M%S)"
one 0 hard 1000 "$check-bc" Check "${bc[@]}" --stage short &&
  one 0 yoked 1000 "$check-yoked" Check --config configs/exp2/serial.yaml --schedule "$OUT/s1-hard-0/metrics.jsonl" --stage short ||
  { echo "Check failed, nothing started: $LOGS/$check-*.log"; exit 1; }
for seed in 0 1 2 3 4; do
  one $((seed % 2)) learner "$seed" "s1-bc-$seed" "Live Q-filter BC" "${bc[@]}" &
  sleep "${STAGGER:-5}"
  one $(((seed + 1) % 2)) hard "$seed" "s1-hardbc-$seed" "Q-filter (hard) + live BC" "${bc[@]}" &
  sleep "${STAGGER:-5}"
  one $((seed % 2)) yoked "$seed" "s1-yoked-$seed" "Random, hard's schedule" \
    --config configs/exp2/serial.yaml --schedule "$OUT/s1-hard-$seed/metrics.jsonl" &
  sleep "${STAGGER:-5}"
done
wait
echo "$(date +%H:%M) ALL DONE"
