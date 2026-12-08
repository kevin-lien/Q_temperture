#!/usr/bin/env bash
# Experiment 2 with the group's formal setting: serial collector (1 env), seeds 0-4, 1M steps.
# Six arms x five seeds = 30 runs, JOBS at a time, alternating between two GPUs.
#   nohup bash scripts/exp2_serial_batch.sh > ~/exp2s.log 2>&1 &
set -uo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SPRED_TORCH_THREADS=1
export EXP2_WANDB_PROJECT="${EXP2_WANDB_PROJECT:-spred-exp2-serial}" LOGS="${LOGS:-$HOME/exp2s}"
mkdir -p "$LOGS"
one() {  # GPU mode seed name label [options]
  local gpu=$1 mode=$2 seed=$3 name=$4 label=$5 status; shift 5
  echo "$(date +%H:%M) start $name (GPU $gpu)"
  if bash scripts/run_exp2.sh "$mode" "$gpu" "$seed" "$name" --config configs/exp2/serial.yaml \
      --share-gpu --label "$label" "$@" > "$LOGS/$name.log" 2>&1; then status=OK; else status=FAILED; fi
  echo "$(date +%H:%M) $status $name"
  [[ $status == OK ]]
}
check="check-$(date +%m%d-%H%M%S)"
one 0 soft 1000 "$check" Check --stage short || { echo "Check failed, nothing started: $LOGS/$check.log"; exit 1; }
i=0
for seed in ${SEEDS:-0 1 2 3 4}; do
  while IFS='|' read -r name mode label options; do
    while (( $(jobs -rp | wc -l) >= ${JOBS:-20} )); do wait -n; done
    one $((i % 2)) "$mode" "$seed" "s1-$name-$seed" "$label" $options < /dev/null &
    i=$((i + 1)); sleep "${STAGGER:-5}"
  done <<'ARMS'
learner|learner|Learner only|
rand50|random|Random 50%|--probability 0.5
hard|hard|Q-filter (hard)|
soft|soft|Q-filter (soft, T=0.2)|--temperature 0.2
rand30|random|Random 30%|--probability 0.3
rand40|random|Random 40%|--probability 0.4
ARMS
done
wait
echo "$(date +%H:%M) ALL DONE"
