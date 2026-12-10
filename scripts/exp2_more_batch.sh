#!/usr/bin/env bash
# Experiment 2, third batch: Random 60% / 70% with the medium teacher, and seven arms with the
# weak teacher (teachers/weak.npz, 18%): Random 30-70%, hard, soft. Same setting as the first two
# batches; Learner only is not rerun (it never uses a teacher). 9 arms x 5 seeds = 45 runs, JOBS at a time.
#   nohup bash scripts/exp2_more_batch.sh > ~/exp2m.log 2>&1 &
# Then: python experiments/exp2_results.py                  (medium, now with 60% / 70%)
#       python experiments/exp2_results.py --teacher weak   (writes assets/exp2_weak)
set -uo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SPRED_TORCH_THREADS=1
export EXP2_WANDB_PROJECT="${EXP2_WANDB_PROJECT:-spred-exp2-serial}" LOGS="${LOGS:-$HOME/exp2m}"
mkdir -p "$LOGS"
[[ -f teachers/weak.npz && -f teachers/medium.npz ]] || { echo "teachers/ is missing, nothing started"; exit 1; }
one() {  # GPU teacher mode seed name label [options]
  local gpu=$1 teacher=$2 mode=$3 seed=$4 name=$5 label=$6 status; shift 6
  echo "$(date +%H:%M) start $name (GPU $gpu)"
  if EXP2_TEACHER="teachers/$teacher.npz" bash scripts/run_exp2.sh "$mode" "$gpu" "$seed" "$name" \
      --share-gpu --label "$label" "$@" > "$LOGS/$name.log" 2>&1; then status=OK; else status=FAILED; fi
  echo "$(date +%H:%M) $status $name"
  [[ $status == OK ]]
}
S=configs/exp2/serial.yaml
check="check-$(date +%m%d-%H%M%S)"
one 0 weak hard 1000 "$check-weak" Check --config $S --stage short ||
  { echo "Check failed, nothing started: $LOGS/$check-*.log"; exit 1; }
i=0
for seed in ${SEEDS:-0 1 2 3 4}; do
  while IFS='|' read -r name teacher mode label options; do
    while (( $(jobs -rp | wc -l) >= ${JOBS:-20} )); do wait -n; done
    one $((i % 2)) "$teacher" "$mode" "$seed" "s1-$name-$seed" "$label" $options < /dev/null &
    i=$((i + 1)); sleep "${STAGGER:-5}"
  done <<ARMS
rand60|medium|random|Random 60%|--config $S --probability 0.6
rand70|medium|random|Random 70%|--config $S --probability 0.7
weak-rand30|weak|random|Weak: Random 30%|--config $S --probability 0.3
weak-rand40|weak|random|Weak: Random 40%|--config $S --probability 0.4
weak-rand50|weak|random|Weak: Random 50%|--config $S --probability 0.5
weak-rand60|weak|random|Weak: Random 60%|--config $S --probability 0.6
weak-rand70|weak|random|Weak: Random 70%|--config $S --probability 0.7
weak-hard|weak|hard|Weak: Q-filter (hard)|--config $S
weak-soft|weak|soft|Weak: Q-filter (soft, T=0.2)|--config $S --temperature 0.2
ARMS
done
wait
echo "$(date +%H:%M) ALL DONE"
