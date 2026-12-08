#!/usr/bin/env bash
# All four Experiment 2 arms for the given seeds on two GPUs, in the background:
#   nohup bash scripts/exp2_batch.sh 1002 > ~/exp2.log 2>&1 &
set -uo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ $# -gt 0 ]] || { echo "usage: $0 SEED..." >&2; exit 2; }
lane() {  # GPU, two modes, seeds...
  local gpu=$1 modes=("$2" "$3"); shift 3
  local seed mode name status
  for seed in "$@"; do for mode in "${modes[@]}"; do
    name="exp2-$mode-$seed"
    echo "$(date +%H:%M) start $name (GPU $gpu)"
    if bash scripts/run_exp2.sh "$mode" "$gpu" "$seed" "$name" > "$HOME/$name.log" 2>&1; then status=OK; else status=FAILED; fi
    echo "$(date +%H:%M) $status $name"
    sleep 10
  done; done
}
lane 0 learner hard "$@" &
lane 1 random soft "$@" &
wait
echo "$(date +%H:%M) ALL DONE"
