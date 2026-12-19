#!/usr/bin/env bash
# After the EXP_M1-b and EXP_M2 chains end, regenerate results/EXP_M1 and results/EXP_M2 (CPU only, GPU hidden).
# Started detached by Claude 2026-12-19; log runs/tmp2/EXP_M2/finish.log.
set -u
cd "$(dirname "$0")/.."
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=2
alive() { pgrep -f "$1" >/dev/null; }
m1=0
while true; do
    if (( ! m1 )) && ! alive "scripts/run_exp_m1.sh _"; then
        taskset -c 10-11 "$PY" experiments/exp_m1_results.py m1 && echo "$(date '+%F %T') EXP_M1 results written"; m1=1
    fi
    if ! alive "scripts/run_exp_m2.sh _"; then
        taskset -c 10-11 "$PY" experiments/exp_m1_results.py m2 && echo "$(date '+%F %T') EXP_M2 results written"
        break
    fi
    sleep 300
done
