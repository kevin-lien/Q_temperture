#!/usr/bin/env bash
# After the exp_final chain ends, regenerate results/exp_final_3a_ii and results/exp_final_3b (CPU only, GPU hidden).
# Log runs/tmp2/exp_final/finish.log.
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=2
while pgrep -f "scripts/run_exp_final.sh _" >/dev/null; do sleep 300; done
taskset -c 10-11 /tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python experiments/exp_final_results.py \
    && echo "$(date '+%F %T') exp_final results written"
