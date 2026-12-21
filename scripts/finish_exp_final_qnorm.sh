#!/usr/bin/env bash
# After the exp_final_3b_qnorm chain ends, regenerate results/exp_final_3b/stackcube/qnorm (CPU only, GPU hidden).
set -u
cd "$(dirname "$0")/.."
LOG=runs/tmp2/exp_final_3b_qnorm/finish.log
while pgrep -f "scripts/run_exp_final_qnorm.sh _run" >/dev/null; do sleep 300; done
echo "$(date '+%F %T') chain ended; making results" >> "$LOG"
CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
taskset -c 10-11 /tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python experiments/exp_final_qnorm_results.py >> "$LOG" 2>&1
echo "$(date '+%F %T') done rc=$?" >> "$LOG"
