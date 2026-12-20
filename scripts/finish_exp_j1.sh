#!/usr/bin/env bash
# After the EXP_J1 chain ends, regenerate results/EXP_J1 (CPU only, GPU hidden). Log runs/tmp2/EXP_J1/finish.log.
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=2
while pgrep -f "scripts/run_exp_j1.sh _" >/dev/null; do sleep 300; done
taskset -c 10-11 /tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python experiments/exp_j1_results.py \
    && echo "$(date '+%F %T') EXP_J1 results written"
