#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .env
gpu=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$gpu" ]]
export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
r=runs/tmp2/exp_x1-psbc/weighting
mkdir -p "$r"
if [[ ${1:-} != worker ]]; then
    setsid nohup taskset -c 0-9 bash "$PWD/scripts/run_exp_x1_weights.sh" worker >>"$r/chain.log" 2>&1 </dev/null &
    echo "$!"
    sleep 1
    exit
fi
exec 9>"$r/lock"
flock -n 9 || exit 1
note() { echo "$(date '+%F %T') $*" >>"$r/status"; }
trap 'note FAILED' ERR
for seed in 90000 60000 70000 80000; do
    busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$busy" ]]; then note BUSY; exit 1; fi
    steps=51200
    if [[ "$seed" == 90000 ]]; then steps=12800; fi
    note "$seed START"
    scripts/run_maniskill_compare.sh rollout --out "$r/$seed.pt" --seed "$seed" --steps "$steps"
    "$MANISKILL_PYTHON" -m experiments.exp_x1_weights "$seed"
    note "$seed PASS"
done
"$MANISKILL_PYTHON" -m experiments.exp_x1_weights
note DONE
