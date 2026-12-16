#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .env
gpu=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$gpu" && -f "$MANISKILL_TEACHER" && -f "$MANISKILL_DEMOS" ]]
export CUDA_VISIBLE_DEVICES="$gpu" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
root="$PWD/runs/tmp2/EXP_B1"
mkdir -p "$root"
if [[ ${1:-} != worker ]]; then
    setsid nohup taskset -c 0-9 bash scripts/run_exp_b1.sh worker >>"$root/chain.log" 2>&1 </dev/null &
    echo "EXP_B1 pid $! $root/status"
    exit
fi
exec 9>"$root/lock"
flock -n 9 || exit 1
note() { echo "$(date '+%F %T') $*" | tee -a "$root/status"; }
trap 'rc=$?; if ((rc)); then note "FAILED rc=$rc"; fi' EXIT
[[ $(nvidia-smi -i "$gpu" --query-gpu=index --format=csv,noheader) == 1 ]]
# Freeze the worker and imports across seeds while other experiments are under development.
if [[ ! -d "$root/source" ]]; then
    mkdir -p "$root/source/experiments"
    cp experiments/*.py "$root/source/experiments/"
    sha256sum "$root"/source/experiments/*.py > "$root/source.sha256"
fi
batch() {
    local phase=$1 seed=$2 steps=$3 dir="$root/$1" rc=0
    local -a jobs=()
    mkdir -p "$dir"
    if [[ -f "$dir/s$seed.pass" ]]; then
        CUDA_VISIBLE_DEVICES="" "$MANISKILL_PYTHON" "$root/source/experiments/exp_b1_check.py" "$dir" "$seed" "$steps"
        return
    fi
    local busy
    busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$busy" ]] || { note "GPU 1 busy $busy"; return 1; }
    for arm in hard shadow dual; do
        [[ ! -e "$dir/s$seed-$arm" ]] || return 1
    done
    note "$phase seed=$seed START"
    for arm in hard shadow dual; do
        "$MANISKILL_PYTHON" "$root/source/experiments/maniskill_exp2_run.py" \
            --arm "$arm" --label "EXP_B1 $arm" --exp-b1 "$arm" --mode hard --bootstrap hard \
            --teacher "$MANISKILL_TEACHER" --demo-data "$MANISKILL_DEMOS" --seed "$seed" \
            --reward-mode sparse --max-steps "$steps" --eval-every 50000 --final-eval-episodes 512 \
            --final-eval-seed "$((50000+1000*seed))" --out-dir "$dir/s$seed-$arm" \
            --wandb-group EXP_B1 >"$dir/s$seed-$arm.log" 2>&1 &
        jobs+=("$!")
    done
    for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
    ((rc==0)) || return 1
    CUDA_VISIBLE_DEVICES="" "$MANISKILL_PYTHON" "$root/source/experiments/exp_b1_check.py" "$dir" "$seed" "$steps"
    touch "$dir/s$seed.pass"
    note "$phase seed=$seed PASS"
}
batch smoke 0 100000
for seed in 0 1 2; do batch formal "$seed" 1000000; done
note DONE
