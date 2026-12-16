#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .env
gpu=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$gpu" && -f "$MANISKILL_TEACHER" && -f "$MANISKILL_DEMOS" ]]
export CUDA_VISIBLE_DEVICES="$gpu" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
root="$PWD/runs/tmp2/exp_x1-psbc/x12"
mkdir -p "$root"
if [[ ${1:-} != worker ]]; then
    setsid nohup taskset -c 0-9 bash scripts/run_exp_x12.sh worker >>"$root/chain.log" 2>&1 </dev/null &
    echo "exp_x1-psbc/x12 pid $! $root/status"
    sleep 1; exit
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
progress="$PWD/teachers/stackcube_progress_demos200.pt"
git rev-parse HEAD > "$root/base_commit"
batch() {
    local dir="$root/$1" seed=$2 steps=$3 rc=0 busy
    shift 3
    local -a jobs=()
    mkdir -p "$dir"
    busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$busy" ]] || { note "BUSY $busy"; return 1; }
    for arm in "$@"; do [[ ! -e "$dir/s$seed-$arm" ]] || return 1; done
    note "$seed $steps $* START"
    for arm in "$@"; do
        "$MANISKILL_PYTHON" "$root/source/experiments/maniskill_exp2_run.py" \
            --arm "$arm" --label "X1.2 $arm" --mode hard --bootstrap hard --self-bc "$arm" \
            --progress-model "$progress" --sbc-lambda 0.5 --sbc-k 5 \
            --teacher "$MANISKILL_TEACHER" --demo-data "$MANISKILL_DEMOS" --seed "$seed" \
            --reward-mode sparse --max-steps "$steps" --eval-every 25000 --final-eval-episodes 512 \
            --out-dir "$dir/s$seed-$arm" --wandb-group exp_x12 >"$dir/s$seed-$arm.log" 2>&1 &
        jobs+=("$!")
    done
    for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
    ((rc==0)) || return 1
    note "$seed $steps $* FINISHED"
}
stage() {
    batch "$@" none random_recovery recovery
    batch "$@" peak success
    CUDA_VISIBLE_DEVICES="" "$MANISKILL_PYTHON" "$root/source/experiments/exp_x12_check.py" "$root/$1" "$2" "$3"
    note "$1 $2 PASS"
}
stage smoke 0 200000
for seed in 0 1 2; do stage formal "$seed" 1000000; done
note DONE
