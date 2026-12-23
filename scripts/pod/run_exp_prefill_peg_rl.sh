#!/usr/bin/env bash
# exp_prefill_2 (roadmap/exp_prefill_2_peginsertion_rl.md) on a RunPod pod: PegInsertionSide-v1, RL teacher
# peg_td3_25pct, Soft Q-BC with --teacher-prefill-steps 100000, 4M steps, seeds 0 1 2 (PREFILL_SEEDS), all at once
# (PREFILL_MAXC, default 3). Same worker flags as the plan; only the GPU/CPU pinning of the lab script is dropped.
#   bash scripts/pod/run_exp_prefill_peg_rl.sh run | status
set -euo pipefail
cd "${PREFILL_REPO:-/workspace/q_ibrl}"
[[ -f .env ]] && { set -a; source .env; set +a; }
PY=${PREFILL_PYTHON:-/workspace/venv/bin/python}
ROOT="$PWD/runs/tmp2/exp_prefill/peg_rl"
read -r -a SEEDS <<< "${PREFILL_SEEDS:-0 1 2}"
MAXC=${PREFILL_MAXC:-3}
mkdir -p "$ROOT"
note() { echo "$(date '+%F %T') $*" | tee -a "$ROOT/status"; }
run_seed() {
    local s=$1 out="$ROOT/prefill100k_soft_lqbc_peg_rl_s$1"
    mkdir -p "$out"
    "$PY" experiments/exp6_sac_lqbc.py --arm soft_lqbc \
        --teacher teachers/peginsertionside/peg_td3_25pct.pt --teacher-tag peg_td3_25pct \
        --env-id PegInsertionSide-v1 --control-mode pd_joint_delta_pos --reward-mode sparse \
        --seed "$s" --max-steps 4000000 --temperature 0.3 --lambda2 1.0 \
        --teacher-prefill-steps 100000 --out-dir "$out" --run-name "prefill100k_soft_lqbc_peg_rl_s$s" \
        --wandb-group exp_prefill-peg-rl > "$out/train.log" 2>&1
}
case ${1:-} in
run)
    export CUDA_VISIBLE_DEVICES=${PREFILL_GPU:-0} VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export WANDB_MODE=${PREFILL_WANDB:-online} WANDB_PROJECT=${WANDB_PROJECT:-${MANISKILL_WANDB_PROJECT:-exp_prefill}} WANDB_DIR="$ROOT/wandb" WANDB_SILENT=true
    mkdir -p "$WANDB_DIR"
    setsid nohup bash -c '
        source "'"$0"'" __lib
        note "CHAIN START peg_rl prefill: seeds '"${SEEDS[*]}"', '"$MAXC"' at once"
        for s in '"${SEEDS[*]}"'; do
            while (( $(jobs -rp | wc -l) >= '"$MAXC"' )); do sleep 30; done
            note "start s$s"; ( run_seed "$s" && note "done s$s" || note "FAILED s$s" ) &
            sleep 20
        done
        wait; note "CHAIN END"' >> "$ROOT/scheduler.log" 2>&1 </dev/null &
    echo "launched; status: $ROOT/status" ;;
status) cat "$ROOT/status" 2>/dev/null || echo "not started" ;;
__lib) ;;   # sourced by the detached scheduler for note()/run_seed()
*) echo "usage: $0 run|status"; exit 1 ;;
esac
