#!/usr/bin/env bash
# exp_ibrl (roadmap/exp_ibrl.md): IBRL soft on the SAC backbone, in the six settings of the "Results" table
# (talk slide 19): StackCube RL-15% (rl14) / BC-12% (n75), PegInsertionSide RL-19% (peg_rl22) / BC-26% (peg_bc25),
# AntMaze-UMaze RL-23% (td3_19pct) / BC-19% (n100). Worker: experiments/exp_001_sac_baselines.py --arm ibrl_soft
# (ActionSelector mode soft + SACLQBCAgent boot_rule soft, T 0.2). Per task the flags of the table's own runs:
#   StackCube  (run_exp_final.sh)  --env-id StackCube-v1 --control-mode pd_ee_delta_pos --reward-mode sparse, 3M steps
#   Peg        (run_exp_final.sh)  --env-id PegInsertionSide-v1 --control-mode pd_joint_delta_pos --reward-mode sparse, 4M
#   AntMaze    (run_exp_m1.sh)     --env-id maze/antmaze-umaze --num-envs 32 --eval-envs 32 --eval-episodes 64
#                                  --eval-every 50000 --utd 0.5, 2M
# Everything else = the exp6 SAC defaults of the worker (256 envs, eval every 50K x 128 episodes, UTD 0.125, ...).
# Seeds 0 1 2, seed-major. Runs -> runs/tmp2/exp_ibrl/<teacher>/ibrl_soft-s<seed>; W&B group exp_ibrl-<teacher>
# (project $MANISKILL_WANDB_PROJECT or RL-finalproject, entity $WANDB_ENTITY, same as the workers of the table).
#   bash scripts/run_exp_ibrl.sh test                 CPU unit tests (GPU hidden)
#   bash scripts/run_exp_ibrl.sh list                 the 18 jobs
#   bash scripts/run_exp_ibrl.sh smoke [setting]      one short run (60K steps) of a setting, default stack:rl14
#   bash scripts/run_exp_ibrl.sh run                  detached chain of all jobs, EXP_IBRL_MAXC (3) at once
#   bash scripts/run_exp_ibrl.sh status | results
# Env: EXP_IBRL_PYTHON (else $MANISKILL_PYTHON, else python); EXP_IBRL_GPU (CUDA_VISIBLE_DEVICES value, default 0);
# EXP_IBRL_SETTINGS / EXP_IBRL_SEEDS to restrict; EXP_IBRL_WANDB=offline for no upload; MINARI_DATASETS_PATH for AntMaze.
set -euo pipefail
cd "${EXP_IBRL_REPO:-$(dirname "$0")/..}"
[[ -f .env ]] && source .env
PY=${EXP_IBRL_PYTHON:-${MANISKILL_PYTHON:-python}}
ROOT="$PWD/runs/tmp2/exp_ibrl"
MAXC=${EXP_IBRL_MAXC:-3}
read -r -a SETTINGS <<< "${EXP_IBRL_SETTINGS:-stack:rl14 stack:n75 peg:peg_rl22 peg:peg_bc25 maze:td3_19pct maze:n100}"
read -r -a SEEDS <<< "${EXP_IBRL_SEEDS:-0 1 2}"
SMOKE_STEPS=60000
ARM=ibrl_soft
mkdir -p "$ROOT"

tpath() {   # teacher tag -> file (the table's teachers)
    case $1 in
    rl14) echo "$PWD/teachers/stackcube_18pct.pt" ;;
    n75) echo "$PWD/teachers/exp5_demo_count/stackcube_n75.pt" ;;
    peg_rl22) echo "$PWD/teachers/peginsertionside/peg_td3_25pct.pt" ;;
    peg_bc25) echo "$PWD/teachers/peginsertionside/peg_bc25.pt" ;;
    td3_19pct) echo "$PWD/teachers/maze/antmaze-umaze_td3_19pct.pt" ;;
    n100) echo "$PWD/teachers/maze/antmaze-umaze_n100.pt" ;;
    *) return 1 ;;
    esac
}
task_args() {   # task -> worker flags incl. --max-steps
    case $1 in
    stack) echo "--env-id StackCube-v1 --control-mode pd_ee_delta_pos --reward-mode sparse --max-steps 3000000" ;;
    peg) echo "--env-id PegInsertionSide-v1 --control-mode pd_joint_delta_pos --reward-mode sparse --max-steps 4000000" ;;
    maze) echo "--env-id maze/antmaze-umaze --num-envs 32 --eval-envs 32 --eval-episodes 64 --eval-every 50000 --utd 0.5 --max-steps 2000000" ;;
    *) return 1 ;;
    esac
}
# job = task:teacher:seed
jobs_all() { local s x; for s in "${SEEDS[@]}"; do for x in "${SETTINGS[@]}"; do echo "$x:$s"; done; done; }
outdir() { local t x s; IFS=: read -r t x s <<< "$1"; echo "$ROOT/$x/$ARM-s$s"; }

cpu_env() { export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; }
gpu_env() {
    export CUDA_VISIBLE_DEVICES="${EXP_IBRL_GPU:-0}" MUJOCO_GL=${MUJOCO_GL:-disable}
    # ManiSkill: state obs only, software Vulkan is enough for the render system sapien still creates (as run_exp_final.sh)
    export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/lvp_icd.json} MANISKILL_RENDER_BACKEND=${MANISKILL_RENDER_BACKEND:-cpu}
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export WANDB_MODE="${EXP_IBRL_WANDB:-online}" WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}"
    export WANDB_DIR="$ROOT/wandb" WANDB_SILENT=true
    mkdir -p "$WANDB_DIR"
}
note() { echo "$(date '+%F %T') $*" | tee -a "$ROOT/status"; }
SRC="${EXP_IBRL_SRC:-$PWD}"
worker() {   # job out [extra...]
    local job=$1 out=$2; shift 2
    local t x s ta
    IFS=: read -r t x s <<< "$job"
    read -r -a ta <<< "$(task_args "$t")"
    mkdir -p "$(dirname "$out")"
    "$PY" "$SRC/experiments/exp_001_sac_baselines.py" --arm "$ARM" --teacher "$(tpath "$x")" --teacher-tag "$x" \
        --ibrl-temperature 0.2 --ibrl-boot soft "${ta[@]}" --seed "$s" --out-dir "$out" \
        --wandb-group "exp_ibrl-$x" --run-name "${ARM}_${x}_s$s" "$@" >"$out.log" 2>&1
}
detach() {
    local snap="$ROOT/source-run"
    [[ ! -e "$snap" ]] || snap="$snap-$(date +%H%M%S)"
    mkdir -p "$snap/experiments" "$snap/scripts"
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_ibrl.sh "$snap/scripts/"; cp -r repro "$snap/"
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_IBRL_REPO="$PWD" EXP_IBRL_SRC="$snap" setsid nohup bash "$snap/scripts/run_exp_ibrl.sh" _run \
        >>"$ROOT/run.log" 2>&1 </dev/null &
    echo "exp_ibrl run pid $! log $ROOT/run.log status $ROOT/status"
}

cmd=${1:-}
case $cmd in
test)
    cpu_env
    "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp6_sac_lqbc.py experiments/test_exp_001_sac_baselines.py ;;
list)
    n=0; for j in $(jobs_all); do n=$((n+1)); echo "$n $j -> $(outdir "$j")"; done ;;
smoke)
    x=${2:-stack:rl14}; gpu_env; export WANDB_MODE=offline
    out="$ROOT/smoke/${x##*:}-s0"
    note "smoke $x -> $out ($SMOKE_STEPS steps)"
    worker "$x:0" "$out" --max-steps "$SMOKE_STEPS" --eval-every 20000 && note "smoke $x done" ;;
run) detach ;;
status) cat "$ROOT/status" ;;
results) "$PY" experiments/exp_ibrl_results.py "${@:2}" ;;
_run)
    trap 'rc=$?; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    for x in "${SETTINGS[@]}"; do [[ -f $(tpath "${x##*:}") ]] || { note "missing teacher ${x##*:}"; exit 1; }; done
    gpu_env
    note "CHAIN START: $(jobs_all | wc -l) runs, $MAXC at once"
    for j in $(jobs_all); do
        out=$(outdir "$j")
        if [[ -f "$out/run.json" ]] && grep -q '"status": "completed"' "$out/run.json"; then note "skip $j (done)"; continue; fi
        while (( $(jobs -rp | wc -l) >= MAXC )); do sleep 30; done
        note "start $j -> ${out#$PWD/}"
        ( worker "$j" "$out" && note "done $j" || note "FAILED $j (see $out.log)" ) &
        sleep 30
    done
    wait
    note "CHAIN END"
    "$PY" experiments/exp_ibrl_results.py >>"$ROOT/status" 2>&1 || note "results script failed" ;;
*) echo "usage: $0 test|list|smoke [setting]|run|status|results"; exit 1 ;;
esac
