#!/usr/bin/env bash
# EXP_M2 (roadmap/EXP_M2_adroit.md): the EXP_M1 comparison on D4RL Adroit Pen with sparse reward (gymnasium-robotics
# AdroitHandPenSparse-v1, experiments/maze_env.py "adroit/pen"). Zero demos for the learner; a frozen MLP BC teacher
# trained on a few D4RL human demos (experiments/exp_m1_teacher.py, teachers/adroit/pen_<tag>.pt). Arms: sac,
# const_bc, lqbc, soft_lqbc (exp6_sac_lqbc.py) and e1, jsrl, tgrl (exp_001_sac_baselines.py), the EXP_M1 config
# (32 CPU envs, UTD 0.5). Seeds 0-2, seed-major. GPU 1 only, at most 3 runs at once (one pool with EXP_M1); the
# chain waits until every EXP_M1-b run has started, and shares EXP_M1's slot lock.
#   bash scripts/run_exp_m2.sh test     CPU unit tests (GPU hidden)
#   bash scripts/run_exp_m2.sh run      detached chain: smoke (6 arms x 30K on the first setting) -> formal runs
#   bash scripts/run_exp_m2.sh status
set -euo pipefail
cd "${EXP_M2_REPO:-$(dirname "$0")/..}"
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
ROOT="$PWD/runs/tmp2/EXP_M2"
M1="$PWD/runs/tmp2/EXP_M1"
TDIR="$PWD/teachers/adroit"
MAXC=3
read -r -a SETTINGS <<< "${EXP_M2_SETTINGS:-pen:n5}"
declare -A STEPS=([pen]=1000000 [door]=1000000)
SMOKE_STEPS=30000
read -r -a ARMS <<< "${EXP_M2_ARMS:-sac const_bc lqbc soft_lqbc e1 jsrl tgrl}"
SEEDS=(0 1 2)
COMMON=(--num-envs 32 --eval-envs 32 --eval-episodes 64 --eval-every 50000 --utd 0.5)
PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"
mkdir -p "$ROOT"

cpu_env() { export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; }
gpu_env() {
    export CUDA_VISIBLE_DEVICES="$GPU" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1 MUJOCO_GL=disable
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export MINARI_DATASETS_PATH=/tmp2/kevinlien/Q_temperture/artifacts/minari
    export WANDB_MODE="${EXP_M2_WANDB:-online}" WANDB_DIR="$ROOT/wandb" WANDB_SILENT=true
    mkdir -p "$WANDB_DIR"
}
note() { echo "$(date '+%F %T') $*" | tee -a "$ROOT/status"; }
gpu1_check() {
    [[ $(nvidia-smi -i "$GPU" --query-gpu=index --format=csv,noheader) == 1 ]] || { note "GPU UUID is not index 1"; return 1; }
    local me pid owner
    me=$(id -un)
    for pid in $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader); do
        owner=$(ps -o user= -p "$pid" | tr -d ' ')
        [[ "$owner" == "$me" ]] || { note "GPU 1 used by $owner pid $pid"; return 1; }
    done
}
detach() {
    local name=$1; shift
    local snap="$ROOT/source-$name"
    [[ ! -e "$snap" ]] || snap="$snap-$(date +%H%M%S)"
    mkdir -p "$snap/experiments" "$snap/scripts"
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_m2.sh "$snap/scripts/"; cp -r repro "$snap/"
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_M2_REPO="$PWD" EXP_M2_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_m2.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "EXP_M2 $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_M2_SRC:-$PWD}"

busy() {   # every GPU-1 job of every experiment (one shared 3-slot pool)
    pgrep -fc "experiments/(exp6_sac_lqbc|exp_001_sac_baselines|exp_b2_run|exp_b3_run|exp_b3_bc|exp_b4_run|exp_b4_teacher|exp_b6_mix|exp_m1_teacher)\.py" || true
}
worker() {  # arm setting seed out steps [extra...]
    local arm=$1 maze=${2%%:*} tag=${2##*:} seed=$3 out=$4 steps=$5; shift 5
    local t="$TDIR/${maze}_${tag}.pt" cmd
    case $arm in
    sac) cmd=("$SRC/experiments/exp6_sac_lqbc.py" --arm sac --teacher-tag none) ;;
    lqbc) cmd=("$SRC/experiments/exp6_sac_lqbc.py" --arm lqbc --teacher "$t" --teacher-tag "$tag" --lambda2 1.0) ;;
    soft_lqbc) cmd=("$SRC/experiments/exp6_sac_lqbc.py" --arm soft_lqbc --teacher "$t" --teacher-tag "$tag" --temperature 0.3 --lambda2 1.0) ;;
    const_bc) cmd=("$SRC/experiments/exp6_sac_lqbc.py" --arm const_bc --teacher "$t" --teacher-tag "$tag" --lambda2 1.0 --bc-const-weight "${EXP_M2_BCW:-0.33}") ;;
    e1|jsrl|tgrl) cmd=("$SRC/experiments/exp_001_sac_baselines.py" --arm "$arm" --teacher "$t" --teacher-tag "$tag") ;;
    *) note "unknown arm $arm"; return 1 ;;
    esac
    "$PY" "${cmd[@]}" --seed "$seed" --env-id "adroit/$maze" --max-steps "$steps" --out-dir "$out" \
        --wandb-group "EXP_M2-$maze-$tag" "${COMMON[@]}" "$@" >"$out.log" 2>&1
}

cmd=${1:-}
case $cmd in
test)
    cpu_env
    taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_maze_env.py experiments/test_exp6_sac_lqbc.py
    ;;
run) detach "run" ;;
status) cat "$ROOT/status" ;;
_run)
    trap 'rc=$?; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN START: smoke then formal: settings ${SETTINGS[*]}, arms ${ARMS[*]}, seeds ${SEEDS[*]} (seed-major), ${COMMON[*]}"
    for x in "${SETTINGS[@]}"; do [[ -f "$TDIR/${x%%:*}_${x##*:}.pt" ]] || { note "missing teacher for $x"; exit 1; }; done
    gpu_env
    # queue order (user 2026-12-19): EXP_M1-b first; wait until all 6 of its runs have started
    for t in n100 n300; do for s in 0 1 2; do
        while [[ ! -e "$M1/antmaze-umaze-$t/const_bc-s$s/run.json" ]]; do sleep 60; done
    done; done
    note "EXP_M1-b fully started; EXP_M2 takes free slots"
    exec 9>"${EXP_M2_LOCK:-$M1/slot.lock}"   # EXP_M1's lock: the two chains never start runs at the same moment
    hold() {   # a free GPU-1 slot on two checks 20 s apart, and no cut-in job waiting
        flock 9
        while true; do
            while (( $(busy) >= MAXC )) || [[ -f "$PRIO" ]]; do sleep 20; done
            sleep 20
            (( $(busy) < MAXC )) && [[ ! -f "$PRIO" ]] && break
        done
        gpu1_check
    }
    start() {   # arm maze seed out steps [extra...]
        hold
        mkdir -p "$(dirname "$4")"
        note "start $1 $2 s$3 -> ${4#$ROOT/} ($5 steps)"
        worker "$@" &
        pids+=($!)
        sleep 30
        flock -u 9
    }
    pids=()
    # 1. smoke: the 7 arms on the first setting, seed 0, 30K steps (eval at 25K and 30K), W&B offline
    SM="$ROOT/smoke"
    m0=${SETTINGS[0]}
    if [[ ! -f "$SM/PASSED" ]]; then
        export WANDB_MODE=offline
        for a in "${ARMS[@]}"; do
            [[ -e "$SM/$a-s0/run.json" ]] || start "$a" "$m0" 0 "$SM/$a-s0" "$SMOKE_STEPS" --eval-every 25000
        done
        for p in "${pids[@]}"; do wait "$p" || true; done
        pids=()
        export WANDB_MODE="${EXP_M2_WANDB:-online}"
        if "$PY" - "$SM" "${ARMS[@]}" <<'PYEOF' >>"$ROOT/status"
import json, math, sys
from pathlib import Path
root, bad = Path(sys.argv[1]), []
for a in sys.argv[2:]:
    d = root / f"{a}-s0"
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()] if (d / "metrics.jsonl").exists() else []
    ev = [r for r in rows if "eval/success_rate" in r]
    last = ev[-1] if ev else {}
    nums = [v for v in last.values() if isinstance(v, float)]
    ok = run.get("status") == "completed" and len(ev) >= 1 and all(math.isfinite(v) for v in nums)
    print(f"  smoke {a}: {run.get('status')} step {run.get('train_env_steps')} evals {len(ev)} "
          f"success {last.get('eval/success_rate')} q {last.get('train/q_mean')} alpha {last.get('sac/alpha')} "
          f"teacher_frac {last.get('exec/teacher_fraction')} sps {last.get('perf/avg_sps')}")
    if not ok:
        bad.append(a)
sys.exit(1 if bad else 0)
PYEOF
        then date '+%F %T' > "$SM/PASSED"; note "SMOKE PASSED"
        else note "SMOKE FAILED: chain stops (see $SM/*.log)"; exit 1; fi
    fi
    # 2. formal: seed-major (seed -> setting -> arm)
    for s in "${SEEDS[@]}"; do for x in "${SETTINGS[@]}"; do for a in "${ARMS[@]}"; do
        # plain SAC ignores the teacher: one run per seed and maze (the first setting of that maze), shared
        [[ $a == sac && $x != "$(printf '%s\n' "${SETTINGS[@]}" | grep -m1 "^${x%%:*}:")" ]] && continue
        out="$ROOT/${x%%:*}-${x##*:}/$a-s$s"
        [[ -e "$out/run.json" ]] && continue
        start "$a" "$x" "$s" "$out" "${STEPS[${x%%:*}]}"
    done; done; done
    rc=0
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc)) && note "some run failed"
    note "CHAIN DONE"
    ;;
*) echo "usage: $0 test|run|status"; exit 1 ;;
esac
