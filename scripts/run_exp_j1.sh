#!/usr/bin/env bash
# EXP_J1 (roadmap/EXP_J1_rollin_lqbc.md): teacher roll-in + Q-filtered BC on the exp_001 setting (sparse StackCube-v1,
# zero demos, SAC, 256 GPU envs, 3M steps), BC teachers n50 (6.6%) and n75 (15.0%) from teachers/exp5_demo_count/.
#   method A  roll_soft : JSRL-Curriculum prefix + soft LQBC          (experiments/exp_001_sac_baselines.py)
#   method B' qhand     : Q-handover prefix + LCB soft LQBC           (experiments/exp_001_sac_baselines.py)
# Seeds 1 and 2 (user 2026-12-19). After them, same-machine references for the figure: jsrl n75 and soft_lqbc n50,
# seeds 1-2 (exp_001 has no local curves for these two). GPU 1 only, at most 3 runs at once (shared pool).
#   bash scripts/run_exp_j1.sh test     CPU unit tests (GPU hidden)
#   bash scripts/run_exp_j1.sh run      detached chain: smoke (2 arms x 60K, n50, seed 1) -> formal -> references
#   bash scripts/run_exp_j1.sh status
set -euo pipefail
cd "${EXP_J1_REPO:-$(dirname "$0")/..}"
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
ROOT="$PWD/runs/tmp2/EXP_J1"
TDIR="$PWD/teachers/exp5_demo_count"
MAXC=3
read -r -a TAGS <<< "${EXP_J1_TAGS:-n50 n75}"
read -r -a ARMS <<< "${EXP_J1_ARMS:-roll_soft qhand}"
read -r -a SEEDS <<< "${EXP_J1_SEEDS:-1 2}"
REFS=("jsrl:n75" "soft_lqbc:n50")      # arm:teacher, run after the formal runs, same seeds
STEPS=3000000
SMOKE_STEPS=60000
PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"
mkdir -p "$ROOT"

cpu_env() { export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; }
gpu_env() {
    export CUDA_VISIBLE_DEVICES="$GPU" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export WANDB_MODE="${EXP_J1_WANDB:-online}" WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}"
    export WANDB_DIR="$ROOT/wandb" WANDB_SILENT=true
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
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_j1.sh "$snap/scripts/"; cp -r repro "$snap/"
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_J1_REPO="$PWD" EXP_J1_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_j1.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "EXP_J1 $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_J1_SRC:-$PWD}"

busy() {   # every GPU-1 job of every experiment (one shared 3-slot pool)
    pgrep -fc "experiments/(exp6_sac_lqbc|exp_001_sac_baselines|exp_b2_run|exp_b3_run|exp_b3_bc|exp_b4_run|exp_b4_teacher|exp_b6_mix|exp_m1_teacher)\.py" || true
}
worker() {  # arm tag seed out steps [extra...]
    local arm=$1 tag=$2 seed=$3 out=$4 steps=$5; shift 5
    local t="$TDIR/stackcube_${tag}.pt" cmd
    case $arm in
    roll_soft|qhand|jsrl) cmd=("$SRC/experiments/exp_001_sac_baselines.py" --arm "$arm" --teacher "$t" --teacher-tag "$tag") ;;
    soft_lqbc) cmd=("$SRC/experiments/exp6_sac_lqbc.py" --arm soft_lqbc --teacher "$t" --teacher-tag "$tag" --temperature 0.3 --lambda2 1.0) ;;
    *) note "unknown arm $arm"; return 1 ;;
    esac
    "$PY" "${cmd[@]}" --seed "$seed" --max-steps "$steps" --out-dir "$out" --wandb-group "EXP_J1-$tag" "$@" >"$out.log" 2>&1
}

cmd=${1:-}
case $cmd in
test)
    cpu_env
    taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp_001_sac_baselines.py experiments/test_exp6_sac_lqbc.py
    ;;
run) detach "run" ;;
status) cat "$ROOT/status" ;;
_run)
    trap 'rc=$?; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN START: smoke then formal: teachers ${TAGS[*]}, arms ${ARMS[*]}, seeds ${SEEDS[*]} (seed-major), then refs ${REFS[*]}"
    for t in "${TAGS[@]}"; do [[ -f "$TDIR/stackcube_$t.pt" ]] || { note "missing teacher $t"; exit 1; }; done
    gpu_env
    exec 9>"$ROOT/slot.lock"
    hold() {   # a free GPU-1 slot on two checks 20 s apart, and no cut-in job waiting
        flock 9
        while true; do
            while (( $(busy) >= MAXC )) || [[ -f "$PRIO" ]]; do sleep 20; done
            sleep 20
            (( $(busy) < MAXC )) && [[ ! -f "$PRIO" ]] && break
        done
        gpu1_check
    }
    start() {   # arm tag seed out steps [extra...]
        hold
        mkdir -p "$(dirname "$4")"
        note "start $1 $2 s$3 -> ${4#$ROOT/} ($5 steps)"
        worker "$@" &
        pids+=($!)
        sleep 30
        flock -u 9
    }
    pids=()
    # 1. smoke: both arms, teacher n50, seed 1, 60K steps (evals at 30K, 60K), W&B offline
    SM="$ROOT/smoke"
    if [[ ! -f "$SM/PASSED" ]]; then
        export WANDB_MODE=offline
        for a in "${ARMS[@]}"; do
            [[ -e "$SM/$a-s1/run.json" ]] || start "$a" "${TAGS[0]}" 1 "$SM/$a-s1" "$SMOKE_STEPS" --eval-every 30000
        done
        for p in "${pids[@]}"; do wait "$p" || true; done
        pids=()
        export WANDB_MODE="${EXP_J1_WANDB:-online}"
        if "$PY" - "$SM" "${ARMS[@]}" <<'PYEOF' >>"$ROOT/status"
import json, math, sys
from pathlib import Path
root, bad = Path(sys.argv[1]), []
for a in sys.argv[2:]:
    d = root / f"{a}-s1"
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()] if (d / "metrics.jsonl").exists() else []
    ev = [r for r in rows if "eval/success_rate" in r]
    last = ev[-1] if ev else {}
    nums = [v for v in last.values() if isinstance(v, float)]
    ok = (run.get("status") == "completed" and len(ev) >= 2 and all(math.isfinite(v) for v in nums)
          and "bc/soft_weight_mean" in last and last.get("exec/teacher_steps_total", 0) > 0)
    print(f"  smoke {a}: {run.get('status')} step {run.get('train_env_steps')} evals {len(ev)} "
          f"success {last.get('eval/success_rate')} teacher_frac {last.get('exec/teacher_fraction')} "
          f"bc_w {last.get('bc/soft_weight_mean')} prefix {last.get('jsrl/horizon')} "
          f"handover {last.get('qhand/handover_step_mean')} q {last.get('train/q_mean')} sps {last.get('perf/avg_sps')}")
    if not ok:
        bad.append(a)
sys.exit(1 if bad else 0)
PYEOF
        then date '+%F %T' > "$SM/PASSED"; note "SMOKE PASSED"
        else note "SMOKE FAILED: chain stops (see $SM/*.log)"; exit 1; fi
    fi
    # 2. formal: seed-major (seed -> teacher -> arm); 3. references (same order) after them
    for s in "${SEEDS[@]}"; do for t in "${TAGS[@]}"; do for a in "${ARMS[@]}"; do
        out="$ROOT/$t/$a-s$s"
        [[ -e "$out/run.json" ]] || start "$a" "$t" "$s" "$out" "$STEPS"
    done; done; done
    for s in "${SEEDS[@]}"; do for r in "${REFS[@]}"; do
        a=${r%%:*} t=${r##*:}
        out="$ROOT/$t/$a-s$s"
        [[ -e "$out/run.json" ]] || start "$a" "$t" "$s" "$out" "$STEPS"
    done; done
    rc=0
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc)) && note "some run failed"
    note "CHAIN DONE"
    ;;
*) echo "usage: $0 test|run|status"; exit 1 ;;
esac
