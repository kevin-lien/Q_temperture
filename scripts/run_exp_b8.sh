#!/usr/bin/env bash
# EXP_B8 (roadmap/EXP_B8_sac.md): EXP_B7 settings 1-4 (N = 10, 20, 25, 50 demos; the B7 MLP BC teacher of that N,
# the same N demos in the replay) with a SAC learner instead of TD3: n-step 1, gamma 0.99, UTD 0.5 (update every 2
# env steps x 256 envs = 128 updates per 256 steps), lr 1e-4, width 256, batch 256, replay 2M. Arms: IBRL soft, E1,
# LQBC, plain SAC (noteach: demos in replay, no teacher). 2M steps, seeds 0-2. GPU 1 only, at most 3 ManiSkill jobs.
#   bash scripts/run_exp_b8.sh test     CPU unit tests (GPU hidden)
#   bash scripts/run_exp_b8.sh run      detached chain: smoke (cut-in: 4 arms x 30K + resume test) -> 48 formal runs
#   bash scripts/run_exp_b8.sh status
set -euo pipefail
cd "${EXP_B8_REPO:-$(dirname "$0")/..}"
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
DD=/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/demos
MAP="$PWD/runs/tmp2/EXP_B2/mapping.json"
B7T="$PWD/runs/tmp2/EXP_B7/teacher"     # the B7 MLP BC teachers (same format, reused)
ROOT="$PWD/runs/tmp2/EXP_B8"
MAXC=3
STEPS="${EXP_B8_STEPS:-2000000}"
SMOKE_STEPS=30000
ARMS=(ibrl_soft e1 lqbc noteach)
NS=(20 25 50 10)                        # within a seed: N = 10 last (all arms were 0 at N = 10 in EXP_B7)
SEEDS=(0 1 2)
# replay 2M (the demos are never overwritten); LQBC label buffer = the B7 default 1M (most recent 1M visited states):
# a 2M label buffer made LQBC ~4.2 GB and the third run on GPU 1 ran out of memory (14:46, row 252)
LEARNER=(--algo sac --nstep 1 --gamma 0.99 --update-every 2 --lr 1e-4 --buffer-size 2000000)
NEED_MIB=4300                           # free GPU-1 memory needed before a start (a B8 run peaks at ~3.8-4.0 GB)
PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"
mkdir -p "$ROOT"

cpu_env() { export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; }
gpu_env() {
    export CUDA_VISIBLE_DEVICES="$GPU" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export WANDB_MODE=online WANDB_DIR="$ROOT/wandb" WANDB_SILENT=true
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
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_b8.sh "$snap/scripts/"; cp -r repro "$snap/"
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_B8_REPO="$PWD" EXP_B8_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_b8.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "EXP_B8 $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_B8_SRC:-$PWD}"

busy() {
    echo $(( $(pgrep -fc "experiments/exp_b2_run.py" || true) + $(pgrep -fc "experiments/exp_b3_(run|bc).py" || true) \
             + $(pgrep -fc "experiments/exp_b4_(run|teacher).py" || true) + $(pgrep -fc "experiments/exp_b6_mix.py" || true) ))
}
flag_on()  { echo "EXP_B8 cutin $(date '+%F %T')" > "$PRIO"; }
flag_off() { [[ -f "$PRIO" ]] && grep -q "^EXP_B8 cutin" "$PRIO" && rm -f "$PRIO"; true; }
teacher_file() { "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['teacher_file'])" "$B7T/d$1/ckpt_eval.json"; }
worker() {  # arm n seed out steps [extra args...]
    local arm=$1 n=$2 seed=$3 out=$4 steps=$5; shift 5
    "$PY" "$SRC/experiments/exp_b4_run.py" --arm "$arm" --seed "$seed" --max-steps "$steps" --out-dir "$out" \
        --demos "$DD/stackcube_rl_demos$n.pt" --teacher "$(teacher_file "$n")" --bc-eval "$B7T/d$n/bc_eval.json" \
        --mapping "$MAP" --wandb-group EXP_B8 "${LEARNER[@]}" "$@" >>"$out.log" 2>&1
}

cmd=${1:-}
case $cmd in
test)
    cpu_env
    taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp_b4.py
    ;;
run) detach "run" ;;
status) cat "$ROOT/status" ;;
_run)
    trap 'rc=$?; flag_off; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN START: smoke (cut-in) then formal: N ${NS[*]}, arms ${ARMS[*]}, seeds ${SEEDS[*]} (seed-major), $STEPS steps, ${LEARNER[*]}"
    for n in "${NS[@]}"; do
        [[ -f "$B7T/d$n/ckpt_eval.json" && -f "$DD/stackcube_rl_demos$n.pt" ]] || { note "missing B7 teacher or demos for N = $n"; exit 1; }
    done
    gpu_env
    exec 9>"${EXP_B8_LOCK:-$ROOT/slot.lock}"   # a new chain after a restart uses a new lock (old workers keep fd 9)
    free_mib() { nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '; }
    other_flag() { [[ -f "$PRIO" ]] && ! grep -q "^EXP_B8 cutin" "$PRIO"; }
    hold() {   # cut|normal: lock, then a free GPU-1 slot on two checks 20 s apart
        local cut=$1
        flock 9
        [[ $cut == cut ]] && flag_on
        while true; do
            while (( $(busy) >= MAXC )) || (( $(free_mib) < NEED_MIB )) || { [[ $cut == normal ]] && other_flag; }; do
                [[ $cut == cut ]] && flag_on; sleep 20; done
            sleep 20
            (( $(busy) < MAXC )) && (( $(free_mib) >= NEED_MIB )) && { [[ $cut == cut ]] || ! other_flag; } && break
        done
        gpu1_check
    }
    start() {   # mode arm n seed out steps [extra...]
        local mode=$1 t; shift
        hold "$mode"
        mkdir -p "$(dirname "$4")"
        note "start $1 d$2 s$3 -> ${4#$ROOT/} ($5 steps$([[ $mode == cut ]] && echo ", cut-in"))"
        worker "$@" &
        pids+=($!)
        sleep 15; [[ $mode == cut ]] && flag_off
        # keep the lock until this run has taken its full GPU memory (CUDA graph captured at 10K steps: the first
        # metrics row with updates > 0, at 25K), so the next free-memory check sees it; at most 6 min
        for t in $(seq 36); do
            grep -q '"perf/updates": [1-9]' "$4/metrics.jsonl" 2>/dev/null && break
            kill -0 "${pids[-1]}" 2>/dev/null || break
            sleep 10
        done
        flock -u 9; sleep 5
    }
    oom_retry() {   # out: a run that failed with CUDA out of memory is moved aside (kept) so it runs again
        local out=$1
        [[ -f "$out/run.json" ]] && "$PY" -c "import json,sys;r=json.load(open(sys.argv[1]));sys.exit(0 if r.get('status')=='failed' and 'out of memory' in r.get('error','') else 1)" "$out/run.json" || return 0
        mv "$out" "$out.oom-$(date +%H%M%S)"; mv "$out.log" "$out.oom-$(date +%H%M%S).log" 2>/dev/null || true
        note "re-queue ${out#$ROOT/} (CUDA out of memory; old dir kept as .oom-*)"
    }
    # 1. smoke (cut-in): the 4 arms, N = 25, seed 0, 30K steps (checkpoint every 12.8K), then LQBC resumed to 45K
    pids=()
    SM="$ROOT/smoke/d25"
    if [[ ! -f "$ROOT/smoke/PASSED" ]]; then
        for a in "${ARMS[@]}"; do
            [[ -e "$SM/$a-s0/run.json" ]] || start cut "$a" 25 0 "$SM/$a-s0" "$SMOKE_STEPS" --ckpt-every 12800 --no-wandb
        done
        for p in "${pids[@]}"; do wait "$p" || true; done
        pids=()
        start cut lqbc 25 0 "$SM/lqbc-s0" 45000 --ckpt-every 12800 --no-wandb --resume
        wait "${pids[-1]}" || true
        pids=()
        if "$PY" - "$ROOT/smoke" <<'PYEOF' >>"$ROOT/status"
import json, math, sys
from pathlib import Path
root, bad, lines = Path(sys.argv[1]), [], []
for a in ("ibrl_soft", "e1", "lqbc", "noteach"):
    d = root / "d25" / f"{a}-s0"
    run = json.loads((d / "run.json").read_text())
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    tr = [r for r in rows if "sac/alpha" in r]
    last = tr[-1] if tr else {}
    vals = [v for k, v in last.items() if isinstance(v, float)]
    ok = run.get("status") == "completed" and tr and all(math.isfinite(v) for v in vals) and last["sac/alpha"] < 1.0
    if a == "lqbc":
        ok = ok and len(run.get("resumes", [])) == 1 and run.get("train_env_steps", 0) >= 45000 and "lqbc/bc_loss" in last
    lines.append(f"  smoke {a}: {run.get('status')} step {run.get('train_env_steps')} alpha {last.get('sac/alpha')} "
                 f"entropy {last.get('sac/entropy')} q {last.get('train/q_mean')} teacher_frac {last.get('exec/teacher_frac')} "
                 f"sps {last.get('perf/avg_sps')} F512 {run.get('final_eval', {}).get('eval_student/success')}")
    if not ok:
        bad.append(a)
print("\n".join(lines))
sys.exit(1 if bad else 0)
PYEOF
        then date '+%F %T' > "$ROOT/smoke/PASSED"; note "SMOKE PASSED"
        else note "SMOKE FAILED: chain stops (see $ROOT/smoke/*.log)"; exit 1; fi
    fi
    # 2. formal: seed-major (seed -> N -> arm), normal queued runs; passes 2-3 re-run runs that ran out of memory
    for pass in 1 2 3; do
        for s in "${SEEDS[@]}"; do for n in "${NS[@]}"; do for a in "${ARMS[@]}"; do
            out="$ROOT/d$n/$a-s$s"
            oom_retry "$out"
            [[ -e "$out/run.json" ]] && continue
            start normal "$a" "$n" "$s" "$out" "$STEPS"
        done; done; done
        ((pass < 3)) && while (( $(busy) >= MAXC )); do sleep 60; done
    done
    flag_off
    rc=0
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc)) && note "some run failed"
    ( cpu_env; "$PY" "$SRC/experiments/exp_b_results.py" b8 > "$ROOT/results.log" 2>&1 ) || note "results script failed"
    note "CHAIN DONE"
    ;;
*) echo "usage: $0 test|run|status"; exit 1 ;;
esac
