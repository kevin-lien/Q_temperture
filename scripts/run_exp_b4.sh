#!/usr/bin/env bash
# EXP_B4: weak teacher (30-50%) from 100 demos (50 gave <= 0.21, 2026-12-15); IBRL soft, TIGER soft, random / Q selection, E1, LQBC
# (roadmap/EXP_B4_weak_teacher.md). GPU 1 only.
#   scripts/run_exp_b4.sh test            CPU tests (GPU hidden)
#   scripts/run_exp_b4.sh queue           detached chain: teachers -> selection -> smoke -> formal (21 runs)
#   scripts/run_exp_b4.sh extend STEPS    detached: resume every completed formal run from its ckpt.pt to STEPS
#   scripts/run_exp_b4.sh cutin           detached cut-in: flow teachers from 75 and 135 demos (look only, not used by RL)
#   scripts/run_exp_b4.sh cutin2          detached cut-in (row 67): A IBRL soft s0, 1M, demos NOT in the replay
#   scripts/run_exp_b4.sh status          show the status file
#   scripts/run_exp_b4.sh results         figures / tables (CPU)
set -euo pipefail
cd "${EXP_B4_REPO:-$(dirname "$0")/..}"
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
DEMOS=/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/demos/stackcube_rl_demos100.pt
MAP="$PWD/runs/tmp2/EXP_B2/mapping.json"
ROOT="$PWD/runs/tmp2/EXP_B4"
TD="$ROOT/teacher_d100"           # 50-demo attempt kept in $ROOT/teacher (no ckpt in range)
MAXC=3                                  # GPU 1: at most 3 ManiSkill jobs (all experiments together)
FSTEPS="${EXP_B4_FORMAL_STEPS:-1000000}"
SSTEPS=50000
ARMS_ORDER=(ibrl_soft tiger_soft rand_rand rand_qboot q_randboot e1 lqbc)
PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"
mkdir -p "$ROOT"

cpu_env() { export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=4; }
gpu_env() {
    export CUDA_VISIBLE_DEVICES="$GPU" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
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
    [[ ! -e "$snap" ]] || snap="$snap-$(date +%H%M%S)"   # never delete a snapshot a running worker may use
    mkdir -p "$snap/experiments" "$snap/scripts"
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_b4.sh "$snap/scripts/"; cp -r repro "$snap/"   # maniskill_core imports repro.jsrl
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_B4_REPO="$PWD" EXP_B4_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_b4.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "EXP_B4 $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_B4_SRC:-$PWD}"

# ---- shared GPU-1 slots (EXP_B2 / B3 / B4 workers and teacher jobs all count) ----------------------------
busy() {
    echo $(( $(pgrep -fc "experiments/exp_b2_run.py" || true) + $(pgrep -fc "experiments/exp_b3_(run|bc).py" || true) \
             + $(pgrep -fc "experiments/exp_b4_(run|teacher).py" || true) ))
}
slot_free() { (( $(busy) < MAXC )) && [[ ! -e "$PRIO" ]]; }
wait_slot() {   # a free slot (and no cut-in waiting) on two checks 20 s apart
    while true; do
        while ! slot_free; do sleep 20; done
        sleep 20
        slot_free && break
    done
    gpu1_check
}

teacher_path() { "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['teacher_file'])" "$TD/flow/ckpt_eval.json"; }
worker() {  # arm seed steps outdir [extra...]
    local arm=$1 seed=$2 steps=$3 out=$4; shift 4
    "$PY" "$SRC/experiments/exp_b4_run.py" --arm "$arm" --seed "$seed" --max-steps "$steps" --out-dir "$out" \
        --demos "$DEMOS" --teacher "$(teacher_path)" --bc-eval "$TD/flow/bc_eval.json" --mapping "$MAP" "$@" \
        >>"$out.log" 2>&1
}
run_queue() {   # steps dir extra-args-string job...   (job = arm:seed); returns 1 if any run failed
    local steps=$1 dir=$2 extra=$3; shift 3
    local j rc=0 pids=()
    mkdir -p "$dir"
    for j in "$@"; do
        [[ -e "$dir/${j%%:*}-s${j##*:}/run.json" ]] && continue
        wait_slot
        note "start ${j%%:*} s${j##*:} ($steps steps) -> $dir"
        # shellcheck disable=SC2086
        worker "${j%%:*}" "${j##*:}" "$steps" "$dir/${j%%:*}-s${j##*:}" $extra &
        pids+=($!)
        sleep 45
    done
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    return $rc
}
check_runs() {  # dir steps job... : every run completed, reached steps, finite student success at every eval
    cpu_env
    "$PY" - "$@" <<'EOF'
import json, math, sys
d, steps, jobs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
bad = []
for j in jobs:
    arm, s = j.split(":")
    p = f"{d}/{arm}-s{s}"
    try:
        r = json.load(open(f"{p}/run.json"))
        rows = [json.loads(x) for x in open(f"{p}/metrics.jsonl")]
    except Exception as e:
        bad.append(f"{j}: {e!r}"); continue
    if r.get("status") != "completed" or r.get("train_env_steps", 0) < steps:
        bad.append(f"{j}: status {r.get('status')} at {r.get('train_env_steps')}")
    v = [x.get("eval_student/success") for x in rows]
    if not v or any(x is None or not math.isfinite(x) for x in v):
        bad.append(f"{j}: missing/non-finite student success")
    q = [x.get("train/q_mean") for x in rows if "train/q_mean" in x]
    if any(not math.isfinite(x) for x in q):
        bad.append(f"{j}: non-finite Q")
print("CHECK PASS" if not bad else "CHECK FAIL: " + "; ".join(bad))
sys.exit(1 if bad else 0)
EOF
}

cmd=${1:-}
case $cmd in
test)
    cpu_env
    taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp_b4.py
    ;;
queue) detach chain ;;
cutin) detach cutin ;;
cutin2) detach cutin2 ;;
extend)
    [[ -n "${2:-}" ]] || { echo "usage: $0 extend STEPS"; exit 1; }
    detach extend "$2" ;;
status) tail -40 "$ROOT/status" 2>/dev/null ;;
results)
    cpu_env
    taskset -c 0-3 "$PY" experiments/exp_b4_results.py --root "$ROOT"
    ;;
_chain)
    gpu_env; trap 'rc=$?; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN START (100 demos: teacher + replay): teachers (flow, mlp, mlp_chunk) -> selection [0.30, 0.50] -> smoke (7 arms x ${SSTEPS}) -> formal (7 arms x 3 seeds x ${FSTEPS})"
    # B4-1 teachers: train the three in parallel, then select one by one
    if ! { [[ -f "$TD/flow/ckpt_eval.json" ]] && grep -q '"pass": true' "$TD/flow/ckpt_eval.json"; }; then
        tp=()
        for k in flow mlp mlp_chunk; do
            [[ -f "$TD/$k/train_done.json" ]] && continue
            wait_slot
            mkdir -p "$TD/$k"
            note "teacher train START $k"
            "$PY" "$SRC/experiments/exp_b4_teacher.py" train --kind "$k" --demos "$DEMOS" --out-dir "$TD/$k" --save-every 2500 \
                > "$TD/$k.train.log" 2>&1 &
            tp+=($!)
            sleep 30
        done
        for p in ${tp[@]+"${tp[@]}"}; do wait "$p" || note "a teacher training failed"; done
        for k in flow mlp mlp_chunk; do
            wait_slot
            note "teacher select START $k"
            if "$PY" "$SRC/experiments/exp_b4_teacher.py" select --kind "$k" --out-dir "$TD/$k" --mapping "$MAP" \
                    --teacher-out "$PWD/teachers/stackcube_${k/_/}bc_demos100_pXX.pt" > "$TD/$k.select.log" 2>&1; then
                note "teacher $k: $(tail -1 "$TD/$k.select.log")"
            else
                note "teacher $k: NO checkpoint in [0.30, 0.50] ($(tail -1 "$TD/$k.select.log"))"
            fi
        done
        grep -q '"pass": true' "$TD/flow/ckpt_eval.json" || { note "FLOW TEACHER NOT IN RANGE: chain stops (report to user)"; exit 3; }
    fi
    # B4-2 smoke: every arm, seed 0, 50k; ibrl_soft also resumed to 75k (checkpoint test)
    if [[ ! -f "$ROOT/smoke/PASS" ]]; then
        note "SMOKE START"
        SJ=(); for a in "${ARMS_ORDER[@]}"; do SJ+=("$a:0"); done
        run_queue "$SSTEPS" "$ROOT/smoke" "--ckpt-every 25000 --wandb-group EXP_B4-smoke" "${SJ[@]}" || note "SMOKE some run failed"
        wait_slot
        note "smoke resume test ibrl_soft s0 -> 75000"
        worker ibrl_soft 0 75000 "$ROOT/smoke/ibrl_soft-s0" --resume --ckpt-every 25000 --wandb-group EXP_B4-smoke \
            || note "SMOKE resume failed"
        if out=$(check_runs "$ROOT/smoke" "$SSTEPS" "${SJ[@]}") && check_runs "$ROOT/smoke" 75000 ibrl_soft:0 >/dev/null; then
            touch "$ROOT/smoke/PASS"; note "SMOKE PASS"
        else
            note "SMOKE $out: chain stops"; exit 4
        fi
        gpu_env
    fi
    # B4-3 formal, seed-major
    FJ=(); for s in 0 1 2; do for a in "${ARMS_ORDER[@]}"; do FJ+=("$a:$s"); done; done
    note "FORMAL START: ${#FJ[@]} runs x $FSTEPS, seed-major (${ARMS_ORDER[*]})"
    run_queue "$FSTEPS" "$ROOT/formal" "" "${FJ[@]}" || note "FORMAL some run failed"
    out=$(check_runs "$ROOT/formal" "$FSTEPS" "${FJ[@]}") || true
    note "FORMAL $out"
    (cpu_env; "$PY" "$SRC/experiments/exp_b4_results.py" --root "$ROOT" >/dev/null 2>&1) || true
    note "CHAIN DONE"
    ;;
_cutin)
    # cut-in (rows 65, 66): flow BC teacher from 75 and 135 demos, same recipe as row 34 (100K steps, ckpt every 2.5K),
    # selection scans every ckpt. Takes the next free GPU-1 slots before any queued run; never stops a running one.
    gpu_env
    CS="$ROOT/cutin_status"
    cnote() { echo "$(date '+%F %T') $*" | tee -a "$CS" >> "$ROOT/status"; }
    flag_on()  { echo "EXP_B4 cutin $(date '+%F %T')" > "$PRIO"; }
    flag_off() { [[ -f "$PRIO" ]] && grep -q "^EXP_B4 cutin" "$PRIO" && rm -f "$PRIO"; true; }
    trap 'rc=$?; flag_off; ((rc)) && cnote "CUTIN FAILED rc=$rc"' EXIT
    cut_slot() {   # free slot on two checks 20 s apart; the flag keeps other schedulers from starting meanwhile
        flag_on
        while true; do
            while (( $(busy) >= MAXC )); do sleep 20; done
            sleep 20
            (( $(busy) < MAXC )) && break
        done
        gpu1_check; flag_off
    }
    cnote "CUTIN START: flow teachers d75, d135 (100K steps, ckpt every 2.5K)"
    tp=()
    for n in 75 135; do
        d="$ROOT/teacher_d$n/flow"
        [[ -f "$d/train_done.json" ]] && continue
        cut_slot; mkdir -p "$d"
        cnote "teacher train START d$n"
        "$PY" "$SRC/experiments/exp_b4_teacher.py" train --kind flow --save-every 2500 \
            --demos "/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/demos/stackcube_rl_demos$n.pt" \
            --out-dir "$d" > "$ROOT/teacher_d$n/flow.train.log" 2>&1 &
        tp+=($!)
        sleep 30
    done
    for p in ${tp[@]+"${tp[@]}"}; do wait "$p" || cnote "a cut-in teacher training failed"; done
    for n in 75 135; do
        cut_slot
        cnote "teacher select START d$n"
        "$PY" "$SRC/experiments/exp_b4_teacher.py" select --kind flow --out-dir "$ROOT/teacher_d$n/flow" --mapping "$MAP" \
            --teacher-out "$PWD/teachers/stackcube_flowbc_demos${n}_pXX.pt" > "$ROOT/teacher_d$n/flow.select.log" 2>&1 || true
        cnote "teacher d$n: $(tail -1 "$ROOT/teacher_d$n/flow.select.log")"
    done
    cnote "CUTIN DONE"
    ;;
_cutin2)
    # cut-in row 67: A IBRL soft s0 with the same 100-demo teacher, but the replay starts empty (no demos),
    # to measure what the demos in the replay are worth. Next free GPU-1 slot before any queued run.
    gpu_env
    CS="$ROOT/cutin_status"
    cnote() { echo "$(date '+%F %T') $*" | tee -a "$CS" >> "$ROOT/status"; }
    flag_off() { [[ -f "$PRIO" ]] && grep -q "^EXP_B4 cutin" "$PRIO" && rm -f "$PRIO"; true; }
    trap 'rc=$?; flag_off; ((rc)) && cnote "CUTIN2 FAILED rc=$rc"' EXIT
    D="$ROOT/cutin/ibrl_soft_nodemo-s0"
    mkdir -p "$ROOT/cutin"
    cnote "CUTIN2 START: ibrl_soft s0, no demos in replay, 1M -> $D"
    echo "EXP_B4 cutin2 $(date '+%F %T')" > "$PRIO"
    while true; do
        while (( $(busy) >= MAXC )); do sleep 20; done
        sleep 20
        (( $(busy) < MAXC )) && break
    done
    gpu1_check; flag_off
    cnote "start ibrl_soft_nodemo s0 (1000000 steps)"
    if worker ibrl_soft 0 1000000 "$D" --no-demo-replay --wandb-group EXP_B4-cutin; then
        cnote "CUTIN2 DONE"
    else
        cnote "CUTIN2 run failed"; exit 1
    fi
    ;;
_extend)
    gpu_env; trap 'rc=$?; ((rc)) && note "EXTEND FAILED rc=$rc"' EXIT
    new=$2
    note "EXTEND START: resume completed formal runs to $new steps, seed-major"
    pids=(); rc=0
    for s in 0 1 2; do for a in "${ARMS_ORDER[@]}"; do
        d="$ROOT/formal/$a-s$s"
        [[ -f "$d/ckpt.pt" ]] || continue
        wait_slot
        note "resume $a s$s -> $new"
        worker "$a" "$s" "$new" "$d" --resume &
        pids+=($!)
        sleep 45
    done; done
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc == 0)) && note "EXTEND DONE" || note "EXTEND some run failed"
    ;;
*) sed -n 2,8p "$0"; exit 1 ;;
esac
