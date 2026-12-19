#!/usr/bin/env bash
# EXP_B5: very weak teacher (flow BC from 50 demos, ~0.09) + 50 demos in the replay; the 7 EXP_B4 arms plus
# H Explore (ours: shell exploration around the teacher), I Gauss (control of H), J no teacher
# (roadmap/EXP_B5_explore.md). Same worker as EXP_B4 (experiments/exp_b4_run.py). GPU 1 only.
#   scripts/run_exp_b5.sh test            CPU tests (GPU hidden)
#   scripts/run_exp_b5.sh queue           detached chain: teacher check -> smoke (new arms) -> formal (30 runs)
#   scripts/run_exp_b5.sh extend STEPS    detached: resume every completed formal run from its ckpt.pt to STEPS
#   scripts/run_exp_b5.sh cutin_mlp       detached cut-in EXP_B5-2 (row 102): EXP_B2 w256 setup (200 demos) but the older MLP BC teacher
#   scripts/run_exp_b5.sh status          show the status file
set -euo pipefail
cd "${EXP_B5_REPO:-$(dirname "$0")/..}"
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
DEMOS=/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/demos/stackcube_rl_demos50.pt
SRC_CKPT="$PWD/runs/tmp2/EXP_B4/teacher/flow/ckpt_s100000.pt"   # 50-demo flow, last ckpt (0.094 on 512 episodes)
MAP="$PWD/runs/tmp2/EXP_B2/mapping.json"
ROOT="$PWD/runs/tmp2/EXP_B5"
TD="$ROOT/teacher"
MAXC=3                                  # GPU 1: at most 3 ManiSkill jobs (all experiments together)
FSTEPS="${EXP_B5_FORMAL_STEPS:-1000000}"
SSTEPS=50000
ARMS_ORDER=(ibrl_soft tiger_soft rand_rand rand_qboot q_randboot e1 lqbc explore gauss noteach)
NEW_ARMS=(explore gauss noteach)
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
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_b5.sh "$snap/scripts/"; cp -r repro "$snap/"   # maniskill_core imports repro.jsrl
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_B5_REPO="$PWD" EXP_B5_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_b5.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "EXP_B5 $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_B5_SRC:-$PWD}"

# ---- shared GPU-1 slots (EXP_B2 / B3 / B4 / B5 workers and teacher jobs all count; B5 uses the B4 worker) ----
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
        --demos "$DEMOS" --teacher "$(teacher_path)" --bc-eval "$TD/flow/bc_eval.json" --mapping "$MAP" \
        --wandb-group "${WGROUP:-EXP_B5}" "$@" >>"$out.log" 2>&1
}
run_queue() {   # steps dir job...   (job = arm:seed); returns 1 if any run failed
    local steps=$1 dir=$2; shift 2
    local j rc=0 pids=()
    mkdir -p "$dir"
    for j in "$@"; do
        [[ -e "$dir/${j%%:*}-s${j##*:}/run.json" ]] && continue
        wait_slot
        note "start ${j%%:*} s${j##*:} ($steps steps) -> $dir"
        worker "${j%%:*}" "${j##*:}" "$steps" "$dir/${j%%:*}-s${j##*:}" &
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
    if arm == "noteach" and r.get("teacher_queries_total", 1) != 0:
        bad.append(f"{j}: no-teacher arm queried the teacher")
    if arm in ("explore", "gauss") and not any("explore/dist_mean" in x for x in rows):
        bad.append(f"{j}: no explore/dist_mean logged")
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
cutin_mlp) detach cutin_mlp ;;
extend)
    [[ -n "${2:-}" ]] || { echo "usage: $0 extend STEPS"; exit 1; }
    detach extend "$2" ;;
status) tail -40 "$ROOT/status" 2>/dev/null ;;
_chain)
    gpu_env; trap 'rc=$?; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN START: teacher check (50-demo flow, [0.05, 0.15]) -> smoke (${NEW_ARMS[*]} x ${SSTEPS}) -> formal (${#ARMS_ORDER[@]} arms x 3 seeds x ${FSTEPS})"
    # B5-1 teacher: the EXP_B4 50-demo flow, last checkpoint; re-measured here (step + chunk mode, lambda_env)
    if ! { [[ -f "$TD/flow/ckpt_eval.json" ]] && grep -q '"pass": true' "$TD/flow/ckpt_eval.json"; }; then
        mkdir -p "$TD/flow"
        [[ -e "$TD/flow/ckpt_s100000.pt" ]] || ln -s "$SRC_CKPT" "$TD/flow/ckpt_s100000.pt"
        wait_slot
        note "teacher select START flow"
        if "$PY" "$SRC/experiments/exp_b4_teacher.py" select --kind flow --out-dir "$TD/flow" --mapping "$MAP" \
                --lo 0.05 --hi 0.15 --teacher-out "$PWD/teachers/stackcube_flowbc_demos50_pXX.pt" > "$TD/flow.select.log" 2>&1; then
            note "teacher flow: $(tail -1 "$TD/flow.select.log")"
        else
            note "TEACHER NOT IN [0.05, 0.15]: chain stops (report to user) ($(tail -1 "$TD/flow.select.log"))"; exit 3
        fi
    fi
    # B5-2 smoke: only the new arms (the 7 EXP_B4 arms passed their smoke in EXP_B4), seed 0, 50k
    if [[ ! -f "$ROOT/smoke/PASS" ]]; then
        note "SMOKE START"
        SJ=(); for a in "${NEW_ARMS[@]}"; do SJ+=("$a:0"); done
        WGROUP=EXP_B5-smoke run_queue "$SSTEPS" "$ROOT/smoke" "${SJ[@]}" || note "SMOKE some run failed"
        if out=$(check_runs "$ROOT/smoke" "$SSTEPS" "${SJ[@]}"); then
            touch "$ROOT/smoke/PASS"; note "SMOKE PASS"
        else
            note "SMOKE $out: chain stops"; exit 4
        fi
        gpu_env
    fi
    # B5-3 formal, seed-major
    FJ=(); for s in 0 1 2; do for a in "${ARMS_ORDER[@]}"; do FJ+=("$a:$s"); done; done
    note "FORMAL START: ${#FJ[@]} runs x $FSTEPS, seed-major (${ARMS_ORDER[*]})"
    run_queue "$FSTEPS" "$ROOT/formal" "${FJ[@]}" || note "FORMAL some run failed"
    out=$(check_runs "$ROOT/formal" "$FSTEPS" "${FJ[@]}") || true
    note "FORMAL $out"
    note "CHAIN DONE"
    ;;
_cutin_mlp)
    # EXP_B5-2: does the flow teacher matter? Same learner and data as the EXP_B2 width-256 ablation (flow 0.62,
    # 200 demos in the replay, 3 seeds), but the teacher is the older IBRL-recipe MLP BC from the same 200 demos.
    gpu_env
    R2="$PWD/runs/tmp2/EXP_B5_2"; T2="$R2/teacher"
    D200=/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/demos/stackcube_rl_demos200.pt
    MLP="$PWD/runs/tmp2/maniskill-stackcube/teachers/bc_demos200.pt"
    mkdir -p "$T2"
    cnote() { echo "$(date '+%F %T') $*" | tee -a "$R2/status"; }
    flag_on()  { echo "EXP_B5-2 cutin $(date '+%F %T')" > "$PRIO"; }
    flag_off() { [[ -f "$PRIO" ]] && grep -q "^EXP_B5-2 cutin" "$PRIO" && rm -f "$PRIO"; true; }
    trap 'rc=$?; flag_off; ((rc)) && cnote "CUTIN FAILED rc=$rc"' EXIT
    cut_slot() {
        flag_on
        while true; do
            while (( $(busy) >= MAXC )); do sleep 20; done
            sleep 20
            (( $(busy) < MAXC )) && break
        done
        gpu1_check; flag_off
    }
    cnote "CUTIN START: MLP BC teacher (bc_demos200.pt) re-measure, then ibrl_soft s0 1M with 200 demos"
    if [[ ! -f "$T2/bc_eval.json" ]]; then
        [[ -e "$T2/ckpt_s150000.pt" ]] || ln -s "$MLP" "$T2/ckpt_s150000.pt"
        cut_slot
        cnote "teacher select START mlp200"
        "$PY" "$SRC/experiments/exp_b4_teacher.py" select --kind mlp --out-dir "$T2" --lo 0 --hi 1 > "$T2.select.log" 2>&1
        "$PY" -c 'import json,sys; t2,mlp=sys.argv[1:3]; e=json.load(open(t2+"/ckpt_eval.json")); json.dump({"bc": mlp, "step_mode": e["step_mode"], "chunk_mode": None, "eq5": None}, open(t2+"/bc_eval.json","w"), indent=2)' "$T2" "$MLP"
        cnote "teacher mlp200: $(tail -1 "$T2.select.log")"
    fi
    cut_slot
    out="$R2/ibrl_soft_mlp200-s0"
    cnote "start ibrl_soft_mlp200 s0 (1000000 steps)"
    if "$PY" "$SRC/experiments/exp_b4_run.py" --arm ibrl_soft --seed 0 --max-steps 1000000 --out-dir "$out" \
            --demos "$D200" --teacher "$MLP" --bc-eval "$T2/bc_eval.json" --mapping "$MAP" \
            --wandb-group EXP_B5-2 >>"$out.log" 2>&1; then
        cnote "CUTIN DONE"
    else
        cnote "CUTIN run failed"; exit 1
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
*) sed -n 2,9p "$0"; exit 1 ;;
esac
