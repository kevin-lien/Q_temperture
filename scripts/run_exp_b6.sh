#!/usr/bin/env bash
# EXP_B6: no demos for the student (roadmap/EXP_B6_no_demo.md). The 200 expert demos only make the teachers:
# flow BC snapshots at ~25% and ~50%. Student replay starts empty, no pretraining, online teacher queries only.
# Same worker as EXP_B4/B5 (experiments/exp_b4_run.py --no-demo-replay). GPU 1 only.
#   scripts/run_exp_b6.sh queue           detached chain: teachers -> mixing test -> learner pilot -> formal (36 runs)
#   scripts/run_exp_b6.sh extend STEPS    detached: resume every completed formal run from its ckpt.pt to STEPS
#   scripts/run_exp_b6.sh status          show the status file
set -euo pipefail
cd "${EXP_B6_REPO:-$(dirname "$0")/..}"
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
DEMOS=/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/demos/stackcube_rl_demos200.pt   # teachers only
MAP="$PWD/runs/tmp2/EXP_B2/mapping.json"
ROOT="$PWD/runs/tmp2/EXP_B6"
TD="$ROOT/teacher"
MAXC=3                                  # GPU 1: at most 3 ManiSkill jobs (all experiments together)
FSTEPS="${EXP_B6_FORMAL_STEPS:-1000000}"
PSTEPS=1000000
ARMS_ORDER=(noteach ibrl_soft ibrl_hard lqbc e1 explore)
TEACHERS=(p50 p25)
declare -A LO=([p25]=0.20 [p50]=0.45) HI=([p25]=0.30 [p50]=0.55)
# where each snapshot comes from: p25 needs a finer grid (the 1K grid jumped 0.16 -> 0.33 between 3K and 4K)
declare -A TSRC=([p50]=train [p25]=train_fine)
declare -A CFG=([B]="" [C]="--gamma 0.9 --nstep 1 --update-every 8")   # B: EXP_B2-B5 learner; C: exp4 C5-like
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
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_b6.sh "$snap/scripts/"; cp -r repro "$snap/"   # maniskill_core imports repro.jsrl
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_B6_REPO="$PWD" EXP_B6_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_b6.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "EXP_B6 $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_B6_SRC:-$PWD}"

busy() {   # all experiments' GPU-1 jobs (B5 and B6 use the B4 worker)
    echo $(( $(pgrep -fc "experiments/exp_b2_run.py" || true) + $(pgrep -fc "experiments/exp_b3_(run|bc).py" || true) \
             + $(pgrep -fc "experiments/exp_b4_(run|teacher).py" || true) + $(pgrep -fc "experiments/exp_b6_mix.py" || true) ))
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

tfile() { "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['teacher_file'])" "$TD/$1/ckpt_eval.json"; }
worker() {  # arm teacher(p25|p50) seed steps outdir cfg-args...
    local arm=$1 t=$2 seed=$3 steps=$4 out=$5; shift 5
    "$PY" "$SRC/experiments/exp_b4_run.py" --arm "$arm" --seed "$seed" --max-steps "$steps" --out-dir "$out" \
        --demos "$DEMOS" --no-demo-replay --teacher "$(tfile "$t")" --bc-eval "$TD/$t/bc_eval.json" --mapping "$MAP" \
        --wandb-group "${WGROUP:-EXP_B6}" "$@" >>"$out.log" 2>&1
}
pick_cfg() {   # learner config from the pilot: higher mean student AUC (evals to 1M) over ibrl_soft and e1
    cpu_env
    "$PY" - "$ROOT/pilot" <<'EOF'
import json, sys
root = sys.argv[1]
def curve(p):
    c = {}
    for l in open(f"{p}/metrics.jsonl"):
        x = json.loads(l)
        if x.get("eval_student/success") is not None:
            c[x["train_env_steps"]] = x["eval_student/success"]
    return c
res, best_final = {}, 0.0
for cfg in ("B", "C"):
    aucs = []
    for arm in ("ibrl_soft", "e1"):
        c = curve(f"{root}/{cfg}/{arm}-p50-s0")
        g = [c[max(k for k in c if k <= t + 300)] for t in range(50_000, 1_000_001, 50_000)]
        aucs.append(sum(g) / len(g))
        best_final = max(best_final, c[max(c)])
    res[cfg] = sum(aucs) / len(aucs)
cfg = max(res, key=res.get)
print(json.dumps({"auc": res, "chosen": cfg, "best_final": best_final}))
sys.exit(0 if best_final >= 0.10 else 5)
EOF
}

cmd=${1:-}
case $cmd in
queue) detach chain ;;
extend)
    [[ -n "${2:-}" ]] || { echo "usage: $0 extend STEPS"; exit 1; }
    detach extend "$2" ;;
status) tail -40 "$ROOT/status" 2>/dev/null ;;
_chain)
    gpu_env; trap 'rc=$?; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN START: teacher (flow, 200 demos) -> p25 [0.20,0.30], p50 [0.45,0.55] -> mixing test -> pilot (ibrl_soft, e1 x learner B, C; p50; 1M) -> formal (${#ARMS_ORDER[@]} arms x 2 teachers x 3 seeds x ${FSTEPS})"
    # B6-1 teacher: one flow BC on the 200 demos, a checkpoint every 1K steps; two snapshots picked from it
    if [[ ! -f "$TD/train/train_done.json" ]]; then
        wait_slot; mkdir -p "$TD/train"
        note "teacher train START flow200"
        "$PY" "$SRC/experiments/exp_b4_teacher.py" train --kind flow --demos "$DEMOS" --out-dir "$TD/train" \
            --steps 100000 --save-every 1000 > "$TD/train.log" 2>&1
        note "teacher train DONE"
    fi
    if [[ ! -f "$TD/train_fine/train_done.json" ]]; then
        wait_slot; mkdir -p "$TD/train_fine"
        note "teacher train START flow200 fine (6K steps, a checkpoint every 200)"
        "$PY" "$SRC/experiments/exp_b4_teacher.py" train --kind flow --demos "$DEMOS" --out-dir "$TD/train_fine" \
            --steps 6000 --save-every 200 > "$TD/train_fine.log" 2>&1
        note "teacher train fine DONE"
    fi
    for t in "${TEACHERS[@]}"; do
        if [[ -f "$TD/$t/ckpt_eval.json" ]] && grep -q '"pass": true' "$TD/$t/ckpt_eval.json"; then continue; fi
        mkdir -p "$TD/$t"
        for c in "$TD/${TSRC[$t]}"/ckpt_s*.pt; do [[ -e "$TD/$t/$(basename "$c")" ]] || ln -s "$c" "$TD/$t/$(basename "$c")"; done
        wait_slot
        note "teacher select START $t [${LO[$t]}, ${HI[$t]}]"
        if "$PY" "$SRC/experiments/exp_b4_teacher.py" select --kind flow --out-dir "$TD/$t" --mapping "$MAP" \
                --lo "${LO[$t]}" --hi "${HI[$t]}" --teacher-out "$PWD/teachers/stackcube_flowbc_demos200_b6_pXX.pt" \
                > "$TD/$t.select.log" 2>&1; then
            note "teacher $t: $(tail -1 "$TD/$t.select.log")"
        else
            note "TEACHER $t NOT IN [${LO[$t]}, ${HI[$t]}]: chain stops (report to user) ($(tail -1 "$TD/$t.select.log"))"; exit 3
        fi
    done
    # B6-2 mixing test: how much of each teacher's success survives other actions mixed in
    for t in "${TEACHERS[@]}"; do
        [[ -f "$TD/mix_$t.json" ]] && continue
        wait_slot
        note "mixing test START $t"
        "$PY" "$SRC/experiments/exp_b6_mix.py" --teacher "$(tfile "$t")" --out "$TD/mix_$t.json" > "$TD/mix_$t.log" 2>&1 \
            || note "mixing test $t failed (chain continues)"
        note "mixing test $t: $(grep -E '^(alone|step_rand50|seg10_rand50) ' "$TD/mix_$t.log" | tr '\n' ' ')"
    done
    # B6-3 learner pilot (seed 0, teacher p50): which learner learns at all without demos?
    if [[ ! -f "$ROOT/chosen_cfg" ]]; then
        note "PILOT START"
        pids=()
        for arm in ibrl_soft e1; do for cfg in B C; do
            out="$ROOT/pilot/$cfg/$arm-p50-s0"
            [[ -e "$out/run.json" ]] && continue
            mkdir -p "$ROOT/pilot/$cfg"
            wait_slot
            note "start pilot $arm cfg $cfg (p50, $PSTEPS steps)"
            # shellcheck disable=SC2086
            WGROUP=EXP_B6-pilot worker "$arm" p50 0 "$PSTEPS" "$out" ${CFG[$cfg]} &
            pids+=($!)
            sleep 45
        done; done
        for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || note "a pilot run failed"; done
        if out=$(pick_cfg); then
            note "PILOT RESULT $out"
            "$PY" -c "import json,sys;print(json.loads(sys.argv[1])['chosen'])" "$out" > "$ROOT/chosen_cfg"
        else
            note "PILOT: no run reached student success 0.10 at 1M ($out): chain stops (report to user)"; exit 5
        fi
        gpu_env
    fi
    C=$(cat "$ROOT/chosen_cfg")
    # B6-4 formal, seed-major (seed -> teacher -> arm); the pilot's seed-0 p50 runs of the chosen learner are reused
    mkdir -p "$ROOT/formal"
    for arm in ibrl_soft e1; do
        [[ -e "$ROOT/formal/$arm-p50-s0" ]] || ln -s "$ROOT/pilot/$C/$arm-p50-s0" "$ROOT/formal/$arm-p50-s0"
    done
    note "FORMAL START: learner $C, ${#ARMS_ORDER[@]} arms x ${#TEACHERS[@]} teachers x 3 seeds x $FSTEPS, seed-major"
    pids=(); rc=0
    for s in 0 1 2; do for t in "${TEACHERS[@]}"; do for a in "${ARMS_ORDER[@]}"; do
        out="$ROOT/formal/$a-$t-s$s"
        [[ -e "$out/run.json" ]] && continue
        wait_slot
        note "start $a $t s$s ($FSTEPS steps)"
        # shellcheck disable=SC2086
        worker "$a" "$t" "$s" "$FSTEPS" "$out" ${CFG[$C]} &
        pids+=($!)
        sleep 45
    done; done; done
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc == 0)) && note "FORMAL all runs completed" || note "FORMAL some run failed"
    note "CHAIN DONE"
    ;;
_extend)
    gpu_env; trap 'rc=$?; ((rc)) && note "EXTEND FAILED rc=$rc"' EXIT
    new=$2; C=$(cat "$ROOT/chosen_cfg")
    note "EXTEND START: resume completed formal runs to $new steps, seed-major"
    pids=(); rc=0
    for s in 0 1 2; do for t in "${TEACHERS[@]}"; do for a in "${ARMS_ORDER[@]}"; do
        d="$ROOT/formal/$a-$t-s$s"
        [[ -f "$d/ckpt.pt" ]] || continue
        wait_slot
        note "resume $a $t s$s -> $new"
        # shellcheck disable=SC2086
        worker "$a" "$t" "$s" "$new" "$d" --resume ${CFG[$C]} &
        pids+=($!)
        sleep 45
    done; done; done
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc == 0)) && note "EXTEND DONE" || note "EXTEND some run failed"
    ;;
*) sed -n 2,7p "$0"; exit 1 ;;
esac
