#!/usr/bin/env bash
# EXP_B3: Q2RL (experiment) vs IBRL (control) on StackCube (roadmap/EXP_B3_q2rl_vs_ibrl.md). GPU 1 only.
#   scripts/run_exp_b3.sh test      CPU tests (GPU hidden)
#   scripts/run_exp_b3.sh queue     detached chain, queued behind EXP_B2: BC -> smoke -> formal (GPU 1)
#   scripts/run_exp_b3.sh queue2    the same chain from a second snapshot (source-chain2)
#   scripts/run_exp_b3.sh status    show the status file
#   scripts/run_exp_b3.sh results   figures / tables (CPU)
# The chain shares GPU 1's 3 ManiSkill slots with EXP_B2: a B3 job starts only when every EXP_B2 run has started
# (none left in its queue) and fewer than 3 ManiSkill jobs (B2 + B3) are running.
set -euo pipefail
cd "${EXP_B3_REPO:-$(dirname "$0")/..}"
[[ -f .env ]] && source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
DEMOS=/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/demos/stackcube_rl_demos200.pt
ROOT="$PWD/runs/tmp2/EXP_B3"
B2="$PWD/runs/tmp2/EXP_B2"
BCD="$ROOT/bc"
MAXC="${EXP_B3_MAX_CONCURRENT:-3}"      # GPU 1 holds 3 ManiSkill runs (~3 GB each), shared with EXP_B2
FSTEPS="${EXP_B3_FORMAL_STEPS:-1000000}"
SSTEPS="${EXP_B3_SMOKE_STEPS:-60000}"
mkdir -p "$ROOT"

cpu_env() { export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=4; }
gpu_env() {
    export CUDA_VISIBLE_DEVICES="$GPU" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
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
    rm -rf "$snap"; mkdir -p "$snap/experiments" "$snap/scripts"
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_b3.sh "$snap/scripts/"; cp -r repro "$snap/"   # maniskill_core imports repro.jsrl
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_B3_REPO="$PWD" EXP_B3_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_b3.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "EXP_B3 $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_B3_SRC:-$PWD}"

# ---- shared GPU-1 slots -------------------------------------------------------------------------------------
B2_JOBS=(formal/ibrl_soft-s0 formal/tiger_soft-s0 formal/ibrl_hard-s0 formal/tiger_hard-s0 formal/ibrl_soft-s1
         formal/tiger_soft-s1 formal/tiger_soft_nopre-s0 ablation/ibrl_soft_bc028-s0 ablation/ibrl_soft_w256-s0
         ablation/ibrl_soft_utd0125-s0 formal/tiger_soft_nopre-s1 formal/ibrl_hard-s1 formal/tiger_hard-s1
         formal/tiger_soft_nopre-s2 formal/ibrl_soft-s2 formal/tiger_soft-s2 formal/ibrl_hard-s2 formal/tiger_hard-s2
         ablation/ibrl_soft_bc028-s1 ablation/ibrl_soft_w256-s1 ablation/ibrl_soft_utd0125-s1
         ablation/ibrl_soft_bc028-s2 ablation/ibrl_soft_w256-s2 ablation/ibrl_soft_utd0125-s2)
b2_waiting() {   # EXP_B2 runs not started yet (no run.json) while an EXP_B2 scheduler is still alive
    pgrep -f "run_exp_b2.sh _" >/dev/null || { echo 0; return; }
    local n=0 j
    for j in "${B2_JOBS[@]}"; do [[ -e "$B2/$j/run.json" ]] || n=$((n + 1)); done
    echo $n
}
busy() {         # ManiSkill jobs on GPU 1 now: EXP_B2 workers + EXP_B3 workers / BC
    local a b
    a=$(pgrep -fc "experiments/exp_b2_run.py" || true)
    b=$(pgrep -fc "source-[a-z0-9]*/experiments/exp_b3_(run|bc).py" || true)
    echo $((a + b))
}
PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"   # cut-in flag: while it exists the EXP_B2 scheduler (formal4) starts nothing
wait_slot_cutin() {   # cut-in job: higher priority than queued EXP_B2 runs; never stops a running run
    local said=0
    echo "EXP_B3 $(date '+%F %T')" > "$PRIO"
    while (( $(busy) >= MAXC )); do
        ((said)) || { note "CUT-IN waiting for a free GPU-1 slot (busy: $(busy)/$MAXC); EXP_B2 starts nothing meanwhile"; said=1; }
        sleep 15
    done
    gpu1_check
}
cutin_done() { if grep -qs "^EXP_B3" "$PRIO"; then rm -f "$PRIO"; fi; }   # only our own flag
slot_free() { (( $(b2_waiting) == 0 && $(busy) < MAXC )) && [[ ! -e "$PRIO" ]]; }
wait_slot() {    # block until EXP_B2 has nothing queued, no cut-in job waits, and a slot is free on 2 checks 20 s apart
    local said=0
    while true; do
        while ! slot_free; do
            ((said)) || { note "waiting for a GPU-1 slot (EXP_B2 queued: $(b2_waiting), busy: $(busy)/$MAXC, cut-in waiting: $([[ -e $PRIO ]] && echo yes || echo no))"; said=1; }
            sleep 20
        done
        sleep 20
        slot_free && break
    done
    gpu1_check
}

worker() {  # arm seed steps outdir
    local arm=$1 seed=$2 steps=$3 out=$4
    [[ ! -e "$out/run.json" ]] || { note "refuse to overwrite $out"; return 1; }
    mkdir -p "$out"
    "$PY" "$SRC/experiments/exp_b3_run.py" --arm "$arm" --seed "$seed" --max-steps "$steps" --out-dir "$out" \
        --demos "$DEMOS" --bc "$BCD/gmm_bc.pt" --bc-eval "$BCD/bc_eval.json" >"$out.log" 2>&1
}
run_queue() {   # waitfn steps dir job... ; each job waits for a shared slot; returns 1 if any job failed
    local waitfn=$1 steps=$2 dir=$3; shift 3
    local j rc=0 pids=()
    for j in "$@"; do
        [[ -e "$dir/${j%%:*}-s${j##*:}/run.json" ]] && continue
        $waitfn
        note "start ${j%%:*} s${j##*:} ($steps steps) -> $dir"
        worker "${j%%:*}" "${j##*:}" "$steps" "$dir/${j%%:*}-s${j##*:}" &
        pids+=($!)
        sleep 45   # let it allocate GPU memory (and show up in busy) before the next start
        [[ $waitfn != wait_slot_cutin ]] || cutin_done
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    return $rc
}

cmd=${1:-}
case $cmd in
test)
    cpu_env
    taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp_b3.py
    ;;
queue) detach chain ;;
queue2) detach chain2 ;;   # same chain, new snapshot folder (source-chain stays for runs it started)
status) tail -40 "$ROOT/status" 2>/dev/null ;;
results)
    cpu_env
    taskset -c 0-3 "$PY" experiments/exp_b3_results.py --root "$ROOT"
    ;;
_chain|_chain2)
    gpu_env; trap 'rc=$?; cutin_done; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN: CUT-IN (BC -> smoke ibrl, q2rl s0, ${SSTEPS}) before queued EXP_B2 runs; formal (6 x ${FSTEPS}) after EXP_B2"
    # B3-1: BC-RNN-GMM teacher
    if ! { [[ -f "$BCD/bc_eval.json" ]] && grep -q '"pass": true' "$BCD/bc_eval.json"; }; then
        wait_slot_cutin
        mkdir -p "$BCD"
        note "BC train START (cut-in)"
        "$PY" "$SRC/experiments/exp_b3_bc.py" train --demos "$DEMOS" --out-dir "$BCD" > "$BCD/train.log" 2>&1 &
        bcpid=$!
        sleep 45; cutin_done           # BC now holds its slot; free the other slots for EXP_B2 meanwhile
        wait "$bcpid"
        note "BC train DONE; checkpoint selection START"
        if "$PY" "$SRC/experiments/exp_b3_bc.py" select --out-dir "$BCD" > "$BCD/select.log" 2>&1; then
            note "BC PASS: $(grep -o '"success": [0-9.]*' "$BCD/bc_eval.json" | tail -1), epoch $(grep -o '"selected_epoch": [0-9]*' "$BCD/bc_eval.json")"
        else
            note "BC GATE FAIL (see $BCD/bc_eval.json): chain stops"; exit 3
        fi
    fi
    # B3-2: smoke
    if ! { [[ -f "$ROOT/smoke/smoke_check.json" ]] && grep -q '"all_pass": true' "$ROOT/smoke/smoke_check.json"; }; then
        note "SMOKE START (cut-in)"
        run_queue wait_slot_cutin "$SSTEPS" "$ROOT/smoke" ibrl:0 q2rl:0 || note "SMOKE some run failed"
        (cpu_env; "$PY" "$SRC/experiments/exp_b3_check.py" smoke "$ROOT/smoke" --steps "$SSTEPS") \
            && note "SMOKE PASS" || { note "SMOKE CHECK FAIL: chain stops"; exit 4; }
    fi
    # B3-3/4: formal, seed 0 pair first
    note "FORMAL START: 6 runs x $FSTEPS, order ibrl s0, q2rl s0, ibrl s1, q2rl s1, ibrl s2, q2rl s2"
    run_queue wait_slot "$FSTEPS" "$ROOT/formal" ibrl:0 q2rl:0 ibrl:1 q2rl:1 ibrl:2 q2rl:2 || note "FORMAL some run failed"
    # formal runs started by an earlier chain process are not children of this one: wait for them too
    while pgrep -f "experiments/exp_b3_run.py .*EXP_B3/formal" >/dev/null; do sleep 60; done
    (cpu_env; "$PY" "$SRC/experiments/exp_b3_check.py" formal "$ROOT/formal" --steps "$FSTEPS") \
        && note "FORMAL PASS (all runs completed and checked)" || note "FORMAL CHECK FAIL"
    (cpu_env; "$PY" "$SRC/experiments/exp_b3_results.py" --root "$ROOT" >/dev/null 2>&1) || true
    note "CHAIN DONE"
    ;;
*) sed -n 2,8p "$0"; exit 1 ;;
esac
