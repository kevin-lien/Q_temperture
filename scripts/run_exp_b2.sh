#!/usr/bin/env bash
# EXP_B2: TIGER+IBRL vs IBRL on StackCube (roadmap/EXP_B2_tiger_vs_ibrl.md). GPU 1 only.
#   scripts/run_exp_b2.sh test      CPU tests (GPU hidden)
#   scripts/run_exp_b2.sh mapping   B2-1 controller mapping fit (CPU)
#   scripts/run_exp_b2.sh bc        B2-2/3 flow BC train + eval + lambda_env (GPU 1, detached)
#   scripts/run_exp_b2.sh smoke     B2-4 five arms, seed 0, 100k (GPU 1, detached) + smoke check
#   scripts/run_exp_b2.sh formal    B2-5 one priority queue P1 > P2 > P3 > P4, 1M steps (GPU 1, detached)
#   scripts/run_exp_b2.sh ablation  three IBRL-soft ablations, seed 0, 1M, after the formal chain (GPU 1, detached)
#   scripts/run_exp_b2.sh cutin     cut-in: the three ablations again at seeds 1 and 2 (6 runs), before queued runs
#   scripts/run_exp_b2.sh status    show status files
#   scripts/run_exp_b2.sh results   B2-6 figures / tables (CPU)
set -euo pipefail
cd "${EXP_B2_REPO:-$(dirname "$0")/..}"   # detached copies run from runs/, but always in the repo
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
ROOT="$PWD/runs/tmp2/EXP_B2"
PY="$MANISKILL_PYTHON"
DEMOS="$MANISKILL_DEMOS"
MAP="$ROOT/mapping.json"
BC="$ROOT/bc/flow_bc.pt"
BCEVAL="$ROOT/bc/bc_eval.json"
MAXC="${EXP_B2_MAX_CONCURRENT:-3}"   # GPU memory: ~3 GB per run (two PhysX scenes) -> 3 fit in 11.6 GB, 4 OOM
FSTEPS="${EXP_B2_FORMAL_STEPS:-1000000}"   # formal budget per run (was 3M; cut to 1M on 2026-12-14)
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
# Detached chains run a frozen copy of this script and of experiments/*.py.
detach() {
    local name=$1; shift
    local snap="$ROOT/source-$name"
    rm -rf "$snap"; mkdir -p "$snap/experiments" "$snap/scripts"
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_b2.sh "$snap/scripts/"; cp -r repro "$snap/"   # maniskill_core imports repro.jsrl
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_B2_REPO="$PWD" EXP_B2_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_b2.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "EXP_B2 $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_B2_SRC:-$PWD}"

worker() {  # arm seed steps outdir [extra worker flags...]
    local arm=$1 seed=$2 steps=$3 out=$4 sel flags=()
    shift 4
    case $arm in
        ibrl_soft) sel=soft ;;
        tiger_soft) sel=soft; flags=(--tiger --pretrain) ;;
        ibrl_hard) sel=hard ;;
        tiger_hard) sel=hard; flags=(--tiger --pretrain) ;;
        tiger_soft_nopre) sel=soft; flags=(--tiger) ;;
        *) echo "unknown arm $arm"; return 1 ;;
    esac
    [[ ! -e "$out/run.json" ]] || { note "refuse to overwrite $out"; return 1; }
    mkdir -p "$out"
    "$PY" "$SRC/experiments/exp_b2_run.py" --arm "$arm" --select "$sel" "${flags[@]}" --seed "$seed" \
        --max-steps "$steps" --out-dir "$out" --demos "$DEMOS" --flow-bc "$BC" --mapping "$MAP" \
        --bc-eval "$BCEVAL" --eval-every 25000 --final-eval-episodes 512 "$@" >"$out.log" 2>&1
}
# Run "arm:seed" jobs in the given (priority) order with at most $1 at once; after every finished job
# run the optional hook "$ON_DONE". Returns 1 if any job failed.
queue() {
    local maxc=$1 steps=$2 dir=$3; shift 3
    local job rc=0
    for job in "$@"; do
        while (( $(jobs -rp | wc -l) >= maxc )); do wait -n || rc=1; [[ -z "${ON_DONE:-}" ]] || $ON_DONE; done
        note "start ${job%%:*} s${job##*:} ($steps steps)"
        worker "${job%%:*}" "${job##*:}" "$steps" "$dir/${job%%:*}-s${job##*:}" &
    done
    while (( $(jobs -rp | wc -l) > 0 )); do wait -n || rc=1; [[ -z "${ON_DONE:-}" ]] || $ON_DONE; done
    return $rc
}
# Formal hook: refresh the partial figure; note each batch (P1..P4) once all its runs completed.
batch_done() {
    local b runs r ok
    for b in "P1:ibrl_soft:0 tiger_soft:0" "P2:ibrl_hard:0 tiger_hard:0" \
             "P3:ibrl_soft:1 tiger_soft:1 ibrl_hard:1 tiger_hard:1 ibrl_soft:2 tiger_soft:2 ibrl_hard:2 tiger_hard:2" \
             "P4:tiger_soft_nopre:0 tiger_soft_nopre:1 tiger_soft_nopre:2"; do
        [[ -e "$F/.${b%%:*}.noted" ]] && continue
        runs=${b#*:}; ok=1
        for r in $runs; do
            grep -q '"status": "completed"' "$F/${r%%:*}-s${r##*:}/run.json" 2>/dev/null \
                || [[ -e "$F/${r%%:*}-s${r##*:}/truncated.json" ]] || ok=0
        done
        if ((ok)); then
            touch "$F/.${b%%:*}.noted"
            (cpu_env; "$PY" "$SRC/experiments/exp_b2_check.py" formal "$F" --steps "$FSTEPS" --runs $runs >/dev/null) \
                && note "${b%%:*} PASS (all runs completed and checked)" || note "${b%%:*} CHECK FAIL"
        fi
    done
    (cpu_env; "$PY" "$SRC/experiments/exp_b2_results.py" --root "$ROOT" --partial >/dev/null 2>&1) || true
}

cmd=${1:-}
case $cmd in
test)
    cpu_env
    taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp_b2.py experiments/test_maniskill_exp2.py
    ;;
mapping)
    cpu_env
    taskset -c 0-3 "$PY" experiments/exp_b2_mapping.py --demos "$DEMOS" --out "$MAP"
    ;;
bc)      detach bc ;;
smoke)   detach smoke ;;
formal)
    [[ -f "$ROOT/smoke/smoke_check.json" ]] && grep -q '"all_pass": true' "$ROOT/smoke/smoke_check.json" \
        || [[ ${2:-} == --force ]] || { echo "smoke not passed (use --force)"; exit 1; }
    detach formal ;;
ablation) detach ablation ;;
formal2)  detach formal2 ;;
formal3)  detach formal3 ;;
formal4)  detach formal4 ;;
cutin)    detach cutin ;;
status)
    cat "$ROOT/status" 2>/dev/null | tail -40
    ;;
results)
    cpu_env
    taskset -c 0-3 "$PY" experiments/exp_b2_results.py --root "$ROOT"
    ;;
_bc)
    gpu_env; trap 'rc=$?; ((rc)) && note "BC FAILED rc=$rc"' EXIT
    gpu1_check
    [[ -f "$MAP" ]] || { note "mapping missing: run mapping first"; exit 1; }
    mkdir -p "$ROOT/bc"
    note "BC train START"
    "$PY" "$SRC/experiments/exp_b2_flow_bc.py" train --demos "$DEMOS" --out "$BC" > "$ROOT/bc/train.log" 2>&1
    note "BC train DONE; eval START"
    "$PY" "$SRC/experiments/exp_b2_flow_bc.py" eval --bc "$BC" --mapping "$MAP" --out "$BCEVAL" > "$ROOT/bc/eval.log" 2>&1 \
        && note "BC eval PASS" || { note "BC eval GATE FAIL (see $BCEVAL)"; exit 3; }
    ;;
_smoke)
    gpu_env; trap 'rc=$?; ((rc)) && note "SMOKE FAILED rc=$rc"' EXIT
    gpu1_check
    [[ -f "$BCEVAL" ]] && grep -q '"pass": true' "$BCEVAL" || { note "BC gate not passed"; exit 1; }
    note "SMOKE START (5 arms, seed 0, 100k, $MAXC at once)"
    queue "$MAXC" 100000 "$ROOT/smoke" ibrl_soft:0 tiger_soft:0 ibrl_hard:0 tiger_hard:0 tiger_soft_nopre:0 \
        || note "SMOKE some run failed"
    cpu_env
    "$PY" "$SRC/experiments/exp_b2_check.py" smoke "$ROOT/smoke" --steps 100000 \
        && note "SMOKE PASS" || { note "SMOKE CHECK FAIL"; exit 1; }
    ;;
_formal)
    gpu_env; trap 'rc=$?; ((rc)) && note "FORMAL FAILED rc=$rc"' EXIT
    gpu1_check
    F="$ROOT/formal"; mkdir -p "$F"
    # Budget 1M (user decision 2026-12-14). Runs that already exist (completed, or 3M runs stopped after 1M
    # with truncated.json) are skipped; the queue keeps the P1 > P2 > P3 > P4 order for the rest.
    todo=()
    for j in ibrl_soft:0 tiger_soft:0 ibrl_hard:0 tiger_hard:0 \
             ibrl_soft:1 tiger_soft:1 ibrl_hard:1 tiger_hard:1 \
             ibrl_soft:2 tiger_soft:2 ibrl_hard:2 tiger_hard:2 \
             tiger_soft_nopre:0 tiger_soft_nopre:1 tiger_soft_nopre:2; do
        [[ -e "$F/${j%%:*}-s${j##*:}/run.json" ]] || todo+=("$j")
    done
    note "FORMAL START: ${#todo[@]} runs x $FSTEPS steps, priority P1 > P2 > P3 > P4, at most $MAXC at once"
    ON_DONE=batch_done queue "$MAXC" "$FSTEPS" "$F" "${todo[@]}" || note "FORMAL some run failed"
    batch_done
    note "FORMAL CHAIN DONE"
    ;;
_formal2)
    # Re-ordered formal queue (user request 2026-12-14 15:50): E (no pretraining) s0-2 first, then the rest of P3.
    # Workers of the first chain (source-formal) may still run; they count as busy slots, so nothing is interrupted.
    gpu_env; trap 'rc=$?; ((rc)) && note "FORMAL2 FAILED rc=$rc"' EXIT
    F="$ROOT/formal"; rc=0; pids=()
    ext() { pgrep -fc "source-formal/experiments/exp_b2_run.py" || true; }
    todo=()
    for j in tiger_soft_nopre:0 tiger_soft_nopre:1 tiger_soft_nopre:2 \
             ibrl_hard:1 tiger_hard:1 ibrl_soft:2 tiger_soft:2 ibrl_hard:2 tiger_hard:2; do
        [[ -e "$F/${j%%:*}-s${j##*:}/run.json" ]] || todo+=("$j")
    done
    note "FORMAL2 START: ${#todo[@]} runs x $FSTEPS steps (E first), at most $MAXC at once incl. running first-chain workers"
    nfin=-1
    for job in "${todo[@]}"; do
        while (( $(jobs -rp | wc -l) + $(ext) >= MAXC )); do
            sleep 20
            n=$(find "$F" -name final_eval.json | wc -l)
            if (( n != nfin )); then nfin=$n; batch_done; fi
        done
        gpu1_check
        note "start ${job%%:*} s${job##*:} ($FSTEPS steps)"
        worker "${job%%:*}" "${job##*:}" "$FSTEPS" "$F/${job%%:*}-s${job##*:}" &
        pids+=($!)
        sleep 30   # let the new run allocate GPU memory before the next start
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    batch_done
    ((rc == 0)) || note "FORMAL2 some run failed"
    note "FORMAL2 CHAIN DONE"
    ;;
_formal3)
    # Re-ordered queue (user request 2026-12-14 15:53): the three IBRL-soft ablations first, then the remaining
    # seed-1 runs, then all of seed 2. Workers of earlier schedulers (source-formal, source-formal2) keep running and
    # count as busy slots, so nothing is interrupted. Job = arm:seed:folder:extra-flag[:value].
    gpu_env; trap 'rc=$?; ((rc)) && note "FORMAL3 FAILED rc=$rc"' EXIT
    F="$ROOT/formal"; A="$ROOT/ablation"; mkdir -p "$A"; rc=0; pids=()
    ext() { pgrep -fc "source-formal2?/experiments/exp_b2_run.py" || true; }
    jobs_all=(ibrl_soft_bc028:0:ablation:--teacher-mode:chunk ibrl_soft_w256:0:ablation:--hidden:256
              ibrl_soft_utd0125:0:ablation:--update-every:8
              tiger_soft_nopre:1:formal ibrl_hard:1:formal tiger_hard:1:formal
              tiger_soft_nopre:2:formal ibrl_soft:2:formal tiger_soft:2:formal ibrl_hard:2:formal tiger_hard:2:formal)
    todo=()
    for j in "${jobs_all[@]}"; do
        IFS=: read -r name seed dir _ <<<"$j"
        [[ -e "$ROOT/$dir/$name-s$seed/run.json" ]] || todo+=("$j")
    done
    note "FORMAL3 START: ${#todo[@]} runs x $FSTEPS steps (ablations, then seed 1, then seed 2), at most $MAXC at once"
    nfin=-1
    for j in "${todo[@]}"; do
        IFS=: read -r name seed dir flag val <<<"$j"
        while (( $(jobs -rp | wc -l) + $(ext) >= MAXC )); do
            sleep 20
            n=$(find "$F" -name final_eval.json | wc -l)
            if (( n != nfin )); then nfin=$n; batch_done; fi
        done
        gpu1_check
        extra=(); [[ -z "${flag:-}" ]] || extra=("$flag" "$val")
        arm=${name%%_bc028}; arm=${arm%%_w256}; arm=${arm%%_utd0125}
        note "start $name s$seed ($FSTEPS steps)"
        worker "$arm" "$seed" "$FSTEPS" "$ROOT/$dir/$name-s$seed" "${extra[@]}" &
        pids+=($!)
        sleep 30
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    batch_done
    ((rc == 0)) || note "FORMAL3 some run failed"
    note "FORMAL3 CHAIN DONE"
    ;;
_formal4)
    # Same queue as formal3 (user request 2026-12-14 16:3x) plus cut-in priority: while any cut-in job waits for a
    # GPU-1 slot (flag file runs/tmp2/PRIORITY_WAITING, written by the EXP_B3 chain), no EXP_B2 run starts. Running
    # workers of earlier schedulers keep running; every ManiSkill worker on GPU 1 (B2 and B3) counts as a busy slot.
    gpu_env; trap 'rc=$?; ((rc)) && note "FORMAL4 FAILED rc=$rc"' EXIT
    F="$ROOT/formal"; A="$ROOT/ablation"; mkdir -p "$A"; rc=0; pids=()
    PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"
    allbusy() { echo $(( $(pgrep -fc "experiments/exp_b2_run.py" || true) + $(pgrep -fc "experiments/exp_b3_(run|bc).py" || true) )); }
    jobs_all=(ibrl_soft_utd0125:0:ablation:--update-every:8
              tiger_soft_nopre:1:formal ibrl_hard:1:formal tiger_hard:1:formal
              tiger_soft_nopre:2:formal ibrl_soft:2:formal tiger_soft:2:formal ibrl_hard:2:formal tiger_hard:2:formal)
    todo=()
    for j in "${jobs_all[@]}"; do
        IFS=: read -r name seed dir _ <<<"$j"
        [[ -e "$ROOT/$dir/$name-s$seed/run.json" ]] || todo+=("$j")
    done
    note "FORMAL4 START: ${#todo[@]} runs x $FSTEPS steps (formal3 order), cut-in jobs first, at most $MAXC on GPU 1"
    nfin=-1
    for j in "${todo[@]}"; do
        IFS=: read -r name seed dir flag val <<<"$j"
        while true; do   # a slot must look free (and no cut-in waiting) on two checks 20 s apart
            while (( $(allbusy) >= MAXC )) || [[ -e "$PRIO" ]]; do
                sleep 20
                n=$(find "$F" -name final_eval.json | wc -l)
                if (( n != nfin )); then nfin=$n; batch_done; fi
            done
            sleep 20
            (( $(allbusy) < MAXC )) && [[ ! -e "$PRIO" ]] && break
        done
        gpu1_check
        extra=(); [[ -z "${flag:-}" ]] || extra=("$flag" "$val")
        arm=${name%%_bc028}; arm=${arm%%_w256}; arm=${arm%%_utd0125}
        note "start $name s$seed ($FSTEPS steps)"
        worker "$arm" "$seed" "$FSTEPS" "$ROOT/$dir/$name-s$seed" "${extra[@]}" &
        pids+=($!)
        sleep 45
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    batch_done
    ((rc == 0)) || note "FORMAL4 some run failed"
    note "FORMAL4 CHAIN DONE"
    ;;
_cutin)
    # Cut-in (user request 2026-12-14 20:1x): the three A-IBRL-soft ablations again at seeds 1 and 2, seed-major
    # (bc028 s1, w256 s1, utd0125 s1, then s2). While any of them still waits, the flag runs/tmp2/PRIORITY_WAITING
    # exists, so no queued EXP_B2/EXP_B3 run starts; running runs are never stopped. 3 ManiSkill runs at most on GPU 1.
    PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"
    gpu_env; own_flag_off() { if grep -qs "^EXP_B2 cutin" "$PRIO"; then rm -f "$PRIO"; fi; }
    trap 'rc=$?; own_flag_off; ((rc)) && note "CUTIN FAILED rc=$rc"' EXIT
    A="$ROOT/ablation"; mkdir -p "$A"; rc=0; pids=()
    allbusy() { echo $(( $(pgrep -fc "experiments/exp_b2_run.py" || true) + $(pgrep -fc "experiments/exp_b3_(run|bc).py" || true) )); }
    jobs_all=(ibrl_soft_bc028:1:--teacher-mode:chunk ibrl_soft_w256:1:--hidden:256 ibrl_soft_utd0125:1:--update-every:8
              ibrl_soft_bc028:2:--teacher-mode:chunk ibrl_soft_w256:2:--hidden:256 ibrl_soft_utd0125:2:--update-every:8)
    todo=()
    for j in "${jobs_all[@]}"; do
        IFS=: read -r name seed _ <<<"$j"
        [[ -e "$A/$name-s$seed/run.json" ]] || todo+=("$j")
    done
    note "CUTIN START: ${#todo[@]} ablation runs x $FSTEPS steps (seeds 1, 2), before every queued run"
    for j in "${todo[@]}"; do
        IFS=: read -r name seed flag val <<<"$j"
        echo "EXP_B2 cutin $(date '+%F %T')" > "$PRIO"
        while (( $(allbusy) >= MAXC )); do sleep 15; done
        gpu1_check
        note "start (cut-in) $name s$seed ($FSTEPS steps)"
        worker ibrl_soft "$seed" "$FSTEPS" "$A/$name-s$seed" "$flag" "$val" &
        pids+=($!)
        sleep 45   # let it allocate GPU memory and show up in allbusy before the next check
    done
    own_flag_off   # every cut-in job holds a slot now; queued runs may start again
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    ((rc == 0)) && note "CUTIN DONE (all 6 ablation runs completed)" || note "CUTIN some run failed"
    ;;
_ablation)
    # Three one-factor ablations of A IBRL soft, seed 0, 1M (user request 2026-12-14): teacher = BC chunk open loop
    # (0.28 instead of step mode 0.62), width 256 instead of 1024, UTD 0.125 (update every 8 env steps) instead of 0.5.
    # Starts after the formal chain is done (GPU 1 holds at most 3 runs).
    gpu_env; trap 'rc=$?; ((rc)) && note "ABLATION FAILED rc=$rc"' EXIT
    note "ABLATION queued: waits until every formal scheduler and formal run has ended"
    sleep 120   # give a formal scheduler started just before this one time to appear
    while pgrep -f "run_exp_b2.sh _formal" >/dev/null || pgrep -f "source-formal[0-9]*/experiments/exp_b2_run.py" >/dev/null; do
        sleep 60
    done
    gpu1_check
    A="$ROOT/ablation"; mkdir -p "$A"; rc=0
    note "ABLATION START: 3 runs x $FSTEPS steps (bc028, w256, utd0125)"
    worker ibrl_soft 0 "$FSTEPS" "$A/ibrl_soft_bc028-s0" --teacher-mode chunk &
    worker ibrl_soft 0 "$FSTEPS" "$A/ibrl_soft_w256-s0" --hidden 256 &
    worker ibrl_soft 0 "$FSTEPS" "$A/ibrl_soft_utd0125-s0" --update-every 8 &
    while (( $(jobs -rp | wc -l) > 0 )); do wait -n || rc=1; done
    ((rc == 0)) && note "ABLATION DONE" || note "ABLATION some run failed"
    ;;
*) sed -n 2,9p "$0"; exit 1 ;;
esac
