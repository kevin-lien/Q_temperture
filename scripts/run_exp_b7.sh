#!/usr/bin/env bash
# EXP_B7: few demos (roadmap/EXP_B7_few_demo.md). The same N demos train an IBRL-recipe MLP BC teacher AND go
# into the student replay (IBRL paper setting, but N small). Arms: IBRL soft, E1 (ours), LQBC. Learner B (EXP_B4).
# All GPU jobs are cut-in jobs (runs/tmp2/PRIORITY_WAITING): they take the next free GPU-1 slot before queued runs
# of other experiments, and never stop a running run. BC training runs on the CPU (GPU hidden). GPU 1 only.
#   scripts/run_exp_b7.sh test                       CPU tests (GPU hidden)
#   scripts/run_exp_b7.sh run "25 10" "0"            detached: teachers for each N, then arms x N x seeds
#   scripts/run_exp_b7.sh jobs "25:1 T40 pick:40,50:0"   detached job list (see _jobs); waits for EXP_B7_AFTER_PID
#   scripts/run_exp_b7.sh status                     show the status file
set -euo pipefail
cd "${EXP_B7_REPO:-$(dirname "$0")/..}"
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
DD=/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube/demos
MAP="$PWD/runs/tmp2/EXP_B2/mapping.json"
ROOT="$PWD/runs/tmp2/EXP_B7"
TD="$ROOT/teacher"
MAXC=3                                  # GPU 1: at most 3 ManiSkill jobs (all experiments together)
STEPS="${EXP_B7_STEPS:-1000000}"
BC_STEPS=40000                          # IBRL-recipe BC on the CPU (~14 ms/step); snapshots every 1K to 20K, then 30K, 40K
ARMS=(ibrl_soft e1 lqbc)
PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"
mkdir -p "$ROOT" "$TD"

cpu_env() { export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; }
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
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_b7.sh "$snap/scripts/"; cp -r repro "$snap/"   # maniskill_core imports repro.jsrl
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_B7_REPO="$PWD" EXP_B7_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_b7.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "EXP_B7 $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_B7_SRC:-$PWD}"

# ---- shared GPU-1 slots: every experiment's GPU jobs count ----
busy() {
    echo $(( $(pgrep -fc "experiments/exp_b2_run.py" || true) + $(pgrep -fc "experiments/exp_b3_(run|bc).py" || true) \
             + $(pgrep -fc "experiments/exp_b4_(run|teacher).py" || true) + $(pgrep -fc "experiments/exp_b6_mix.py" || true) ))
}
flag_on()  { echo "EXP_B7 cutin $(date '+%F %T')" > "$PRIO"; }
flag_off() { [[ -f "$PRIO" ]] && grep -q "^EXP_B7 cutin" "$PRIO" && rm -f "$PRIO"; true; }
cut_slot() {   # cut-in: raise the flag (other schedulers start nothing), wait for a free slot on two checks 20 s apart
    flag_on
    while true; do
        while (( $(busy) >= MAXC )); do sleep 20; done
        sleep 20
        (( $(busy) < MAXC )) && break
    done
    gpu1_check; flag_off
}

make_demos() {   # N: the first N of the 200 demos (same slicing as the 50/75/100/135 files)
    local n=$1
    [[ -f "$DD/stackcube_rl_demos$n.pt" ]] && return 0
    cpu_env
    "$PY" - "$DD" "$n" <<'EOF'
import json, sys, torch
dd, n = sys.argv[1], int(sys.argv[2])
d = torch.load(f"{dd}/stackcube_rl_demos200.pt", weights_only=False)
m = d["meta"]
rows = int(sum(m["lengths"][:n]))
out = {k: d[k][:rows].clone() for k in ("obs", "act", "rew", "next_obs", "mask")}
meta = {**m, "episodes": list(m["episodes"][:n]), "num_demos": n, "lengths": list(m["lengths"][:n]), "steps": rows,
        "mean_reward": float(out["rew"].float().mean()), "sliced_from": "stackcube_rl_demos200.pt (first n)"}
out["meta"] = meta
torch.save(out, f"{dd}/stackcube_rl_demos{n}.pt")
json.dump({k: v for k, v in meta.items()}, open(f"{dd}/stackcube_rl_demos{n}.json", "w"), indent=2, default=str)
print(f"demos{n}: {n} episodes, {rows} steps")
EOF
}
teacher_file() { "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['teacher_file'])" "$TD/d$1/ckpt_eval.json"; }
worker() {  # arm n seed out [extra learner args...]
    local arm=$1 n=$2 seed=$3 out=$4; shift 4
    "$PY" "$SRC/experiments/exp_b4_run.py" --arm "$arm" --seed "$seed" --max-steps "$STEPS" --out-dir "$out" \
        --demos "$DD/stackcube_rl_demos$n.pt" --teacher "$(teacher_file "$n")" --bc-eval "$TD/d$n/bc_eval.json" \
        --mapping "$MAP" --wandb-group EXP_B7 "$@" >>"$out.log" 2>&1
}
# exp5-like learner (user 2026-12-16 00:00): gamma 0.9, UTD 0.125 (update every 8 steps), lr 3e-4, n-step 1
X5_ARGS=(--gamma 0.9 --nstep 1 --update-every 8 --lr 3e-4)
# 2M extensions (user 2026-12-16 08:40): copies in $ROOT/2m/<dir>/<arm>-s<seed> resume the 1M run's last checkpoint
# (908.8K) to 2M; replay and label buffers grow to 2M rows so the demos are never overwritten (a 1M FIFO would
# push them out after 1M steps, for every arm). The 1M runs and their W&B runs stay untouched.
EXT_STEPS=2000000

cmd=${1:-}
case $cmd in
test)
    cpu_env
    taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp_b4.py
    ;;
run) detach "run" "${2:-25 10}" "${3:-0}" ;;
x5) detach "x5" "${2:-25}" "${3:-0 1 2}" ;;
td3) detach "td3" "${2:-25}" "${3:-0 1 2}" ;;  # cut-in: plain TD3 (arm noteach: demos in replay, no teacher), learner B   # cut-in: exp5-like learner, N demos (teacher must exist), seeds
jobs) detach "jobs" "$2" ;;
status) cat "$ROOT/status" ;;
_run)
    NS=($2); SEEDS=($3)
    trap 'rc=$?; flag_off; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN START: N = ${NS[*]}, seeds ${SEEDS[*]}, arms ${ARMS[*]}, $STEPS steps (cut-in)"
    # 1. demos + BC teachers on the CPU (in parallel; GPU hidden)
    pids=()
    for n in "${NS[@]}"; do
        make_demos "$n"
        [[ -f "$TD/d$n/snapshots/step$(printf %07d $BC_STEPS).pt" ]] && { note "teacher d$n already trained"; continue; }
        note "teacher train START mlp d$n ($BC_STEPS steps, CPU)"
        ( cpu_env; "$PY" "$SRC/experiments/bc_teacher.py" --task stackcube --demos "$DD/stackcube_rl_demos$n.pt" \
              --out-dir "$TD/d$n" --device cpu --steps "$BC_STEPS" --overwrite > "$TD/d$n.train.log" 2>&1 ) &
        pids+=($!)
    done
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
    # 2.+3. per N: pick the best snapshot of its teacher (GPU, cut-in, in the foreground: the select process holds
    # the slot), then start that N's RL runs (cut-in), so the first N's runs never wait for the next N's teacher
    gpu_env
    pids=(); rc=0
    for s in "${SEEDS[@]}"; do for n in "${NS[@]}"; do
        if [[ ! -f "$TD/d$n/ckpt_eval.json" ]]; then
            for f in "$TD/d$n"/snapshots/step*.pt; do
                k=$(basename "$f" .pt); k=$((10#${k#step}))
                ln -sf "$f" "$TD/d$n/$(printf 'ckpt_s%06d.pt' "$k")"
            done
            cut_slot
            note "teacher select START mlp d$n (best snapshot)"
            "$PY" "$SRC/experiments/exp_b4_teacher.py" select --kind mlp --out-dir "$TD/d$n" --best \
                --teacher-out "$PWD/teachers/stackcube_mlpbc_demos${n}_pXX.pt" > "$TD/d$n.select.log" 2>&1 \
                || note "teacher select d$n failed"
            note "teacher d$n: $(tail -1 "$TD/d$n.select.log" 2>/dev/null)"
        fi
        [[ -f "$TD/d$n/bc_eval.json" ]] || { note "skip d$n: no teacher"; continue; }
        for a in "${ARMS[@]}"; do
            out="$ROOT/d$n/$a-s$s"
            [[ -e "$out/run.json" ]] && continue
            mkdir -p "$ROOT/d$n"
            cut_slot
            note "start $a d$n s$s ($STEPS steps)"
            worker "$a" "$n" "$s" "$out" &
            pids+=($!)
            sleep 45
        done
    done; done
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc)) && note "some run failed"
    ( cpu_env; "$PY" "$SRC/experiments/exp_b_results.py" b7 > "$ROOT/results.log" 2>&1 ) || note "results script failed"
    note "CHAIN DONE"
    ;;
_jobs)
    # Job list, in order. "n:s" = the 3 arms for N=n, seed s. "Tn" = pick N=n's teacher now (GPU select).
    # "pick:a,b,...:s" = the 3 arms, seed s, for the smallest listed N whose teacher success >= MIN_TEACHER
    # (else the largest listed N). All listed Ns' BC teachers train on the CPU at once, in the background.
    # Only teacher selection is a cut-in job (flag up while it waits); RL runs are normal queued runs.
    # B7 chains share slots through a lock.
    JOBS=($2); MIN_TEACHER=0.05
    trap 'rc=$?; flag_off; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN START (jobs): ${JOBS[*]}, arms ${ARMS[*]}, $STEPS steps (teacher select = cut-in, runs = normal)"
    declare -A TP=()
    allns=()
    for j in "${JOBS[@]}"; do
        j=${j#!}
        case $j in ext:*|smoke) continue ;; T*) allns+=("${j#T}") ;; pick:*) IFS=, read -ra xs <<< "$(cut -d: -f2 <<< "$j")"; allns+=("${xs[@]}") ;;
                    x5:*|td3:*|td3x5:*) allns+=("$(cut -d: -f2 <<< "$j")") ;;
                    *) allns+=("${j%%:*}") ;; esac
    done
    for n in $(printf '%s\n' "${allns[@]}" | sort -nu); do
        make_demos "$n"
        [[ -f "$TD/d$n/snapshots/step$(printf %07d $BC_STEPS).pt" ]] && continue
        if pgrep -f "bc_teacher.py .*--out-dir $TD/d$n " >/dev/null; then   # still training (from a stopped chain)
            ( while pgrep -f "bc_teacher.py .*--out-dir $TD/d$n " >/dev/null; do sleep 20; done ) &
            TP[$n]=$!; note "teacher d$n: training already running, waiting for it"; continue
        fi
        note "teacher train START mlp d$n ($BC_STEPS steps, CPU)"
        ( cpu_env; "$PY" "$SRC/experiments/bc_teacher.py" --task stackcube --demos "$DD/stackcube_rl_demos$n.pt" \
              --out-dir "$TD/d$n" --device cpu --steps "$BC_STEPS" --overwrite > "$TD/d$n.train.log" 2>&1 ) &
        TP[$n]=$!
    done
    if [[ -n "${EXP_B7_AFTER_PID:-}" ]]; then   # an older B7 chain (no lock) still has runs to start
        note "waiting for B7 chain pid $EXP_B7_AFTER_PID to start its last run"
        while kill -0 "$EXP_B7_AFTER_PID" 2>/dev/null && ! grep -q "${EXP_B7_AFTER_PAT:-NEVER}" "$ROOT/status"; do sleep 20; done
    fi
    gpu_env
    # After a reorder the new chain uses a new lock (EXP_B7_LOCK): the old lock can stay held by the old workers' fd 9.
    exec 9>"${EXP_B7_LOCK:-$ROOT/slot.lock}"
    # hold cut|normal: take the B7 lock, then wait for a free GPU-1 slot on two checks 20 s apart.
    # cut = cut-in job (teacher select): raises the flag while it waits. normal = RL run: also waits while
    # another experiment's cut-in flag is up (user 2026-12-15 23:50: only teacher work is cut-in).
    other_flag() { [[ -f "$PRIO" ]] && ! grep -q "^EXP_B7 cutin" "$PRIO"; }
    hold() {
        local cut=$1
        flock 9
        [[ $cut == cut ]] && flag_on
        while true; do
            while (( $(busy) >= MAXC )) || { [[ $cut == normal ]] && other_flag; }; do [[ $cut == cut ]] && flag_on; sleep 20; done
            sleep 20
            (( $(busy) < MAXC )) && { [[ $cut == cut ]] || ! other_flag; } && break
        done
        gpu1_check
    }
    teacher_ok() { [[ -f "$TD/d$1/ckpt_eval.json" ]] && "$PY" -c "import json,sys;r=json.load(open(sys.argv[1]));sys.exit(0 if r.get('chosen_confirm',0)>=float(sys.argv[2]) else 1)" "$TD/d$1/ckpt_eval.json" "$MIN_TEACHER"; }
    select_teacher() {
        local n=$1
        [[ -f "$TD/d$n/ckpt_eval.json" ]] && return 0
        [[ -n "${TP[$n]:-}" ]] && { wait "${TP[$n]}" || note "teacher train d$n rc $?"; }
        for f in "$TD/d$n"/snapshots/step*.pt; do
            k=$(basename "$f" .pt); k=$((10#${k#step})); ln -sf "$f" "$TD/d$n/$(printf 'ckpt_s%06d.pt' "$k")"
        done
        hold cut
        note "teacher select START mlp d$n (best snapshot, cut-in)"
        "$PY" "$SRC/experiments/exp_b4_teacher.py" select --kind mlp --out-dir "$TD/d$n" --best \
            --teacher-out "$PWD/teachers/stackcube_mlpbc_demos${n}_pXX.pt" > "$TD/d$n.select.log" 2>&1 &
        local sp=$!; sleep 15; flag_off; flock -u 9
        wait "$sp" || note "teacher select d$n failed"
        note "teacher d$n: $(tail -1 "$TD/d$n.select.log" 2>/dev/null)"
    }
    extend() {   # dir arm seed [target-steps out-root]: resume a finished 1M run (copied to out-root) to target-steps
        local d=$1 a=$2 s=$3 tgt=${4:-$EXT_STEPS} oroot=${5:-$ROOT/2m} n src out xa=()
        n=${d#d}; n=${n%%_*}
        [[ $d == *_x5 ]] && xa=("${X5_ARGS[@]}")
        src="$ROOT/$d/$a-s$s"; out="$oroot/$d/$a-s$s"
        [[ -e "$out/run.json" ]] && return 0
        until [[ -f "$src/run.json" ]] && "$PY" -c "import json,sys;sys.exit(json.load(open(sys.argv[1]))['status']!='completed')" "$src/run.json"; do sleep 60; done
        hold "$HMODE"
        mkdir -p "$out"
        ln "$src/ckpt.pt" "$out/ckpt.pt"            # hard link: save_ckpt writes ckpt.tmp, then renames, so src stays intact
        "$PY" - "$src" "$out" <<'PYEOF'
import json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
run = json.loads((src / "run.json").read_text())
cut = run["last_ckpt_step"]
rows = [x for x in (src / "metrics.jsonl").read_text().splitlines() if x.strip() and json.loads(x)["train_env_steps"] <= cut]
(out / "metrics.jsonl").write_text("\n".join(rows) + "\n")
for k in ("wandb_id", "wandb_url", "final_eval", "finished_at_taipei", "elapsed_seconds"):
    run.pop(k, None)
run.update(status="running", extended_from=str(src), extended_from_step=cut)
(out / "run.json").write_text(json.dumps(run, indent=1))
PYEOF
        note "start ext $a $d s$s (from 1M run ckpt -> $tgt steps, buffers $EXT_STEPS$([[ $HMODE == cut ]] && echo ", cut-in"))"
        worker "$a" "$n" "$s" "$out" ${xa[@]+"${xa[@]}"} --resume --max-steps "$tgt" --buffer-size "$EXT_STEPS" \
            --label-buffer-size "$EXT_STEPS" --wandb-group EXP_B7_2M &
        pids+=($!)
        sleep 15; [[ $HMODE == cut ]] && flag_off; flock -u 9; sleep 30
    }
    arms() {   # n seed [dir-suffix arm-list extra-args...]   e.g. arms 25 0 _x5 "ibrl_soft e1 lqbc" --gamma 0.9 ...
        local n=$1 s=$2 suf=${3:-} list a out
        list=(${4:-${ARMS[*]}}); shift $(( $# < 4 ? $# : 4 ))
        select_teacher "$n"
        [[ -f "$TD/d$n/bc_eval.json" ]] || { note "skip d$n s$s: no teacher"; return 0; }
        for a in "${list[@]}"; do
            out="$ROOT/d$n$suf/$a-s$s"
            [[ -e "$out/run.json" ]] && continue
            mkdir -p "$ROOT/d$n$suf"
            hold "$HMODE"
            note "start $a d$n$suf s$s ($STEPS steps${*:+, $*}$([[ $HMODE == cut ]] && echo ", cut-in"))"
            worker "$a" "$n" "$s" "$out" "$@" &
            pids+=($!)
            sleep 15; [[ $HMODE == cut ]] && flag_off; flock -u 9; sleep 30
        done
    }
    pids=(); rc=0
    for j in "${JOBS[@]}"; do
        HMODE=normal; [[ $j == !* ]] && { HMODE=cut; j=${j#!}; }   # "!job" = cut-in job (flag up while it waits)
        case $j in
            smoke) [[ -f "$ROOT/2m_smoke/d25_x5/lqbc-s0/final_eval.json" ]] && continue
                   extend d25_x5 lqbc 0 935000 "$ROOT/2m_smoke"; wait "${pids[-1]}" || { note "ext smoke FAILED: stop"; exit 1; }
                   note "ext smoke ok: $(tail -1 "$ROOT/2m_smoke/d25_x5/lqbc-s0/metrics.jsonl" | cut -c1-120)" ;;
            ext:*) IFS=: read -r _ d a s <<< "$j"; extend "$d" "$a" "$s" ;;
            td3x5:*) arms "$(cut -d: -f2 <<< "$j")" "${j##*:}" _x5 noteach "${X5_ARGS[@]}" ;;
            T*) select_teacher "${j#T}" ;;
            pick:*)
                IFS=, read -ra xs <<< "$(cut -d: -f2 <<< "$j")"; s=${j##*:}; chosen=""
                for n in "${xs[@]}"; do select_teacher "$n"; teacher_ok "$n" && { chosen=$n; break; }; done
                [[ -n "$chosen" ]] || chosen=${xs[-1]}
                note "pick: N = $chosen for seed $s (first teacher >= $MIN_TEACHER among ${xs[*]}, else the largest)"
                arms "$chosen" "$s" ;;
            x5:*) arms "$(cut -d: -f2 <<< "$j")" "${j##*:}" _x5 "${ARMS[*]}" "${X5_ARGS[@]}" ;;
            td3:*) arms "$(cut -d: -f2 <<< "$j")" "${j##*:}" "" noteach ;;
            *) arms "${j%%:*}" "${j##*:}" ;;
        esac
    done
    flag_off
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc)) && note "some run failed"
    ( cpu_env; "$PY" "$SRC/experiments/exp_b_results.py" b7 > "$ROOT/results.log" 2>&1 ) || note "results script failed"
    note "CHAIN DONE"
    ;;
_x5)
    # Cut-in jobs: the 3 arms x seeds with the exp5-like learner, out dir d<N>_x5. Own flag text, so the main B7
    # chain's normal runs wait for it (other_flag); no B7 lock, so it never queues behind them. Seed-major.
    n=$2; SEEDS=($3); XF="EXP_B7x5 cutin"
    xflag_on()  { echo "$XF $(date '+%F %T')" > "$PRIO"; }
    xflag_off() { [[ -f "$PRIO" ]] && grep -q "^$XF" "$PRIO" && rm -f "$PRIO"; true; }
    trap 'rc=$?; xflag_off; ((rc)) && note "x5 CHAIN FAILED rc=$rc"' EXIT
    [[ -f "$TD/d$n/bc_eval.json" ]] || { note "x5: no teacher for d$n"; exit 1; }
    note "x5 CHAIN START: N = $n, seeds ${SEEDS[*]}, arms ${ARMS[*]}, $STEPS steps, learner ${X5_ARGS[*]} (cut-in)"
    gpu_env; pids=(); rc=0
    for s in "${SEEDS[@]}"; do for a in "${ARMS[@]}"; do
        out="$ROOT/d${n}_x5/$a-s$s"
        [[ -e "$out/run.json" ]] && continue
        mkdir -p "$ROOT/d${n}_x5"
        xflag_on
        while true; do
            while (( $(busy) >= MAXC )); do xflag_on; sleep 20; done
            sleep 20; (( $(busy) < MAXC )) && break
        done
        gpu1_check
        note "x5 start $a d${n}_x5 s$s ($STEPS steps, cut-in)"
        worker "$a" "$n" "$s" "$out" "${X5_ARGS[@]}" &
        pids+=($!)
        sleep 45
    done; done
    xflag_off
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc)) && note "x5 some run failed"
    note "x5 CHAIN DONE"
    ;;
_td3)
    # Cut-in: arm noteach (TD3 + the N demos in replay, teacher never used), same learner as rows 153-155.
    # Waits until the x5 cut-in chain has started its last run (user asked for x5 first), then takes free slots.
    n=$2; SEEDS=($3); XF="EXP_B7td3 cutin"
    tflag_on()  { echo "$XF $(date '+%F %T')" > "$PRIO"; }
    tflag_off() { [[ -f "$PRIO" ]] && grep -q "^$XF" "$PRIO" && rm -f "$PRIO"; true; }
    trap 'rc=$?; tflag_off; ((rc)) && note "td3 CHAIN FAILED rc=$rc"' EXIT
    note "td3 CHAIN START: N = $n, seeds ${SEEDS[*]}, arm noteach (plain TD3 + demos), $STEPS steps (cut-in, after x5)"
    while pgrep -f "run_exp_b7.sh _x5" >/dev/null && ! grep -q "x5 start lqbc d${n}_x5 s2" "$ROOT/status"; do sleep 20; done
    gpu_env; pids=(); rc=0
    for s in "${SEEDS[@]}"; do
        out="$ROOT/d$n/noteach-s$s"
        [[ -e "$out/run.json" ]] && continue
        mkdir -p "$ROOT/d$n"
        tflag_on
        while true; do
            while (( $(busy) >= MAXC )); do tflag_on; sleep 20; done
            sleep 20; (( $(busy) < MAXC )) && break
        done
        gpu1_check
        note "td3 start noteach d$n s$s ($STEPS steps, cut-in)"
        worker noteach "$n" "$s" "$out" &
        pids+=($!)
        sleep 45
    done
    tflag_off
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc)) && note "td3 some run failed"
    note "td3 CHAIN DONE"
    ;;
*) sed -n '2,10p' "$0"; exit 2 ;;
esac
