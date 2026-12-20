#!/usr/bin/env bash
# exp_final_3a_ii + exp_final_3b (roadmap/exp_final_3a_ii.md, roadmap/exp_final_3b.md), one chain on GPU 1, two tasks.
# Setting of exp6 / exp_001 (StackCube) and exp_002 (PegInsertionSide): sparse reward, zero demos, SAC, 256 GPU envs,
# eval every 50K x 128 episodes; StackCube 3M steps (pd_ee_delta_pos, H 50), PegInsertionSide 4M (pd_joint_delta_pos, H 100).
#   3a_ii  weak vs good RL teacher; arms soft_lqbc, const_bc, lqbc (exp6 worker, lambda2 1) and jsrl (exp_001 worker).
#          StackCube: rl14 (teachers/stackcube_18pct.pt) and rl47 (new local SAC dense-reward snapshot, target 0.47 =
#          n200; the stored stackcube_40pct.pt measured 16% here). Peg: peg_rl22 (peginsertionside/peg_td3_25pct.pt)
#          and peg_rl46 (new local SAC dense-reward snapshot, target 0.46 = peg_bc50).
#   3b     weak vs good BC teacher; soft_lqbc vs const_bc (w 0.33), lambda2 0.1 .. 10.
#          StackCube: n75 / n200 (teachers/exp5_demo_count/). Peg: peg_bc25 / peg_bc50 (teachers/peginsertionside/).
#   extras (after the main runs): soft_shuffle control (3b, lambda2 1) and jsrl on the BC teachers (2x2 figure).
# Seeds 0, 1, 2. Order (user 2026-12-19 22:30): seed 0 of StackCube, seed 0 of Peg, then seed 1 of both, seed 2 of
# both, then the extras. GPU 1 only, shared pool of 3 ManiSkill runs.
#   bash scripts/run_exp_final.sh test | list | run | status
set -euo pipefail
cd "${EXP_FINAL_REPO:-$(dirname "$0")/..}"
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
ROOT="$PWD/runs/tmp2/exp_final"            # chain bookkeeping: status, logs, teacher checks, smoke
R3A="$PWD/runs/tmp2/exp_final_3a_ii"
R3B="$PWD/runs/tmp2/exp_final_3b"
MAXC=3
SEEDS=(0 1 2)
TASKS=(stack peg)
A_ARMS=(soft_lqbc const_bc lqbc jsrl)
B_LAMS=(0.1 0.3 1 3 10)
B_ARMS=(soft_lqbc const_bc)
SMOKE_STEPS=60000
PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"
TP="$PWD/teachers/peginsertionside"
mkdir -p "$ROOT"

a_teachers() { if [[ $1 == stack ]]; then echo "rl14 rl47"; else echo "peg_rl22 peg_rl46"; fi; }
b_teachers() { if [[ $1 == stack ]]; then echo "n75 n200"; else echo "peg_bc25 peg_bc50"; fi; }
task_of() { if [[ $1 == peg_* ]]; then echo peg; else echo stack; fi; }
steps_of() { if [[ $(task_of "$1") == peg ]]; then echo 4000000; else echo 3000000; fi; }
env_args() {   # teacher tag -> env flags for the workers
    if [[ $(task_of "$1") == peg ]]; then echo "--env-id PegInsertionSide-v1 --control-mode pd_joint_delta_pos --reward-mode sparse"
    else echo "--env-id StackCube-v1 --control-mode pd_ee_delta_pos --reward-mode sparse"; fi
}
tpath() {
    case $1 in
    rl14) echo "$PWD/teachers/stackcube_18pct.pt" ;;
    rl47) echo "$PWD/teachers/stackcube_rl47_local.pt" ;;
    n75|n200) echo "$PWD/teachers/exp5_demo_count/stackcube_$1.pt" ;;
    peg_rl22) echo "$TP/peg_td3_25pct.pt" ;;
    peg_rl46) echo "$TP/peg_rl46_local.pt" ;;
    peg_bc25|peg_bc50) echo "$TP/$1.pt" ;;
    *) return 1 ;;
    esac
}
NEW_TEACHERS=(rl47 peg_rl46)      # trained by this chain; their runs wait for <ROOT>/<tag>.READY
# job = exp:arm:teacher:lambda2:seed ; out dir from job (teacher tags are unique across tasks)
outdir() {
    local e a t l s; IFS=: read -r e a t l s <<< "$1"
    if [[ $e == 3a ]]; then echo "$R3A/$t/$a-s$s"; else echo "$R3B/$t/$a-l$l-s$s"; fi
}
seed_jobs() {   # task seed
    local t a l
    for t in $(a_teachers "$1"); do for a in "${A_ARMS[@]}"; do echo "3a:$a:$t:1:$2"; done; done
    for t in $(b_teachers "$1"); do for l in "${B_LAMS[@]}"; do for a in "${B_ARMS[@]}"; do
        echo "3b:$a:$t:$l:$2"; done; done; done
}
task_main() { local s; for s in "${SEEDS[@]}"; do seed_jobs "$1" "$s"; done; }
task_extra() {   # task: soft_shuffle control (3b) and jsrl on the BC teachers (3a_ii 2x2; StackCube n75 s1/s2 are in EXP_J1)
    local s t
    for s in "${SEEDS[@]}"; do
        for t in $(b_teachers "$1"); do echo "3b:soft_shuffle:$t:1:$s"; done
        for t in $(b_teachers "$1"); do
            [[ $t == n75 && $s != 0 ]] || echo "3a:jsrl:$t:1:$s"
        done
    done
}
main_jobs() { local k; for k in "${TASKS[@]}"; do task_main "$k"; done; }
extra_jobs() { local k; for k in "${TASKS[@]}"; do task_extra "$k"; done; }
# 12-19 23:05 (user): StackCube first. Queue = StackCube main (s0, s1, s2) -> StackCube extras -> Peg main -> Peg extras
queue_jobs() { local k; for k in "${TASKS[@]}"; do task_main "$k"; task_extra "$k"; done; }
smoke_jobs() {   # task
    local at bt; at=$(a_teachers "$1" | cut -d' ' -f1); bt=$(b_teachers "$1" | cut -d' ' -f1)
    echo "3a:soft_lqbc:$at:1:0 3a:const_bc:$at:1:0 3a:lqbc:$at:1:0 3a:jsrl:$at:1:0"
    echo "3b:soft_lqbc:$bt:10:0 3b:const_bc:$bt:10:0 3b:soft_shuffle:$bt:1:0"
}

cpu_env() { export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; }
gpu_env() {
    export CUDA_VISIBLE_DEVICES="$GPU" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export WANDB_MODE="${EXP_FINAL_WANDB:-online}" WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}"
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
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_final.sh "$snap/scripts/"; cp -r repro "$snap/"
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_FINAL_REPO="$PWD" EXP_FINAL_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_final.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "exp_final $name pid $! log $ROOT/$name.log status $ROOT/status"
}
SRC="${EXP_FINAL_SRC:-$PWD}"

busy() {   # every GPU-1 job of every experiment (one shared 3-slot pool)
    pgrep -fc "experiments/(exp6_sac_lqbc|exp_001_sac_baselines|exp_b2_run|exp_b3_run|exp_b3_bc|exp_b4_run|exp_b4_teacher|exp_b6_mix|exp_m1_teacher|exp_final_teacher_check|exp_final_pick_teacher|maniskill_teacher)\.py" || true
}
worker() {  # job out steps [extra...]
    local job=$1 out=$2 steps=$3; shift 3
    local e a t l s; IFS=: read -r e a t l s <<< "$job"
    local tp grp cmd ea
    tp=$(tpath "$t")
    read -r -a ea <<< "$(env_args "$t")"
    grp="exp_final_3$([[ $e == 3a ]] && echo a_ii || echo b)-$t"
    case $a in
    jsrl) cmd=("$SRC/experiments/exp_001_sac_baselines.py" --arm jsrl --teacher "$tp" --teacher-tag "$t"
               --run-name "${e}_jsrl_${t}_s$s") ;;
    soft_lqbc|soft_shuffle|lqbc|const_bc)
          cmd=("$SRC/experiments/exp6_sac_lqbc.py" --arm "$a" --teacher "$tp" --teacher-tag "$t" --temperature 0.3
               --lambda2 "$l" --bc-const-weight 0.33 --run-name "${e}_${a}_${t}_l${l}_s$s") ;;
    *) note "unknown arm $a"; return 1 ;;
    esac
    "$PY" "${cmd[@]}" "${ea[@]}" --seed "$s" --max-steps "$steps" --out-dir "$out" --wandb-group "$grp" "$@" >"$out.log" 2>&1
}

cmd=${1:-}
case $cmd in
test)
    cpu_env
    taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp6_sac_lqbc.py experiments/test_exp_001_sac_baselines.py
    ;;
list)
    n=0; for j in $(queue_jobs); do n=$((n+1)); echo "$n $j $(steps_of "$(cut -d: -f3 <<< "$j")") -> $(outdir "$j")"; done ;;
run) detach "run" ;;
status) cat "$ROOT/status" ;;
_run)
    trap 'rc=$?; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    note "CHAIN START (two tasks, StackCube first): teacher checks -> new RL teachers -> smoke -> $(queue_jobs | wc -l) runs (StackCube main+extras, then Peg main+extras)"
    for t in rl14 n75 n200 peg_rl22 peg_bc25 peg_bc50; do [[ -f $(tpath "$t") ]] || { note "missing teacher $t"; exit 1; }; done
    gpu_env
    exec 9>"$ROOT/slot2.lock"   # slot2: the 22:30 stop left slot.lock held by runs that inherited fd 9
    hold() {   # a free GPU-1 slot on two checks 20 s apart, and no cut-in job waiting
        flock 9
        while true; do
            while (( $(busy) >= MAXC )) || [[ -f "$PRIO" ]]; do sleep 20; done
            sleep 20
            (( $(busy) < MAXC )) && [[ ! -f "$PRIO" ]] && break
        done
        gpu1_check
    }
    pids=()
    start() {   # job out steps [extra...]
        hold
        mkdir -p "$(dirname "$2")"
        note "start $1 -> ${2#$PWD/runs/tmp2/} ($3 steps)"
        worker "$@" 9>&- &          # the run must not inherit the lock descriptor
        pids+=($!)
        sleep 30
        flock -u 9
    }
    # 1. teacher checks: stored teachers x 512 episodes (seed 90000), |diff| <= 0.05 vs stored
    tcheck() {   # marker-dir env-args teachers...
        local dir=$1 ea=$2; shift 2
        [[ -f "$ROOT/$dir/PASSED" ]] && return 0
        hold
        note "teacher check $dir (512 episodes each)"
        # shellcheck disable=SC2086
        if "$PY" "$SRC/experiments/exp_final_teacher_check.py" --out "$ROOT/$dir" --tolerance 0.05 $ea --teachers "$@" \
            >>"$ROOT/status" 2>"$ROOT/$dir.err"
        then date '+%F %T' > "$ROOT/$dir/PASSED"; note "TEACHER CHECK $dir PASSED"; flock -u 9
        else note "TEACHER CHECK $dir FAILED: chain stops (see $ROOT/$dir.err)"; exit 1; fi
    }
    tcheck teacher_check "--env-id StackCube-v1 --control-mode pd_ee_delta_pos" \
        rl14="$(tpath rl14)" n75="$(tpath n75)" n200="$(tpath n200)"
    tcheck teacher_check_peg "--env-id PegInsertionSide-v1 --control-mode pd_joint_delta_pos" \
        peg_rl22="$(tpath peg_rl22)" peg_bc25="$(tpath peg_bc25)" peg_bc50="$(tpath peg_bc50)"
    # 1b. new good RL teachers: SAC (exp6 worker, same SAC settings, no teacher) on the normalized_dense reward,
    #     snapshot at every 25K eval with success in [lo, hi], stop once an eval reaches hi with a snapshot; then
    #     exp_final_pick_teacher.py re-evaluates the 3 snapshots nearest the target on 512 episodes (seed 90000).
    #     (22:35: TD3 dense with maniskill_teacher.py reached only ~0.00 at 5.2M steps on StackCube here.)
    rl_make() {   # tag target lo hi cap
        local tag=$1 target=$2 lo=$3 hi=$4 cap=$5
        local dir="$ROOT/${tag}_teacher" ea
        read -r -a ea <<< "$(env_args "$tag" | sed 's/--reward-mode sparse/--reward-mode normalized_dense/')"
        local ce=("${ea[@]:0:4}")      # env-id + control-mode for the pick script
        mkdir -p "$dir"
        if "$PY" "$SRC/experiments/exp6_sac_lqbc.py" --arm sac --teacher-tag none "${ea[@]}" --seed 42 --max-steps "$cap" \
               --eval-every 25000 --snapshot-range "$lo" "$hi" --stop-after-success "$hi" --out-dir "$dir/run" \
               --wandb-group exp_final-rl-teacher --run-name "${tag}_sac_dense" >"$dir/run.log" 2>&1 \
           && "$PY" "$SRC/experiments/exp_final_pick_teacher.py" --snap-dir "$dir/run/snapshots" --tag "$tag" \
               --dest "$(tpath "$tag")" --out "$dir/check" --target "$target" --range "$lo" "$hi" "${ce[@]}" \
               >>"$ROOT/status" 2>>"$dir/run.log"; then
            date '+%F %T' > "$ROOT/$tag.READY"; note "NEW TEACHER $tag READY -> $(tpath "$tag")"
        else
            date '+%F %T' > "$ROOT/$tag.FAILED"; note "NEW TEACHER $tag FAILED (see $dir/run.log); its runs are skipped"
        fi
    }
    for spec in "rl47 0.47 0.40 0.56 6000000" "peg_rl46 0.46 0.38 0.55 10000000"; do
        read -r tag target lo hi cap <<< "$spec"
        [[ -f "$ROOT/$tag.READY" || -f "$ROOT/$tag.FAILED" ]] && continue
        pgrep -f "run-name ${tag}_sac_dense" >/dev/null && continue
        hold; note "start new RL teacher $tag (SAC dense reward, target $target, keep [$lo, $hi], cap $cap steps)"
        rl_make "$tag" "$target" "$lo" "$hi" "$cap" 9>&- &
        sleep 30; flock -u 9
    done
    # 2. smoke per task: each 3a arm on the weak RL teacher, both 3b arms at lambda2 10 and soft_shuffle on the weak BC
    #    teacher; seed 0, 60K steps
    smoke_verdict() {   # SM jobs...: wait until no smoke run of SM is alive (also ones started by an earlier scheduler)
        local SM=$1; shift
        while pgrep -f -- "--out-dir $SM/" >/dev/null; do sleep 30; done
        "$PY" - "$SM" "$@" <<'PYEOF' >>"$ROOT/status"
import json, math, sys
from pathlib import Path
root, bad = Path(sys.argv[1]), []
for j in sys.argv[2:]:
    d = root / j.replace(":", "_")
    arm = j.split(":")[1]
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()] if (d / "metrics.jsonl").exists() else []
    ev = [r for r in rows if "eval/success_rate" in r]
    last = ev[-1] if ev else {}
    nums = [v for v in last.values() if isinstance(v, float)]
    ok = run.get("status") == "completed" and len(ev) >= 2 and all(math.isfinite(v) for v in nums)
    if arm == "jsrl":
        ok = ok and last.get("exec/teacher_steps_total", 0) > 0
    else:
        ok = ok and "bc/soft_weight_mean" in last and run.get("teacher_steps_total", 1) == 0
    print(f"  smoke {j}: {run.get('status')} {run.get('env_id')} step {run.get('train_env_steps')} evals {len(ev)} "
          f"success {last.get('eval/success_rate')} bc_w {last.get('bc/soft_weight_mean')} "
          f"teacher_steps {last.get('exec/teacher_steps_total')} prefix {last.get('jsrl/horizon')} "
          f"q {last.get('train/q_mean')} sps {last.get('perf/avg_sps')} {'OK' if ok else 'BAD'}")
    if not ok:
        bad.append(j)
sys.exit(1 if bad else 0)
PYEOF
    }
    for k in "${TASKS[@]}"; do
        SM="$ROOT/smoke"; [[ $k == stack ]] || SM="$ROOT/smoke_$k"
        [[ -f "$SM/PASSED" || -f "$SM/FAILED" ]] && continue
        read -r -a SJ <<< "$(smoke_jobs "$k" | tr '\n' ' ')"
        export WANDB_MODE=offline
        for j in "${SJ[@]}"; do
            o="$SM/${j//:/_}"
            [[ -e "$o/run.json" ]] || start "$j" "$o" "$SMOKE_STEPS" --eval-every 30000
        done
        export WANDB_MODE="${EXP_FINAL_WANDB:-online}"
        if [[ $k == stack ]]; then   # StackCube smoke gates the whole chain
            if smoke_verdict "$SM" "${SJ[@]}"; then date '+%F %T' > "$SM/PASSED"; note "SMOKE $k PASSED"
            else note "SMOKE $k FAILED: chain stops (see $SM/*.log)"; exit 1; fi
        else                         # other tasks: verdict in the background; their runs wait for it, StackCube goes on
            ( if smoke_verdict "$SM" "${SJ[@]}"; then date '+%F %T' > "$SM/PASSED"; note "SMOKE $k PASSED"
              else date '+%F %T' > "$SM/FAILED"; note "SMOKE $k FAILED: its runs are skipped (see $SM/*.log)"; fi ) 9>&- &
        fi
    done
    # 3. one queue (queue_jobs order). Each pass starts the first startable run, so a run that waited for its new
    #    teacher (or for its task's smoke verdict) goes first once ready, and later runs go ahead while it waits.
    note "MAIN START"
    pend=($(queue_jobs)); last_wait=""
    while (( ${#pend[@]} )); do
        rest=(); started=0
        for j in "${pend[@]}"; do
            o=$(outdir "$j"); t=$(cut -d: -f3 <<< "$j")
            [[ -e "$o/run.json" || -f "$ROOT/$t.FAILED" ]] && continue
            k=stack; [[ $t == peg_* ]] && k=peg
            if [[ $k != stack ]]; then
                [[ -f "$ROOT/smoke_$k/FAILED" ]] && continue
                [[ -f "$ROOT/smoke_$k/PASSED" ]] || { rest+=("$j"); continue; }
            fi
            if [[ " ${NEW_TEACHERS[*]} " == *" $t "* && ! -f "$ROOT/$t.READY" ]]; then rest+=("$j"); continue; fi
            if (( started )); then rest+=("$j"); continue; fi
            start "$j" "$o" "$(steps_of "$t")"; started=1
        done
        pend=(${rest[@]+"${rest[@]}"})
        if (( ! started && ${#pend[@]} )); then
            w="${#pend[@]} runs wait for a new teacher or a smoke verdict"
            [[ $w == "$last_wait" ]] || note "$w"; last_wait=$w
            sleep 60
        fi
    done
    note "ALL STARTED"
    rc=0
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc)) && note "some run failed"
    note "CHAIN DONE"
    ;;
*) echo "usage: $0 test|list|run|status"; exit 1 ;;
esac
