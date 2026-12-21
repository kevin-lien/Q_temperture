#!/usr/bin/env bash
# exp_final_3b_qnorm (roadmap/exp_final_3b_qnorm.md): why does RL + constant BC (const_bc, w 0.33) not stay at the
# weak teacher's level even at lambda2 10? Hypothesis: our actor loss is not normalised, Q grows ~0 -> ~85, so the BC
# term's share shrinks ~100x by itself (implicit annealing).
#   A  const_bc + --q-normalize (RL term / max(mean|Q|, 1), TD3+BC style), lambda2 1 and 10
#   C  const_bc (plain), lambda2 30 and 100 (extends the exp_final_3b sweep 0.1 .. 10)
# Phase 2 (QN_PHASE=2, user 12-21): soft_lqbc + --q-normalize, lambda2 1, 3, 10 (9 runs; does the Q-filter beat
#   RL + const BC once the implicit annealing is removed?). Own smoke dir (smoke2) and status file (status2).
#   QN_PHASE=2 bash scripts/run_exp_final_qnorm.sh list | run | status
# StackCube, BC teacher n75 (local 0.123), sparse reward, zero demos, SAC, 3M steps; same settings as exp_final_3b.
# Seeds 0, 1, 2, seed-major. All GPU jobs are cut-in jobs (runs/tmp2/PRIORITY_WAITING): they take the next free
# GPU-1 slot before queued runs of other experiments (exp_final Peg) and never stop a running run. GPU 1 only.
#   bash scripts/run_exp_final_qnorm.sh test | list | run | status
set -euo pipefail
cd "${QN_REPO:-$(dirname "$0")/..}"
source .env
GPU=GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e
[[ "$SPRED_GPU_UUID" == "$GPU" ]] || { echo "SPRED_GPU_UUID is not GPU 1"; exit 1; }
PY=/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python
ROOT="$PWD/runs/tmp2/exp_final_3b_qnorm"
MAXC=3
STEPS=3000000
SMOKE_STEPS=60000
PRIO="$PWD/runs/tmp2/PRIORITY_WAITING"
TEACHER="$PWD/teachers/exp5_demo_count/stackcube_n75.pt"
mkdir -p "$ROOT"

# job = variant:lambda2:seed ; variant qnorm = const_bc + --q-normalize, plain = const_bc,
#   softqn = soft_lqbc + --q-normalize (phase 2)
PHASE="${QN_PHASE:-1}"
if [[ $PHASE == 2 ]]; then
    jobs() { local s; for s in 0 1 2; do echo "softqn:1:$s softqn:3:$s softqn:10:$s"; done | tr ' ' '\n'; }
    SMOKE=(softqn:10:0); SMDIR=smoke2; STATUS="$ROOT/status2"
else
    jobs() { local s; for s in 0 1 2; do echo "qnorm:1:$s qnorm:10:$s plain:30:$s plain:100:$s"; done | tr ' ' '\n'; }
    SMOKE=(qnorm:10:0 plain:100:0); SMDIR=smoke; STATUS="$ROOT/status"
fi
arm_of() { [[ $1 == softqn ]] && echo soft_lqbc || echo const_bc; }
outdir() {
    local v l s; IFS=: read -r v l s <<< "$1"
    if [[ $v == softqn ]]; then echo "$ROOT/n75/soft_lqbc_qnorm-l$l-s$s"; else echo "$ROOT/n75/const_bc_$v-l$l-s$s"; fi
}

cpu_env() { export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; }
gpu_env() {
    export CUDA_VISIBLE_DEVICES="$GPU" LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export WANDB_MODE="${QN_WANDB:-online}" WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}"
    export WANDB_DIR="$ROOT/wandb" WANDB_SILENT=true
    mkdir -p "$WANDB_DIR"
}
note() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }
gpu1_check() {
    [[ $(nvidia-smi -i "$GPU" --query-gpu=index --format=csv,noheader) == 1 ]] || { note "GPU UUID is not index 1"; return 1; }
    local me pid owner
    me=$(id -un)
    for pid in $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader); do
        owner=$(ps -o user= -p "$pid" | tr -d ' ')
        [[ "$owner" == "$me" ]] || { note "GPU 1 used by $owner pid $pid"; return 1; }
    done
}
busy() {   # every GPU-1 job of every experiment (one shared 3-slot pool)
    pgrep -fc "experiments/(exp6_sac_lqbc|exp_001_sac_baselines|exp_b2_run|exp_b3_run|exp_b3_bc|exp_b4_run|exp_b4_teacher|exp_b6_mix|exp_m1_teacher|exp_final_teacher_check|exp_final_pick_teacher|maniskill_teacher)\.py" || true
}
flag_on()  { echo "exp_final_3b_qnorm cutin $(date '+%F %T')" > "$PRIO"; }
flag_off() { [[ -f "$PRIO" ]] && grep -q "^exp_final_3b_qnorm cutin" "$PRIO" && rm -f "$PRIO"; true; }
cut_slot() {   # the flag stays up while we wait, so other schedulers start nothing; free slot on two checks 20 s apart
    flag_on
    while true; do
        while (( $(busy) >= MAXC )); do sleep 20; done
        sleep 20
        (( $(busy) < MAXC )) && break
    done
    gpu1_check
}
SRC="${QN_SRC:-$PWD}"
worker() {   # job out steps [extra...]
    local job=$1 out=$2 steps=$3; shift 3
    local v l s a qn=(); IFS=: read -r v l s <<< "$job"; a=$(arm_of "$v")
    [[ $v == qnorm || $v == softqn ]] && qn=(--q-normalize --q-norm-floor 1.0)
    mkdir -p "$(dirname "$out")"
    "$PY" "$SRC/experiments/exp6_sac_lqbc.py" --arm "$a" --teacher "$TEACHER" --teacher-tag n75 --temperature 0.3 \
        --lambda2 "$l" --bc-const-weight 0.33 "${qn[@]}" --run-name "3bqn_${a}_${v}_n75_l${l}_s$s" \
        --env-id StackCube-v1 --control-mode pd_ee_delta_pos --reward-mode sparse \
        --seed "$s" --max-steps "$steps" --out-dir "$out" --wandb-group exp_final_3b_qnorm-n75 "$@" >"$out.log" 2>&1
}
detach() {
    local snap="$ROOT/source-$(date +%m%d-%H%M%S)"
    mkdir -p "$snap/experiments" "$snap/scripts"
    cp experiments/*.py "$snap/experiments/"; cp scripts/run_exp_final_qnorm.sh "$snap/scripts/"; cp -r repro "$snap/"
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    QN_PHASE="$PHASE" QN_REPO="$PWD" QN_SRC="$snap" setsid nohup taskset -c 0-9 bash "$snap/scripts/run_exp_final_qnorm.sh" _run \
        >>"$ROOT/chain.log" 2>&1 </dev/null &
    echo "exp_final_3b_qnorm phase $PHASE pid $! log $ROOT/chain.log status $STATUS"
}

case ${1:-} in
test)
    cpu_env
    taskset -c 0-3 "$PY" -m pytest -q -p no:cacheprovider experiments/test_exp6_sac_lqbc.py ;;
list) n=0; for j in $(jobs); do n=$((n+1)); echo "$n $j -> $(outdir "$j")"; done ;;
run) detach ;;
status) cat "$STATUS" ;;
_run)
    trap 'rc=$?; flag_off; ((rc)) && note "CHAIN FAILED rc=$rc"' EXIT
    [[ -f "$TEACHER" ]] || { note "missing teacher $TEACHER"; exit 1; }
    gpu_env
    note "CHAIN START (cut-in, phase $PHASE): smoke ${SMOKE[*]} (60K) -> $(jobs | wc -l) runs, seed-major"
    # 1. smoke: one cut-in slot, the two smoke runs one after the other (~2 min each)
    SM="$ROOT/$SMDIR"
    if [[ ! -f "$SM/PASSED" ]]; then
        cut_slot
        export WANDB_MODE=offline
        for j in "${SMOKE[@]}"; do
            o="$SM/${j//:/_}"
            note "smoke start $j"
            worker "$j" "$o" "$SMOKE_STEPS" --eval-every 30000 || note "smoke $j exited non-zero"
        done
        export WANDB_MODE="${QN_WANDB:-online}"
        if "$PY" - "$SM" "${SMOKE[@]}" <<'PYEOF' >>"$STATUS"
import json, math, sys
from pathlib import Path
root, bad = Path(sys.argv[1]), []
for j in sys.argv[2:]:
    d = root / j.replace(":", "_")
    v, lam, _ = j.split(":")
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()] if (d / "metrics.jsonl").exists() else []
    ev = [r for r in rows if "eval/success_rate" in r]
    tr = [r for r in rows if "train/actor_loss" in r]
    last = ev[-1] if ev else {}
    nums = [v_ for r in tr[-5:] + ev for v_ in r.values() if isinstance(v_, float)]
    cfg = run.get("config", run)
    ok = (run.get("status") == "completed" and len(ev) >= 2 and len(tr) > 0 and all(math.isfinite(x) for x in nums)
          and bool(cfg.get("q_normalize")) == (v in ("qnorm", "softqn")) and float(cfg.get("lambda2", -1)) == float(lam)
          and cfg.get("arm") == ("soft_lqbc" if v == "softqn" else "const_bc")
          and "bc/soft_weight_mean" in last and run.get("teacher_steps_total", 0) == 0)
    print(f"  smoke {j}: {run.get('status')} step {run.get('train_env_steps')} evals {len(ev)} "
          f"arm {cfg.get('arm')} q_normalize {cfg.get('q_normalize')} lambda2 {cfg.get('lambda2')} success {last.get('eval/success_rate')} "
          f"actor_loss {tr[-1].get('train/actor_loss') if tr else None} q {tr[-1].get('train/q_mean') if tr else None} "
          f"sps {last.get('perf/avg_sps')} {'OK' if ok else 'BAD'}")
    if not ok:
        bad.append(j)
sys.exit(1 if bad else 0)
PYEOF
        then date '+%F %T' > "$SM/PASSED"; note "SMOKE PASSED"
        else note "SMOKE FAILED: chain stops (see $SM/*.log)"; exit 1; fi
    fi
    # 2. formal runs, seed-major; the flag stays up until the last one has started
    pids=()
    for j in $(jobs); do
        o=$(outdir "$j")
        [[ -e "$o/run.json" ]] && continue
        cut_slot
        note "start $j -> ${o#$PWD/runs/tmp2/} ($STEPS steps)"
        worker "$j" "$o" "$STEPS" &
        pids+=($!)
        sleep 30
    done
    flag_off
    note "ALL STARTED (cut-in flag down; exp_final queue resumes)"
    rc=0
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    ((rc)) && note "some run failed"
    note "CHAIN DONE"
    ;;
*) echo "usage: $0 test|list|run|status"; exit 1 ;;
esac
