#!/usr/bin/env bash
# Soft IBRL (ibrl_soft) unified SAC + zero-demo launcher on GPU 1 ONLY.
#
# Tier 1 (ManiSkill3, maniskill3-b21):
#   - StackCube-v1      (pd_ee_delta_pos, sparse, 3M): n75 (BC), rl14 (RL), seeds 0..2 + T=10.0 on s0
#   - PegInsertionSide-v1 (pd_joint_delta_pos, sparse, 4M): peg_bc25 (BC), peg_rl22 (RL), seeds 0..2
# Tier 2 (MuJoCo, spred-fetchpush):
#   - maze/antmaze-umaze (sparse, 2M): n100 (BC), td3_19pct (RL), seeds 0..2
#   - adroit/pen         (sparse, 1M): pen_n5 (BC), seeds 0..2
#
# Usage:
#   bash scripts/run_exp_ibrl_sac.sh test     # CPU unit tests + import checks (GPU hidden)
#   bash scripts/run_exp_ibrl_sac.sh list     # print formal queue order & output dirs
#   bash scripts/run_exp_ibrl_sac.sh smoke    # detached 60K smoke (4 representative settings) + VRAM/SPS report
#   bash scripts/run_exp_ibrl_sac.sh formal   # detached seed-major formal queue (s0->s1->s2)
#   bash scripts/run_exp_ibrl_sac.sh status   # print status log
set -euo pipefail

REPO="${EXP_IBRL_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO"
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi

GPU="GPU-47502714-7697-fd8b-5049-e1d212ef36a7"
if [[ "${SPRED_GPU_UUID:-}" != "$GPU" ]]; then
    echo "ERROR: SPRED_GPU_UUID (${SPRED_GPU_UUID:-unset}) != expected GPU 1 UUID $GPU" >&2
    exit 1
fi

PY_MS="${EXP_IBRL_PY_MS:-/tmp2/ronaldou/Q_temperture/environments/maniskill3-b21/bin/python}"
PY_MJ="${EXP_IBRL_PY_MJ:-/tmp2/ronaldou/Q_temperture/environments/spred-fetchpush/bin/python}"
ROOT="$REPO/runs/tmp2/exp_ibrl_sac"
SRC="${EXP_IBRL_SRC:-$REPO}"
MAXC="${EXP_IBRL_MAXC:-2}"
SMOKE_STEPS="${EXP_IBRL_SMOKE_STEPS:-60000}"
SEEDS=(0 1 2)
# Faster settings first within each seed: Adroit Pen -> AntMaze -> StackCube -> PegInsertionSide.
SETTINGS=(
    adroit_pen_n5
    antmaze_n100
    antmaze_td3_19pct
    stackcube_n75
    stackcube_rl14
    peginsertion_peg_bc25
    peginsertion_peg_rl22
)
SMOKE_SETTINGS=(
    adroit_pen_n5
    antmaze_n100
    stackcube_n75
    peginsertion_peg_bc25
)
mkdir -p "$ROOT"

py_of() {
    case "$1" in
        adroit_*|antmaze_*) echo "$PY_MJ" ;;
        stackcube_*|peginsertion_*) echo "$PY_MS" ;;
        *) return 1 ;;
    esac
}

tpath_of() {
    case "$1" in
        adroit_pen_n5)        echo "$REPO/teachers/adroit/pen_n5.pt" ;;
        antmaze_n100)         echo "$REPO/teachers/maze/antmaze-umaze_n100.pt" ;;
        antmaze_td3_19pct)    echo "$REPO/teachers/maze/antmaze-umaze_td3_19pct.pt" ;;
        stackcube_n75)        echo "$REPO/teachers/exp5_demo_count/stackcube_n75.pt" ;;
        stackcube_rl14)       echo "$REPO/teachers/stackcube_18pct.pt" ;;
        peginsertion_peg_bc25) echo "$REPO/teachers/peginsertionside/peg_bc25.pt" ;;
        peginsertion_peg_rl22) echo "$REPO/teachers/peginsertionside/peg_td3_25pct.pt" ;;
        *) return 1 ;;
    esac
}

ttag_of() {
    case "$1" in
        adroit_pen_n5)         echo "pen_n5" ;;
        antmaze_n100)          echo "n100" ;;
        antmaze_td3_19pct)     echo "td3_19pct" ;;
        stackcube_n75)         echo "n75" ;;
        stackcube_rl14)        echo "rl14" ;;
        peginsertion_peg_bc25) echo "peg_bc25" ;;
        peginsertion_peg_rl22) echo "peg_rl22" ;;
        *) return 1 ;;
    esac
}

steps_of() {
    case "$1" in
        adroit_*)       echo 1000000 ;;
        antmaze_*)      echo 2000000 ;;
        stackcube_*)    echo 3000000 ;;
        peginsertion_*) echo 4000000 ;;
        *) return 1 ;;
    esac
}

env_args_of() {
    case "$1" in
        adroit_pen_*)
            echo "--env-id adroit/pen --reward-mode sparse --num-envs 32 --eval-envs 32 --eval-episodes 64 --eval-every 50000 --utd 0.5" ;;
        antmaze_*)
            echo "--env-id maze/antmaze-umaze --reward-mode sparse --num-envs 32 --eval-envs 32 --eval-episodes 64 --eval-every 50000 --utd 0.5" ;;
        stackcube_*)
            echo "--env-id StackCube-v1 --control-mode pd_ee_delta_pos --reward-mode sparse --num-envs 256 --eval-envs 64 --eval-episodes 128 --eval-every 50000 --utd 0.125" ;;
        peginsertion_*)
            echo "--env-id PegInsertionSide-v1 --control-mode pd_joint_delta_pos --reward-mode sparse --num-envs 256 --eval-envs 64 --eval-episodes 128 --eval-every 50000 --utd 0.125" ;;
        *) return 1 ;;
    esac
}

# Job spec: "<setting>:<temperature>:<seed>"
formal_jobs() {
    local s st
    for s in "${SEEDS[@]}"; do
        for st in "${SETTINGS[@]}"; do
            echo "${st}:0.3:${s}"
            if [[ "$s" == "0" && "$st" == "stackcube_rl14" ]]; then
                # Targeted Hu et al. (2024) Q-scaled sensitivity check on StackCube s0
                echo "stackcube_n75:10.0:0"
                echo "stackcube_rl14:10.0:0"
            fi
        done
    done
}

smoke_jobs() {
    local st
    for st in "${SMOKE_SETTINGS[@]}"; do
        echo "${st}:0.3:0"
    done
}

outdir_of() {
    local phase=$1 job=$2
    local st temp s
    IFS=: read -r st temp s <<< "$job"
    echo "$ROOT/$phase/${st}/T${temp}_s${s}"
}

cpu_env() {
    export CUDA_VISIBLE_DEVICES=""
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
    export MUJOCO_GL=disable
    export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
}

gpu_env() {
    export CUDA_VISIBLE_DEVICES="$GPU"
    export LAB_GPU_INDEX=1
    export MUJOCO_EGL_DEVICE_ID=1
    export MUJOCO_GL=disable
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
    export MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export WANDB_MODE="${EXP_IBRL_WANDB:-${WANDB_MODE:-online}}"
    export WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}"
    export WANDB_DIR="$ROOT/wandb"
    export WANDB_SILENT=true
    mkdir -p "$WANDB_DIR"
}

note() {
    echo "$(date '+%F %T') $*" | tee -a "$ROOT/status"
}

gpu1_check() {
    local idx
    idx=$(nvidia-smi -i "$GPU" --query-gpu=index --format=csv,noheader | tr -d '[:space:]')
    if [[ "$idx" != "1" ]]; then
        note "ABORT: GPU UUID $GPU resolved to index '$idx' != 1"
        return 1
    fi
    local me pid owner
    me=$(id -un)
    for pid in $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | tr -d ' '); do
        [[ -z "$pid" ]] && continue
        owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ' || true)
        if [[ -n "$owner" && "$owner" != "$me" ]]; then
            note "ABORT: GPU 1 in use by $owner (pid $pid)"
            return 1
        fi
    done
}

busy() {
    ps -u "$(id -u)" -o comm=,args= \
        | grep -cE '^python[^ ]* .*experiments/(exp6_sac_lqbc|exp_001_sac_baselines)\.py' || true
}

detach() {
    local name=$1; shift
    gpu1_check
    local snap="$ROOT/source-$name"
    [[ ! -e "$snap" ]] || snap="$snap-$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$snap/experiments" "$snap/scripts"
    cp "$REPO"/experiments/*.py "$snap/experiments/"
    cp "$REPO/scripts/run_exp_ibrl_sac.sh" "$snap/scripts/"
    cp -r "$REPO/repro" "$snap/"
    sha256sum "$snap"/experiments/*.py > "$snap/source.sha256"
    git -C "$REPO" rev-parse HEAD > "$snap/base_commit" 2>/dev/null || true
    EXP_IBRL_REPO="$REPO" EXP_IBRL_SRC="$snap" EXP_IBRL_MAXC="$MAXC" setsid nohup taskset -c 0-9 \
        bash "$snap/scripts/run_exp_ibrl_sac.sh" "_$name" "$@" \
        >>"$ROOT/$name.log" 2>&1 </dev/null &
    echo "exp_ibrl_sac $name pid=$! log=$ROOT/$name.log status=$ROOT/status"
}

run_worker() {
    local job=$1 out=$2 steps=$3; shift 3
    local st temp s py tp tag ea
    IFS=: read -r st temp s <<< "$job"
    py=$(py_of "$st")
    tp=$(tpath_of "$st")
    tag=$(ttag_of "$st")
    read -r -a ea <<< "$(env_args_of "$st")"
    mkdir -p "$(dirname "$out")"
    "$py" "$SRC/experiments/exp_001_sac_baselines.py" \
        --arm ibrl_soft \
        --teacher "$tp" \
        --teacher-tag "$tag" \
        --temperature "$temp" \
        --seed "$s" \
        --max-steps "$steps" \
        --out-dir "$out" \
        --wandb-group "exp_ibrl_sac-${st}-T${temp}" \
        --run-name "ibrl_soft_${st}_T${temp}_s${s}" \
        "${ea[@]}" \
        "$@" >"$out.log" 2>&1
}

check_teachers() {
    local st tp
    for st in "${SETTINGS[@]}"; do
        tp=$(tpath_of "$st")
        [[ -f "$tp" ]] || { echo "Missing teacher: $tp" >&2; exit 1; }
    done
}

cmd=${1:-}
case "$cmd" in
test)
    cpu_env
    taskset -c 0-3 "$PY_MS" -m pytest -q -p no:cacheprovider \
        experiments/test_exp6_sac_lqbc.py experiments/test_exp_001_sac_baselines.py
    taskset -c 0-3 "$PY_MJ" -c \
        "from experiments.exp_001_sac_baselines import ARMS, evaluate_deployed_soft_ibrl; \
         from experiments.exp6_sac_lqbc import SACLQBCAgent; \
         from experiments.maniskill_core import make_stackcube_env; \
         assert 'ibrl_soft' in ARMS; \
         e = make_stackcube_env(2, 0, 'maze/antmaze-umaze'); e.close(); \
         print('spred-fetchpush import & maze env check OK')"
    ;;
list)
    n=0
    for j in $(formal_jobs); do
        n=$((n + 1))
        st=$(cut -d: -f1 <<< "$j")
        echo "$n  $j  steps=$(steps_of "$st")  -> $(outdir_of main "$j")"
    done
    ;;
smoke)
    check_teachers
    detach "smoke"
    ;;
formal)
    check_teachers
    detach "formal"
    ;;
status)
    cat "$ROOT/status" 2>/dev/null || echo "No status yet at $ROOT/status"
    ;;
_smoke)
    trap 'rc=$?; ((rc)) && note "SMOKE FAILED rc=$rc"' EXIT
    check_teachers
    gpu_env
    export WANDB_MODE=offline
    note "SMOKE START (MAXC=$MAXC, steps=$SMOKE_STEPS, GPU=$GPU)"
    exec 9>"$ROOT/slot.lock"
    hold() {
        flock 9
        while (( $(busy) >= MAXC )); do sleep 10; done
        gpu1_check
    }
    pids=()
    # Sample GPU 1 VRAM while smoke runs
    vram_log="$ROOT/smoke/vram_samples.csv"
    mkdir -p "$ROOT/smoke"
    (
        while true; do
            ts=$(date '+%F %T')
            nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null \
                | sed "s/^/$ts, /" >> "$vram_log" || true
            sleep 5
        done
    ) 9>&- &
    mon_pid=$!

    for j in $(smoke_jobs); do
        out=$(outdir_of smoke "$j")
        if [[ -e "$out/run.json" ]]; then
            note "smoke skip existing $j -> $out"
            continue
        fi
        hold
        note "smoke start $j -> $out ($SMOKE_STEPS steps)"
        run_worker "$j" "$out" "$SMOKE_STEPS" --eval-every 30000 9>&- &
        pids+=($!)
        sleep 15
        flock -u 9
    done
    rc=0
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    kill "$mon_pid" 2>/dev/null || true
    wait "$mon_pid" 2>/dev/null || true

    "$PY_MS" - "$ROOT/smoke" "$vram_log" $(smoke_jobs) <<'PYEOF' | tee -a "$ROOT/status"
import json, math, sys
from pathlib import Path

smoke_root = Path(sys.argv[1])
vram_log = Path(sys.argv[2])
jobs = sys.argv[3:]

peak_proc_mib = 0
if vram_log.exists():
    by_ts = {}
    for line in vram_log.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and "MiB" in parts[2]:
            mib = int(parts[2].replace("MiB", "").strip())
            peak_proc_mib = max(peak_proc_mib, mib)
            by_ts[parts[0]] = by_ts.get(parts[0], 0) + mib
    peak_total_mib = max(by_ts.values(), default=0)
else:
    peak_total_mib = 0

bad = []
for j in jobs:
    st, temp, s = j.split(":")
    d = smoke_root / st / f"T{temp}_s{s}"
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()] if (d / "metrics.jsonl").exists() else []
    ev = [r for r in rows if "eval/success_rate" in r]
    last = ev[-1] if ev else {}
    nums = [v for v in last.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    ok = (
        run.get("status") == "completed"
        and len(ev) >= 2
        and all(math.isfinite(float(v)) for v in nums)
        and last.get("exec/teacher_steps_total", 0.0) > 0.0
        and 0.0 < last.get("exec/boot_teacher_fraction", -1.0) < 1.0
        and "eval_deployed/success_rate" in last
        and "eval_deployed/teacher_fraction" in last
    )
    exec_t = last.get("exec/teacher_fraction")
    boot_t = last.get("exec/boot_teacher_fraction")
    exec_s = f"{exec_t:.3f}" if isinstance(exec_t, (int, float)) else str(exec_t)
    boot_s = f"{boot_t:.3f}" if isinstance(boot_t, (int, float)) else str(boot_t)
    print(
        f"  smoke {j}: status={run.get('status')} steps={run.get('train_env_steps')} evals={len(ev)} "
        f"sr={last.get('eval/success_rate')} dep_sr={last.get('eval_deployed/success_rate')} "
        f"exec_t={exec_s} boot_t={boot_s} "
        f"boot_q={run.get('teacher_boot_queries')} sps={last.get('perf/avg_sps')} {'OK' if ok else 'BAD'}"
    )
    if not ok:
        bad.append(j)
print(f"  smoke GPU1 peak_per_proc_mib={peak_proc_mib} peak_concurrent_mib={peak_total_mib}")
sys.exit(1 if bad else 0)
PYEOF
    note "SMOKE PASSED"
    ;;
_formal)
    trap 'rc=$?; ((rc)) && note "FORMAL FAILED rc=$rc"' EXIT
    check_teachers
    gpu_env
    note "FORMAL START (MAXC=$MAXC, total=$(formal_jobs | wc -l) jobs, GPU=$GPU)"
    exec 9>"$ROOT/slot.lock"
    hold() {
        flock 9
        while true; do
            while (( $(busy) >= MAXC )); do sleep 20; done
            sleep 15
            (( $(busy) < MAXC )) && break
        done
        gpu1_check
    }
    pids=()
    for j in $(formal_jobs); do
        st=$(cut -d: -f1 <<< "$j")
        steps=$(steps_of "$st")
        out=$(outdir_of main "$j")
        if [[ -e "$out/run.json" ]] && grep -q '"status": "completed"' "$out/run.json" 2>/dev/null; then
            note "skip completed $j"
            continue
        fi
        hold
        note "start $j -> ${out#$REPO/} ($steps steps)"
        run_worker "$j" "$out" "$steps" 9>&- &
        pids+=($!)
        sleep 25
        flock -u 9
    done
    rc=0
    for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || rc=1; done
    if ((rc)); then
        note "FORMAL DONE WITH FAILURES"
        exit 1
    fi
    note "FORMAL DONE"
    ;;
*)
    echo "usage: $0 test|list|smoke|formal|status" >&2
    exit 1
    ;;
esac
