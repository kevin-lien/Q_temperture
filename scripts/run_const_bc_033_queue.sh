#!/usr/bin/env bash
# Unified seed-major GPU-1 queue to run const_bc (w=0.33, lambda2=1.0) across all
# exp_001 and exp_002 settings that do not yet have const_bc = 0.33:
#   1. exp_001 (StackCube-v1, n75 BC 15.0%)          : 3M steps, seeds 0..3
#   2. exp_001/n50 (StackCube-v1, n50 BC 6.6%)       : 3M steps, seeds 0..3
#   3. exp_001/18pctRL (StackCube-v1, 18pctRL 13.9%) : 3M steps, seeds 0..3 (s0 also covers exp_003 stackcube_18pctRL)
#   4. exp_002 (PegInsertionSide-v1, peg_bc25 26.4%) : 4M steps, seeds 0..3
#   5. exp_002/td3_25pct (PegInsertionSide-v1, TD3)  : 4M steps, seeds 0..3
#
# GPU 1 ONLY. CPU bound to taskset -c 0-9.
#
# Usage:
#   scripts/run_const_bc_033_queue.sh test    # CPU-only unit tests (GPU hidden)
#   scripts/run_const_bc_033_queue.sh smoke   # 100k smoke test (StackCube n75 + Peg peg_bc25, s0, GPU 1)
#   scripts/run_const_bc_033_queue.sh main    # detached seed-major formal queue (20 runs, 2 concurrent, GPU 1)
#   scripts/run_const_bc_033_queue.sh status  # show progress across all 20 runs
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

set -a
# shellcheck disable=SC1091
source "${ROOT}/.env"
set +a

GPU1_LAB1011="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
GPU1_3080="GPU-55c00979-9658-3e7c-daa9-8289ef5fe362"
GPU1_USER3080="GPU-47502714-7697-fd8b-5049-e1d212ef36a7"
case "${SPRED_GPU_UUID:-}" in
    "${GPU1_LAB1011}"|"${GPU1_3080}"|"${GPU1_USER3080}") ;;
    *)
        echo "Refusing: SPRED_GPU_UUID in .env must be a known GPU 1. Got '${SPRED_GPU_UUID:-}'." >&2
        exit 1
        ;;
esac

PY="${MANISKILL_PYTHON:?set MANISKILL_PYTHON in .env}"
QUEUE_ROOT="${ROOT}/runs/tmp2/const_bc_033"
MAXC="${CONST_BC_MAX_CONCURRENT:-2}"
BCW="${CONST_BC_WEIGHT:-0.33}"
PRIO="${ROOT}/runs/tmp2/PRIORITY_WAITING"
SEEDS=(0 1 2 3)

mkdir -p "${QUEUE_ROOT}"

# Format: id|env_id|ctrl_mode|teacher_path|teacher_tag|max_steps|out_dir_pattern|wandb_group
SETTINGS=(
    "exp_001_n75|StackCube-v1|pd_ee_delta_pos|${ROOT}/teachers/exp5_demo_count/stackcube_n75.pt|n75|3000000|${ROOT}/runs/tmp2/exp_001/main/const_bc_n75_s{s}|exp_001-sac-baselines-n75"
    "exp_001_n50|StackCube-v1|pd_ee_delta_pos|${ROOT}/teachers/exp5_demo_count/stackcube_n50.pt|n50|3000000|${ROOT}/runs/tmp2/exp_001_n50/main/const_bc_n50_s{s}|exp_001-sac-baselines-n50"
    "exp_001_18pctRL|StackCube-v1|pd_ee_delta_pos|${ROOT}/teachers/stackcube_18pct.pt|18pctRL|3000000|${ROOT}/runs/tmp2/exp_001_18pctRL/main/const_bc_18pctRL_s{s}|exp_001-sac-baselines-18pctRL"
    "exp_002_bc25|PegInsertionSide-v1|pd_joint_delta_pos|${ROOT}/teachers/peginsertionside/peg_bc25.pt|peg_bc25|4000000|${ROOT}/runs/tmp2/exp_002/main/const_bc_s{s}|exp_002-peginsertionside-bc25-5m"
    "exp_002_td3_25pct|PegInsertionSide-v1|pd_joint_delta_pos|${ROOT}/teachers/peginsertionside/peg_td3_25pct.pt|td3_25pct|4000000|${ROOT}/runs/tmp2/exp_002_td3_25pct/main/const_bc_s{s}|exp_002-peginsertionside-td3_25pct-4m"
)

cpu_env() {
    export CUDA_VISIBLE_DEVICES=""
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
}

gpu_env() {
    export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
    export LAB_GPU_INDEX=1
    export MUJOCO_EGL_DEVICE_ID=1
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
    export MANISKILL_RENDER_BACKEND=cpu
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export WANDB_MODE="${MANISKILL_WANDB_MODE:-online}"
    export WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}"
    export WANDB_DIR="${QUEUE_ROOT}/wandb"
    export WANDB_SILENT=true
    mkdir -p "${WANDB_DIR}"
}

note() { echo "[$(date '+%F %T')] $*" | tee -a "${QUEUE_ROOT}/status"; }

gpu1_check() {
    local idx
    idx="$(nvidia-smi -i "${SPRED_GPU_UUID}" --query-gpu=index --format=csv,noheader | tr -d ' ')"
    [[ "${idx}" == "1" ]] || { note "ERROR: GPU UUID ${SPRED_GPU_UUID} is index ${idx}, not 1"; return 1; }
    local me pid owner
    me="$(id -un)"
    for pid in $(nvidia-smi -i "${SPRED_GPU_UUID}" --query-compute-apps=pid --format=csv,noheader | tr -d ' '); do
        [[ -n "${pid}" ]] || continue
        owner="$(ps -o user= -p "${pid}" 2>/dev/null | tr -d ' ' || true)"
        [[ -z "${owner}" || "${owner}" == "${me}" ]] || { note "ERROR: GPU 1 used by ${owner} pid ${pid}"; return 1; }
    done
}

busy_slots() {
    pgrep -fc "experiments/(exp6_sac_lqbc|exp_001_sac_baselines|maniskill_teacher|exp_m1_teacher)\.py" || true
}

wait_slot() {
    while true; do
        while (( $(busy_slots) >= MAXC )) || [[ -e "${PRIO}" ]]; do
            sleep 20
        done
        sleep 20
        if (( $(busy_slots) < MAXC )) && [[ ! -e "${PRIO}" ]]; then
            break
        fi
    done
    gpu1_check
}

is_done_or_running() {
    local rj="$1/run.json"
    [[ -f "${rj}" ]] || return 1
    "${PY}" -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('status') in ('completed','running') else 1)" "${rj}"
}

run_one() {
    # env_id ctrl_mode teacher teacher_tag seed steps out_dir wgroup
    local env_id="$1" ctrl="$2" teacher="$3" ttag="$4" seed="$5" steps="$6" out_dir="$7" wgroup="$8"
    [[ -f "${teacher}" ]] || { echo "Teacher not found: ${teacher}" >&2; return 1; }
    mkdir -p "${out_dir}"
    taskset -c 0-9 "${PY}" "${ROOT}/experiments/exp6_sac_lqbc.py" \
        --arm const_bc \
        --bc-const-weight "${BCW}" \
        --teacher "${teacher}" \
        --teacher-tag "${ttag}" \
        --env-id "${env_id}" \
        --control-mode "${ctrl}" \
        --reward-mode sparse \
        --seed "${seed}" \
        --max-steps "${steps}" \
        --temperature 0.3 \
        --lambda2 1.0 \
        --out-dir "${out_dir}" \
        --wandb-group "${wgroup}" > "${out_dir}/train.log" 2>&1
}

cmd="${1:-}"
shift || true

case "${cmd}" in
    test)
        cpu_env
        exec "${PY}" -m pytest -q experiments/test_exp6_sac_lqbc.py experiments/test_exp_001_sac_baselines.py "$@"
        ;;

    smoke)
        gpu_env
        gpu1_check
        SMOKE_DIR="${QUEUE_ROOT}/smoke"
        note "Starting const_bc (w=${BCW}) smoke (100k steps, seed 0): StackCube n75 + PegInsertionSide peg_bc25"
        run_one StackCube-v1 pd_ee_delta_pos "${ROOT}/teachers/exp5_demo_count/stackcube_n75.pt" n75 0 100000 \
            "${SMOKE_DIR}/exp_001_n75_s0" "const_bc_033-smoke" &
        p1=$!
        run_one PegInsertionSide-v1 pd_joint_delta_pos "${ROOT}/teachers/peginsertionside/peg_bc25.pt" peg_bc25 0 100000 \
            "${SMOKE_DIR}/exp_002_bc25_s0" "const_bc_033-smoke" &
        p2=$!
        wait "${p1}"
        wait "${p2}"
        note "Smoke runs finished. Checking outputs..."
        cpu_env
        "${PY}" - "${SMOKE_DIR}" "${BCW}" <<'EOF'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
bcw = float(sys.argv[2])
for name in ("exp_001_n75_s0", "exp_002_bc25_s0"):
    d = root / name
    rj = json.loads((d / "run.json").read_text())
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert rj["status"] == "completed", f"{name}: status={rj['status']}"
    assert rj["arm"] == "const_bc", f"{name}: arm={rj['arm']}"
    assert math.isclose(float(rj.get("bc_const_weight", -1)), bcw, rel_tol=1e-6), f"{name}: bcw={rj.get('bc_const_weight')}"
    assert math.isclose(float(rj.get("lambda2", -1)), 1.0, rel_tol=1e-6), f"{name}: l2={rj.get('lambda2')}"
    assert int(rj.get("teacher_steps_total", -1)) == 0, f"{name}: teacher_steps={rj.get('teacher_steps_total')}"
    assert rj["train_env_steps"] >= 100000, f"{name}: steps={rj['train_env_steps']}"
    assert len(rows) >= 2, f"{name}: only {len(rows)} eval rows"
    last = rows[-1]
    for k in ("eval/success_rate", "eval/success_once", "bc/bc_loss", "bc/rl_loss", "sac/alpha", "sac/entropy", "sac/policy_std"):
        assert k in last and math.isfinite(last[k]), f"{name}: bad {k}"
    print(f"OK {name:16s}: sr={last['eval/success_rate']:.3f}, sps={last['perf/avg_sps']:.0f}, "
          f"bc_loss={last['bc/bc_loss']:.4f}, rl_loss={last['bc/rl_loss']:.3f}")
EOF
        note "Smoke check PASSED."
        ;;

    main)
        setsid nohup taskset -c 0-9 bash "${ROOT}/scripts/run_const_bc_033_queue.sh" _main \
            >> "${QUEUE_ROOT}/main_scheduler.log" 2>&1 </dev/null &
        spid=$!
        sleep 1
        echo "Started const_bc=0.33 detached scheduler pid=${spid} log=${QUEUE_ROOT}/main_scheduler.log status=${QUEUE_ROOT}/status"
        ;;

    _main)
        gpu_env
        note "const_bc (w=${BCW}, lambda2=1.0) queue started: 5 settings x 4 seeds = 20 runs (seed-major, max_concurrent=${MAXC})"
        pids=()
        rc=0
        for s in "${SEEDS[@]}"; do
            for entry in "${SETTINGS[@]}"; do
                IFS='|' read -r sid env_id ctrl teacher ttag steps out_pat wgroup <<< "${entry}"
                out="${out_pat//\{s\}/${s}}"
                if is_done_or_running "${out}"; then
                    continue
                fi
                wait_slot
                if is_done_or_running "${out}"; then
                    continue
                fi
                note "START ${sid} const_bc (w=${BCW}) s${s} (${steps} steps) -> ${out}"
                run_one "${env_id}" "${ctrl}" "${teacher}" "${ttag}" "${s}" "${steps}" "${out}" "${wgroup}" &
                pids+=($!)
                sleep 20
            done
        done
        for p in ${pids[@]+"${pids[@]}"}; do
            wait "${p}" || rc=1
        done
        if (( rc == 0 )); then
            note "CONST_BC_033 COMPLETE (20/20 runs)."
        else
            note "CONST_BC_033 FINISHED WITH ERRORS (rc=${rc})."
        fi
        exit "${rc}"
        ;;

    status)
        cpu_env
        "${PY}" - "${ROOT}" "${SETTINGS[@]}" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
settings = sys.argv[2:]
done = running = failed = queued = 0
for s in (0, 1, 2, 3):
    for entry in settings:
        sid, env_id, ctrl, teacher, ttag, steps, out_pat, wgroup = entry.split("|")
        out = Path(out_pat.replace("{s}", str(s)))
        rj = out / "run.json"
        target_m = int(steps) / 1e6
        if not rj.exists():
            queued += 1
            continue
        st = json.loads(rj.read_text())
        status = st.get("status")
        mj = out / "metrics.jsonl"
        step, sr, l5, auc = 0, None, None, None
        if mj.exists():
            rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
            if rows:
                step = rows[-1].get("train_env_steps", 0)
                srs = [r["eval/success_rate"] for r in rows if "eval/success_rate" in r]
                if srs:
                    sr = srs[-1]
                    l5 = sum(srs[-5:]) / min(5, len(srs))
                    auc = sum(srs) / len(srs)
        lbl = f"{sid:18s} s{s}"
        if status == "completed":
            done += 1
            print(f"  DONE    {lbl}: step={step/1e6:.2f}M/{target_m:.0f}M auc={auc:.3f} l5={l5:.3f}")
        elif status == "running":
            running += 1
            sr_s = f"{sr:.3f}" if sr is not None else "None"
            print(f"  RUNNING {lbl}: step={step/1e6:.2f}M/{target_m:.0f}M sr={sr_s}")
        else:
            failed += 1
            print(f"  FAILED  {lbl}: {st.get('error')}")
print(f"Summary (const_bc=0.33): {done} completed, {running} running, {failed} failed, {queued} queued (total {done+running+failed+queued})")
EOF
        ;;

    *)
        echo "Usage: $0 {test|smoke|main|status}" >&2
        exit 1
        ;;
esac
