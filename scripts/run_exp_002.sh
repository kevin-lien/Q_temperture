#!/usr/bin/env bash
# exp_002: PegInsertionSide-v1 (bc25 teacher, 4M steps, 4 seeds, SAC backbone):
#   arms = (soft_lqbc, lqbc, e1, jsrl, tgrl) -> 20 runs total. GPU 1 ONLY.
#
# Usage:
#   scripts/run_exp_002.sh test             # CPU unit tests (GPU hidden)
#   scripts/run_exp_002.sh smoke            # 100k smoke test on seed 0 for all 5 arms (GPU 1)
#   scripts/run_exp_002.sh main             # detached 20-run formal queue (2 concurrent, GPU 1)
#   scripts/run_exp_002.sh status           # show progress of all 20 runs
#   scripts/run_exp_002.sh plot [--partial] # generate figures & summary tables (CPU)
#
# Pure-SAC baseline (no teacher; shared by every teacher version, run once):
#   EXP_002_TAG=sac scripts/run_exp_002.sh smoke|main|status
#   -> runs/tmp2/exp_002_sac/{smoke,main}/sac_s{0..3}; plot of any teacher version reads it via --sac-root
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
TAG="${EXP_002_TAG:-}"
SAC_ROOT="${EXP_002_SAC_ROOT:-${ROOT}/runs/tmp2/exp_002_sac}"
if [[ "${TAG}" == "sac" ]]; then
    RUN_ROOT="${SAC_ROOT}"
    OUT_DIR="${ROOT}/results/exp_002/sac"
    TEACHER=""
    TEACHER_TAG="none"
    WGROUP_MAIN="exp_002-peginsertionside-sac-4m"
    WGROUP_SMOKE="exp_002-smoke-sac"
elif [[ -z "${TAG}" ]]; then
    RUN_ROOT="${EXP_002_RUN_ROOT:-${ROOT}/runs/tmp2/exp_002}"
    OUT_DIR="${ROOT}/results/exp_002"
    TEACHER="${EXP_002_TEACHER:-${ROOT}/teachers/peginsertionside/peg_bc25.pt}"
    TEACHER_TAG="peg_bc25"
    WGROUP_MAIN="exp_002-peginsertionside-bc25-5m"
    WGROUP_SMOKE="exp_002-smoke"
else
    RUN_ROOT="${EXP_002_RUN_ROOT:-${ROOT}/runs/tmp2/exp_002_${TAG}}"
    OUT_DIR="${ROOT}/results/exp_002/${TAG}"
    if [[ "${TAG}" == "TD3_teacher" ]]; then
        TEACHER="${EXP_002_TEACHER:-${ROOT}/teachers/peginsertionside/peg_td3_20pct.pt}"
        TEACHER_TAG="peg_td3_20pct"
    else
        TEACHER="${EXP_002_TEACHER:-${ROOT}/teachers/peginsertionside/peg_${TAG}.pt}"
        TEACHER_TAG="${TAG}"
    fi
    WGROUP_MAIN="exp_002-peginsertionside-${TAG}-4m"
    WGROUP_SMOKE="exp_002-smoke-${TAG}"
fi
TEACHER_JSON="${TEACHER%.pt}.json"
[[ -n "${TEACHER}" ]] || TEACHER_JSON=""
ENV_ID="PegInsertionSide-v1"
CTRL_MODE="pd_joint_delta_pos"
if [[ "${TAG}" == "sac" ]]; then
    ARMS=(sac)
else
    read -r -a ARMS <<< "${EXP_002_ARMS:-soft_lqbc lqbc e1 jsrl tgrl}"
    for a in "${ARMS[@]}"; do
        case "${a}" in soft_lqbc|lqbc|const_bc|e1|jsrl|tgrl) ;; *) echo "Unknown arm in EXP_002_ARMS: ${a}" >&2; exit 1 ;; esac
    done
fi
read -r -a SEEDS <<< "${EXP_002_SEEDS:-0 1 2 3}"
BCW="${EXP_002_BCW:-0.33}"
MAXC="${EXP_002_MAX_CONCURRENT:-2}"
SMOKE_MAXC="${EXP_002_SMOKE_CONCURRENT:-2}"
PRIO="${ROOT}/runs/tmp2/PRIORITY_WAITING"

mkdir -p "${RUN_ROOT}"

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
    export WANDB_DIR="${RUN_ROOT}/wandb"
    export WANDB_SILENT=true
    mkdir -p "${WANDB_DIR}"
}

note() { echo "[$(date '+%F %T')] $*" | tee -a "${RUN_ROOT}/status"; }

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
    echo $(( $(pgrep -fc "experiments/exp6_sac_lqbc.py" || true) + $(pgrep -fc "experiments/exp_001_sac_baselines.py" || true) + $(pgrep -fc "experiments/maniskill_teacher.py" || true) ))
}

wait_slot() {
    while true; do
        while (( $(busy_slots) >= MAXC )) || [[ -e "${PRIO}" ]]; do
            sleep 15
        done
        sleep 10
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
    # arm seed steps out_dir wandb_group
    local arm="$1" seed="$2" steps="$3" out_dir="$4" wgroup="$5"
    mkdir -p "${out_dir}"
    if [[ "${arm}" == "sac" ]]; then
        # Pure SAC: same exp6 worker / hyper-parameters as soft_lqbc & lqbc, but no teacher at all.
        taskset -c 0-9 "${PY}" "${ROOT}/experiments/exp6_sac_lqbc.py" \
            --arm sac \
            --teacher-tag none \
            --env-id "${ENV_ID}" \
            --control-mode "${CTRL_MODE}" \
            --reward-mode sparse \
            --seed "${seed}" \
            --max-steps "${steps}" \
            --out-dir "${out_dir}" \
            --wandb-group "${wgroup}" > "${out_dir}/train.log" 2>&1
        return
    fi
    [[ -f "${TEACHER}" ]] || { echo "Teacher not found: ${TEACHER}" >&2; exit 1; }
    if [[ "${arm}" == "lqbc" || "${arm}" == "soft_lqbc" || "${arm}" == "const_bc" ]]; then
        local extra=()
        if [[ "${arm}" == "const_bc" ]]; then
            extra+=(--bc-const-weight "${BCW}")
        fi
        taskset -c 0-9 "${PY}" "${ROOT}/experiments/exp6_sac_lqbc.py" \
            --arm "${arm}" \
            --teacher "${TEACHER}" \
            --teacher-tag "${TEACHER_TAG}" \
            --env-id "${ENV_ID}" \
            --control-mode "${CTRL_MODE}" \
            --reward-mode sparse \
            --seed "${seed}" \
            --max-steps "${steps}" \
            --temperature 0.3 \
            --lambda2 1.0 \
            --out-dir "${out_dir}" \
            --wandb-group "${wgroup}" \
            ${extra[@]+"${extra[@]}"} > "${out_dir}/train.log" 2>&1
    else
        taskset -c 0-9 "${PY}" "${ROOT}/experiments/exp_001_sac_baselines.py" \
            --arm "${arm}" \
            --teacher "${TEACHER}" \
            --teacher-tag "${TEACHER_TAG}" \
            --env-id "${ENV_ID}" \
            --control-mode "${CTRL_MODE}" \
            --reward-mode sparse \
            --seed "${seed}" \
            --max-steps "${steps}" \
            --out-dir "${out_dir}" \
            --wandb-group "${wgroup}" > "${out_dir}/train.log" 2>&1
    fi
}

cmd="${1:-}"
shift || true

case "${cmd}" in
    test)
        cpu_env
        exec "${PY}" -m pytest -q experiments/test_exp_001_sac_baselines.py experiments/test_exp6_sac_lqbc.py "$@"
        ;;

    teacher)
        [[ "${TAG}" != "sac" ]] || { echo "EXP_002_TAG=sac has no teacher to train." >&2; exit 1; }
        gpu_env
        gpu1_check
        T_OUT="${RUN_ROOT}/teacher"
        mkdir -p "${T_OUT}" "$(dirname "${TEACHER}")"
        note "Starting TD3 dense teacher training for ${ENV_ID} (${CTRL_MODE}) -> ${TEACHER}"
        taskset -c 0-9 "${PY}" "${ROOT}/experiments/maniskill_teacher.py" \
            --env-id "${ENV_ID}" \
            --control-mode "${CTRL_MODE}" \
            --reward-mode normalized_dense \
            --seed "${EXP_002_TEACHER_SEED:-42}" \
            --gamma "${EXP_002_TEACHER_GAMMA:-0.95}" \
            --max-steps "${EXP_002_TEACHER_MAX_STEPS:-8000000}" \
            --target-success 0.20 \
            --min-candidate-success 0.14 \
            --max-candidate-success 0.26 \
            --stop-after-success 0.30 \
            --out-dir "${T_OUT}" \
            --tag "${TEACHER_TAG}" "$@" 2>&1 | tee "${T_OUT}/train.log"
        SRC_PT="${T_OUT}/${TEACHER_TAG}.pt"
        [[ -f "${SRC_PT}" ]] || { note "ERROR: TD3 teacher checkpoint not produced at ${SRC_PT}"; exit 1; }
        cp "${SRC_PT}" "${TEACHER}"
        cpu_env
        "${PY}" - "${TEACHER}" "${TEACHER_JSON}" <<'EOF'
import json, sys, torch
from pathlib import Path
pt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
meta = dict(pt.get("meta", {}))
meta.setdefault("success_at_end", meta.get("eval_success_rate"))
meta.setdefault("success_once", meta.get("eval_success_once"))
Path(sys.argv[2]).write_text(json.dumps(meta, indent=2, default=str) + "\n")
print(f"Verified teacher saved: {sys.argv[1]} (sr512={meta.get('eval_success_rate'):.4f}, once512={meta.get('eval_success_once'):.4f})")
EOF
        note "TD3 teacher ready: ${TEACHER}"
        ;;

    smoke)
        gpu_env
        gpu1_check
        SMOKE_DIR="${RUN_ROOT}/smoke"
        note "Starting exp_002 smoke (100k steps, ${ENV_ID}, ${TEACHER_TAG}, seed 0, conc=${SMOKE_MAXC}): arms=(${ARMS[*]})"
        spids=()
        for arm in "${ARMS[@]}"; do
            if (( ${#spids[@]} >= SMOKE_MAXC )); then
                for p in "${spids[@]}"; do wait "${p}"; done
                spids=()
            fi
            run_one "${arm}" 0 100000 "${SMOKE_DIR}/${arm}_s0" "${WGROUP_SMOKE}" &
            spids+=($!)
        done
        for p in ${spids[@]+"${spids[@]}"}; do wait "${p}"; done
        note "Smoke runs finished. Checking outputs..."
        cpu_env
        "${PY}" - "${SMOKE_DIR}" "${ARMS[@]}" <<'EOF'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in [f"{a}_s0" for a in sys.argv[2:]]:
    d = root / name
    rj = json.loads((d / "run.json").read_text())
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert rj["status"] == "completed", f"{name}: status={rj['status']}"
    assert rj["train_env_steps"] >= 100000, f"{name}: steps={rj['train_env_steps']}"
    assert len(rows) >= 2, f"{name}: only {len(rows)} eval rows"
    last = rows[-1]
    for k in ("eval/success_rate", "eval/success_once", "sac/alpha", "sac/entropy", "sac/policy_std"):
        assert k in last and math.isfinite(last[k]), f"{name}: bad {k}"
    print(f"OK {name:12s}: sr={last['eval/success_rate']:.3f}, once={last['eval/success_once']:.3f}, "
          f"sps={last['perf/avg_sps']:.0f}, tfrac={last.get('exec/teacher_fraction', 0.0):.3f}, std={last['sac/policy_std']:.3f}")
EOF
        note "Smoke check PASSED."
        ;;

    main)
        setsid nohup taskset -c 0-9 bash "${ROOT}/scripts/run_exp_002.sh" _main \
            >> "${RUN_ROOT}/main_scheduler.log" 2>&1 </dev/null &
        echo "Started exp_002 detached scheduler pid=$! log=${RUN_ROOT}/main_scheduler.log status=${RUN_ROOT}/status"
        ;;

    _main)
        gpu_env
        MAIN_DIR="${RUN_ROOT}/main"
        mkdir -p "${MAIN_DIR}"
        note "exp_002 main started: ${ENV_ID}, ${TEACHER_TAG}, 4M steps, arms=(${ARMS[*]}), seeds=(${SEEDS[*]}), max_concurrent=${MAXC}"

        # Seed-major queue order (per CLAUDE.md §3)
        jobs=()
        for s in "${SEEDS[@]}"; do
            for arm in "${ARMS[@]}"; do
                jobs+=("${arm}:${s}")
            done
        done

        pids=()
        rc=0
        for j in "${jobs[@]}"; do
            IFS=':' read -r arm s <<< "${j}"
            out="${MAIN_DIR}/${arm}_s${s}"
            if is_done_or_running "${out}"; then
                continue
            fi
            wait_slot
            if is_done_or_running "${out}"; then
                continue
            fi
            note "START ${arm} ${TEACHER_TAG} s${s} (4M) -> ${out}"
            run_one "${arm}" "${s}" 4000000 "${out}" "${WGROUP_MAIN}" &
            pids+=($!)
            sleep 20
        done
        for p in ${pids[@]+"${pids[@]}"}; do
            wait "${p}" || rc=1
        done
        if (( rc == 0 )); then
            note "EXP_002 COMPLETE ($(( ${#ARMS[@]} * ${#SEEDS[@]} )) runs, arms=(${ARMS[*]}))."
        else
            note "EXP_002 FINISHED WITH ERRORS (rc=${rc})."
        fi
        exit "${rc}"
        ;;

    status)
        cpu_env
        "${PY}" - "${RUN_ROOT}/main" "${ARMS[@]}" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
keys = [f"{arm}_s{s}" for s in (0, 1, 2, 3) for arm in sys.argv[2:]]
done = running = failed = queued = 0
for k in keys:
    d = root / k
    rj = d / "run.json"
    if not rj.exists():
        queued += 1
        continue
    st = json.loads(rj.read_text())
    s = st.get("status")
    if s == "completed":
        done += 1
    elif s == "running":
        running += 1
        mj = d / "metrics.jsonl"
        step, sr = 0, None
        if mj.exists():
            lines = [x for x in mj.read_text().splitlines() if x.strip()]
            if lines:
                last = json.loads(lines[-1])
                step = last.get("train_env_steps", 0)
                sr = last.get("eval/success_rate")
        print(f"  RUNNING {k}: step={step/1e6:.2f}M/4.00M sr={sr}")
    else:
        failed += 1
        print(f"  FAILED  {k}: {st.get('error')}")
print(f"Summary: {done} completed, {running} running, {failed} failed, {queued} queued (total {len(keys)})")
EOF
        ;;

    plot)
        [[ "${TAG}" != "sac" ]] || { echo "Plot a teacher version (it includes the shared SAC runs), not EXP_002_TAG=sac." >&2; exit 1; }
        cpu_env
        tjson_args=()
        [[ -n "${TEACHER_JSON}" && -f "${TEACHER_JSON}" ]] && tjson_args=(--teacher-json "${TEACHER_JSON}")
        exec "${PY}" "${ROOT}/experiments/exp_002_plot.py" \
            --root "${RUN_ROOT}/main" \
            --out-dir "${OUT_DIR}" \
            --teacher-tag "${TEACHER_TAG}" \
            --sac-root "${SAC_ROOT}/main" \
            ${tjson_args[@]+"${tjson_args[@]}"} "$@"
        ;;

    *)
        echo "Usage: $0 {test|teacher|smoke|main|status|plot [--partial]}" >&2
        exit 1
        ;;
esac
