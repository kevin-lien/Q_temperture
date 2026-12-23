#!/usr/bin/env bash
# exp_001: SAC-backbone comparison (Hard/Soft LQBC from exp6 vs E1, JSRL, TGRL) on StackCube-v1.
# Teacher defaults to n75 (the original exp_001). Other teachers from teachers/exp5_demo_count/:
#   EXP_001_TEACHER_TAG=n50 EXP_001_ARMS="jsrl e1 tgrl" scripts/run_exp_001.sh smoke|main|status|plot
# n75 keeps its original paths (runs/tmp2/exp_001, results/exp_001); other tags use
# runs/tmp2/exp_001_<tag> and results/exp_001/<tag>.
# GPU 1 ONLY.
#
# Usage:
#   scripts/run_exp_001.sh test        # CPU unit tests (GPU hidden)
#   scripts/run_exp_001.sh smoke       # 100k smoke test on seed 0 for e1, jsrl, tgrl (GPU 1)
#   scripts/run_exp_001.sh main        # detached 12-run formal queue (3 arms x 4 seeds, 2 concurrent, GPU 1)
#   scripts/run_exp_001.sh status      # show progress of the 12 runs
#   scripts/run_exp_001.sh plot [--partial]  # generate merged results & figures (CPU)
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
TAG="${EXP_001_TEACHER_TAG:-n75}"
if [[ "${TAG}" == "n75" ]]; then
    RUN_ROOT="${EXP_001_RUN_ROOT:-${ROOT}/runs/tmp2/exp_001}"
    OUT_DIR="${ROOT}/results/exp_001"
else
    RUN_ROOT="${EXP_001_RUN_ROOT:-${ROOT}/runs/tmp2/exp_001_${TAG}}"
    OUT_DIR="${ROOT}/results/exp_001/${TAG}"
fi
TEACHER="${EXP_001_TEACHER:-}"
if [[ -z "${TEACHER}" ]]; then
    if [[ "${TAG}" == "18pctRL" ]]; then
        TEACHER="${ROOT}/teachers/stackcube_18pct.pt"
    else
        TEACHER="${ROOT}/teachers/exp5_demo_count/stackcube_${TAG}.pt"
    fi
fi
[[ -f "${TEACHER}" ]] || { echo "Teacher not found: ${TEACHER}" >&2; exit 1; }
read -r -a ARMS <<< "${EXP_001_ARMS:-e1 jsrl tgrl}"
for a in "${ARMS[@]}"; do
    case "${a}" in e1|jsrl|tgrl|soft_lqbc|lqbc|const_bc) ;; *) echo "Unknown arm in EXP_001_ARMS: ${a}" >&2; exit 1 ;; esac
done
read -r -a FIRST_ARMS <<< "${EXP_001_FIRST_ARMS:-}"
for a in ${FIRST_ARMS[@]+"${FIRST_ARMS[@]}"}; do
    case "${a}" in e1|jsrl|tgrl|soft_lqbc|lqbc|const_bc) ;; *) echo "Unknown arm in EXP_001_FIRST_ARMS: ${a}" >&2; exit 1 ;; esac
done
read -r -a SEEDS <<< "${EXP_001_SEEDS:-0 1 2 3}"
BCW="${EXP_001_BCW:-0.33}"
MAXC="${EXP_001_MAX_CONCURRENT:-2}"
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
    echo $(( $(pgrep -fc "experiments/exp_001_sac_baselines.py" || true) + $(pgrep -fc "experiments/exp6_sac_lqbc.py" || true) ))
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

is_completed() {
    local rj="$1/run.json"
    [[ -f "${rj}" ]] || return 1
    "${PY}" -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('status')=='completed' else 1)" "${rj}"
}

run_one() {
    # arm seed steps out_dir wandb_group
    local arm="$1" seed="$2" steps="$3" out_dir="$4" wgroup="$5"
    mkdir -p "${out_dir}"
    if [[ "${arm}" == "lqbc" || "${arm}" == "soft_lqbc" || "${arm}" == "const_bc" ]]; then
        local extra=()
        if [[ "${arm}" == "const_bc" ]]; then
            extra+=(--bc-const-weight "${BCW}")
        fi
        taskset -c 0-9 "${PY}" "${ROOT}/experiments/exp6_sac_lqbc.py" \
            --arm "${arm}" \
            --teacher "${TEACHER}" \
            --teacher-tag "${TAG}" \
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
            --teacher-tag "${TAG}" \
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

    smoke)
        gpu_env
        gpu1_check
        SMOKE_DIR="${RUN_ROOT}/smoke"
        note "Starting exp_001 smoke (100k steps, ${TAG} seed 0): ${ARMS[*]}"
        # at most 2 at a time (same as before: two, then the rest)
        spids=()
        for arm in "${ARMS[@]}"; do
            if (( ${#spids[@]} >= 2 )); then
                for p in "${spids[@]}"; do wait "${p}"; done
                spids=()
            fi
            run_one "${arm}" 0 100000 "${SMOKE_DIR}/${arm}_${TAG}_s0" "exp_001-smoke-${TAG}" &
            spids+=($!)
        done
        for p in ${spids[@]+"${spids[@]}"}; do wait "${p}"; done
        note "Smoke runs finished. Checking outputs..."
        cpu_env
        "${PY}" - "${SMOKE_DIR}" "${TAG}" "${ARMS[@]}" <<'EOF'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
tag = sys.argv[2]
for name in [f"{a}_{tag}_s0" for a in sys.argv[3:]]:
    d = root / name
    rj = json.loads((d / "run.json").read_text())
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert rj["status"] == "completed", f"{name}: status={rj['status']}"
    assert rj["train_env_steps"] >= 100000, f"{name}: steps={rj['train_env_steps']}"
    assert len(rows) >= 2, f"{name}: only {len(rows)} eval rows"
    last = rows[-1]
    for k in ("eval/success_rate", "eval/success_once", "sac/alpha", "sac/entropy", "sac/policy_std"):
        assert k in last and math.isfinite(last[k]), f"{name}: bad {k}"
    print(f"OK {name}: sr={last['eval/success_rate']:.3f}, sps={last['perf/avg_sps']:.0f}, "
          f"tfrac={last.get('exec/teacher_fraction', 0.0):.3f}, std={last['sac/policy_std']:.3f}")
EOF
        note "Smoke check PASSED."
        ;;

    main)
        setsid nohup taskset -c 0-9 bash "${ROOT}/scripts/run_exp_001.sh" _main \
            >> "${RUN_ROOT}/main_scheduler.log" 2>&1 </dev/null &
        echo "Started exp_001 detached scheduler pid=$! log=${RUN_ROOT}/main_scheduler.log status=${RUN_ROOT}/status"
        ;;

    _main)
        gpu_env
        MAIN_DIR="${RUN_ROOT}/main"
        mkdir -p "${MAIN_DIR}"
        note "exp_001 main started: ${TAG}, arms=(${ARMS[*]}), seeds=(0..3), max_concurrent=${MAXC}"

        # Seed-major queue order (per CLAUDE.md §3).
        # If EXP_001_FIRST_ARMS is set, run those arms seed-major first, then the remaining arms seed-major.
        jobs=()
        if (( ${#FIRST_ARMS[@]} > 0 )); then
            rest_arms=()
            for arm in "${ARMS[@]}"; do
                in_first=0
                for fa in "${FIRST_ARMS[@]}"; do
                    [[ "${arm}" == "${fa}" ]] && in_first=1 && break
                done
                (( in_first == 0 )) && rest_arms+=("${arm}")
            done
            for s in "${SEEDS[@]}"; do
                for arm in "${FIRST_ARMS[@]}"; do
                    jobs+=("${arm}:${s}")
                done
            done
            for s in "${SEEDS[@]}"; do
                for arm in ${rest_arms[@]+"${rest_arms[@]}"}; do
                    jobs+=("${arm}:${s}")
                done
            done
        else
            for s in "${SEEDS[@]}"; do
                for arm in "${ARMS[@]}"; do
                    jobs+=("${arm}:${s}")
                done
            done
        fi

        pids=()
        rc=0
        for j in "${jobs[@]}"; do
            IFS=':' read -r arm s <<< "${j}"
            out="${MAIN_DIR}/${arm}_${TAG}_s${s}"
            if is_completed "${out}"; then
                continue
            fi
            wait_slot
            note "START ${arm} ${TAG} s${s} -> ${out}"
            run_one "${arm}" "${s}" 3000000 "${out}" "exp_001-sac-baselines-${TAG}" &
            pids+=($!)
            sleep 20
        done
        for p in ${pids[@]+"${pids[@]}"}; do
            wait "${p}" || rc=1
        done
        if (( rc == 0 )); then
            note "EXP_001 COMPLETE (${#jobs[@]}/${#jobs[@]} new runs, teacher ${TAG})."
        else
            note "EXP_001 FINISHED WITH ERRORS (rc=${rc})."
        fi
        exit "${rc}"
        ;;

    status)
        cpu_env
        "${PY}" - "${RUN_ROOT}/main" "${TAG}" "${ARMS[@]}" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
tag = sys.argv[2]
keys = [f"{arm}_{tag}_s{s}" for s in (0, 1, 2, 3) for arm in sys.argv[3:]]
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
        print(f"  RUNNING {k}: step={step/1e6:.2f}M sr={sr}")
    else:
        failed += 1
        print(f"  FAILED  {k}: {st.get('error')}")
print(f"Summary (new baselines): {done} completed, {running} running, {failed} failed, {queued} queued (total {len(keys)})")
EOF
        ;;

    plot)
        cpu_env
        tjson_args=()
        tjson="${ROOT}/teachers/exp5_demo_count/stackcube_${TAG}.json"
        [[ -f "${tjson}" ]] && tjson_args=(--teacher-json "${tjson}")
        exec "${PY}" "${ROOT}/experiments/exp_001_plot.py" \
            --root "${RUN_ROOT}/main" \
            --anchor-root "${ROOT}/results/exp_001/exp6_anchors" \
            --exp6-results "${ROOT}/results/exp6/results.json" \
            --teacher-tag "${TAG}" \
            "${tjson_args[@]}" \
            --arms "${ARMS[*]}" \
            --out-dir "${OUT_DIR}" "$@"
        ;;

    *)
        echo "Usage: $0 {test|smoke|main|status|plot [--partial]}" >&2
        exit 1
        ;;
esac
