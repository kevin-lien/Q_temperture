#!/usr/bin/env bash
# exp6: SAC + Hard / Soft Live Q-filter BC (roadmap/exp6_sac_lqbc.md). GPU 1 ONLY.
#
# Usage:
#   scripts/run_exp6_sac_lqbc.sh test                           # CPU unit tests (GPU hidden)
#   scripts/run_exp6_sac_lqbc.sh smoke                          # 100k smoke on n100 seed 0 (GPU 1)
#   scripts/run_exp6_sac_lqbc.sh calib_base                     # Stage 1a: n100 s0 3M sac + lqbc (GPU 1)
#   scripts/run_exp6_sac_lqbc.sh calib_soft T1 T2               # Stage 1b: n100 s0 3M soft_lqbc for 2 candidate Ts
#   scripts/run_exp6_sac_lqbc.sh main TEMPERATURE [LAMBDA2]     # Stage 2: full 44-run matrix (detached, 2 concurrent, GPU 1)
#   scripts/run_exp6_sac_lqbc.sh status                         # show progress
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
RUN_ROOT="${ROOT}/runs/tmp2/exp6-sac-lqbc"
TEACHER_DIR="${ROOT}/teachers/exp5_demo_count"
TEACHERS=(n50 n75 n100 n150 n200)
SEEDS=(0 1 2 3)
MAXC="${EXP6_MAX_CONCURRENT:-2}"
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
    pgrep -fc "experiments/exp6_sac_lqbc.py" || true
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

is_done_or_running() {
    local rj="$1/run.json"
    [[ -f "${rj}" ]] || return 1
    "${PY}" -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('status') in ('completed','running') else 1)" "${rj}"
}

run_one() {
    # arm teacher_tag seed steps out_dir wandb_group temp lambda2
    local arm="$1" ttag="$2" seed="$3" steps="$4" out_dir="$5" wgroup="$6" temp="$7" l2="$8"
    local extra=()
    if [[ "${arm}" != "sac" ]]; then
        extra+=(--teacher "${TEACHER_DIR}/stackcube_${ttag}.pt")
    fi
    if [[ "${arm}" == "const_bc" ]]; then
        extra+=(--bc-const-weight 1.0)
    fi
    mkdir -p "${out_dir}"
    taskset -c 0-9 "${PY}" "${ROOT}/experiments/exp6_sac_lqbc.py" \
        --arm "${arm}" \
        --teacher-tag "${ttag}" \
        --seed "${seed}" \
        --max-steps "${steps}" \
        --out-dir "${out_dir}" \
        --wandb-group "${wgroup}" \
        --temperature "${temp}" \
        --lambda2 "${l2}" \
        "${extra[@]}" > "${out_dir}/train.log" 2>&1
}

cmd="${1:-}"
shift || true

case "${cmd}" in
    test)
        cpu_env
        exec "${PY}" -m pytest -q experiments/test_exp6_sac_lqbc.py "$@"
        ;;

    smoke)
        gpu_env
        gpu1_check
        SMOKE_DIR="${RUN_ROOT}/smoke"
        note "Starting exp6 smoke (100k steps, n100 seed 0): sac, lqbc, soft_lqbc"
        run_one sac none 0 100000 "${SMOKE_DIR}/sac_s0" "exp6-sac-lqbc-smoke" 0.1 1.0 &
        p1=$!
        run_one lqbc n100 0 100000 "${SMOKE_DIR}/lqbc_n100_s0" "exp6-sac-lqbc-smoke" 0.1 1.0 &
        p2=$!
        wait "${p1}"
        wait "${p2}"
        run_one soft_lqbc n100 0 100000 "${SMOKE_DIR}/soft_lqbc_n100_T0.1_s0" "exp6-sac-lqbc-smoke" 0.1 1.0
        note "Smoke runs finished. Checking outputs..."
        cpu_env
        "${PY}" - "${SMOKE_DIR}" <<'EOF'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ("sac_s0", "lqbc_n100_s0", "soft_lqbc_n100_T0.1_s0"):
    d = root / name
    rj = json.loads((d / "run.json").read_text())
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert rj["status"] == "completed", f"{name}: status={rj['status']}"
    assert rj["train_env_steps"] >= 100000, f"{name}: steps={rj['train_env_steps']}"
    assert len(rows) >= 2, f"{name}: only {len(rows)} eval rows"
    last = rows[-1]
    for k in ("eval/success_rate", "eval/success_once", "bc/rl_loss", "bc/bc_loss", "sac/alpha", "sac/entropy"):
        assert k in last and math.isfinite(last[k]), f"{name}: bad {k}"
    if name != "sac_s0":
        for k in ("bc/accept_rate_hard", "bc/soft_weight_mean", "bc/soft_weight_std",
                  "bc/q_gap_mean", "bc/q_gap_p25", "bc/q_gap_p50", "bc/q_gap_p75",
                  "bc/abs_q_gap_p25", "bc/abs_q_gap_p50", "bc/abs_q_gap_p75"):
            assert k in last and math.isfinite(last[k]), f"{name}: bad {k}"
    print(f"OK {name}: sr={last['eval/success_rate']:.3f}, sps={last['perf/avg_sps']:.0f}, "
          f"alpha={last['sac/alpha']:.4f}, ent={last['sac/entropy']:.2f}, "
          f"acc={last.get('bc/accept_rate_hard', -1):.3f}, abs_p50={last.get('bc/abs_q_gap_p50', -1):.4f}")
EOF
        note "Smoke check PASSED."
        ;;

    calib_base)
        gpu_env
        gpu1_check
        MAIN_DIR="${RUN_ROOT}/main"
        note "Stage 1a calibration: n100 seed 0 (3M steps) sac + lqbc -> ${MAIN_DIR}"
        pids=()
        if ! is_completed "${MAIN_DIR}/sac_s0"; then
            run_one sac none 0 3000000 "${MAIN_DIR}/sac_s0" "exp6-sac-lqbc-calib" 0.1 1.0 &
            pids+=($!)
        fi
        if ! is_completed "${MAIN_DIR}/lqbc_n100_s0"; then
            run_one lqbc n100 0 3000000 "${MAIN_DIR}/lqbc_n100_s0" "exp6-sac-lqbc-calib" 0.1 1.0 &
            pids+=($!)
        fi
        for p in ${pids[@]+"${pids[@]}"}; do wait "${p}"; done
        note "Stage 1a calibration DONE."
        ;;

    calib_soft)
        T1="${1:?usage: calib_soft T1 T2 [LAMBDA2]}"
        T2="${2:?usage: calib_soft T1 T2 [LAMBDA2]}"
        L2="${3:-1.0}"
        gpu_env
        gpu1_check
        CALIB_DIR="${RUN_ROOT}/calib_soft"
        note "Stage 1b calibration: n100 seed 0 (3M steps) soft_lqbc T=${T1}, T=${T2}, lambda2=${L2}"
        pids=()
        if ! is_completed "${CALIB_DIR}/soft_lqbc_n100_T${T1}_s0"; then
            run_one soft_lqbc n100 0 3000000 "${CALIB_DIR}/soft_lqbc_n100_T${T1}_s0" "exp6-sac-lqbc-calib" "${T1}" "${L2}" &
            pids+=($!)
        fi
        if ! is_completed "${CALIB_DIR}/soft_lqbc_n100_T${T2}_s0"; then
            run_one soft_lqbc n100 0 3000000 "${CALIB_DIR}/soft_lqbc_n100_T${T2}_s0" "exp6-sac-lqbc-calib" "${T2}" "${L2}" &
            pids+=($!)
        fi
        for p in ${pids[@]+"${pids[@]}"}; do wait "${p}"; done
        note "Stage 1b calibration DONE."
        ;;

    main)
        TEMP="${1:?usage: main TEMPERATURE [LAMBDA2]}"
        L2="${2:-1.0}"
        setsid nohup taskset -c 0-9 bash "${ROOT}/scripts/run_exp6_sac_lqbc.sh" _main "${TEMP}" "${L2}" \
            >> "${RUN_ROOT}/main_scheduler.log" 2>&1 </dev/null &
        echo "Started exp6 Stage 2 detached scheduler pid=$! temp=${TEMP} lambda2=${L2} log=${RUN_ROOT}/main_scheduler.log"
        ;;

    _main)
        TEMP="${1:?}"
        L2="${2:-1.0}"
        gpu_env
        MAIN_DIR="${RUN_ROOT}/main"
        mkdir -p "${MAIN_DIR}"
        note "Stage 2 main experiment started: T=${TEMP}, lambda2=${L2}, max_concurrent=${MAXC}"

        # Seed-major queue order (per CLAUDE.md §3): all methods/teachers for seed 0, then seed 1, 2, 3.
        jobs=()
        for s in "${SEEDS[@]}"; do
            jobs+=("sac:none:${s}")
            for t in "${TEACHERS[@]}"; do
                jobs+=("lqbc:${t}:${s}")
                jobs+=("soft_lqbc:${t}:${s}")
            done
        done

        pids=()
        rc=0
        for j in "${jobs[@]}"; do
            IFS=':' read -r arm ttag s <<< "${j}"
            if [[ "${arm}" == "sac" ]]; then
                out="${MAIN_DIR}/sac_s${s}"
            else
                out="${MAIN_DIR}/${arm}_${ttag}_s${s}"
            fi
            if is_completed "${out}"; then
                continue
            fi
            wait_slot
            note "START ${arm} ${ttag} s${s} (T=${TEMP}, l2=${L2}) -> ${out}"
            run_one "${arm}" "${ttag}" "${s}" 3000000 "${out}" "exp6-sac-lqbc-3m" "${TEMP}" "${L2}" &
            pids+=($!)
            sleep 20
        done
        for p in ${pids[@]+"${pids[@]}"}; do
            wait "${p}" || rc=1
        done
        if (( rc == 0 )); then
            note "STAGE 2 COMPLETE (44/44 runs)."
        else
            note "STAGE 2 FINISHED WITH ERRORS (rc=${rc})."
        fi
        exit "${rc}"
        ;;

    status)
        cpu_env
        "${PY}" - "${RUN_ROOT}/main" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
teachers = ["n50", "n75", "n100", "n150", "n200"]
seeds = [0, 1, 2, 3]
keys = [f"sac_s{s}" for s in seeds] + [f"{arm}_{t}_s{s}" for s in seeds for t in teachers for arm in ("lqbc", "soft_lqbc")]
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
        step = 0
        sr = None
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
print(f"Summary: {done} completed, {running} running, {failed} failed, {queued} queued (total {len(keys)})")
EOF
        ;;

    const_bc_n50)
        setsid nohup taskset -c 0-9 bash "${ROOT}/scripts/run_exp6_sac_lqbc.sh" _const_bc_n50 \
            >> "${RUN_ROOT}/const_bc_n50_scheduler.log" 2>&1 </dev/null &
        echo "Started exp6 const_bc_n50 detached scheduler pid=$! log=${RUN_ROOT}/const_bc_n50_scheduler.log"
        ;;

    _const_bc_n50)
        gpu_env
        SUB_DIR="${RUN_ROOT}/const_bc_n50"
        mkdir -p "${SUB_DIR}"
        read -r -a LAMBDAS <<< "${EXP6_CONST_BC_LAMBDAS:-0.5 0.3 0.1}"
        read -r -a CSEEDS <<< "${EXP6_CONST_BC_SEEDS:-0 1 2 3 4}"
        note "exp6 const_bc_n50 started: lambdas=(${LAMBDAS[*]}), seeds=(${CSEEDS[*]}), max_concurrent=${MAXC}"

        # Seed-major queue order (per CLAUDE.md §3)
        jobs=()
        for s in "${CSEEDS[@]}"; do
            for l2 in "${LAMBDAS[@]}"; do
                jobs+=("${l2}:${s}")
            done
        done

        pids=()
        rc=0
        for j in "${jobs[@]}"; do
            IFS=':' read -r l2 s <<< "${j}"
            out="${SUB_DIR}/const_bc_n50_l${l2}_s${s}"
            if is_done_or_running "${out}"; then
                continue
            fi
            wait_slot
            note "START const_bc n50 l=${l2} s${s} -> ${out}"
            run_one const_bc n50 "${s}" 3000000 "${out}" "exp6-const-bc-n50" 0.3 "${l2}" &
            pids+=($!)
            sleep 20
        done
        for p in ${pids[@]+"${pids[@]}"}; do
            wait "${p}" || rc=1
        done
        if (( rc == 0 )); then
            note "EXP6 CONST_BC_N50 COMPLETE (${#jobs[@]}/${#jobs[@]} runs)."
        else
            note "EXP6 CONST_BC_N50 FINISHED WITH ERRORS (rc=${rc})."
        fi
        exit "${rc}"
        ;;

    const_bc_n50_status)
        cpu_env
        "${PY}" - "${RUN_ROOT}/const_bc_n50" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
lambdas = ["0.5", "0.3", "0.1"]
seeds = [0, 1, 2, 3, 4]
done = running = failed = queued = 0
for s in seeds:
    for l2 in lambdas:
        k = f"const_bc_n50_l{l2}_s{s}"
        d = root / k
        rj = d / "run.json"
        if not rj.exists():
            queued += 1
            continue
        st = json.loads(rj.read_text())
        status = st.get("status")
        mj = d / "metrics.jsonl"
        step, sr, l5, auc = 0, None, None, None
        if mj.exists():
            rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
            if rows:
                step = rows[-1].get("train_env_steps", 0)
                srs = [r["eval/success_rate"] for r in rows if "eval/success_rate" in r]
                if srs:
                    sr, l5, auc = srs[-1], sum(srs[-5:]) / min(5, len(srs)), sum(srs) / len(srs)
        if status == "completed":
            done += 1
            print(f"  DONE    {k}: step={step/1e6:.2f}M l5={l5:.3f} auc={auc:.3f}")
        elif status == "running":
            running += 1
            sr_s = f"{sr:.3f}" if sr is not None else "None"
            print(f"  RUNNING {k}: step={step/1e6:.2f}M sr={sr_s}")
        else:
            failed += 1
            print(f"  FAILED  {k}: {st.get('error')}")
print(f"Summary (exp6 const_bc_n50): {done} completed, {running} running, {failed} failed, {queued} queued (total {done+running+failed+queued})")
EOF
        ;;

    *)
        echo "Usage: $0 {test|smoke|calib_base|calib_soft T1 T2|main TEMP [L2]|status|const_bc_n50|_const_bc_n50|const_bc_n50_status}" >&2
        exit 1
        ;;
esac
