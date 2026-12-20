#!/usr/bin/env bash
# exp_003: BC weight (lambda2) sensitivity sweep — Soft LQBC (T=0.3) vs RL + BC (no Q-filter, const_bc w=1.0).
# Setting 1: StackCube-v1 sparse + teachers/stackcube_18pct.pt (18pctRL, 13.9% end), 3M steps.
# GPU 1 ONLY.
#
# Usage:
#   scripts/run_exp_003.sh test               # CPU unit tests (GPU hidden)
#   scripts/run_exp_003.sh smoke              # 100k smoke test on seed 0, lambda2=10.0 (GPU 1)
#   scripts/run_exp_003.sh pilot              # detached Phase 1 seed-0 pilot (11 new runs, 2 concurrent, GPU 1)
#   scripts/run_exp_003.sh _pilot             # foreground Phase 1 seed-0 pilot worker
#   scripts/run_exp_003.sh status             # show progress
#   scripts/run_exp_003.sh plot [--partial]   # generate lambda-sweep & curve figures (CPU)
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
SETTING="${EXP_003_SETTING:-stackcube_18pctRL}"
RUN_ROOT="${EXP_003_RUN_ROOT:-${ROOT}/runs/tmp2/exp_003/${SETTING}}"
OUT_DIR="${ROOT}/results/exp_003/${SETTING}"
TEACHER="${EXP_003_TEACHER:-${ROOT}/teachers/stackcube_18pct.pt}"
TEACHER_TAG="${EXP_003_TEACHER_TAG:-18pctRL}"
REUSE_SOFT_L1_DIR="${ROOT}/runs/tmp2/exp_001_18pctRL/main"
[[ -f "${TEACHER}" ]] || { echo "Teacher not found: ${TEACHER}" >&2; exit 1; }

# Queue order: high/extreme lambdas first so breakdown of const_bc is visible early.
read -r -a LAMBDAS <<< "${EXP_003_LAMBDAS:-10.0 30.0 0.1 3.0 0.3 1.0 0.03 0.01}"
read -r -a SEEDS <<< "${EXP_003_SEEDS:-0}"
ARMS=(const_bc soft_lqbc)
MAXC="${EXP_003_MAX_CONCURRENT:-2}"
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
    echo $(( $(pgrep -fc "experiments/exp6_sac_lqbc.py" || true) + $(pgrep -fc "experiments/exp_001_sac_baselines.py" || true) ))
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
    # arm lambda2 seed steps out_dir wandb_group
    local arm="$1" lam="$2" seed="$3" steps="$4" out_dir="$5" wgroup="$6"
    mkdir -p "${out_dir}"
    local extra=()
    if [[ "${arm}" == "const_bc" ]]; then
        extra+=(--bc-const-weight 1.0)
    fi
    taskset -c 0-9 "${PY}" "${ROOT}/experiments/exp6_sac_lqbc.py" \
        --arm "${arm}" \
        --teacher "${TEACHER}" \
        --teacher-tag "${TEACHER_TAG}" \
        --seed "${seed}" \
        --max-steps "${steps}" \
        --temperature 0.3 \
        --lambda2 "${lam}" \
        --out-dir "${out_dir}" \
        --wandb-group "${wgroup}" \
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
        note "Starting exp_003 smoke (100k steps, ${SETTING}, lambda2=10.0, seed 0): const_bc, soft_lqbc"
        run_one const_bc 10.0 0 100000 "${SMOKE_DIR}/const_bc_l10.0_s0" "exp_003-smoke-${SETTING}" &
        p1=$!
        run_one soft_lqbc 10.0 0 100000 "${SMOKE_DIR}/soft_lqbc_l10.0_s0" "exp_003-smoke-${SETTING}" &
        p2=$!
        wait "${p1}"
        wait "${p2}"
        note "Smoke runs finished. Checking outputs..."
        cpu_env
        "${PY}" - "${SMOKE_DIR}" <<'EOF'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ("const_bc_l10.0_s0", "soft_lqbc_l10.0_s0"):
    d = root / name
    rj = json.loads((d / "run.json").read_text())
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()]
    assert rj["status"] == "completed", f"{name}: status={rj['status']}"
    assert rj["train_env_steps"] >= 100000, f"{name}: steps={rj['train_env_steps']}"
    assert len(rows) >= 2, f"{name}: only {len(rows)} eval rows"
    if name.startswith("const_bc"):
        assert rj.get("bc_const_weight") == 1.0, f"{name}: bad bc_const_weight={rj.get('bc_const_weight')}"
    assert rj.get("lambda2") == 10.0, f"{name}: bad lambda2={rj.get('lambda2')}"
    last = rows[-1]
    for k in ("eval/success_rate", "bc/bc_loss", "bc/rl_loss", "sac/alpha", "sac/entropy"):
        assert k in last and math.isfinite(last[k]), f"{name}: bad {k}"
    print(f"OK {name}: sr={last['eval/success_rate']:.3f}, sps={last['perf/avg_sps']:.0f}, "
          f"bc_loss={last['bc/bc_loss']:.4f}, rl_loss={last['bc/rl_loss']:.3f}")
EOF
        note "Smoke check PASSED."
        ;;

    pilot)
        setsid nohup taskset -c 0-9 bash "${ROOT}/scripts/run_exp_003.sh" _pilot \
            >> "${RUN_ROOT}/pilot_scheduler.log" 2>&1 </dev/null &
        echo "Started exp_003 detached pilot scheduler pid=$! log=${RUN_ROOT}/pilot_scheduler.log status=${RUN_ROOT}/status"
        ;;

    _pilot)
        gpu_env
        MAIN_DIR="${RUN_ROOT}/main"
        mkdir -p "${MAIN_DIR}"
        note "exp_003 pilot started: setting=${SETTING}, lambdas=(${LAMBDAS[*]}), seeds=(${SEEDS[*]}), max_concurrent=${MAXC}"

        jobs=()
        for s in "${SEEDS[@]}"; do
            for lam in "${LAMBDAS[@]}"; do
                for arm in "${ARMS[@]}"; do
                    # Reuse completed soft_lqbc lambda2=1.0 from exp_001/18pctRL
                    if [[ "${SETTING}" == "stackcube_18pctRL" && "${arm}" == "soft_lqbc" && "${lam}" == "1.0" ]]; then
                        if is_completed "${REUSE_SOFT_L1_DIR}/soft_lqbc_18pctRL_s${s}"; then
                            continue
                        fi
                    fi
                    jobs+=("${arm}:${lam}:${s}")
                done
            done
        done

        pids=()
        rc=0
        for j in "${jobs[@]}"; do
            IFS=':' read -r arm lam s <<< "${j}"
            out="${MAIN_DIR}/${arm}_l${lam}_s${s}"
            if is_completed "${out}"; then
                continue
            fi
            wait_slot
            note "START ${arm} l=${lam} s${s} -> ${out}"
            run_one "${arm}" "${lam}" "${s}" 3000000 "${out}" "exp_003-lambda-sweep-${SETTING}" &
            pids+=($!)
            sleep 20
        done
        for p in ${pids[@]+"${pids[@]}"}; do
            wait "${p}" || rc=1
        done
        if (( rc == 0 )); then
            note "EXP_003 PILOT COMPLETE (${#jobs[@]}/${#jobs[@]} new runs, setting=${SETTING})."
        else
            note "EXP_003 PILOT FINISHED WITH ERRORS (rc=${rc})."
        fi
        exit "${rc}"
        ;;

    status)
        cpu_env
        "${PY}" - "${RUN_ROOT}/main" "${REUSE_SOFT_L1_DIR}" "${SETTING}" "${SEEDS[*]}" "${LAMBDAS[*]}" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
reuse_root = Path(sys.argv[2])
setting = sys.argv[3]
seeds = [int(x) for x in sys.argv[4].split()]
lambdas = sys.argv[5].split()
done = running = failed = queued = reused = 0
for s in seeds:
    for lam in lambdas:
        for arm in ("const_bc", "soft_lqbc"):
            d = root / f"{arm}_l{lam}_s{s}"
            is_reused = False
            if setting == "stackcube_18pctRL" and arm == "soft_lqbc" and lam == "1.0" and not (d / "run.json").exists():
                rd = reuse_root / f"soft_lqbc_18pctRL_s{s}"
                if (rd / "run.json").exists():
                    d = rd
                    is_reused = True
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
                        sr = srs[-1]
                        l5 = sum(srs[-5:]) / min(5, len(srs))
                        auc = sum(srs) / len(srs)
            tag = f"{arm:9s} l={lam:4s} s{s}"
            if status == "completed":
                if is_reused:
                    reused += 1
                    print(f"  REUSED    {tag}: step={step/1e6:.2f}M l5={l5:.3f} auc={auc:.3f}")
                else:
                    done += 1
                    print(f"  DONE      {tag}: step={step/1e6:.2f}M l5={l5:.3f} auc={auc:.3f}")
            elif status == "running":
                running += 1
                sr_s = f"{sr:.3f}" if sr is not None else "None"
                print(f"  RUNNING   {tag}: step={step/1e6:.2f}M sr={sr_s}")
            else:
                failed += 1
                print(f"  FAILED    {tag}: {st.get('error')}")
total = done + running + failed + queued + reused
print(f"Summary ({setting}): {done} completed, {reused} reused, {running} running, {failed} failed, {queued} queued (total {total})")
EOF
        ;;

    plot)
        cpu_env
        exec "${PY}" "${ROOT}/experiments/exp_003_plot.py" \
            --root "${RUN_ROOT}/main" \
            --reuse-soft-l1-dir "${REUSE_SOFT_L1_DIR}" \
            --setting "${SETTING}" \
            --seeds "$(IFS=,; echo "${SEEDS[*]}")" \
            --lambdas "0.01,0.03,0.1,0.3,1.0,3.0,10.0,30.0" \
            --out-dir "${OUT_DIR}" "$@"
        ;;

    *)
        echo "Usage: $0 {test|smoke|pilot|_pilot|status|plot [--partial]}" >&2
        exit 1
        ;;
esac
