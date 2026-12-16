#!/usr/bin/env bash
# exp_x1: IBRL hard + progress-weighted self-BC on StackCube (roadmap/exp_x1_progress_self_bc.md). GPU 1 ONLY.
#
#   scripts/run_exp_x1.sh test          X0  CPU unit tests (GPU hidden)
#   scripts/run_exp_x1.sh progress      X1  train the progress model on the demos (CPU, GPU hidden)
#   scripts/run_exp_x1.sh rollout       X2  teacher rollouts for the progress check (GPU 1, ~1 min)
#   scripts/run_exp_x1.sh check         X3  progress check G1-G4 (CPU) -> results/exp_x1/progress_check.md
#   scripts/run_exp_x1.sh smoke         X4  5 arms x seed 0 x 200k, detached, then the automatic smoke check
#   scripts/run_exp_x1.sh formal        X5  5 arms x seeds 0-2 x 1M, detached (needs a passed smoke check)
#   scripts/run_exp_x1.sh status        status files of the detached chains
#   scripts/run_exp_x1.sh results       X6  tables + figure (CPU) -> results/exp_x1/
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
# shellcheck disable=SC1091
source "${ROOT}/.env"
set +a

GPU1_UUID="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
if [[ "${SPRED_GPU_UUID:-}" != "${GPU1_UUID}" ]]; then
    echo "Refusing: SPRED_GPU_UUID in .env must be GPU 1 (${GPU1_UUID}). GPU 0 is never used." >&2
    exit 1
fi
PY="${MANISKILL_PYTHON:?set MANISKILL_PYTHON in .env (scripts/setup_maniskill.sh)}"
TEACHER="${MANISKILL_TEACHER:?set MANISKILL_TEACHER in .env}"
DEMOS="${MANISKILL_DEMOS:?set MANISKILL_DEMOS in .env}"
PROGRESS="${ROOT}/teachers/stackcube_progress_demos200.pt"
X1="${ROOT}/runs/tmp2/exp_x1-psbc"          # raw data on /tmp2 (runs/tmp2 -> /tmp2/<user>/Q_temperture/artifacts)
ROLL="${X1}/teacher_rollouts"
CPU_ENV=(env CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json)
# common launcher arguments (roadmap section 2 and 4)
LAUNCH=(scripts/run_maniskill_compare.sh --arms ibrl_hard,d_e1_hboot_nf,x1_rand_sbc,x1_prog_sbc,x1_succ_sbc
        --teacher "${TEACHER}" --demos "${DEMOS}" --progress-model "${PROGRESS}" --sbc-lambda 0.5 --sbc-k 5
        --final-eval-episodes 512 --eval-every 25000 --max-concurrent 3 --status-interval 300
        --wandb-group exp_x1-psbc)
export MANISKILL_WANDB_MODE=disabled LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1
export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
cd "${ROOT}"
mkdir -p "${X1}"

detach() {  # detach NAME COMMAND... : survives SSH close, CPU cores 0-9 (<= 50% of the 20 cores)
    local name="$1"; shift
    local status="${X1}/${name}.status" log="${X1}/${name}.log"
    if [[ -f "${status}" ]] && ! grep -q "CHAIN DONE\|CHAIN FAILED" "${status}"; then
        echo "Refusing: ${status} says a ${name} chain is still running (delete it if that is stale)." >&2
        exit 1
    fi
    echo "started $(date '+%F %T')" > "${status}"
    setsid nohup taskset -c 0-9 bash -c '
        status="$1"; shift
        if "$@"; then echo "CHAIN DONE $(date "+%F %T")" >> "${status}";
        else echo "CHAIN FAILED rc=$? $(date "+%F %T")" >> "${status}"; fi' _ "${status}" "$@" \
        > "${log}" 2>&1 < /dev/null &
    echo "detached ${name} (pid $!): log ${log}, status ${status}"
}

manifest() {
    sha256sum experiments/{exp_x1*,maniskill_core,maniskill_compare,maniskill_exp2_run,self_bc,progress_model,maniskill_teacher_rollout}.py scripts/run_exp_x1.sh "$TEACHER" "$DEMOS" "$PROGRESS" "$PROGRESS_JSON" "$ROLL"/{det,noise03}.pt
}
PROGRESS_JSON="${PROGRESS%.pt}.json"
case "${1:-}" in
    smoke|formal)
        "$PY" -c 'import json,sys; d=json.load(open("results/exp_x1/partial/progress_check.json")); failed=[k for k in ("G1","G2","G3","G4") if not d[k]["pass"]]; sys.exit("X3 blocked: "+",".join(failed) if failed or not d["all_pass"] else 0)'
        manifest | cmp - "$X1/check.sha256"
        ;;
esac
case "${1:-}" in
    test)
        "${CPU_ENV[@]}" "${PY}" -m pytest -q -p no:cacheprovider experiments/test_exp_x1.py experiments/test_maniskill_exp2.py experiments/test_exp_b1.py
        ;;
    progress)
        "${CPU_ENV[@]}" OMP_NUM_THREADS=4 taskset -c 0-3 "${PY}" experiments/progress_model.py \
            --demos "${DEMOS}" --out "${PROGRESS}"
        ;;
    rollout)
        # deterministic teacher (G2, G4) + teacher with action noise 0.3 (more drops for G3); 4 rounds x 256 each
        mkdir -p "${ROLL}"
        scripts/run_maniskill_compare.sh rollout --out "${ROLL}/det.pt" --steps 51200 --seed 40000
        scripts/run_maniskill_compare.sh rollout --out "${ROLL}/noise03.pt" --steps 51200 --seed 41000 --action-noise 0.3
        ;;
    check)
        "${CPU_ENV[@]}" "${PY}" experiments/exp_x1_progress_check.py --progress-model "${PROGRESS}" \
            --rollouts "${ROLL}/det.pt" "${ROLL}/noise03.pt" --out-dir results/exp_x1/partial
        manifest > "$X1/check.sha256"
        ;;
    smoke)
        manifest > "$X1/smoke.sha256"
        detach smoke bash -c '"$@" --seeds 0 --max-steps 200000 --run-root "'"${X1}"'/smoke" &&
            env CUDA_VISIBLE_DEVICES="" "'"${PY}"'" experiments/exp_x1_smoke_check.py --root "'"${X1}"'/smoke" \
            --max-steps 200000 --final-eval-episodes 512' _ "${LAUNCH[@]}"
        ;;
    formal)
        manifest | cmp - "$X1/smoke.sha256"
        grep -q "CHAIN DONE" "$X1/smoke.status"
        if ! grep -q '"all_pass": true' "${X1}/smoke/smoke_check.json" 2>/dev/null; then
            echo "Refusing: ${X1}/smoke/smoke_check.json has not passed (run smoke first)." >&2
            exit 1
        fi
        detach formal "${LAUNCH[@]}" --seeds 0,1,2 --max-steps 1000000 --run-root "${X1}/formal"
        ;;
    status)
        for f in "${X1}"/*.status; do [[ -f "$f" ]] && { echo "== $f"; tail -3 "$f"; }; done
        for r in smoke formal; do
            [[ -d "${X1}/${r}" ]] && for d in "${X1}/${r}"/s*-*/; do
                [[ -f "${d}run.json" ]] && printf '%-60s %s\n' "${d#${X1}/}" \
                    "$("${PY}" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("status"), d.get("train_env_steps"))' "${d}run.json")"
            done
        done
        ;;
    results)
        shift
        "${CPU_ENV[@]}" "${PY}" experiments/exp_x1_results.py --root "${X1}/formal" --out results/exp_x1 "$@"
        ;;
    *)
        sed -n '2,12p' "$0"
        exit 1
        ;;
esac
