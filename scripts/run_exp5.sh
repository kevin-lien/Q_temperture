#!/usr/bin/env bash
# Exp 5 (roadmap/exp5_protocol.md, protocol v3 = team protocol, user decision 2026-12-14 20:10):
#   StackCube-v1, horizon 50, pd_ee_delta_pos, sparse; teachers = team BC teachers teachers/stackcube_bc25.pt (21.9%) and
#   stackcube_bc50.pt (46.7%); demos = 200 official RL demos (runs/demos/stackcube_rl_demos200.pt) preloaded for every arm;
#   TD3 256 envs / UTD 0.125, 3M steps, seeds 0-2, eval every 50k x 128 episodes.
#
#   scripts/run_exp5.sh train TEACHER ARMS SEEDS [extra]   # TEACHER = bc25 | bc50 ; e.g. train bc25 rlpd,ibrl_soft 0,1,2
#   scripts/run_exp5.sh phase0                             # RLPD + IBRL soft + JSRL for both teachers
# Raw run data: runs/exp5/v3/StackCube-v1/<TEACHER>/s<seed>-<arm>/.  Old v1/v2 helpers (mpdemos, bc, rl demos) were removed;
# see git history (2026-12-14) if needed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a; source "${ROOT}/.env"; set +a
export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-$(ls /usr/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | head -1)}" MANISKILL_RENDER_BACKEND=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_MODE="${WANDB_MODE:-online}" WANDB_PROJECT=exp5-il-rl WANDB_ENTITY=Brasil_volleyball WANDB_DIR="${ROOT}/runs/exp5/wandb"
mkdir -p "${WANDB_DIR}" "${ROOT}/runs/demos" "${ROOT}/runs/teachers"
PY="${MANISKILL_PYTHON:?set MANISKILL_PYTHON in .env}"
MAX_STEPS="${EXP5_MAX_STEPS:-3000000}"
EVAL_EVERY="${EXP5_EVAL_EVERY:-50000}"
cd "${ROOT}"
cmd="${1:-}"; shift || true
TASK=StackCube-v1; H=50; DEMOS="runs/demos/stackcube_rl_demos200.pt"
teacher_pt() { case "$1" in bc25) echo teachers/stackcube_bc25.pt ;; bc50) echo teachers/stackcube_bc50.pt ;; *) echo "unknown teacher $1 (bc25|bc50)" >&2; exit 2 ;; esac; }
case "${cmd}" in
    train)
        T="${1:?TEACHER bc25|bc50}"; ARMS="${2:?ARMS}"; SEEDS="${3:?SEEDS}"; shift 3
        [[ -f "${DEMOS}" ]] || { echo "missing ${DEMOS}: convert the official RL demos first (maniskill_demos.py)" >&2; exit 2; }
        exec "${PY}" experiments/maniskill_compare.py --env-id "${TASK}" --control-mode pd_ee_delta_pos --reward-mode sparse \
            --teacher "$(teacher_pt "${T}")" --demos "${DEMOS}" --max-episode-steps "${H}" \
            --arms "${ARMS}" --seeds "${SEEDS}" --max-steps "${MAX_STEPS}" --eval-every "${EVAL_EVERY}" \
            --num-envs "${EXP5_NUM_ENVS:-256}" --utd "${EXP5_UTD:-0.125}" \
            --max-concurrent "${EXP5_CONCURRENT:-2}" --allow-busy-gpu --wandb-group "exp5v3-${T}" \
            --run-root "runs/exp5/v3/${TASK}/${T}" "$@"
        ;;
    smoke)  # 1 seed x 3 arms x 60k steps with the bc25 teacher: checks the stack on a new machine (~5 min)
        EXP5_MAX_STEPS=60000 EXP5_EVAL_EVERY=20000 EXP5_CONCURRENT="${EXP5_CONCURRENT:-3}" train bc25 rlpd,ibrl_soft,jsrl_curriculum 0 \
            --run-root "runs/exp5/smoke_$(hostname)" ;;
    phase0)
        for T in bc25 bc50; do "$0" train "${T}" rlpd,ibrl_soft,jsrl_curriculum 0,1,2 "$@"; done
        echo "PHASE0 DONE $(date)"
        ;;
    *) echo "usage: $0 {train|phase0} ..." >&2; exit 2 ;;
esac
