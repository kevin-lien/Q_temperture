#!/usr/bin/env bash
# exp5 BC teachers (roadmap/exp5_bc_teacher_qfilter.md §4.3): StackCube, FetchPush, FetchSlide.
# GPU 1 ONLY. Fetch picking runs on the CPU (GPU hidden). CPU pinned to cores 0-9 (AGENTS.md §1).
#
#   scripts/exp5_teachers.sh test                    # CPU tests (GPU hidden), SPReD python
#   scripts/exp5_teachers.sh demos stackcube [N]     # official demos -> ${MANISKILL_OUTPUT_ROOT}/demos/stackcube_rl_demosN.pt (GPU 1)
#   scripts/exp5_teachers.sh train stackcube [args]  # BC snapshots -> runs/exp5-teachers/stackcube (GPU 1)
#   scripts/exp5_teachers.sh train fetchpush [args]  # (GPU 1; add --device cpu to stay on the CPU)
#   scripts/exp5_teachers.sh train fetchslide [args]
#   scripts/exp5_teachers.sh pick stackcube [args]   # screen/confirm/pick -> teachers/stackcube_bc25|bc50.pt (GPU 1)
#   scripts/exp5_teachers.sh pick fetchpush [args]   # -> teachers/fetchpush_bc25|bc50.npz (CPU)
#   scripts/exp5_teachers.sh pick fetchslide [args]
#
# Long runs: setsid nohup scripts/exp5_teachers.sh train stackcube > runs/exp5-teachers/stackcube.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a
# shellcheck disable=SC1091
source "${ROOT}/.env"
set +a
# GPU 1 of each lab machine. Teachers may be trained on one machine and used on the other (files in teachers/).
# GPU 0 of either machine is never used, and never two GPUs at once.
GPU1_LAB1011="GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"   # lab-1011, RTX 4070 Ti (CLAUDE.md)
GPU1_3080="GPU-55c00979-9658-3e7c-daa9-8289ef5fe362"      # 3080 Ti server (ssh lab3080); its GPU 0 is GPU-683c27b3-...
GPU1_USER3080="GPU-47502714-7697-fd8b-5049-e1d212ef36a7"  # user 3080 Ti server; its GPU 0 is GPU-0fee4c4c-...
cd "${ROOT}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SPRED_DATA_ROOT="${SPRED_DATA_ROOT:-${ROOT}/Demonstrations}"
CPUS="${EXP5_CPUS:-0-9}"
mkdir -p "${ROOT}/runs/exp5-teachers"

use_gpu1() {
    case "${SPRED_GPU_UUID:-}" in
        "${GPU1_LAB1011}"|"${GPU1_3080}"|"${GPU1_USER3080}") ;;
        *) echo "Refusing: SPRED_GPU_UUID in .env must be a known GPU 1 (${GPU1_LAB1011}, ${GPU1_3080}, or" \
                "${GPU1_USER3080}). GPU 0 is never used." >&2; exit 1 ;;
    esac
    if command -v nvidia-smi >/dev/null && ! nvidia-smi -L | grep -q "${SPRED_GPU_UUID}"; then
        echo "Refusing: ${SPRED_GPU_UUID} is not on this machine (nvidia-smi -L)." >&2; exit 1
    fi
    export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
}
maniskill_env() {
    # As run_maniskill_compare.sh: CPU Vulkan only, so SAPIEN opens no context on GPU 0.
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
    PY="${MANISKILL_PYTHON:?set MANISKILL_PYTHON in .env}"
}
fetch_env() { PY="${SPRED_ENV_PREFIX:?set SPRED_ENV_PREFIX in .env}/bin/python"; }

cmd="${1:-}"; task="${2:-}"
case "${cmd}" in
    test)
        shift; fetch_env
        CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
            exec taskset -c "${CPUS}" "${PY}" experiments/test_bc_teacher.py "$@"
        ;;
    demos)
        # demos stackcube [N]: official StackCube-v1 'rl' demos -> first N (default 200) successful episodes with
        # state obs (as run_maniskill_compare.sh demos N, with this script's GPU 1 check for either machine).
        [[ "${task}" == stackcube ]] || { echo "usage: $0 demos stackcube [N]" >&2; exit 2; }
        N="${3:-200}"
        use_gpu1; maniskill_env
        D="${MANISKILL_OUTPUT_ROOT:?set MANISKILL_OUTPUT_ROOT in .env}/demos"
        H5="${D}/StackCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5"
        mkdir -p "${D}"
        [[ -f "${H5}" ]] || CUDA_VISIBLE_DEVICES="" "${PY}" -m mani_skill.utils.download_demo StackCube-v1 -o "${D}"
        exec taskset -c "${CPUS}" "${PY}" experiments/maniskill_demos.py --traj "${H5}" \
            --out "${D}/stackcube_rl_demos${N}.pt" --num-demos "${N}" --reward-mode sparse
        ;;
    train|pick)
        shift 2 || { echo "usage: $0 ${cmd} {stackcube|fetchpush|fetchslide} [args]" >&2; exit 2; }
        script="experiments/bc_teacher.py"; [[ "${cmd}" == pick ]] && script="experiments/pick_bc_teacher.py"
        extra=()
        case "${task}" in
            stackcube)
                use_gpu1; maniskill_env
                if [[ "${cmd}" == train ]]; then
                    demos="${EXP5_STACKCUBE_DEMOS:-${MANISKILL_OUTPUT_ROOT:?set MANISKILL_OUTPUT_ROOT in .env}/demos/stackcube_rl_demos200.pt}"
                    [[ -f "${demos}" ]] || { echo "Missing ${demos}: run scripts/run_maniskill_compare.sh demos 200" >&2; exit 1; }
                    extra=(--demos "${demos}")
                fi
                ;;
            liftpeg)
                use_gpu1; maniskill_env
                if [[ "${cmd}" == train && " $* " != *" --demos "* ]]; then
                    demos="${EXP5_LIFTPEG_DEMOS:-/tmp2/${USER}/Q_temperture/artifacts/maniskill-liftpeg/demos/liftpeg_rl_demos200.pt}"
                    [[ -f "${demos}" ]] || { echo "Missing ${demos}" >&2; exit 1; }
                    extra=(--demos "${demos}")
                fi
                ;;
            fetchpush|fetchslide)
                fetch_env
                if [[ "${cmd}" == train && " $* " != *" --device cpu "* ]]; then use_gpu1; else export CUDA_VISIBLE_DEVICES=""; fi
                ;;
            *) echo "unknown task '${task}' (stackcube, fetchpush, fetchslide; LiftPegUpright is deferred)" >&2; exit 2 ;;
        esac
        exec taskset -c "${CPUS}" "${PY}" "${script}" --task "${task}" "${extra[@]}" "$@"
        ;;
    *)
        sed -n '2,14p' "$0"; exit 2 ;;
esac
