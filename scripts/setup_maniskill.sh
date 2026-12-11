#!/usr/bin/env bash
# Build the ManiSkill3 Python environment used by the StackCube experiments (Exp 2, IBRL compare).
# No GPU is used here. Override the location with MANISKILL_ENV=/path.
#
#   bash scripts/setup_maniskill.sh
#
# Afterwards put MANISKILL_PYTHON=<env>/bin/python in .env (run_maniskill_compare.sh reads it).
set -euo pipefail

ENV_DIR="${MANISKILL_ENV:-/tmp2/${USER}/Q_temperture/environments/maniskill3}"
UV="${UV:-$(command -v uv || echo "${HOME}/.local/bin/uv")}"
export UV_CACHE_DIR="${UV_CACHE_DIR_MANISKILL:-/tmp2/${USER}/Q_temperture/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR_MANISKILL:-/tmp2/${USER}/Q_temperture/.cache/uv-python}"

mkdir -p "$(dirname "${ENV_DIR}")" "${UV_CACHE_DIR}" "${UV_PYTHON_INSTALL_DIR}"
"${UV}" venv --python 3.11 "${ENV_DIR}"
PY="${ENV_DIR}/bin/python"

# PyTorch with CUDA 12.4 kernels (driver 580 supports it), then ManiSkill3 and the tools the scripts import.
"${UV}" pip install --python "${PY}" torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
"${UV}" pip install --python "${PY}" "mani_skill==3.0.0b21" gymnasium wandb matplotlib numpy pytest

# CPU-only import check: CUDA hidden and Vulkan forced to the CPU driver (lavapipe), so no GPU is opened.
CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json "${PY}" -c "import torch, mani_skill, gymnasium, sapien; print('torch', torch.__version__, '| mani_skill', mani_skill.__version__, '| sapien', sapien.__version__)"
"${UV}" pip freeze --python "${PY}" > "$(dirname "${ENV_DIR}")/maniskill3-freeze.txt"
echo "OK: ${PY}"
echo "Add to .env:  MANISKILL_PYTHON=${PY}"
