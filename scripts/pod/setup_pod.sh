#!/usr/bin/env bash
# One-shot environment setup on a fresh RunPod GPU pod (Ubuntu 24.04 PyTorch image), as used for exp_ibrl 2026-12-22.
# Python 3.11 venv at /workspace/venv with the team's pinned simulation stack (mani_skill 3.0.0b21, gymnasium 0.29.1,
# gymnasium-robotics 1.2.4, mujoco 2.3.7); software Vulkan for sapien's render system; code expected in /workspace/q_ibrl.
#   bash scripts/pod/setup_pod.sh
set -euo pipefail
apt-get update -qq && apt-get install -y -qq libvulkan1 mesa-vulkan-drivers libgl1 libglib2.0-0 rsync >/dev/null
mkdir -p /workspace
[[ -x /workspace/venv/bin/python ]] || uv venv --python 3.11 -q /workspace/venv
source /workspace/venv/bin/activate
uv pip install -q torch "mani_skill==3.0.0b21" wandb "gymnasium-robotics==1.2.4" "mujoco==2.3.7" "minari[hdf5]" matplotlib pytest
python -W ignore -c "import torch, mani_skill, gymnasium_robotics, sapien; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mani_skill', mani_skill.__version__, 'sapien', sapien.__version__)"
echo "setup done; now rsync experiments repro scripts teachers to /workspace/q_ibrl and put WANDB settings in /workspace/q_ibrl/.env"
