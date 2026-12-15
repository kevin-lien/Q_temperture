# Rules for Claude in this repo

## Goal of the project now

The SPReD FetchPush reproduction (README, fix200/fix300) is finished and is **not** the goal any more. The repo is used
as a code base for **designing our own experiments and comparing our method (EMA / OQ-EMA teacher scheduling,
roadmap/exp3_adaptive.md and exp4_oq_schedule.md) against other methods** (Random, Q-filter, IBRL, RLPD, BC).
Consequences:
- Faithfulness to the paper's exact setup, versions or lock files is not required. Fair comparison between arms is.
- Package versions may be changed when the hardware needs it (e.g. a newer torch for the FetchPush env so it can use
  the sm_120 GPU), as long as every compared arm runs in the same environment.
- Prefer small, clear changes to the existing experiment scripts in `experiments/` over new frameworks.

## Machine: local laptop (chichigod-ROG-Strix-G18)

- One GPU: RTX 5070 Laptop (8 GB, sm_120), UUID `GPU-22208c0e-6fa2-854d-572d-412500d5f6b6`. It belongs to the user; there is no shared GPU to protect.
- **Claude may start GPU work itself** (training, evaluation, smoke tests, ManiSkill/SAPIEN env creation) when the task calls for it. Long runs (minutes or more) go in the background with `run_in_background` or tmux, with the log path reported to the user.
- Before starting a GPU run, check `nvidia-smi` for jobs already running; the 8 GB of memory is the main limit, so do not stack several ManiSkill runs without checking memory first.
- Settings live in `.env` (`SPRED_GPU_UUID`, `CUDA_VISIBLE_DEVICES`, `MUJOCO_EGL_DEVICE_ID=0`, `MANISKILL_PYTHON`). Do not hard-code the UUID in new scripts; read it from `.env`.
- FetchPush learners run on the **CPU** here (`SPRED_DEVICE=cpu`): the locked torch 2.2.2+cu121 has no kernels for sm_120. ManiSkill StackCube uses the conda env `rpd` (torch 2.15, cu132) and does use the GPU.
- CPU-only checks (tests, plotting) can still hide the GPU: `CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`.
- W&B is offline here (`WANDB_MODE=offline`).

## History: lab server (lab-1011, 2× RTX 4070 Ti)

Earlier work ran on the lab server, where only GPU 1 (`GPU-c8a07b96-...`) could be used and GPU 0 (`GPU-e210c744-...`) belonged to a senior. The roadmaps and some scripts (`run_exp4.sh`, `run_maniskill_compare.sh`, `maniskill_compare.py`, `repro/runtime.py`) still contain guards for those two UUIDs. They only activate when `nvidia-smi` lists those GPUs, so they are inert on this laptop; leave them in place in case the code goes back to the lab.

## Workflow and results

- Experiment workflow, folder meanings and the fixed `summary.md` / `results/README.md` formats: see `AGENTS.md`.
- Results go in `results/expN/` (figures + `summary.md`) and get a section in `results/README.md`. Raw run data goes in `runs/` (not in git).
