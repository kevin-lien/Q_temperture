# Rules for Claude in this repo

## GPU (lab-1011, 2× RTX 4070 Ti)

- **Only GPU 1** (`GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e`). GPU 0 (`GPU-e210c744-ce0f-b76f-fb00-ef838c014d81`) belongs to a senior: never use it.
- **Never use GPU 0 and GPU 1 at the same time.** Plans that split batches over both GPUs (e.g. `LAB_GPU_INDEX=0`) must be changed to run on GPU 1 only.
- **Claude does not start GPU work itself** (training, evaluation, smoke tests, `jax.devices()`, `torch.cuda.*`, ManiSkill/SAPIEN env creation). Write the code and give the user the exact command; the user runs it on GPU 1.
- CPU-only checks must hide the GPU: `CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`.
- Configs and `.env`: `SPRED_GPU_UUID` / `CUDA_VISIBLE_DEVICES` = GPU 1's UUID, `LAB_GPU_INDEX=1`, `MUJOCO_EGL_DEVICE_ID=1`.

## Workflow and results

- Experiment workflow, folder meanings and the fixed `summary.md` / `results/README.md` formats: see `AGENTS.md`.
- Results go in `results/expN/` (figures + `summary.md`) and get a section in `results/README.md`. Raw run data goes in `runs/` (not in git).
