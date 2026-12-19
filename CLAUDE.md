# Rules for Claude in this repo

## 1. GPU and CPU (lab-1011, 2× RTX 4070 Ti, shared server)

- **Only GPU 1** (`GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e`). GPU 0 (`GPU-e210c744-ce0f-b76f-fb00-ef838c014d81`) belongs to a senior: never use it.
- **Never use GPU 0 and GPU 1 at the same time.** Plans that split batches over both GPUs (e.g. `LAB_GPU_INDEX=0`) must be changed to run on GPU 1 only.
- **GPU work starts only when the user asks for it in the conversation.** GPU work means training, evaluation, smoke tests, `jax.devices()`, `torch.cuda.*`, and ManiSkill/SAPIEN env creation.
  - Without such a request, write the code and give the user the exact command; the user runs it on GPU 1.
  - With such a request (e.g. EXP_B2, EXP_B3), run it on GPU 1 only, detached, through the experiment's launcher script.
- GPU 1 holds at most **3 ManiSkill runs at once** (~3 GB each). All experiments share these 3 slots.
- **CPU:** my processes together use at most 55% of the machine. Long runs use `taskset -c 0-9`.
- CPU-only checks must hide the GPU: `CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`.
- Configs and `.env`: `SPRED_GPU_UUID` / `CUDA_VISIBLE_DEVICES` = GPU 1's UUID, `LAB_GPU_INDEX=1`, `MUJOCO_EGL_DEVICE_ID=1`.
- Stop only my own processes, and only by PID (check the owner first; `pgrep -f` can match my own shell).

## 2. Workflow and results

- Experiment workflow, folder meanings and the fixed `summary.md` / `results/README.md` formats: see `AGENTS.md`.
- Results go in `results/expN/` (figures + `summary.md`) and get a section in `results/README.md`. Raw run data goes in `runs/` (not in git).
- **Long runs are detached** (`setsid nohup`), so they survive SSH disconnects and closing VS Code. Every chain writes a status file (e.g. `runs/tmp2/EXP_B3/status`).

## 3. Scheduling on GPU 1

- **Queue order across seeds:** when several methods each need several seeds, queue seed-major:
  - all methods' seed 0 first, then all methods' seed 1, then seed 2, and so on;
  - never run one method's seeds back to back (A0 A1 A2, B0 B1 B2, ...);
  - this way every method has a comparable result as early as possible;
  - a run the user explicitly asks to move up (e.g. an ablation) may go first; the rest keeps the seed-major order.
- **Reordering a queue:** never stop a running run. Stop only the old scheduler process (by PID) and start a new scheduler with the new order. Running workers keep running and still count as busy slots.
- **Cut-in jobs (插隊實驗):**
  - A cut-in job takes the next free GPU-1 slot before any queued run, but never stops a running one.
  - Mechanism: while a cut-in job waits, the flag file `runs/tmp2/PRIORITY_WAITING` exists. Schedulers start nothing while it exists, and need a free slot on two checks 20 s apart before starting a run.

## 4. Running status page (`results/running.md`, gitignored)

### 4.1 Content

While GPU experiments run, keep `results/running.md` up to date. It contains, top to bottom:
1. The **last-updated time** (Taipei).
2. The **cut-in section (🔴 插隊實驗)**. It always exists; when empty it reads "目前沒有插隊實驗". It lists the unfinished cut-in jobs.
3. **The running section (🔄 實驗中)**: a synced copy of every row that is running now (same `#`, same data as in its own table), so the user sees at a glance which runs occupy GPU 1. When none: "目前沒有正在跑的 run".
4. **待跑的實驗: one table per active experiment** (runs queued or running; its finished runs stay in the table), listing every planned run. Columns: #, method, seed, status, steps / target, progress, current SPS, average SPS, latest deployed and student success, ETA, notes.
   **The figure of the data so far**: `results/running_fig.png` (plus one per extra experiment, e.g. `running_fig_b3.png`). Plot style:
   - one line per method: the mean over its seeds;
   - a light shaded band of ± sample SD where at least 2 seeds have data;
   - never one line per seed;
   - the legend gives `n=` (and how many seeds are still running);
   - add the BC/teacher reference lines;
   - title: "Mean ± sample SD | X of Y runs complete" (the style of `results/exp0` FetchPush figure).
5. **Resource and lab-rule check** (after the active experiments):
   - Show use of GPU 0 and GPU 1: utilization, memory, my processes, and other users' processes.
   - Show CPU use: the whole machine and mine (limit 55%).
   - Report pass/fail for each rule:
     - none of my processes on GPU 0;
     - not both GPUs;
     - my CPU ≤ 55%;
     - no other user on GPU 1.
   - If a check fails, fix it at once (stop only my own processes, by PID) and tell the user.
6. **Paused experiments** (section "⚠️ 已暫停的實驗"): one line pointing to `results/running_storage.md` (gitignored), which holds their tables and figures (user, 2026-12-15: keep paused experiments out of `running.md`).
7. **Finished experiments last** (section "✅ 已跑完的實驗"): a one-line pointer each to `results/README.md`.

### 4.2 Table format

- `#` is always a **plain number**. There are no marks in the `#` column.
- **Status cell icons:**

  | Run | Queued | Running | Done | Failed | Paused by the user |
  |---|---|---|---|---|---|
  | Normal run | ⏳ 排隊 | 🔄 跑步中 | ✅ 完成 | ❌ 失敗 | ⚠️ 暫停 |
  | Cut-in job, in the cut-in section | 🔴 排隊 | 🔄 跑步中 | (leaves the section) | ❌ 失敗 | — |
  | Cut-in job, in its own experiment's table | ⚠️ 排隊 | 🔄 跑步中 | ✅ 完成 | ❌ 失敗 | — |

  - Running is always the blue 🔄 icon.
  - The red 🔴 appears only in the cut-in section.
- A cut-in job is listed **twice with the same `#`**: in the cut-in section and in its own experiment's table. Both rows are built from the same data, so they stay in sync. Its note in its own table starts with `插隊；`.
- **Keep every row on one line:** use short labels (e.g. `B3 smoke`, `A IBRL 對照`, `0K/60K`) and short notes.

### 4.3 Generating it

- Generate it with `experiments/running_status.py` (CPU only).
- Start `--loop 600` detached whenever an experiment chain starts. It refreshes every 10 min and stops once the chains end.
- When a new experiment is launched, add its runs to the script.
- **After editing `running_status.py`, restart the `--loop` process** (stop the old one by PID). Otherwise it keeps running the old code.
- The loop is plain Python. It uses no Claude tokens.
- **「renew running」** from the user means: refresh the page now (`python experiments/running_status.py`) and show the table and figure in the reply.
- `results/running.md` and `results/running_fig*.png` are gitignored; never commit them.
