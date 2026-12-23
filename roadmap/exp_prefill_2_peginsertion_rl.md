# exp_prefill_2：PegInsertionSide-v1（RL 19% 老師）— 100k Teacher Prefill + Soft Q-BC

> 狀態：✅ 已執行（2026-12-23，RunPod A100，3/3 runs）；結果見 `results/exp_prefill/peg_rl/summary.md`。
> 規則：`AGENTS.md`、`CLAUDE.md`（**只用 GPU 1**、`taskset -c 0-9`、detached `setsid nohup`）。
> 原始 run 放 `runs/tmp2/exp_prefill/peg_rl/`；成果放 `results/exp_prefill/peg_rl/`。

---

## 1. 研究問題與假設

在 8 維關節控制、長時距（$H=100$）稀疏獎勵的 `PegInsertionSide-v1` + TD3 RL 老師（`peg_td3_25pct.pt`，簡報主表標示 RL 19%）上，原本 0% 老師執行的 `Soft Q-BC` AUC 為 `0.651`（低於 `const BC` 的 `0.700`）。

本實驗測試先用老師預填前 `100,000` 步進 replay buffer（`--teacher-prefill-steps 100000`，計入總步數 4M，之後 0% 老師執行）再執行 `Soft Q-BC`，是否能緩解早期 OOD 偏差與探索瓶頸，超越 `const BC`（`0.700`）、`Soft Q-BC`（`0.651`）與 `JSRL`（`0.586`，0.28M 老師步）。

---

## 2. 實驗設定（與簡報主表／`exp_002` 完全鎖定一致）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `PegInsertionSide-v1`，`sparse` 獎勵，`pd_joint_delta_pos`（43 維 state、8 維 action），$H=100$，`ignore_terminations=True` |
| 老師 | `teachers/peginsertionside/peg_td3_25pct.pt`（`--teacher-tag peg_td3_25pct`，RL 19% / 22.1% 512-ep） |
| 方法與超參數 | `experiments/exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 1.0 --teacher-prefill-steps 100000` |
| SAC 骨幹 | `256×256`、`LayerNorm` twin critic、$\gamma=0.99$、`utd=0.125`、`batch_size=256`、`bc_batch_size=128`、`num_envs=256`、`target_entropy=-8.0`、`backup_entropy=False` |
| 步數與 Seeds | `max_steps = 4,000,000`（含前 100k 老師 prefill），**3 seeds（`0, 1, 2`）**，共 **3 runs** |
| 評估 | 每 50k 步評估 128 episodes（純學生 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`）與 AUC |
| 資源配置 | **只用 GPU 1**、2 並發、CPU 綁 `taskset -c 0-9`、W&B group `exp_prefill-peg-rl` |

---

## 3. 對照基準（簡報主表既有 AUC，3 seeds，4M 步）

| 設定 | `const BC` (0% exec) | `Soft Q-BC` (0% exec) | `Soft IBRL` | `JSRL` (0.28M exec) | `SAC` | **本實驗：`Prefill-100k + Soft Q-BC` (0.1M exec)** |
|---|---:|---:|---:|---:|---:|---:|
| **PegInsertion (RL, 19%)** | **`0.700`** | `0.651` | `0.633` | `0.586` | `0.000` | 待填（3 seeds） |

---

## 4. 判讀標準（事先定好，跑完不改）

1. **對比 0% exec 方法**：3 seeds 平均 AUC 領先 `const BC`（`0.700`）與 `Soft Q-BC`（`0.651`）$\ge +0.03$ 且 3/3 seeds 同向領先，判定顯著勝出。
2. **對比 `JSRL`**：以更少老師執行步（`0.10M` vs. `0.28M`）領先 `JSRL`（`0.586`）$\ge +0.03$ 且 3/3 seeds 同向。
3. **最終成功率（last-5）與穩定性**：統計 3/3 seeds 達標率（last-5 $\ge 0.90$）與 SD。

---

## 5. 執行步驟與指令（預計時間：~2.5 小時）

### Step 1：拉最新 `dev` 並確認 CPU 測試通過（GPU 隱藏）
```bash
git fetch origin && git merge origin/dev
bash scripts/run_exp_mc_oracle.sh test -v
```

### Step 2：啟動 3 runs（2 並發 detached on GPU 1：`s0, s1` → `s2`）
```bash
setsid nohup bash -c '
set -euo pipefail
source .env
export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
export LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_MODE="${MANISKILL_WANDB_MODE:-online}" WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}" WANDB_SILENT=true

ROOT="runs/tmp2/exp_prefill/peg_rl"
mkdir -p "${ROOT}"

run_seed() {
    local s="$1"
    local out="${ROOT}/prefill100k_soft_lqbc_peg_rl_s${s}"
    mkdir -p "${out}"
    echo "[$(date "+%F %T")] START peg_rl s${s}" | tee -a "${ROOT}/status"
    taskset -c 0-9 "${MANISKILL_PYTHON}" experiments/exp6_sac_lqbc.py \
        --arm soft_lqbc \
        --teacher teachers/peginsertionside/peg_td3_25pct.pt \
        --teacher-tag peg_td3_25pct \
        --env-id PegInsertionSide-v1 --control-mode pd_joint_delta_pos --reward-mode sparse \
        --seed "${s}" --max-steps 4000000 --temperature 0.3 --lambda2 1.0 \
        --teacher-prefill-steps 100000 --out-dir "${out}" \
        --wandb-group "exp_prefill-peg-rl" > "${out}/train.log" 2>&1
}

run_seed 0 & p0=$!
sleep 15
run_seed 1 & p1=$!
wait "${p0}"; wait "${p1}"
run_seed 2
echo "[$(date "+%F %T")] PEG_RL PREFILL COMPLETE (3/3 runs)." | tee -a "${ROOT}/status"
' >> runs/tmp2/exp_prefill/peg_rl_scheduler.log 2>&1 </dev/null &
```

### Step 3：跑完後必做 — 更新結果、重畫圖表與提交（CPU）
> **請務必完成以下所有項目，讓結果與圖表同步進 repo：**
1. **產出本設定圖表與數據表**到 `results/exp_prefill/peg_rl/`：
   - `fig_prefill_peg_rl.png`（將 `Prefill-100k + Soft Q-BC` 疊加到 `const BC`、`Soft Q-BC`、`JSRL`、`SAC` 曲線上，mean ± sample SD，含老師虛線）
   - `results.md`、`results.json`（含 3 seeds 的 AUC、last-5、各 seed 數值、老師執行步數 `0.10M`）
   - `summary.md`（依 `AGENTS.md` §4 格式，對照 §4 判讀標準逐條判定）
2. **更新總表與簡報圖**：
   - 更新 `results/README.md` 與 `results/exp_002/td3_25pct/` 相關說明
   - 更新 `experiments/talk_fig_curves.py` 加入 `Prefill-100k + Soft Q-BC` 曲線並重跑 `CUDA_VISIBLE_DEVICES="" python experiments/talk_fig_curves.py`，同步更新 `results/talk/fig_curves_other.png` 與簡報主表數字（註記 `0.1M teacher exec`）。
3. **Git 提交（依 `AGENTS.md` §6）**：
   - `git fetch origin && git merge origin/dev`，重跑 CPU 測試，只 `git add` 自己改動的檔案（不要 commit `runs/`），commit 並 push 到 `dev`。
