# exp_prefill_1：StackCube-v1（RL 15% + BC 12% 老師）— 100k Teacher Prefill + Soft Q-BC

> 狀態：📝 計畫已就緒（2026-12-23），供隊友直接執行。
> 規則：`AGENTS.md`、`CLAUDE.md`（**只用 GPU 1**、`taskset -c 0-9`、detached `setsid nohup`）。
> 原始 run 放 `runs/tmp2/exp_prefill/stackcube/`；成果放 `results/exp_prefill/stackcube/`。

---

## 1. 研究問題與假設

在 `exp_MC_oracle`（`n200` 與 `n50`）中，先讓老師執行前 `100,000` 步把 $(s, a^T, r, s')$ 預填進 replay buffer（`--teacher-prefill-steps 100000`，計入總步數 3M，之後 0% 老師執行）再跑 Soft Q-BC，可顯著消除早期 OOD 負偏差與探索冷啟動（`n200` AUC `0.734 → 0.835`、`n50` AUC `0.324 → 0.70+`）。

本實驗將此方法補齊到簡報主表的 **StackCube 兩個設定**（RL 15% 與 BC 12%，各 3 seeds），檢驗是否能全面超越既有 `const BC`、`Soft Q-BC`（0% exec）與 `JSRL`（使用 0.17M–0.33M 老師執行步）。

---

## 2. 實驗設定（與簡報主表／`exp_001` 完全鎖定一致）

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，`sparse` 獎勵，`pd_ee_delta_pos`（48 維 state、4 維 action），$H=50$，`ignore_terminations=True` |
| 設定 1（RL 15%） | `teachers/stackcube_18pct.pt`（`--teacher-tag rl15`） |
| 設定 2（BC 12%） | `teachers/exp5_demo_count/stackcube_n75.pt`（`--teacher-tag bc12`） |
| 方法與超參數 | `experiments/exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 1.0 --teacher-prefill-steps 100000` |
| SAC 骨幹 | `256×256`、`LayerNorm` twin critic、$\gamma=0.99$、`utd=0.125`、`batch_size=256`、`bc_batch_size=128`、`num_envs=256`、`backup_entropy=False` |
| 步數與 Seeds | `max_steps = 3,000,000`（含前 100k 老師 prefill），**3 seeds（`0, 1, 2`）**，共 **6 runs** |
| 評估 | 每 50k 步評估 128 episodes（純學生 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`）與 AUC |
| 資源配置 | **只用 GPU 1**、2 並發、CPU 綁 `taskset -c 0-9`、W&B group `exp_prefill-stackcube` |

---

## 3. 對照基準（簡報主表既有 AUC，3 seeds）

| 設定 | `const BC` (0% exec) | `Soft Q-BC` (0% exec) | `Soft IBRL` | `JSRL` (老師執行) | `SAC` | **本實驗：`Prefill-100k + Soft Q-BC` (0.1M exec)** |
|---|---:|---:|---:|---:|---:|---:|
| **StackCube (RL, 15%)** | `0.755` | `0.768` | `0.293` | `0.665` | `0.000` | 待填（3 seeds） |
| **StackCube (BC, 12%)** | `0.672` | `0.695` | `0.000` | `0.756` | `0.000` | 待填（3 seeds） |

---

## 4. 判讀標準（事先定好，跑完不改）

1. **對比 0% exec 方法（`const BC`、`Soft Q-BC`）**：3 seeds 平均 AUC 領先 $\ge +0.03$ 且 3/3 seeds 同向領先，判定顯著勝出。
2. **對比老師執行基線（`JSRL`）**：在老師執行步數更少（`0.10M` vs. `0.17M–0.33M`）的前提下，比較 AUC 是否打平或勝出（差值 $\ge +0.03$ 且 3/3 seeds 同向）。
3. **最終成功率（last-5）與穩定性**：統計 3/3 seeds 達標率（last-5 $\ge 0.85$）與 SD。

---

## 5. 執行步驟與指令（預計時間：~2.4 小時）

### Step 1：拉最新 `dev` 並確認 CPU 測試通過（GPU 隱藏）
```bash
git fetch origin && git merge origin/dev
bash scripts/run_exp_mc_oracle.sh test -v
```

### Step 2：啟動 6 runs（seed-major，2 並發 detached on GPU 1）
```bash
setsid nohup bash -c '
set -euo pipefail
source .env
export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
export LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json MANISKILL_RENDER_BACKEND=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WANDB_MODE="${MANISKILL_WANDB_MODE:-online}" WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}" WANDB_SILENT=true

ROOT="runs/tmp2/exp_prefill/stackcube"
mkdir -p "${ROOT}"

run_one() {
    local tag="$1" teacher="$2" s="$3"
    local out="${ROOT}/prefill100k_soft_lqbc_${tag}_s${s}"
    mkdir -p "${out}"
    echo "[$(date "+%F %T")] START ${tag} s${s}" | tee -a "${ROOT}/status"
    taskset -c 0-9 "${MANISKILL_PYTHON}" experiments/exp6_sac_lqbc.py \
        --arm soft_lqbc --teacher "${teacher}" --teacher-tag "${tag}" \
        --seed "${s}" --max-steps 3000000 --temperature 0.3 --lambda2 1.0 \
        --teacher-prefill-steps 100000 --out-dir "${out}" \
        --wandb-group "exp_prefill-stackcube" > "${out}/train.log" 2>&1
}

for s in 0 1 2; do
    run_one rl15 teachers/stackcube_18pct.pt "${s}" & p1=$!
    sleep 15
    run_one bc12 teachers/exp5_demo_count/stackcube_n75.pt "${s}" & p2=$!
    wait "${p1}"; wait "${p2}"
done
echo "[$(date "+%F %T")] STACKCUBE PREFILL COMPLETE (6/6 runs)." | tee -a "${ROOT}/status"
' >> runs/tmp2/exp_prefill/stackcube_scheduler.log 2>&1 </dev/null &
```

### Step 3：跑完後必做 — 更新結果、重畫圖表與提交（CPU）
> **請務必完成以下所有項目，讓結果與圖表同步進 repo：**
1. **產出本設定圖表與數據表**到 `results/exp_prefill/stackcube/`：
   - `fig_prefill_stackcube.png`（左右雙圖：RL 15% 與 BC 12%，將 `Prefill-100k + Soft Q-BC` 疊加到 `const BC`、`Soft Q-BC`、`JSRL`、`SAC` 曲線上，mean ± sample SD，含老師虛線）
   - `results.md`、`results.json`（含 3 seeds 的 AUC、last-5、各 seed 數值、老師執行步數 `0.10M`）
   - `summary.md`（依 `AGENTS.md` §4 格式，對照 §4 判讀標準逐條判定）
2. **更新總表與簡報圖**：
   - 更新 `results/README.md`（依 `AGENTS.md` §5 加入結果）
   - 更新 `experiments/talk_fig_curves.py` 加入 `Prefill-100k + Soft Q-BC` 曲線並重跑 `CUDA_VISIBLE_DEVICES="" python experiments/talk_fig_curves.py`，同步更新 `results/talk/fig_curves_stackcube.png` 與簡報主表數字（註記 `0.1M teacher exec`）。
3. **Git 提交（依 `AGENTS.md` §6）**：
   - `git fetch origin && git merge origin/dev`，重跑 CPU 測試，只 `git add` 自己改動的檔案（不要 commit `runs/`），commit 並 push 到 `dev`。
