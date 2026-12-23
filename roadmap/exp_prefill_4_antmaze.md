# exp_prefill_4：D4RL AntMaze-UMaze（RL 23% + BC 19% 老師）— 100k Teacher Prefill + Soft Q-BC

> 狀態：✅ 已執行（2026-12-23，3080 Ti server GPU 1，6/6 runs）；結果見 `results/exp_prefill/antmaze/summary.md`。
> 規則：`AGENTS.md`、`CLAUDE.md`（**只用 GPU 1**、`taskset -c 0-9`、detached `setsid nohup`）。
> 原始 run 放 `runs/tmp2/exp_prefill/antmaze/`；成果放 `results/exp_prefill/antmaze/`。

---

## 1. 研究問題與假設

在 `EXP_M1` / `EXP_M1-c` 的 D4RL `AntMaze-UMaze` 上，0% 老師執行的 `Soft Q-BC` 在兩個老師上皆落後給 `const BC`（RL 23%：`0.629` vs. `0.662`；BC 19%：`0.468` vs. `0.601`），而 `JSRL` 更在 RL 老師上幾乎崩潰（`0.042`）。

本實驗測試先用老師預填前 `100,000` 步進 replay buffer（`--teacher-prefill-steps 100000`，計入總步數 2M，之後 0% 老師執行）再執行 `Soft Q-BC`，檢驗能否在 **AntMaze 的兩個老師（RL 23%、BC 19%）** 上同步反超 `const BC`（`0.662` / `0.601`）並徹底拉開與 `JSRL` 的差距。

---

## 2. 實驗設定（與簡報主表／`EXP_M1` 完全鎖定一致）

| 項目 | 設定 |
|---|---|
| 環境 | D4RL `maze/antmaze-umaze`（`experiments/maze_env.py`，MuJoCo 稀疏獎勵），`num_envs = 32`，`eval_envs = 32`，`eval_episodes = 64`，`eval_every = 50,000` |
| 設定 1（RL 23%） | `teachers/maze/antmaze-umaze_td3_19pct.pt`（`--teacher-tag td3_19pct`，512-ep 驗證 `22.5%` end / `28.1%` once） |
| 設定 2（BC 19%） | `teachers/maze/antmaze-umaze_n100.pt`（`--teacher-tag n100`，256-ep 驗證 `19.1%` end / `21.1%` once） |
| 方法與超參數 | `experiments/exp6_sac_lqbc.py --arm soft_lqbc --temperature 0.3 --lambda2 1.0 --teacher-prefill-steps 100000 --utd 0.5` |
| SAC 骨幹 | `256×256`、`LayerNorm` twin critic、$\gamma=0.99$、`utd=0.5`、`batch_size=256`、`bc_batch_size=128`、`backup_entropy=False` |
| 步數與 Seeds | `max_steps = 2,000,000`（含前 100k 老師 prefill），**3 seeds（`0, 1, 2`）**，共 **6 runs** |
| 評估 | 每 50k 步評估 64 episodes（純學生 $\mu_\pi(s)$，無老師）；主指標 `eval/success_rate`（`success_at_end`）與 AUC |
| 資源配置 | **只用 GPU 1**、最多 3 並發、CPU 綁 `taskset -c 0-9`、W&B group `exp_prefill-antmaze` |

---

## 3. 對照基準（簡報主表既有 AUC，3 seeds，2M 步）

| 設定 | `const BC` (0% exec) | `Soft Q-BC` (0% exec) | `Soft IBRL` | `JSRL` (老師執行) | `SAC` | **本實驗：`Prefill-100k + Soft Q-BC` (0.1M exec)** |
|---|---:|---:|---:|---:|---:|---:|
| **AntMaze (RL, 23%)** | **`0.662`** | `0.629` | `0.000` | `0.042` | `0.000` | 待填（3 seeds） |
| **AntMaze (BC, 19%)** | **`0.601`** | `0.468` | `0.149` | `0.352` | `0.000` | 待填（3 seeds） |

---

## 4. 判讀標準（事先定好，跑完不改）

1. **對比 0% exec 方法**：在每個老師上，3 seeds 平均 AUC 領先 `const BC`（`0.662` / `0.601`）與 `Soft Q-BC`（`0.629` / `0.468`）$\ge +0.03$ 且 3/3 seeds 同向領先，判定顯著勝出。
2. **對比 `JSRL`**：以更少老師執行步（`0.10M` vs. `0.28M–0.44M`）大幅領先 `JSRL`（`0.042` / `0.352`）。
3. **跨老師穩健性**：檢驗 `Prefill-100k + Soft Q-BC` 在 RL 與 BC 老師上是否都達到 3/3 seeds 成功啟動（last-5 $\ge 0.5$）。

---

## 5. 執行步驟與指令（預計時間：~2.2 小時）

### Step 1：拉最新 `dev` 並確認 CPU 測試通過（GPU 隱藏）
```bash
git fetch origin && git merge origin/dev
bash scripts/run_exp_m1.sh test
bash scripts/run_exp_mc_oracle.sh test -v
```

### Step 2：啟動 6 runs（seed-major，最多 3 並發 detached on GPU 1）
> 注意：請將 `PY` 確認為該機器已安裝 `gymnasium-robotics` 與 `minari` 的 Python 路徑（預設同 `scripts/run_exp_m1.sh`）。
```bash
setsid nohup bash -c '
set -euo pipefail
source .env
PY="${ANTMAZE_PYTHON:-/tmp2/kevinlien/Q_temperture/environments/maniskill3/bin/python}"
export CUDA_VISIBLE_DEVICES="${SPRED_GPU_UUID}"
export LAB_GPU_INDEX=1 MUJOCO_EGL_DEVICE_ID=1 MUJOCO_GL=disable
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MINARI_DATASETS_PATH="${MINARI_DATASETS_PATH:-/tmp2/kevinlien/Q_temperture/artifacts/minari}"
export WANDB_MODE="${EXP_M1_WANDB:-online}" WANDB_PROJECT="${MANISKILL_WANDB_PROJECT:-RL-finalproject}" WANDB_SILENT=true

ROOT="runs/tmp2/exp_prefill/antmaze"
mkdir -p "${ROOT}"

run_one() {
    local tag="$1" teacher="$2" s="$3"
    local out="${ROOT}/prefill100k_soft_lqbc_${tag}_s${s}"
    mkdir -p "${out}"
    echo "[$(date "+%F %T")] START antmaze ${tag} s${s}" | tee -a "${ROOT}/status"
    taskset -c 0-9 "${PY}" experiments/exp6_sac_lqbc.py \
        --arm soft_lqbc --teacher "${teacher}" --teacher-tag "${tag}" \
        --env-id maze/antmaze-umaze --num-envs 32 --eval-envs 32 --eval-episodes 64 --eval-every 50000 \
        --utd 0.5 --seed "${s}" --max-steps 2000000 --temperature 0.3 --lambda2 1.0 \
        --teacher-prefill-steps 100000 --out-dir "${out}" \
        --wandb-group "exp_prefill-antmaze" > "${out}/train.log" 2>&1
}

# Batch 1 (3 concurrent): RL s0, BC s0, RL s1
run_one td3_19pct teachers/maze/antmaze-umaze_td3_19pct.pt 0 & p1=$!; sleep 15
run_one n100      teachers/maze/antmaze-umaze_n100.pt      0 & p2=$!; sleep 15
run_one td3_19pct teachers/maze/antmaze-umaze_td3_19pct.pt 1 & p3=$!
wait "${p1}"; wait "${p2}"; wait "${p3}"

# Batch 2 (3 concurrent): BC s1, RL s2, BC s2
run_one n100      teachers/maze/antmaze-umaze_n100.pt      1 & p4=$!; sleep 15
run_one td3_19pct teachers/maze/antmaze-umaze_td3_19pct.pt 2 & p5=$!; sleep 15
run_one n100      teachers/maze/antmaze-umaze_n100.pt      2 & p6=$!
wait "${p4}"; wait "${p5}"; wait "${p6}"

echo "[$(date "+%F %T")] ANTMAZE PREFILL COMPLETE (6/6 runs)." | tee -a "${ROOT}/status"
' >> runs/tmp2/exp_prefill/antmaze_scheduler.log 2>&1 </dev/null &
```

### Step 3：跑完後必做 — 更新結果、重畫圖表與提交（CPU）
> **請務必完成以下所有項目，讓結果與圖表同步進 repo：**
1. **產出本設定圖表與數據表**到 `results/exp_prefill/antmaze/`：
   - `fig_prefill_antmaze.png`（左右雙圖：RL 23% 與 BC 19%，將 `Prefill-100k + Soft Q-BC` 疊加到 `const BC`、`Soft Q-BC`、`JSRL`、`E1`、`SAC` 曲線上，mean ± sample SD，含老師虛線）
   - `results.md`、`results.json`（含 3 seeds 的 AUC、last-5、once-5、各 seed 數值、老師執行步數 `0.10M`）
   - `summary.md`（依 `AGENTS.md` §4 格式，對照 §4 判讀標準逐條判定）
2. **更新總表與簡報圖**：
   - 更新 `results/README.md`、`results/EXP_M1/` 與 `results/EXP_M1/td3_19pct/` 相關說明
   - 更新 `experiments/talk_fig_curves.py` 加入 `Prefill-100k + Soft Q-BC` 曲線並重跑 `CUDA_VISIBLE_DEVICES="" python experiments/talk_fig_curves.py`，同步更新 `results/talk/fig_curves_other.png` 與簡報主表數字（註記 `0.1M teacher exec`）。
3. **Git 提交（依 `AGENTS.md` §6）**：
   - `git fetch origin && git merge origin/dev`，重跑 CPU 測試，只 `git add` 自己改動的檔案（不要 commit `runs/`），commit 並 push 到 `dev`。
