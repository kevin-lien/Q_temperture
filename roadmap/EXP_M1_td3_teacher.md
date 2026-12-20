# EXP_M1-c：AntMaze-UMaze 換成 RL（TD3）老師

> 狀態：✅ 完成（2026-12-20 06:16，18/18 runs）。成果：`results/EXP_M1/td3_19pct/summary.md`。H1 成立、H2 不成立（`const_bc` 仍略勝 `soft_lqbc`，差距縮小）。
> 規則：`AGENTS.md`、`CLAUDE.md`（只用 GPU 1、`taskset -c 0-9`、CPU 測試先過、smoke 過才跑正式、GPU 1 同時最多 3 個 run）。
> 原始 run：老師 `runs/tmp2/EXP_M1_td3/teachers/`；學生 `runs/tmp2/EXP_M1/antmaze-umaze-td3_19pct/`（`run_exp_m1.sh` 的路徑規則）。
> 成果：`results/EXP_M1/td3_19pct/`。凍結老師：`teachers/maze/antmaze-umaze_td3_19pct.pt`（附同名 `.json`）。

---

## 1. 問題與假設

EXP_M1（`roadmap/EXP_M1_maze.md`）在 AntMaze-UMaze 上用 **BC 老師**（n100 19.1%、n300 34.0%）比較了統一 SAC 骨幹的各種方法，
EXP_M1-b 又加了 `const_bc`（SAC + 固定權重 BC，沒有 Q-filter）。結果：`soft_lqbc` 贏 `jsrl`、`e1`、`lqbc`、`tgrl`，
但 **`const_bc` 在 n100 贏過 `soft_lqbc`（AUC 0.601 vs 0.468，3/3 seeds）、n300 打平**。

在 PegInsertionSide（exp_002）上，只把老師從 BC 換成 RL（TD3），`soft_lqbc` 對 `jsrl` 的排序就翻轉了。
本實驗在 AntMaze 上做同樣的對照：**同一任務、強度相近的老師，只把 BC 老師換成 RL 老師**，問：

1. **H1（排序是否翻轉）**：換成 RL 老師後，`soft_lqbc` 對 `jsrl` 的 AUC 差距是否比 BC 老師時更大？
2. **H2（Q-filter 是否開始有用，本實驗最重要）**：RL 老師下，`soft_lqbc` 是否贏過 `const_bc`？
   推測：RL 老師的動作品質在不同 state 差很多（有的 state 很好、有的很差），Q-filter 比較有東西可以篩；
   BC 老師的動作品質比較平均，固定權重就夠了。
3. **H3**：各方法是否超越老師、是否贏過純 SAC（純 SAC 在 sparse AntMaze 是 0）。

## 2. 為什麼要先改程式

- `maze_env.py` 原本只有 sparse reward，`make_stackcube_env` 遇到 `maze/` 也不會傳 `reward_mode`。
  純 SAC／TD3 在 sparse AntMaze 都是 0，所以練不出 RL 老師。
- 新增 `reward_mode="geodesic_dense"`，**只用來訓練老師**；學生實驗照舊是 sparse（`exp6_sac_lqbc.py`、
  `exp_001_sac_baselines.py` 的預設值本來就是 `sparse`）。
- dense reward 用**迷宮裡的最短路徑距離**，不用直線距離：UMaze 的起點 (3,1) 離目標 (1,1) 直線只有 8 m，
  但沿走廊約 19 m。用直線距離的話，螞蟻會被拉去撞 U 字中間的牆（局部最佳解）。

符號與公式：

| 符號 | 定義 |
|---|---|
| $p_t$ | 螞蟻在第 $t$ 步的 xy 位置（obs 的 `achieved_goal`） |
| $g$ | 目標 xy（obs 的 `desired_goal`，在目標格子內有小幅隨機偏移） |
| $d_{\text{geo}}(p, g)$ | 從 $p$ 走到 $g$、不能穿牆的最短路徑長度（公尺）。實作：每格切成 $10\times10$ 個節點，在空格節點上跑 8 連通 Dijkstra（直走成本 1、斜走 $\sqrt2$，不能切牆角），再乘上節點間距 $s/10$（$s=4$ m 是格子邊長）；$p$ 的距離 = 最近空格節點的距離 + $p$ 到該節點的直線距離 |
| $D$ | $\max_{p\,\in\,\text{空格}} d_{\text{geo}}(p, g)$，迷宮裡離目標最遠的路徑長度（UMaze 約 21.1 m） |
| $r_t^{\text{dense}}$ | $\mathrm{clip}\big(1 - d_{\text{geo}}(p_t, g)/D,\ 0,\ 1\big)$，範圍 $[0,1]$；起點約 0.10、目標約 0.99 |
| 成功 | $\lVert p_t - g\rVert \le 0.45$（與 sparse 完全相同，`info["success"]`） |

沿走廊的獎勵（`d_geo` m / $r$）：起點 (3,1) 18.97 / 0.10 → (3,3) 14.17 / 0.33 → (2,3) 10.17 / 0.52 → (1,3) 8.28 / 0.61 → (1,2) 4.28 / 0.80 → 目標 0.28 / 0.99，一路單調上升。

改動的檔案：

| 檔案 | 改動 |
|---|---|
| `experiments/maze_env.py` | 新增 `GeodesicField`、`REWARD_MODES`；`MazeVectorEnv` 和 `make_maze_env` 多一個 `reward_mode` 參數（預設 `sparse`）。gym 環境本身維持 sparse，只把回傳的 reward 換掉，所以成功判定和 episode 統計不變 |
| `experiments/maniskill_core.py` | `make_stackcube_env` 對 `maze/` 只把 `geodesic_dense` 往下傳，其他值（包括預設的 `normalized_dense`）照舊是 sparse，**既有的 EXP_M1／EXP_M2 run 完全不受影響** |
| `experiments/maniskill_teacher.py` | maze 任務必須明確給 `--reward-mode sparse` 或 `geodesic_dense`（否則報錯，避免以為是 dense 其實是 sparse）；新增 `--wandb-group`；W&B run 名稱對 maze 改用任務名 |
| `experiments/test_maze_env.py` | 新增 6 個測試（v2 加 2 個 `geodesic_progress`／`final_dgeo`）：路徑會繞牆、牆內的點距離有限、dense 環境的 reward 範圍和成功判定、`reward_mode` 的路由與向下相容 |

## 3. 階段一：訓練 ~19% TD3 老師

目標強度對齊 BC 老師 n100（256 局 `success_at_end` 0.191）。

| 項目 | 設定 |
|---|---|
| 腳本 | `experiments/maniskill_teacher.py` |
| 環境 | `maze/antmaze-umaze`，`geodesic_dense`，$H=700$，obs 31 維、action 8 維 |
| 演算法 | TD3（`Actor` 256×256、LayerNorm `TwinCritic` 256×256），$\gamma=0.99$（$H=700$，比 Peg 的 0.95 長）、`lr=3e-4`、`batch_size=256`、`buffer_size=1,000,000`、`expl_noise=0.15`、`random_eps=0.2` |
| 環境數與 UTD | `num_envs=32`、`utd=0.5`（與 EXP_M1 學生相同；maze 是 CPU 迴圈，不用 ManiSkill 的 256） |
| 步數與選點 | `max_steps=5,000,000`，每 50k 步評估 64 局；128-局成功率落在 `[0.14, 0.26]` 的快照存成候選；成功率 ≥ 0.32 且已有候選就提早停 |
| 驗證 | 最接近 0.19 的前 3 個候選用 512 局（`eval_seed=90000`）重驗，選最接近 0.19 者 |
| 過關條件 | 512 局 `success_at_end` ∈ `[0.14, 0.26]`；同時記錄 `success_once`，和 n100（end 0.191／once 0.211）並列寫進 summary |
| 失敗時 | 5M 步都沒進入區間 → 先看 `eval/mean_return` 有沒有上升；有上升但不到 0.14 → 加步數；一下子衝過 0.26 → 把 `--eval-every` 改成 25k 重跑 |

### 3.1 2026-12-19 17:15：`geodesic_dense` 卡在半路，加開 `geodesic_progress`

第一次訓練（`geodesic_dense`，tag `antmaze-umaze_td3_19pct`，GPU 1，約 697 SPS）到 2.8M 步：成功率 0、`once` 0，
eval return 從 70（起點不動）升到 2M 步的約 255，之後持平（2.0M 255、2.4M 261、2.8M 261）。
平均每步 reward 約 0.36，推測螞蟻走過 U 字底部、到右側往上那段就停住（尚未驗證，因為這版沒有記錄終點位置）。

推測原因：$r=1-d_{\text{geo}}/D$ 獎勵的是「待在哪裡」，停在半路每步仍有約 0.4–0.5，走得更遠的額外好處小。
處理方式（兩個同時跑，第一次訓練不停，跑到 5M）：

| 新增 | 內容 |
|---|---|
| `reward_mode="geodesic_progress"` | $r_t=\mathrm{clip}\big(k\,(d_{\text{geo}}(t-1)-d_{\text{geo}}(t)),-1,1\big)+b\cdot\mathbb{1}[\text{success}_t]$，$k=10$／公尺（`PROGRESS_SCALE`）、$b=1$（`SUCCESS_BONUS`）。獎勵「沿路徑前進的速度」，停在半路是 0，抵達目標後每步 $b$，越早到拿越多 |
| 記錄終點距離 | 兩種 geodesic 模式在 `final_info["episode"]["final_dgeo"]` 記錄最後一步的 $d_{\text{geo}}$；`maniskill_teacher.py` 把評估的平均／最小值寫成 `eval/final_dgeo_mean`、`eval/final_dgeo_min`，log 裡是 `dgeo=平均(min 最小)`。起點約 19 m，目標 < 0.45 m 才算成功 |

第二次訓練：tag `antmaze-umaze_td3prog_19pct`，其他設定同 §3。
**17:40 修正（v3 patch）**：第二次訓練跑到 200k 步時發現 $d_{\text{geo}}$ 的算法在節點邊界會跳 0.4 m（原本只取最近的節點，節點間距 0.4 m），
progress reward 每步算的是 $d_{\text{geo}}$ 的差，所以大量步數被截斷在 ±1，總和不等於實際前進距離（本機隨機策略：8 隻螞蟻 300 步有 324 步被截斷）。
修正：節點改為每格 20×20（0.2 m），$d_{\text{geo}}$ 改成取周圍 5×5 個空格節點的 $\min(\text{節點距離} + \text{直線距離})$，連續變化（1 cm 移動最多差 0.025 m）；
截斷改成 ±3 只當保險（螞蟻每步移動 < 0.2 m）。測試確認 progress reward 的總和 = $k\times$（起點距離 − 終點距離）。
第二次訓練停掉，用 v3 重跑（tag 不變，舊 log 改名 `teacher_prog_v2.log`）。第一次（`geodesic_dense`）不重跑：它的 reward 是 $1-d/D$，跳動只有 0.4/21 ≈ 2%，影響小，而且快跑完了。

**選老師規則（事先定好）**：兩次訓練都產出合格老師（512 局 ∈ [0.14, 0.26]）時，選 512 局成功率最接近 0.19 的那個；
兩個都記錄在 summary 的限制裡（獎勵形式不同）。正式實驗只用一個老師，存成 `teachers/maze/antmaze-umaze_td3_19pct.pt`。
若兩次都失敗，再考慮提高 `--expl-noise` 或換 seed。

### 3.2 階段一結果（2026-12-19）

| 訓練 | 獎勵 | 結果 |
|---|---|---|
| `antmaze-umaze_td3_19pct` | `geodesic_dense`（v1 的距離算法） | 5M 步成功率始終 0；eval return 70 → 2M 步 255 → 5M 步 346，失敗 |
| `antmaze-umaze_td3prog_19pct` | `geodesic_progress`（v3） | 1.6M 步 `dgeo` 9.4 m、2.0M 步第一次有成功、2.9M 步 128 局 35.9% → 提早停 |

**選出的老師**：`geodesic_progress` 第 2,850,016 步快照，512 局（seed 90000）`success_at_end` **0.2246**、`success_once` 0.2812、
平均 progress return 242.7。在過關區間 [0.14, 0.26] 內 → **合格**，存成 `teachers/maze/antmaze-umaze_td3_19pct.pt`（檔名照目標 19% 命名，
與 exp_002 `td3_25pct` 實際 22.1% 同一規則）。另一個候選（2.9M 步）512 局 0.2891，超出區間。

與 BC 老師 n100 對照（要寫進 summary 的限制）：

| 老師 | success_at_end | success_once | 怎麼來的 |
|---|---|---|---|
| BC n100 | 0.191 | 0.211 | 100 條 D4RL 軌跡 BC |
| TD3 `td3_19pct` | 0.225 | 0.281 | TD3 + `geodesic_progress` dense reward，early stop |

差距：end +3.4 個百分點（exp_002 對齊差 4.3）、once +7.0 個百分點。成功率從 6% 到 36% 只用約 30 萬步，每 50k 步評估一次，難以更貼近 19%，所以不重練。

**機器**：階段一、二都在 3080 Ti server（server1008）GPU 1 跑（UUID `GPU-55c00979-9658-3e7c-daa9-8289ef5fe362`，
與 RLLab 的 GPU 不同）。為此 `maniskill3` 環境補裝 `gymnasium-robotics==1.2.4`、`mujoco==2.3.7`、`pettingzoo==1.24.3`
（`uv pip`，鎖住 gymnasium 0.29.1／numpy 1.26.4／torch 2.5.1，只新增不改版），`run_exp_m1.sh` 新增 `EXP_M1_GPU` 覆寫 GPU UUID。
EXP_M1 原本的 BC 老師結果是在 RLLab 跑的，兩台機器的 SPS 不同，但步數、seed、設定相同，結果可比。

## 4. 階段二：正式實驗（設定與 EXP_M1 完全相同）

| 項目 | 設定 |
|---|---|
| 環境 | `maze/antmaze-umaze`，**sparse**，$H=700$ |
| 老師 | `teachers/maze/antmaze-umaze_td3_19pct.pt`（確定性黑盒查詢，不加雜訊） |
| 離線資料 | 無（zero-demo） |
| 學習器 | EXP_M1 的 SAC 設定（`run_exp_m1.sh` 的 `COMMON`：32 envs、UTD 0.5、每 50k 步評估 64 局） |
| 步數 | 2M |
| Seeds | 0、1、2（與 EXP_M1 相同） |
| 評估 | 純學生確定性策略；主指標 `success_at_end` |

## 5. 組別（6 組 × 3 seeds = 18 runs）

| 組別 | 老師怎麼用 | 角色 |
|---|---|---|
| `soft_lqbc` | 每步查詢、不執行；BC 權重 $w=\sigma(\Delta Q/T)$，$T=0.3$，$\lambda_2=1.0$ | 實驗組（ours） |
| `lqbc` | 同上，$w=\mathbb{1}[\Delta Q>0]$ | 實驗組（hard） |
| `const_bc` | 同上，$w=0.33$（= EXP_M1 裡 `soft_lqbc` 的平均權重），沒有 Q-filter | **關鍵對照組**（H2） |
| `e1` | 老師執行一部分步，比例 $p=0.6\,(1-\text{EMA})$ | 對照組 |
| `jsrl` | 老師執行前綴，前綴長度遞減 | 對照組（H1） |
| `tgrl` | 雙 actor、自動調整模仿係數 | 對照組 |
| `sac` | 不用老師 | 下限；**沿用 EXP_M1**（`runs/tmp2/EXP_M1/antmaze-umaze-n100/sac-s*`），不重跑 |

其中 $\Delta Q = Q(s, a^T) - Q(s, \mu_\pi(s))$（老師動作和學生動作的 Q 值差）。

## 6. 判讀標準（事先定好，跑完不改）

同 EXP_M1：AUC $=\frac1K\sum_{k=1}^{K}\mathrm{SR}_k$（$\mathrm{SR}_k$ 是第 $k$ 次評估的 `success_at_end`，$K=40$）；
last-5 $=\frac15\sum_{k=K-4}^{K}\mathrm{SR}_k$。「A 勝 B」= 同 seed 配對 $\Delta \ge 0.03$ 且 3/3 seeds 同向；否則「不分勝負」。
$s_T$ = TD3 老師 512 局驗證成功率。

1. **H1 成立**：RL 老師下 $\Delta\text{AUC}(\texttt{soft\_lqbc}-\texttt{jsrl})$ 比 BC n100 下的 $+0.116$ 大至少 0.03，且 RL 老師下判定 `soft_lqbc` 勝。
2. **H2 成立**：RL 老師下判定 `soft_lqbc` 勝 `const_bc`（AUC）。
   若不分勝負但 $\Delta\text{AUC}$ 比 BC n100 的 $-0.133$ 高至少 0.10，記為「部分成立：差距縮小」。
3. **超越老師**：某組 last-5 $\ge s_T + 0.05$ 且至少 2/3 seeds $> s_T$。
4. **贏過純 SAC**：某組 AUC 勝 `sac`（判定規則同上）。
5. **BC vs RL 老師對照**：每個方法在 RL 老師和 BC n100 下的 AUC、last-5、成功啟動數（last-5 ≥ 0.5）並列成一張表；兩個老師的 end／once 差距寫進限制。

## 7. 步驟表

| 步驟 | 內容 | 過關條件 |
|---|---|---|
| S0 套 patch | 在 `~/Q_dev`（dev）`git pull` 後套用 patch | `git status` 只多出這 5 個檔案 |
| S1 CPU 測試 | `CUDA_VISIBLE_DEVICES="" <py> -m pytest -q experiments/test_maze_env.py` | 14/14 通過（v3 patch 後） |
| S2 老師 smoke | 30k 步、`WANDB_MODE=offline` | 跑完、有評估、`ret` 不是 NaN、存得出 `.pt` |
| S3 訓練老師 | 見 §3，detached、GPU 1、`taskset -c 0-9` | 512 局成功率 ∈ [0.14, 0.26] |
| S4 放老師 | 複製到 `teachers/maze/antmaze-umaze_td3_19pct.pt`（和 `.json`） | 學生 worker 讀得進來（S5 的 smoke 會檢查） |
| S5 正式 | `EXP_M1_GPU=GPU-55c00979-9658-3e7c-daa9-8289ef5fe362 EXP_M1_WANDB=offline EXP_M1_SMOKE=smoke_td3 EXP_M1_SETTINGS=antmaze-umaze:td3_19pct EXP_M1_ARMS="lqbc soft_lqbc const_bc e1 jsrl tgrl" bash scripts/run_exp_m1.sh run`（先自動跑 6 組 × 30k 的 smoke） | 18/18 `run.json` 為 completed |
| S6 成果 | `python experiments/exp_m1c_results.py`（圖、`results.md`、`results.json`）＋`summary.md`、更新 `results/README.md` | 照 AGENTS.md §4、§5 格式 |

注意：這台 server 第一次跑學生，`EXP_M1_SMOKE=smoke_td3` 用新的 smoke 資料夾，一定會先跑 smoke。W&B 用 offline（這台的 API key 沒有權限寫入組隊專案）。

## 8. 預計時間（推測，尚未量測）

- 老師：本機 CPU 量到 AntMaze 64 envs 約 3.4K SPS（sparse）／2.8K SPS（dense，多約 20% 計算），加上 TD3 更新，
  推測 1–2K SPS；通常 1–3M 步內會經過 19%，約 0.5–1.5 小時。
- 正式：18 runs × 2M 步，同時 3 個；單 run 時間參考 EXP_M1 的紀錄，推測 3–5 小時跑完全部。
