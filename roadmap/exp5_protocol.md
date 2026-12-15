# Exp 5：少量示範 + 線上互動 —— 凍結協定（2026-12-14 使用者確認）

> 狀態：Phase 0 進行中（建立 RLPD、IBRL baseline）。成果頁：`results/exp5/summary.md`。研究迴圈紀錄：`research_log.md`。
> 這份協定由使用者在 2026-12-14 02:28 確認；**要改任何一欄要先問使用者**。

## 協定 v3（2026-12-14 20:10 使用者決定：與團隊 exp5 計畫對齊）— **目前有效**
使用者指示改用隊友（kevinlien，`roadmap/exp5_bc_teacher_qfilter.md`）的老師與設定；v1、v2 作廢（v2 的 RL 老師訓練在 PickCube 70 萬步 6% 時中止）。
| 項目 | v3 值 |
|---|---|
| 任務 | **只有 StackCube-v1**（PickCube、PegInsertionSide 沒有團隊老師，移除）；state 48 維、`pd_ee_delta_pos` 4 維、sparse、**horizon 50**（ManiSkill 預設） |
| 老師 | 隊友的 IBRL 配方 BC 老師（200 條官方 RL demo 訓練、快照挑選）：`teachers/stackcube_bc25.pt`（最後一步成功 **0.219**，512 eps）與 `teachers/stackcube_bc50.pt`（**0.467**）。**老師強度取代原本的 demo 數維度** |
| 示範 | **200 條官方 RL demo**（`runs/demos_raw/StackCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5` 前 200 條成功 episode）轉成 `runs/demos/stackcube_rl_demos200.pt`，所有組都預載進 replay（RLPD 當離線資料對半取樣；IBRL／JSRL 等預載）。注意：用修正後的轉檔（依序重播取得正確 obs、動作截到 [-1,1]），和隊友訓練老師用的檔（舊轉檔，sha256 40ef78…）內容不同，但來源 demo 相同 |
| 學習器／預算 | TD3（RLPD 為 SAC+10 critics）、256×256、LayerNorm critic、γ 0.9、lr 3e-4、batch 256、**256 envs、UTD 0.125、3M 步**；探索 σ 0.15 + 20% 隨機動作 |
| seeds | **3（0–2）**；回報 mean ± SD 與 95% CI |
| 評估 | 每 50k 步 128 episodes，只用學生、確定性、最後一步成功率；最終值 = 最後 3 次評估平均（另報隊友定義的 L5 = 最後 5 次） |
| Phase 0 arms | RLPD、IBRL soft（T=0.2，soft bootstrap）、JSRL-curriculum（隊友實作，`repro/jsrl.py`） |
| run root／W&B | `runs/exp5/v3/StackCube-v1/<bc25|bc50>/s<seed>-<arm>/`；W&B `Brasil_volleyball/exp5-il-rl` group `exp5v3-<bc25|bc50>` |
| 啟動 | `scripts/run_exp5.sh phase0`（`train TEACHER ARMS SEEDS` 單組） |
v1／v2 的設定表保留在下面供查閱，不再使用。

## 目標
找出結合 IL 與 RL 的新方法，在「少量示範 + 線上互動」下，樣本效率或最終表現勝過 RLPD、IBRL（以及 JSRL、AWAC、SPReD）。

## 凍結的設定

| 項目 | 值 | 備註 |
|---|---|---|
| 環境 | ManiSkill3 **PickCube-v1、StackCube-v1、PegInsertionSide-v1** | state obs（42 / 48 / 43 維）、**sparse** reward、`ignore_terminations=True`。**horizon 100 / 200 / 300**（2026-12-13 23:10 使用者決定；跟 ManiSkill IL 基線一致，因為 motion-planning demo 平均 77 / 108 / 155 步）。控制模式：PickCube、StackCube `pd_ee_delta_pos`（4 維）；PegInsertionSide `pd_ee_delta_pose`（7 維，插入需要旋轉；轉到 delta_pos 只成功 2/150） |
| 示範數量 | **10 條與 50 條** | ManiSkill 官方 **motion-planning** demo（2026-12-13 22:30 使用者決定，取代 PPO RL demo：RL demo 做出的 BC 老師成功率 0–19%），先用 `mani_skill.trajectory.replay_trajectory` 轉成 `pd_ee_delta_pos`，再取前 N 條在我們的物理下**依序重播仍成功**的 episode（`maniskill_demos.py`：從錄下的初始狀態重播動作取得 obs，重播失敗的丟掉並記錄；舊的 set_state 讀法會讓 is_grasped 永遠為 0，已修正） |
| 線上預算 | **1M 環境步**（評估 episode 不計，所有組相同） | |
| seeds | **5（0–4）** | 回報 mean 與 95% CI（t 分布） |
| 主要指標 | 成功率對環境步數曲線（每 50k 步評估 128 episodes，deterministic actor）；1M 時成功率（最後 3 次評估平均） | 次要：首次達 0.5 / 0.9 的步數 |
| 運算 | RTX 5070 Laptop 8 GB，**單次 run ≤ 1 小時** | 和使用者的 Exp 4 佇列共用 GPU，一次只開 1 個 run |
| 共用程式 | `experiments/maniskill_core.py` 的網路、`GPUReplayBuffer`、`evaluate_policy`、`make_stackcube_env`；worker `experiments/maniskill_exp2_run.py` | 所有方法共用同一套架構、replay、評估 |

## 協定 v2（2026-12-14 19:40 使用者決定：換成 30% RL 老師）
使用者指示「用 30% 成功率的老師」。v1（motion-planning 示範 + IBRL 配方 BC 老師，成功率 ≤ 1.6%）的 Phase 0 在 StackCube d10 上 RLPD、IBRL 全部 0，結果存放 `runs/exp5/v1_mp_bc/`，不再延續。
| 項目 | v2 值 |
|---|---|
| 老師 | 每任務一個 **TD3 老師（dense reward 訓練），在協定 horizon 下 512 episodes 成功率落在 22–38%、目標 30%**：StackCube 用現有 `teachers/stackcube_18pct.pt`（H=50 時 13.9%，**H=200 時 35.2%**，複製為 `runs/exp5/teachers_rl/stackcube_30pct.pt`）；PickCube、PegInsertionSide 用 `experiments/maniskill_teacher.py` 新訓練（snapshot 視窗 0.22–0.38，`runs/exp5/teachers_rl/{pickcube,peg}_30pct.pt`） |
| 示範 | **老師自己 deterministic rollout 的前 N 條成功 episode**（N = 10、50，整段 horizon、sparse reward、mask=1，與線上 transition 同格式；`experiments/maniskill_teacher_demos.py` → `runs/demos/rl30_<任務>_d<N>.pt`，seed 30000 + 回合×1000，與訓練／評估 seed 分開） |
| IBRL 的老師 | 直接用上面的 RL 老師（不再訓練 BC） |
| 其他 | 任務、horizon、控制模式、1M 步、5 seeds、評估、64 envs／UTD 0.5 全部不變 |
| run root | `runs/exp5/v2/<任務>/d<N>/`；W&B group `exp5v2-<任務>-d<N>`（線上） |

## 統一的學習器設定（Phase 0 校準後凍結，校準算 baseline 的調參次數）
- 待定：`num_envs` 與 UTD。現有設定 256 envs × UTD 0.125（每 256 步 32 次 critic 更新）是為 3M–5M 步設計的；1M 步需要校準。校準只在 StackCube、RLPD、seed 0–1、500k 步上做，候選 {(256, 0.125), (64, 0.5), (32, 1.0)}，取 1 小時內最佳者，然後**所有方法沿用**。
- γ、網路寬度、lr、batch 依 `maniskill_exp2_run.py` 預設（γ 0.9、256×2、3e-4、256）；RLPD 用 10 critics、LayerNorm、對半取樣；IBRL 用 BC 老師（IBRL recipe：3×1024、dropout 0.5、200k 步、以 128 episodes 選 checkpoint）+ hard/soft bootstrap。

## 紀律（照使用者指示）
- 新方法調參次數 ≤ baseline 調參次數（計數表在 `research_log.md`）。
- 不挑 seed、不挑任務回報；不改評估、環境、示範資料。
- bug 造成的結果作廢重跑並註明。

## Phase 0 步驗
1. 三任務 × {10, 50} 條 demo 轉檔（`runs/demos/`），每份附 `.json`（replay 檢查誤差、成功率）。
2. 速度校準（上面）。
3. RLPD、IBRL（soft）× 3 任務 × 2 demo 數 × 5 seeds = 60 runs。
4. 與原論文對照（`docs/related_methods.md`）；差距過大先除錯。
5. 寫 `results/baselines.md`（使用者指定路徑）與 `results/exp5/summary.md`。
