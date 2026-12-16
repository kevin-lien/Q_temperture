# EXP_B5（尚未完成／NOT FINISHED）：很爛的老師 0.09、50 條 demo，7 種方法的學生仍擠在一起

> 狀態：⏸️ 停止（2026-12-15 16:49 使用者暫停，把 GPU 讓給 EXP_B6；seed 0 的 A–G 7 組跑完 1M，H Explore、I 高斯、J 無老師只跑過 50K smoke，共 7 / 30 個 run）。子實驗 B5-2（MLP 老師）見 [`../mlp_teacher/summary.md`](../mlp_teacher/summary.md)。計畫：`roadmap/EXP_B5_explore.md`。
> 重畫：`CUDA_VISIBLE_DEVICES="" python experiments/exp_b_results.py b5`

![EXP_B5 尚未完成](fig_EXP_B5.png)

## 問題

老師幾乎沒用（約 0.1）、demo 只有 50 條時，哪種方法的學生學得最好？讓學生在老師附近探索、但不完全照抄（Explore），有沒有幫助？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | 和 EXP_B4 相同：`StackCube-v1`，state，`pd_ee_delta_pos`，sparse，50 步 |
| 老師 | EXP_B4 50 條 demo 的 flow BC 最後一個 checkpoint（100K 步）：`teachers/stackcube_flowbc_demos50_p09.pt`，0.094（512 回合） |
| 離線資料 | replay 一開始放 50 條 demo（2,409 步） |
| 步數、seeds | 1M；只有 seed 0 |
| 環境數 | 256 個訓練環境、64 個評估環境（GPU 1） |
| 學習器 | 同 EXP_B4：2 × 256、γ 0.99、n-step 3、lr 1e-4、UTD 0.5 |
| 探索 | 高斯 0.1（clip 0.3） |
| 評估 | 每 25K 步 128 回合，學生單獨是主要指標；1M 後 512 回合 |

## 組別

A–G 和 EXP_B4 相同（A IBRL soft、B TIGER＋IBRL soft、C/D/E 隨機與 Q 的 2×2、F E1、G LQBC）。新組 H Explore（選到老師時執行 a_T ＋ δ，|δ| ∈ [0.05, 0.2]、夾角 ≤ 30°）、I 高斯對照、J 無老師都**還沒有正式 run**。

## 結果

學生單獨，n = 1（seed 0）。AUC＝50K–1M 每次評估的平均。

| 組 | AUC | SR@100K | SR@300K | S50 | S80 | F512 | 老師執行（M 步） |
|---|---|---|---|---|---|---|---|
| A IBRL soft | 0.730 | 0.07 | 0.61 | 275K | 475K | 0.953 | 0.480 |
| B TIGER＋IBRL soft | 0.719 | 0.01 | 0.68 | 300K | 475K | 0.977 | 0.479 |
| C 隨機＋隨機 | 0.715 | 0.04 | 0.77 | 275K | 500K | 0.975 | 0.499 |
| D 隨機執行＋Q boot | 0.729 | 0.05 | 0.64 | 275K | 525K | 0.965 | 0.499 |
| E Q 執行＋隨機 boot | 0.765 | 0.04 | 0.70 | 250K | 375K | 0.969 | 0.477 |
| F E1（ours） | **0.773** | 0.02 | 0.78 | 250K | 400K | 0.980 | **0.143** |
| G Live Q-filter BC | 0.702 | 0.01 | 0.59 | 325K | 500K | 0.959 | 0（查詢 1.0M） |

完整表：`results.md`、`seeds.csv`。Q 選擇的診斷和 EXP_B4 一樣：p(老師) 在 0.4–0.6 的比例 0.83–0.88，|ΔQ| / Q_max 中位數 0.007–0.012。

## 判讀（roadmap §6：差距 < 0.03 AUC 或在 SD 內就判「沒有差別」）

- **H1（一半時間執行老師的組被拖慢）**：A–E 0.715–0.765，F 0.773、G 0.702。F 只比最好的 E 高 0.008，G 反而最低 → 不成立（n = 1，J 沒跑）。
- **H2–H4（Explore、形狀、老師有沒有用）**：H、I、J 沒有正式 run，無法判斷。

## 結論

- 老師從 0.35（B4）降到 0.09、demo 從 100 降到 50 條，學生 AUC 只從 0.79–0.85 降到 0.70–0.77，所有組最後仍到 0.95–0.98。
- 7 組的差距（0.07）比 B4 大一點，但仍只有 1 個 seed；E1 用的老師步數最少（0.143M，約 A 的 30%）。
- replay 裡有成功 demo 時，老師好壞幾乎不影響結果。所以改做 EXP_B6：學生沒有 demo、只能查詢老師。

## 限制

- 只有 seed 0；H、I、J 沒跑，所以 Explore 的假設完全沒有答案。
- B4、B5 的 AUC 用同一個定義（50K–1M 平均）重新算過，和 running 頁上的數字可能差 0.01–0.04（running 頁用的是 0–1M）。

原始資料：`runs/tmp2/EXP_B5/formal/<arm>-s0/`、`runs/tmp2/EXP_B5/smoke/`、老師 `runs/tmp2/EXP_B5/teacher/flow/`。
