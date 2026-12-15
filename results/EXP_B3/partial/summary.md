# EXP_B3（尚未完成／NOT FINISHED）：Q2RL 起步較高，但之後比 IBRL 慢

> 狀態：⏸️ 停止（2026-12-15 10:34 使用者暫停，把 GPU 讓給 EXP_B4；跑完 3 / 6 個 run：ibrl s0、s1，q2rl s0。q2rl s1 停在 580K、ibrl s2 停在 280K、q2rl s2 停在 60K，沒有續跑用的 checkpoint）。計畫：`roadmap/EXP_B3_q2rl_vs_ibrl.md`。
> 重畫：`CUDA_VISIBLE_DEVICES="" python experiments/exp_b3_results.py --partial`

![EXP_B3 尚未完成](fig_success.png)

## 問題

在 StackCube（state、sparse、200 demos）上，Q2RL 是否比 IBRL 起步好、更快達到 BC 的水準，而且最後不比 IBRL 差？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，state，`pd_ee_delta_pos`，成功就結束，reward 5r − 1（照 Q2RL 程式的 robomimic 設定） |
| 老師 | 兩組共用的 BC-RNN-GMM（200 條 demo），512 回合 0.318 |
| 離線資料 | 200 條 demo（照各自的官方程式使用） |
| 步數、seeds | 1M；seeds 0、1、2（只完成 3 個 run） |
| 環境數 | 16 個訓練環境 |
| 學習器 | SAC-REDQ 框架，各組照自己的官方網路設定 |
| 探索 | SAC 隨機策略 |
| 評估 | SR@100K / 300K / 500K（128 回合）、SR@1M（512 回合），部署策略為主 |

## 組別

| 組 | 誰執行／怎麼用老師 | 角色 |
|---|---|---|
| A IBRL | 同一個正在學的 critic 比較 BC 和 RL 動作；TD target 也比較 | 對照組 |
| B Q2RL | 先估計 BC 的 Q（Eq. 6）並初始化 critic、actor 先做 BC；online 時凍結的 Q̂_BC 和 Q_RL 比較後執行 | 實驗組 |

## 結果（部署成功率，每個 seed）

| 組 | seed | Init | SR@100K | SR@300K | SR@500K | SR@1M | 學生 @1M | AUC 0–100K | AUC 0–1M | S_BC |
|---|---|---|---|---|---|---|---|---|---|---|
| A IBRL | 0 | 0.00 | 0.67 | 0.81 | 0.84 | 0.91 | 0.86 | 0.47 | 0.78 | 60K |
| A IBRL | 1 | 0.01 | 0.62 | 0.80 | 0.88 | 0.90 | 0.86 | 0.46 | 0.78 | 40K |
| A IBRL | 2（停在 280K） | 0.00 | 0.66 | — | — | — | — | 0.45 | — | 60K |
| B Q2RL | 0 | 0.16 | 0.42 | 0.48 | 0.51 | 0.55 | 0.83 | 0.35 | 0.50 | 60K |
| B Q2RL | 1（停在 580K） | 0.27 | 0.53 | 0.69 | 0.70 | — | — | 0.31 | — | 100K |
| B Q2RL | 2（停在 60K） | 0.26 | — | — | — | — | — | 0.25 | — | — |

完成的 run 的 mean ± SD：A IBRL SR@1M 0.905 ± 0.007（n = 2），B Q2RL 0.55（n = 1）。完整表：`results.md`、`metrics.json`。

## 判讀（roadmap §6，事先定好的標準；seeds 不足，都是初步）

- **H1 起步較好**：Init 0.23 ≥ 0.5 × BC（0.16）成立，但 AUC 0–100K 差 −0.156（0 / 3 seeds 為正）→ **不成立**。
- **H2 更快達到 BC 水準**：S_BC 沒有一個 seed 較早（n = 2）→ **不成立**。
- **H3 超越 BC**：SR@500K 平均 0.61 ≥ BC ＋ 0.10，2 / 2 seeds 高於 BC → **成立**。
- **H4 最終不比 IBRL 差**：SR@1M 差 −0.35（n = 1）→ **不成立**。

## 結論

- Q2RL 第 0 步就有 0.16–0.27（IBRL 約 0），但 IBRL 在 40–60K 步就超過 BC，100K 時已經 0.62–0.67，Q2RL 只有 0.42–0.53。
- Q2RL 的部署成功率卡在 0.5–0.7，但學生單獨在 1M 時有 0.83：gate 一直偏向只有 0.32 的 BC 老師，把部署成功率拉低。推測：凍結的 Q̂_BC 高估了 BC 動作。
- 在這個設定下沒有重現論文「Q2RL 比 IBRL 快」的主張。

## 限制

- 只完成 3 / 6 個 run；H4 只有 1 個 seed。
- 兩個未解的異常：IBRL 的 critic 發散（Q 約 −1000，低於理論下限 −100）；Q2RL gate 偏向老師。都還沒查原因。
- 停掉的 run 沒有 checkpoint，續跑要從頭開始。

原始資料：`runs/tmp2/EXP_B3/formal/<arm>-s<seed>/`、BC 老師 `runs/tmp2/EXP_B3/bc/`。
