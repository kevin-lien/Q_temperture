# C5：StackCube 弱老師（13.9%）— E1 vs Live Q-filter BC vs IBRL soft（3 seeds × 3M）

> 狀態：✅ 完成（2026-12-13 00:35，9/9 run completed）。計畫和判讀標準：`roadmap/roadmap_ibrl_compare_harder.md` §9。
> 逐 seed 表格：`results.md`。圖：`fig_c5.png`。重畫：`CUDA_VISIBLE_DEVICES="" .envs/spred-fetchpush/bin/python experiments/maniskill_c5_plot.py`。

![C5](fig_c5.png)

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`、`pd_ee_delta_pos`、**sparse reward**、每個 episode 50 步；obs 48 維、action 4 維 |
| 老師 | `teachers/stackcube_18pct.pt`（隊友的 TD3 老師，step 2,100,224；512 episode 驗證：成功 13.9%、曾經疊上 47.3%）。線上即時詢問、權重固定 |
| 離線資料 | **沒有**：replay 不放 demo、沒有預訓練，從空 buffer 開始 |
| 長度、seeds | 3M env steps；seeds 0、1、2 |
| 環境數 | 256 個平行訓練環境 ＋ 64 個評估環境（GPU 1） |
| 學習器（三組相同） | TD3、雙 critic、LayerNorm、256×256、γ 0.9、lr 3e-4、replay 1M、learning starts 10k；UTD 0.125（每 256 步 32 次 critic、16 次 actor 更新，batch 256） |
| 探索 | 高斯 0.15 ＋ 20% 隨機動作 |
| 評估 | 每 50k 步、128 個 episode、只評估學生、不加雜訊；成功率取 trailing-5 平均 |
| 速度 | 每個 run 約 1,300 steps/s，約 38 分鐘；最多 3 個同時跑 |

| 組 | 誰執行 | 怎麼用老師 |
|---|---|---|
| **E1（ours）** `e1_k1` | 每步擲硬幣：老師機率 p = 0.6 ×（1 − EMA），EMA 來自每 5 個 episode 一次的純學生探測 | 只有老師執行時才問老師 |
| **Live Q-filter BC** `lqbc` | 永遠學生 | 每步問老師，存成標籤；actor loss = RL ＋ BC（λ1 = λ2 = 1），BC 只用 Q(老師) > Q(學生) 的標籤 |
| **IBRL soft** `ibrl_soft` | Q-filter soft：老師機率 sigmoid((Q老師 − Q學生)/0.2) | 執行 ＋ TD-target soft bootstrap（和 `roadmap_ibrl_compare.md` 的 IBRL soft 相同） |

## 結果

| 組 | 最後 5 次平均 | 曲線平均 | 到 0.6（s0／s1／s2） | 到 0.9（s0／s1／s2） | 最後老師執行比例 | 老師執行步數 N^T | 老師詢問次數 |
|---|---|---|---|---|---|---|---|
| E1（ours） | 0.922 ± 0.012 | 0.702 | **0.80／0.80／0.80M** | 2.40／1.45／1.40M | 0.18 | **0.81M** | **約 0.81M** |
| Live Q-filter BC | **0.944 ± 0.002** | **0.712** | 0.75／0.90／0.95M | **1.10／1.20／1.40M** | 0 | 0 | 3.0M |
| IBRL soft | 0.902 ± 0.027 | 0.630 | 0.90／0.85／0.90M | 2.90M／沒到／2.95M | 0.43 | 1.31M | 3.0M 執行 ＋ 約 98.5M（TD target） |

### 和隊友結果對照（`roadmap/exp2_stackcube_weak.md`，5 seeds，不同程式）

| 組 | 隊友 | C5 | |
|---|---|---|---|
| Live Q-filter BC | 0.949 ± 0.010 | 0.944 ± 0.002 | 一致：環境、老師、學習器設定對得上 |
| 純 soft Q-filter T=0.2（沒有 bootstrap） | 0.771 ± 0.067，老師 0.40 | 沒跑 | |
| IBRL soft（Q-filter ＋ bootstrap） | 沒跑 | 0.902 ± 0.027，老師 0.43 | 比純 soft Q-filter 高約 0.13 |

## 判讀（標準在跑之前定好：最後 5 次平均高 0.05 以上，或到 0.6 少 20% 以上，3 個 seed 至少 2 個成立）

- **E1 vs Live Q-filter BC：E1 沒贏。** 最後 5 次平均低 0.01–0.03；到 0.6 沒少 20%；Live BC 到 0.9 最快（1.23M vs 1.75M）。
- **E1 vs IBRL soft：照標準不算贏**（1/3 seed 成立）。但 E1 曲線平均較高（0.702 vs 0.630）、到 0.9 早很多（1.75M vs 2.93M，IBRL seed 1 沒到）、老師執行少 38%、老師詢問少約 100 倍。
- **老師用量**：在會讓老師執行的方法裡，E1 用老師最少；Live BC 老師從不執行，但每步都要問老師。

## 為什麼 IBRL 強：TD-target bootstrap

IBRL ＝ ① Q-filter（誰執行）＋ ② bootstrap（critic target 的下一個動作也考慮老師）：

- 普通 TD3：`y = r + γ · Q(s', 學生(s'))`
- IBRL hard：`y = r + γ · max( Q(s', 學生(s')), Q(s', 老師(s')) )`（soft：用 sigmoid 機率選老師）

Sparse reward 下學生一開始都失敗，普通 TD3 的 Q 會塌向 0，actor 沒有方向；bootstrap 讓 Q 至少是「之後交給老師」的價值。診斷（`roadmap_ibrl_compare.md` §13，強老師 ＋ 200 demo 的 StackCube，500k 步）：

| 組 | Q-filter | bootstrap | 500k 成功率 |
|---|---|---|---|
| IBRL hard | ✅ | ✅ | 0.85 / 0.91 |
| IBRL 拿掉 bootstrap | ✅ | ❌ | 0.00 |
| E1 | ❌ | ❌ | 0.03 / 0.30 |
| E1 ＋ hard bootstrap | ❌ | ✅ | 0.84 |
| E1 ＋ soft bootstrap | ❌ | ✅ | 0.84 |
| E1 ＋ lazy bootstrap（只用執行過的老師動作，0 次額外詢問） | ❌ | 部分 | 0.43 / 0.54 |
| E1-QB（hard bootstrap ＋ noise-free 探測） | ❌ | ✅ | 0.83 / 0.88，老師只執行 5–8% |

## 觀察

- **C5 裡 E1 的 Q 沒有塌**（圖下排）：前 0.5M 和 IBRL 一樣上升，所以這個任務 E1 不需要 bootstrap 救 Q（原因沒有驗證）。
- **IBRL soft 的 Q 最高**（約 6.5 vs 4.3），成功率卻沒有較高；推測是用 Q 在老師和學生之間挑選造成的高估（沒有驗證）。TD target 選老師的比例從 0.48 降到 0.37，老師執行比例停在 0.43；推測 13.9% 的老師一直執行近一半的步，拖慢學生（沒有驗證）。
- **E1 的老師比例停在約 0.18**（學生已 0.92）：探測 episode 有探索雜訊，EMA 被壓低（已知問題）。`--probe-noise-free` 可修正，C5 沒開（為了和 C4 的 `e1_k1` 相同）。

## 限制

- 只有 3 seeds；E1 和 Live BC 的差距（0.02）約 2 個 SD，不夠下強結論。
- 和隊友的對照用不同程式和 seed 數，只當參考。
- run root：`$MANISKILL_OUTPUT_ROOT/c5-weak`（`e1_k1`、`lqbc`）、`$MANISKILL_OUTPUT_ROOT/c5-weak-ibrl`（`ibrl_soft`）；`MANISKILL_OUTPUT_ROOT=/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube`。
