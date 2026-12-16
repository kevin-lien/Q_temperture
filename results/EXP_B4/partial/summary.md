# EXP_B4（尚未完成／NOT FINISHED）：弱老師 0.35、100 條 demo 時，7 種方法的學生都擠在一起

> 狀態：⏸️ 停止（2026-12-15 14:18 使用者暫停；seed 0 的 7 組都跑完 1M，seed 1、2 沒跑，共 7 / 21 個 run）。另有插隊實驗第 67 列（A IBRL soft、replay 不放 demo）跑完。計畫：`roadmap/EXP_B4_weak_teacher.md`。
> 重畫：`CUDA_VISIBLE_DEVICES="" python experiments/exp_b_results.py b4`

![EXP_B4 尚未完成](fig_EXP_B4.png)

## 問題

老師只有 30–50% 成功率時，RL 能不能把學生訓練好？用 Q 選「誰執行」和選「TD target 用誰的動作」各有沒有用？E1（ours）、TIGER、Live Q-filter BC 和 IBRL soft 比起來如何？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`，state 48 維，`pd_ee_delta_pos`，sparse（處於成功狀態的每一步為 1），每個 episode 50 步 |
| 老師 | flow BC，用 100 條 demo 訓練 100K 步：`teachers/stackcube_flowbc_demos100_p35.pt`，一次取一個動作 0.352（512 回合） |
| 離線資料 | replay 一開始放 100 條 demo（4,899 步）；插隊組不放 |
| 步數、seeds | 1M；只有 seed 0 |
| 環境數 | 256 個訓練環境、64 個評估環境（GPU 1） |
| 學習器 | TD3 式，actor 和 twin critic 2 × 256（LayerNorm），γ 0.99、n-step 3、lr 1e-4、batch 256、UTD 0.5 |
| 探索 | 高斯 0.1（clip 0.3） |
| 評估 | 每 25K 步 128 回合，學生單獨（不加噪音）是主要指標；1M 後 512 回合 |

## 組別

| 組 | 誰執行／怎麼用老師 | 角色 |
|---|---|---|
| A IBRL soft | P(老師) = σ(10 ΔQ / Q_max)；TD target 同一規則 | 對照組 |
| B TIGER＋IBRL soft | A ＋ 目標觀測、密集獎勵，無預訓練 | 實驗組 |
| C 隨機＋隨機 | 機率 0.5 老師執行；TD target 機率 0.5 用老師 | 2×2 拆解 |
| D 隨機執行＋Q boot | 執行隨機 0.5；TD target 用 Q soft | 2×2 拆解 |
| E Q 執行＋隨機 boot | 執行 Q soft；TD target 隨機 0.5 | 2×2 拆解 |
| F E1（ours） | 每步以 p = 0.6 (1 − EMA) 讓老師執行，EMA 用學生探測的成功率更新；TD target 只用學生 | 實驗組 |
| G Live Q-filter BC | 永遠學生執行；actor 加上 Q 過濾的 BC | 對照組 |
| 插隊 67 | A，但 replay 不放 demo | 檢查 demo 的作用 |

## 結果

學生單獨的成功率，n = 1（seed 0），所以沒有 SD。AUC＝50K–1M 每次評估的平均。

| 組 | AUC | SR@100K | SR@300K | S50 | S80 | F512 | 老師執行（M 步） |
|---|---|---|---|---|---|---|---|
| A IBRL soft | 0.831 | 0.30 | 0.91 | 175K | 300K | 0.986 | 0.483 |
| B TIGER＋IBRL soft | 0.788 | 0.17 | 0.70 | 200K | 375K | 0.949 | 0.484 |
| C 隨機＋隨機 | 0.817 | 0.32 | 0.72 | 200K | 375K | 0.977 | 0.499 |
| D 隨機執行＋Q boot | 0.824 | 0.28 | 0.77 | 175K | 275K | 0.973 | 0.499 |
| E Q 執行＋隨機 boot | 0.817 | 0.25 | 0.83 | 175K | 350K | 0.980 | 0.481 |
| F E1（ours） | 0.844 | 0.30 | 0.86 | 175K | 275K | 0.977 | **0.116** |
| G Live Q-filter BC | **0.854** | 0.34 | 0.92 | 175K | 275K | 0.971 | 0（查詢 1.0M） |
| 插隊 67：A 不放 demo | 0.001 | 0.00 | 0.00 | 沒到 | 沒到 | 0.033 | 0.498 |

完整表（含每個 seed、最後 3 次評估）：`results.md`、`seeds.csv`。

Q 選擇的診斷（seed 0，訓練全程平均）：p(老師) 落在 0.4–0.6 的比例 0.81–0.88，|ΔQ| / Q_max 的中位數 0.006–0.010。

## 判讀（roadmap §5：AUC 差 ≥ 0.05 且 3 個 seed 中 ≥ 2 個方向一致才算有差）

只有 1 個 seed，以下都是**初步**：

- **H1 Q bootstrap 有用（D > C）**：0.824 vs 0.817，差 0.007 → 沒有差別。
- **H2 Q 執行有用（A > D 且 E > C）**：0.831 vs 0.824、0.817 vs 0.817 → 沒有差別。
- **H3 TIGER 有用（B > A）**：0.788 vs 0.831，B 低 0.043（未達 0.05）→ 不成立。
- **H4 E1**：AUC 0.844，和 A（0.831）、G（0.854）差不多，但老師只執行 0.116M 步，是 A 的 24%。

## 結論

- 老師 0.35、replay 有 100 條 demo 時，7 組都在 175–200K 到 0.5、最後都是 0.95–0.99，方法之間看不出差別。
- 用 Q 選擇實際上近似擲硬幣：85% 左右的狀態 p(老師) 在 0.4–0.6，所以 A 和 C 幾乎是同一個實驗。
- **拿掉 demo 後學生學不起來**（插隊 67：1M 步 F512 0.033）。推測：這個設定下學生主要從 replay 裡的成功 demo 學，老師的作用很小。這是 EXP_B5、EXP_B6 的出發點。

## 限制

- 只有 seed 0；roadmap 的判讀標準要 3 個 seed。
- 「學生主要從 demo 學」是推測，B4 沒有「有 demo、無老師」的組（B5 的 J 組要回答，但還沒跑）。
- E1 的探測 episode 帶探索噪音，會壓低 EMA（已知問題，沒修）。

原始資料：`runs/tmp2/EXP_B4/formal/<arm>-s0/`、`runs/tmp2/EXP_B4/cutin/ibrl_soft_nodemo-s0/`、老師 `runs/tmp2/EXP_B4/teacher_d100/`。
