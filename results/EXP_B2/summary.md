# EXP_B2：TIGER＋IBRL 對 IBRL（StackCube，flow BC 老師 0.62，200 demos）

> 狀態：✅ 完成（2026-12-15，5 組 × 3 seeds × 1M 共 15 個 run，另有 3 個拆解實驗 × 3 seeds × 1M）。計畫：`roadmap/EXP_B2_tiger_vs_ibrl.md`。
> 重畫：`CUDA_VISIBLE_DEVICES="" python experiments/exp_b2_results.py --root runs/tmp2/EXP_B2`（拆解表的算法見本文「拆解實驗」一節）。

![EXP_B2](fig_EXP_B2.png)

## 問題

TIGER（把 flow BC 的 action chunk 轉成末端目標位姿，加進觀測並給密集進度獎勵，再加 GA-CQL 預訓練）能否讓 IBRL 在 StackCube 學得更快，而且最終成功率不變差？hard、soft 兩種 IBRL 選擇規則各比一次。

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | ManiSkill3 `StackCube-v1`、state 48 維、`pd_ee_delta_pos`、sparse reward（處於成功狀態的每一步為 1），每個 episode 50 步，不提早結束 |
| 老師 | flow-matching BC，用 200 條 demo 訓練。一次取一個動作（step mode）時 0.619；chunk 開環時 0.281（各 512 回合） |
| 離線資料 | 200 條 demo（9,897 步）先放進 replay；B、D 組另做 GA-CQL 預訓練 |
| 步數、seeds | 每個 run 1M 環境步；seeds 0、1、2 |
| 環境數 | 256 個訓練環境、64 個評估環境（GPU 1） |
| 學習器 | IBRL（TD3 式）：actor 和 twin critic 都是 2 × 1024，LayerNorm，actor dropout 0.5；γ 0.99、n-step 3、lr 1e-4、batch 256、UTD 0.5 |
| 探索 | 高斯 0.1（clip 0.3） |
| 評估 | 每 25K 步 128 回合。主要：部署策略（照各組 IBRL 規則在學生和老師之間選）；次要：學生單獨 |

## 組別

| 組 | 誰執行／怎麼用老師 | 角色 |
|---|---|---|
| A IBRL soft | soft：P(老師) = σ(10 ΔQ / Q_max)；執行和 TD target 用同一規則 | 對照組（soft） |
| B TIGER＋IBRL soft | A ＋ TIGER 目標觀測、密集獎勵、GA-CQL 預訓練 | 實驗組 |
| C IBRL hard | Q 高的一定被選 | 對照組（hard） |
| D TIGER＋IBRL hard | C ＋ TIGER（含預訓練） | 實驗組 |
| E TIGER＋IBRL soft，無預訓練 | B 拿掉 GA-CQL 預訓練 | 拆解預訓練 |

## 結果

S50 / S90 用連續 3 次評估的移動平均判斷。F 是 1M 時最後 3 次評估（384 回合）的平均。seed 0 的 A、B、C 原本是 3M run，跑過 1M 後停掉，沒有 1M 時的 512 回合評估。

| 組 | seeds | 0 步 | S50 | S90 | AUC 0–1M | F（部署） | F（學生） |
|---|---|---|---|---|---|---|---|
| A IBRL soft | 3 | 0.000 ± 0.000 | 300k / 250k / 200k | 425k / 425k / 375k | 0.766 ± 0.027 | 0.962 ± 0.008 | 0.953 ± 0.012 |
| B TIGER＋IBRL soft | 3 | 0.122 ± 0.020 | 125k / 125k / 125k | 350k / 400k / 350k | **0.837 ± 0.009** | 0.969 ± 0.005 | 0.978 ± 0.011 |
| C IBRL hard | 3 | 0.021 ± 0.020 | 450k / 250k / 300k | 575k / 675k / 550k | 0.691 ± 0.019 | 0.948 ± 0.005 | 0.938 ± 0.005 |
| D TIGER＋IBRL hard | 3 | 0.008 ± 0.000 | 150k / 150k / 175k | 425k / 450k / 475k | 0.797 ± 0.012 | 0.960 ± 0.011 | 0.964 ± 0.013 |
| E TIGER＋IBRL soft，無預訓練 | 3 | 0.016 ± 0.021 | 175k / 150k / 150k | 375k / 450k / 375k | 0.810 ± 0.009 | 0.970 ± 0.008 | 0.970 ± 0.007 |

每個 seed 的數字：`results.md`、`seeds.csv`。

### 拆解實驗（A IBRL soft 一次改一個條件，3 seeds）

| 組 | seeds | S50 | S90 | AUC 0–1M（部署） | F（部署） | F（學生） |
|---|---|---|---|---|---|---|
| A IBRL soft（寬度 1024、step 老師 0.62、UTD 0.5） | 3 | 300k / 250k / 200k | 425k / 425k / 375k | 0.766 ± 0.027 | 0.962 ± 0.008 | 0.953 ± 0.012 |
| 老師改 chunk 開環（0.28） | 3 | 225k / 375k / 325k | 525k / 700k / 525k | 0.685 ± 0.057 | 0.943 ± 0.009 | 0.976 ± 0.014 |
| **RL 寬度 256** | 3 | 150k / 125k / 125k | 250k / 350k / 350k | **0.850 ± 0.003** | 0.972 ± 0.007 | 0.971 ± 0.009 |
| UTD 0.125 | 3 | 250k / 275k / 275k | 575k / 625k / 600k | 0.715 ± 0.005 | 0.953 ± 0.014 | 0.946 ± 0.008 |

指標算法同上（`experiments/exp_b2_results.py` 的 `run_metrics`），run 在 `runs/tmp2/EXP_B2/ablation/`。

## 判讀（roadmap §6，事先定好的標準）

- **H1／H2 soft（B vs A）**：S50 少 50%（3/3 seeds 較早），AUC 0–1M 差 +0.071，F 差 +0.007 → **H1 加速成立、H2 最終不變差成立**。
- **H1／H2 hard（D vs C）**：S50 少 52%（3/3 seeds 較早），AUC 差 +0.106，F 差 +0.012 → **H1、H2 都成立**。
- **H4 預訓練（B vs E）**：S50 少 21%（3/3 seeds），但 AUC 差只有 +0.027（標準 +0.03）→ **H1 不成立**，H2 成立。
- **H5 只有線上引導（E vs A）**：S50 少 37%，AUC 差 +0.045 → **H1、H2 都成立**。

## 結論

- 在這個設定下，論文主張成立：TIGER 讓 IBRL 學得更快，最終成功率不變差，hard、soft 都是。增益大多來自線上引導（目標觀測和密集獎勵），GA-CQL 預訓練只多一點。
- **要加註**：A 組（IBRL）的 RL 網路只要從 2 × 1024 改成 2 × 256，AUC 就從 0.766 升到 0.850，比 TIGER soft（0.837）還高一點，3 個 seed 的範圍也不重疊。所以「TIGER 比 IBRL 快」的幅度，和把 IBRL 調好的幅度差不多。這次沒有跑寬度 256 的 TIGER。
- soft 比 hard 快（A 0.766 vs C 0.691；B 0.837 vs D 0.797）。
- CPU 診斷（2026-12-15，A 和 C 的 s1、s2 最終模型，2,000 個 demo 狀態）：IBRL soft 在 91–92% 的狀態上 p(老師) 落在 0.4–0.6；ΔQ 中位數只有 Q 的約 1%。也就是說，soft 選擇實際上接近丟硬幣，訓練和評估時選老師的比例一直停在 0.47–0.49。
- 老師品質：chunk 開環老師（0.28）讓 S90 晚約 150k，但最終成功率差不多。UTD 降到 0.125 學得較慢，最後也追上。

## 限制

- 只有 3 seeds；1M 時各組都接近 0.95–0.97，最終成功率看不出差別，差距在前 0.5M。
- seed 0 的 A、B、C 是從 3M run 截斷的，沒有 1M 的 512 回合評估，所以 F 用最後 3 次評估。
- 「β = 10 在 Q / Q_max 上太平，所以 soft 接近隨機」是根據 s1、s2 最終模型的診斷，訓練過程中的分佈沒有逐點驗證。
- 「寬度 256 較快是因為 48 維 state 不需要 1024 寬的網路」是**推測**，沒有驗證。
- 原始資料：`runs/tmp2/EXP_B2/formal/`（15 個 run）、`runs/tmp2/EXP_B2/ablation/`（9 個 run）；老師 `runs/tmp2/EXP_B2/bc/`。
