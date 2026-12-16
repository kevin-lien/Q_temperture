# EXP_B5-2：replay 有 200 條 demo 時，老師用 MLP BC 或 flow BC 沒有差別

> 狀態：✅ 完成（2026-12-15 16:02，1 個插隊 run × 1M；對照組是 EXP_B2 拆解的 3 個 run）。計畫：插隊實驗，記在 `roadmap/EXP_B5_explore.md` 與 `roadmap/EXP_B6_no_demo.md` §0。
> 重畫：`CUDA_VISIBLE_DEVICES="" python experiments/exp_b_results.py b5`

![EXP_B5-2](fig_EXP_B5_2.png)

## 問題

現在的 IBRL 比 exp2 時強很多，是因為老師換成 flow BC，還是其他設定（寬度、UTD、demo）？把老師換回舊的 MLP BC，其他條件不變，學生是否變差？

## 設定

| 項目 | 設定 |
|---|---|
| 環境 | `StackCube-v1`，state，`pd_ee_delta_pos`，sparse，50 步 |
| 老師 | MLP BC（舊 IBRL 配方，200 條 demo）：`runs/tmp2/maniskill-stackcube/teachers/bc_demos200.pt`，本次 0.500（512 回合）；對照：flow BC 0.619（EXP_B2） |
| 離線資料 | replay 一開始放 200 條 demo（9,897 步） |
| 步數、seeds | 1M；MLP 組 seed 0，flow 組 seeds 0、1、2 |
| 環境數 | 256 個訓練環境、64 個評估環境（GPU 1） |
| 學習器 | IBRL soft，2 × 256、γ 0.99、n-step 3、lr 1e-4、UTD 0.5（和 EXP_B2 拆解「寬度 256」相同） |
| 探索 | 高斯 0.1（clip 0.3） |
| 評估 | 每 25K 步 128 回合，學生單獨；1M 後 512 回合 |

## 組別

| 組 | 誰執行／怎麼用老師 | 角色 |
|---|---|---|
| MLP 老師 | IBRL soft，老師 = MLP BC 0.50 | 實驗組 |
| flow 老師（EXP_B2 拆解 w256） | IBRL soft，老師 = flow BC 0.62 | 對照組 |

## 結果

| 組 | seeds | 學生 AUC 50K–1M | SR@300K | S50 | S80 | F512 |
|---|---|---|---|---|---|---|
| MLP 老師 0.50 | 1 | 0.839 | 0.84 | 150K | 250K | 0.969 |
| flow 老師 0.62 | 3 | 0.846 ± 0.013 | 0.86 ± 0.02 | 175K / 150K / 175K | 225K / 275K / 225K | 0.972 ± 0.023 |

每個 seed：`results.md`、`seeds.csv`。

## 判讀

差距 0.007，在 flow 組的 SD（0.013）以內 → **沒有差別**。

## 結論

- replay 有 200 條 demo 時，老師用 MLP 或 flow、0.50 或 0.62，學生學得一樣快。
- 和 EXP_B2 的拆解（部署 AUC 0–1M，3 seeds）一起看：RL 網路寬度 1024 → 256 是 +0.084（0.766 → 0.850），UTD 0.125 → 0.5 是 +0.051（0.715 → 0.766），老師類型幾乎沒有影響。replay 不放 demo 時學生學不起來（EXP_B4 插隊 67）。
- 早期 exp4 C5 的 IBRL 比較弱，是因為那時 replay 沒有 demo（另外是 γ 0.9、UTD 0.125），不是因為老師是 MLP。

## 限制

- MLP 組只有 1 個 seed。
- 兩個老師成功率不同（0.50 vs 0.62），老師類型和老師強度沒有分開。

原始資料：`runs/tmp2/EXP_B5_2/ibrl_soft_mlp200-s0/`、`runs/tmp2/EXP_B2/ablation/ibrl_soft_w256-s{0,1,2}/`。
