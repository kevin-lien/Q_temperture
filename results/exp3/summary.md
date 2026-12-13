# exp3：自適應的老師執行比例

> 狀態：✅ 完成。54% 老師：20 組 × 5 seeds；18% 老師：13 組 × 5 seeds；每個 run 500k 步。計畫：`roadmap/exp3_adaptive.md`。
> 重畫：`python experiments/exp3_results.py --root $SPRED_OUTPUT_ROOT/exp3-medium --out results/exp3/medium`（weak 同理）

![exp3](medium/fig_curves.png)

## 問題
讓老師執行比例隨學生進步自動下降，能不能 (A) 相同老師預算下學得更快，(B) 用更少老師步數達到 Random 60% 的表現？

## 設定
| 項目 | 值 |
|---|---|
| 環境 | FetchPush-v2 |
| 老師 | 54%（medium）、18%（weak） |
| 離線資料 | 無 |
| 步數 | 500k |
| seeds | 5 |
| 評估 | 只有學生 |

## 組別
| 組 | 說明 | 角色 |
|---|---|---|
| Random 10–70% | 固定比例 | 對照 |
| 線性下降、區塊隨機 | 固定排程 | 對照 |
| AEG-λ（k = 1、10、25、50） | 用 advantage 梯度學老師比例 | 實驗 |
| EMA（E1–E6） | p = p0·(1 − 學生成功率的 EMA)，E1：p0 = 0.6 | 實驗 |

## 結果（medium 老師，5 seeds，mean ± 95% CI）
| 組 | 曲線平均 | 到 90%（k 步） | 老師總步數（k） |
|---|---|---|---|
| E1 EMA p0=0.6 | **0.739 ± 0.024** | **183 ± 10** | **72 ± 1** |
| Random 60% | 0.767 ± 0.017 | 183 ± 20 | 300 |
| Random 30% | 0.627 ± 0.030 | 263 ± 21 | 150 |
| AEG k=10 | 0.706 ± 0.012 | 221 ± 9 | 76 ± 7 |
| Learner only | 0.083 ± 0.059 | 沒到 | 0 |

全部組別：[`medium/summary.md`](medium/summary.md)、[`weak/summary.md`](weak/summary.md)。

## 判讀
- (B) 用更少老師達到 Random 60%：成立（到 90% 一樣是 183k，老師步數約四分之一）。
- 18% 老師：E1 只比 Random 60% 慢 21k 步，老師步數不到三分之一，並自動多用一點老師（72k → 90k）。
- AEG 比 EMA 好：不成立。

## 結論
「前期讓老師適量執行、學生學會後才撤」能大幅省老師而不拖慢學習；EMA 最好。

## 限制
- 只有 FetchPush 一個任務。

![exp3 weak](weak/fig_curves.png)
