# exp2：老師直接執行一部分動作（無 demo）

> 狀態：✅ 完成。FetchPush：9 組 × 5 seeds × 1M；StackCube 弱老師：6 組 × 5 seeds × 3M，加上 BC 消融 4 組 × 5 seeds × 3M。
> 計畫：`roadmap/exp2.md`、`roadmap/exp2_stackcube_weak.md`、`roadmap/exp2_stackcube_bc_ablation.md`。
> 重畫（FetchPush）：`python experiments/exp2_results.py --root runs --out results/exp2/fetchpush`

![exp2 FetchPush](fetchpush/fig_exp2.png)

![exp2 StackCube 弱老師](stackcube_weak/fig_sparse_weak_3m.png)

## 問題
不用固定 demo，改讓線上老師直接執行一部分動作，有沒有幫助？用 Q 值選「誰執行」，有沒有比隨機選好？用 Q 選「模仿哪些動作」（Live Q-filter BC）又如何？

## 設定
| 項目 | FetchPush | StackCube 弱老師 |
|---|---|---|
| 環境 | FetchPush-v2，1 個環境 | ManiSkill3 StackCube-v1，稀疏獎勵，`pd_ee_delta_pos` |
| 老師 | 54% | 13.9%（`teacher_18pct.pt`，512 episodes 驗證） |
| 離線資料 | 無 | 無 |
| 步數 | 1M | 3M |
| seeds | 5 | 5 |
| 評估 | 只有學生，每 5k 步 25 episodes | 只有學生 |

## 組別
| 組 | 誰執行／怎麼用老師 |
|---|---|
| Learner only | 只有學生（RL 參考） |
| Random 30/40/50/70% | 每一步隨機讓老師執行 |
| Q-filter hard／soft（T=0.2） | 每一步用 Q 比較老師和學生，選一個執行 |
| Live Q-filter BC | 老師不執行；Q 判斷老師較好的狀態就模仿老師 |
| Live BC Random 30/50/70%、qgate（消融） | 模仿時不用 Q 篩，或在 Q 還很小時先全部模仿 |

## 結果
FetchPush（曲線平均成功率，5 seeds）：Random 50% 0.832 ± 0.016、Q-filter soft 0.788 ± 0.028、Live Q-filter BC 0.732 ± 0.040、Q-filter hard 0.587 ± 0.062、Learner only 0.348 ± 0.058。完整表：[`fetchpush/summary.md`](fetchpush/summary.md)。

StackCube 弱老師（3M 時，5 seeds）：

| 組 | 3M 成功率 | 曲線平均 | 老師執行比例 |
|---|---|---|---|
| Live Q-filter BC | **0.953 ± 0.016** | 0.777 ± 0.027 | 0 |
| Random 50% | 0.883 ± 0.039 | 0.664 ± 0.024 | 0.50 |
| Random 70% | 0.794 ± 0.051 | 0.504 ± 0.028 | 0.70 |
| Q-filter soft | 0.770 ± 0.078 | 0.600 ± 0.060 | 0.40 |
| Q-filter hard | 0.652 ± 0.096 | 0.465 ± 0.012 | 0.32 |
| Random 30% | 0.420 ± 0.344 | 0.148 ± 0.248 | 0.30 |

BC 消融：Live BC Random 30% 0.972 ± 0.018（曲線平均 0.830）、qgate 0.969 ± 0.025（0.824），都比一直開 Q-filter 的 Live BC 好。

![exp2 BC 消融](stackcube_weak/fig_sparse_weak_3m_bc_ablation.png)

## 判讀
- 老師執行有幫助：成立（FetchPush Random 50% − Learner only = +0.484，5/5 seeds）。
- Q 選誰執行比隨機好：不成立（soft − Random 40% = +0.001；hard − 相同比例的隨機 = −0.019）。
- StackCube 弱老師下，模仿（Live Q-filter BC）比執行好：成立。

## 結論
老師執行能大幅加速，但用 Q 每一步選誰執行沒有比隨機好。弱老師時，讓老師不執行、只用來模仿最好；模仿時不用 Q 篩、固定 30% 的 BC 也一樣好。

## 限制
- FetchPush 的線上老師（54%）比 exp1 的固定 demo 強，不能直接和 exp1 比。

原始資料：`runs/`（FetchPush）、隊友的 `/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/`（StackCube）。
