# exp4：IBRL / RLPD / Live Q-filter BC / E1 比較

> 狀態：🔄 部分完成。Part B、C2、C3、C5、C6 ✅；C1、C4 ⏸️ 尚未完成；C6-b（PokeCube）⏸️ 使用者停止（只有 seed 0 到 2.75M／6M）。
> 計畫：`roadmap/roadmap_ibrl_compare.md`、`roadmap/roadmap_ibrl_compare_harder.md`。
> 重畫：`python experiments/maniskill_c5_plot.py`、`python experiments/maniskill_c6_plot.py`、`python experiments/fetchpush_ibrl_compare_results.py`

![exp4 C5](stackcube_c5/fig_c5.png)

## 問題
exp3 的 E1（EMA 老師排程）能不能用比 IBRL 少很多的老師步數學得一樣好？IBRL 為什麼強？

## 設定
| 項目 | FetchPush（Part B、C2、C3） | StackCube（C5、C6） | PokeCube（C6-b） |
|---|---|---|---|
| 老師 | 54%／18% | 13.9% 弱老師 | 17.4% |
| 步數 | 500k | 3M | 6M（只跑到 2.75M） |
| seeds | 3 | 3 | 1 |
| 學習器 | exp3 的 TD3 | TD3，256 envs，UTD 0.125，γ 0.9 | 同 StackCube，`pd_ee_delta_pose` |
| 評估 | 只有學生 | 每 50k 步 128 episodes，只有學生 | 同 StackCube |

## 組別
| 組 | 怎麼用老師 |
|---|---|
| E1 | 老師執行比例 p = 0.6·(1 − EMA)，學會就撤 |
| IBRL hard／soft | 每一步用 Q 選誰執行，**TD target 也在老師、學生的動作中選**（bootstrap） |
| Live Q-filter BC | 老師不執行，只用來模仿 |
| E1 k2／k3／geo2（C6） | 老師一次執行 2、3 或幾何分布平均 2 步 |

## 結果
| 子實驗 | 結果 | 詳細 |
|---|---|---|
| Part B（FetchPush 54%） | E1 曲線平均 0.729 ± 0.026、IBRL soft 0.706 ± 0.025；E1 老師總步數 73k，IBRL soft 187k | [`fetchpush/summary.md`](fetchpush/summary.md) |
| C2（FetchPush 18%） | E1 0.668 ± 0.022 > IBRL soft 0.562 ± 0.045，3/3 seeds 較快 | [`fetchpush_weak/summary.md`](fetchpush_weak/summary.md) |
| C3（相同詢問預算） | 給 IBRL 和 E1 一樣的詢問數，IBRL soft 掉到 0.450 ± 0.077 | [`fetchpush_c3/summary.md`](fetchpush_c3/summary.md) |
| C5（StackCube 弱老師） | 最後 5 次評估：Live BC 0.944 ± 0.002、E1 0.922 ± 0.012、IBRL soft 0.902 ± 0.027 | [`stackcube_c5/summary.md`](stackcube_c5/summary.md) |
| C6（短段落） | k1 0.922、k2 0.919、k3 0.909、geo2 0.921；短段落沒有幫助 | [`stackcube_c6/summary.md`](stackcube_c6/summary.md) |
| C6-b（PokeCube，seed 0，2.75M） | IBRL soft 0.63、Live BC 0.12、E1 0.03（E1 和 Live BC 的 critic 塌到 Q≈0） | [`pokecube_c6b_partial/partial.md`](pokecube_c6b_partial/partial.md) |
| C1（PickAndPlace） | 尚未完成 | [`pickandplace_partial/partial.md`](pickandplace_partial/partial.md) |

## 判讀
- FetchPush：E1 用更少老師學得一樣快或更快：成立。
- StackCube 弱老師（C5）：E1 贏：不成立（Live BC 最好）。
- 老師一次執行 2–3 步比 1 步好（C6）：不成立。

## 結論
IBRL 強的地方是 TD target 的 bootstrap（讓 Q ≥ 老師的價值），不是選誰執行。稀疏獎勵、老師幫助不夠時（PokeCube），沒有 bootstrap 的方法 critic 會塌掉。

## 限制
- 3 seeds；PokeCube 只有 1 個 seed、沒跑完。
- 「bootstrap 是主因」在 StackCube 有診斷，PokeCube 上是推測。

原始資料：`runs/tmp2/fetchpush-ibrl-compare*`、`runs/tmp2/maniskill-stackcube/`、`runs/tmp2/maniskill-pokecube/`。
