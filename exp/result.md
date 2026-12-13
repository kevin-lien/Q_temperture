# 實驗總表（result.md）

每個實驗一節：在問什麼、怎麼設定、結果、代表圖、詳細內容在哪裡。
格式和流程見 [`../AGENTS.md`](../AGENTS.md)。

- **新的實驗從 exp5 開始**，成果放在 `exp/expN/`（`summary.md` ＋ `fig_*.png`），並在這裡加一節。
- exp0–exp4 是這份總表建立前做的，成果還放在 `assets/`。為了不和隊友的檔案衝突，**沒有搬動**，下面直接連過去。

| 編號 | 一句話 | 任務 | 狀態 |
|---|---|---|---|
| [exp0](#exp0重現-spred-fetchpush) | 重現 SPReD 論文的 FetchPush 結果 | FetchPush | ✅ |
| [exp1](#exp1固定-demo--q-filter) | 固定 demo ＋ Q-filter 模仿 | FetchPush | ⚠️ 成果沒有收進 repo |
| [exp2](#exp2老師直接執行動作無-demo) | 老師直接執行一部分動作（無 demo） | FetchPush、StackCube | ✅ |
| [exp3](#exp3自適應的老師執行比例) | 老師比例隨學生進步自動下降（EMA） | FetchPush | ✅ |
| [exp4](#exp4ibrl--rlpd--e1-比較) | IBRL / RLPD / Live Q-filter BC / E1 比較 | StackCube、FetchPush、PokeCube | 🔄 部分完成 |

---

## exp0：重現 SPReD（FetchPush）

| 項目 | 內容 |
|---|---|
| 問題 | 在公平、事先定好的協定下，能不能重現 SPReD 論文的 FetchPush 圖 1 和表 1？ |
| 任務／設定 | FetchPush，5 個方法 × 5 seeds × 1M 步，每個方法都用 HER |
| 狀態 | ✅ 完成 |
| 主要結果 | 1M 時成功率：SPReD-E 1.000、RLPD 0.952、Q-filter 0.824、TD3 0.240、AWAC-r 0.224；五個都在論文誤差內，排名相同。 |
| 詳細 | [`../README.md`](../README.md)、[`../assets/fix300/table1.md`](../assets/fix300/table1.md)、[`../roadmap/roadmap_fix300_human.md`](../roadmap/roadmap_fix300_human.md) |

![exp0](../assets/fix300/fig_fetchpush_styled.png)

## exp1：固定 demo ＋ Q-filter

| 項目 | 內容 |
|---|---|
| 問題 | 學生模仿一份固定的 demo，用 Q 值篩選要模仿哪些動作（只比 $`Q_1`$）。 |
| 任務／設定 | FetchPush，評估題目和 exp0 相同 |
| 狀態 | ⚠️ 成果沒有收進 repo（只在 [`../roadmap/exp2.md`](../roadmap/exp2.md) 被當成比較對象提到） |
| 主要結果 | —（有成果的人請補上 `exp/exp1/`） |
| 詳細 | — |

## exp2：老師直接執行動作（無 demo）

| 項目 | 內容 |
|---|---|
| 問題 | 讓線上老師直接執行一部分動作，有沒有幫助？用 Q 來選「誰執行」，有沒有比隨機選好？ |
| 任務／設定 | FetchPush（54% 老師，1M 步，5 seeds）；StackCube 稀疏獎勵（13.9% 弱老師，3M 步，5 seeds） |
| 狀態 | ✅ 完成 |
| 主要結果 | FetchPush：老師執行有很大幫助（Random 50% 曲線平均 0.832，只用學生 0.348）；Q-filter 選人**沒有**比隨機好。StackCube 弱老師：Live Q-filter BC 最好（0.953 ± 0.016），老師完全不執行。 |
| 詳細 | [`../assets/exp2/summary.md`](../assets/exp2/summary.md)、[`../roadmap/exp2.md`](../roadmap/exp2.md)、[`../roadmap/exp2_stackcube_weak.md`](../roadmap/exp2_stackcube_weak.md)、[`../roadmap/exp2_stackcube_bc_ablation.md`](../roadmap/exp2_stackcube_bc_ablation.md) |

![exp2 FetchPush](../assets/exp2/fig_exp2.png)

![exp2 StackCube 弱老師](../assets/maniskill-stackcube/fig_sparse_weak_3m.png)

## exp3：自適應的老師執行比例

| 項目 | 內容 |
|---|---|
| 問題 | 老師比例隨學生進步自動下降，能不能學得一樣快、但用更少的老師步數？ |
| 任務／設定 | FetchPush，54% 老師（20 組）和 18% 老師（13 組），5 seeds × 500k 步 |
| 狀態 | ✅ 完成 |
| 主要結果 | EMA 排程（E1：p = 0.6·(1−EMA)）兩種老師下都最好：54% 老師時和 Random 60% 一樣快（到 90%：183k vs 183k），老師總步數只有約四分之一（72k vs 300k）。AEG 比 EMA 慢。 |
| 詳細 | [`../assets/exp3/medium/summary.md`](../assets/exp3/medium/summary.md)、[`../assets/exp3/weak/summary.md`](../assets/exp3/weak/summary.md)、[`../roadmap/exp3_adaptive.md`](../roadmap/exp3_adaptive.md) |

![exp3](../assets/exp3/medium/fig_curves.png)

## exp4：IBRL / RLPD / E1 比較

| 項目 | 內容 |
|---|---|
| 問題 | E1（EMA 老師排程）能不能用比 IBRL 少很多的老師步數，學得一樣好？IBRL 為什麼強？ |
| 任務／設定 | ManiSkill3 StackCube（TD3，256 envs，3 seeds × 3M）、FetchPush（3 seeds × 500k）、PokeCube（只跑到 seed 0 的 2.75M） |
| 狀態 | 🔄 C2、C3、C5、C6 完成；C1、C4 暫停；C6-b（PokeCube）使用者停止 |
| 主要結果 | IBRL 強的原因是 **TD target 的 bootstrap**（TD target 也可以用老師的動作），不是選誰執行。StackCube 弱老師（C5）：Live Q-filter BC 0.944、E1 0.922、IBRL soft 0.902，E1 沒有贏。老師一次示範 2–3 步（C6）沒有比 1 步好。PokeCube（seed 0，2.75M）：只有 IBRL 學會（0.63），E1 和 Live BC 的 critic 塌到 Q≈0。 |
| 詳細 | [`../roadmap/roadmap_ibrl_compare.md`](../roadmap/roadmap_ibrl_compare.md)、[`../roadmap/roadmap_ibrl_compare_harder.md`](../roadmap/roadmap_ibrl_compare_harder.md)、[`../assets/ibrl_compare/`](../assets/ibrl_compare/) |

子實驗：

| 子實驗 | 內容 | 狀態 | 成果 |
|---|---|---|---|
| Part B | FetchPush，54% 老師：E1 vs IBRL hard／soft | ✅ | [`fetchpush/summary.md`](../assets/ibrl_compare/fetchpush/summary.md) |
| C1 | PickAndPlace | ⏸️ 尚未完成 | [`pickandplace_partial/partial.md`](../assets/ibrl_compare/pickandplace_partial/partial.md) |
| C2 | FetchPush 弱老師 | ✅ | [`fetchpush_weak/summary.md`](../assets/ibrl_compare/fetchpush_weak/summary.md) |
| C3 | FetchPush 相同老師詢問預算 | ✅ | [`fetchpush_c3/summary.md`](../assets/ibrl_compare/fetchpush_c3/summary.md) |
| C4 | 段落執行（老師一次執行 10 步或混合長度） | ⏸️ 尚未完成（程式和 StackCube smoke 完成） | — |
| C5 | StackCube 弱老師：IBRL soft vs Live Q-filter BC vs E1 | ✅ | [`stackcube_c5/summary.md`](../assets/ibrl_compare/stackcube_c5/summary.md) |
| C6 | StackCube：老師一次示範 k2、k3、geo2 步 | ✅ | [`stackcube_c6/summary.md`](../assets/ibrl_compare/stackcube_c6/summary.md) |
| C6-b | PokeCube（17.4% 老師） | ⏸️ 使用者停止，只有 seed 0 到 2.75M | [`pokecube_c6b_partial/partial.md`](../assets/ibrl_compare/pokecube_c6b_partial/partial.md) |

![exp4 C5](../assets/ibrl_compare/stackcube_c5/fig_c5.png)

![exp4 C6](../assets/ibrl_compare/stackcube_c6/fig_c6.png)
