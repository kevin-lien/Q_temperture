# Results

每個實驗一個資料夾 `expN/`，裡面有圖（`fig_*.png`）和 `summary.md`；這份檔案是總表，每個實驗一節：在問什麼、怎麼設定、結果、代表圖。
原始 run 資料（`metrics.jsonl`、checkpoint、log）不進 git，放在 repo 根目錄的 `runs/`。
格式和流程見 [`../AGENTS.md`](../AGENTS.md)。**新的實驗從 exp5 開始。**

| 編號 | 一句話 | 任務 | 狀態 |
|---|---|---|---|
| [exp0](#exp0重現-spred-fetchpush) | 重現 SPReD 論文的 FetchPush 結果 | FetchPush | ✅ |
| [exp1](#exp1固定-demo--q-filter) | 固定 demo ＋ Q-filter 模仿 | FetchPush | ⚠️ 成果沒有收進 repo |
| [exp2](#exp2老師直接執行動作無-demo) | 老師直接執行一部分動作（無 demo） | FetchPush、StackCube | ✅ |
| [exp3](#exp3自適應的老師執行比例) | 老師比例隨學生進步自動下降（EMA） | FetchPush | ✅ |
| [exp4](#exp4ibrl--rlpd--e1-比較) | IBRL / RLPD / Live Q-filter BC / E1 比較 | StackCube、FetchPush、PokeCube | 🔄 部分完成 |
| [EXP_B1](EXP_B1/summary.md) | Dual-Critic IBRL 的學生獨立能力 | StackCube | ✅ |
| [EXP_B2](EXP_B2/summary.md) | TIGER＋IBRL 對 IBRL（含 3 個拆解實驗） | StackCube | ✅ |
| [EXP_X1](exp_x1/partial/summary.md) | 進度加權 Self-BC | StackCube | ⏸️ G4 未過 |
| [EXP_X1.1](exp_x1/weighting/summary.md) | 回升動作計分驗證 | StackCube | ✅ |

---

## exp0：重現 SPReD（FetchPush）

| 項目 | 內容 |
|---|---|
| 問題 | 在公平、事先定好的協定下，能不能重現 SPReD 論文的 FetchPush 圖 1 和表 1？ |
| 任務／設定 | FetchPush，5 個方法 × 5 seeds × 1M 步，每個方法都用 HER |
| 狀態 | ✅ 完成 |
| 主要結果 | 1M 時成功率：SPReD-E 1.000、RLPD 0.952、Q-filter 0.824、TD3 0.240、AWAC-r 0.224；五個都在論文誤差內，排名相同。 |
| 詳細 | [`exp0/summary.md`](exp0/summary.md)、[`exp0/table1.md`](exp0/table1.md)、[`../roadmap/roadmap_fix300_human.md`](../roadmap/roadmap_fix300_human.md) |

![exp0](exp0/fig_fetchpush_styled.png)

## exp1：固定 demo ＋ Q-filter

| 項目 | 內容 |
|---|---|
| 問題 | 學生模仿一份固定的 demo，用 Q 值篩選要模仿哪些動作（只比 $`Q_1`$）。 |
| 任務／設定 | FetchPush，評估題目和 exp0 相同 |
| 狀態 | ⚠️ 成果沒有收進 repo（只在 [`../roadmap/exp2.md`](../roadmap/exp2.md) 被當成比較對象提到） |
| 主要結果 | —（有成果的人請補上 `results/exp1/`） |
| 詳細 | — |

## exp2：老師直接執行動作（無 demo）

| 項目 | 內容 |
|---|---|
| 問題 | 讓線上老師直接執行一部分動作，有沒有幫助？用 Q 來選「誰執行」，有沒有比隨機選好？ |
| 任務／設定 | FetchPush（54% 老師，1M 步，5 seeds）；StackCube 稀疏獎勵（13.9% 弱老師，3M 步，5 seeds） |
| 狀態 | ✅ 完成 |
| 主要結果 | FetchPush：老師執行有很大幫助（Random 50% 曲線平均 0.832，只用學生 0.348）；Q-filter 選人**沒有**比隨機好。StackCube 弱老師：Live Q-filter BC 最好（0.953 ± 0.016），老師完全不執行。 |
| 詳細 | [`exp2/summary.md`](exp2/summary.md)、[`../roadmap/exp2.md`](../roadmap/exp2.md)、[`../roadmap/exp2_stackcube_weak.md`](../roadmap/exp2_stackcube_weak.md)、[`../roadmap/exp2_stackcube_bc_ablation.md`](../roadmap/exp2_stackcube_bc_ablation.md) |

![exp2 FetchPush](exp2/fetchpush/fig_exp2.png)

![exp2 StackCube 弱老師](exp2/stackcube_weak/fig_sparse_weak_3m.png)

## exp3：自適應的老師執行比例

| 項目 | 內容 |
|---|---|
| 問題 | 老師比例隨學生進步自動下降，能不能學得一樣快、但用更少的老師步數？ |
| 任務／設定 | FetchPush，54% 老師（20 組）和 18% 老師（13 組），5 seeds × 500k 步 |
| 狀態 | ✅ 完成 |
| 主要結果 | EMA 排程（E1：p = 0.6·(1−EMA)）兩種老師下都最好：54% 老師時和 Random 60% 一樣快（到 90%：183k vs 183k），老師總步數只有約四分之一（72k vs 300k）。AEG 比 EMA 慢。 |
| 詳細 | [`exp3/summary.md`](exp3/summary.md)、[`exp3/medium/summary.md`](exp3/medium/summary.md)、[`exp3/weak/summary.md`](exp3/weak/summary.md)、[`../roadmap/exp3_adaptive.md`](../roadmap/exp3_adaptive.md) |

![exp3](exp3/medium/fig_curves.png)

## exp4：IBRL / RLPD / E1 比較

| 項目 | 內容 |
|---|---|
| 問題 | E1（EMA 老師排程）能不能用比 IBRL 少很多的老師步數，學得一樣好？IBRL 為什麼強？ |
| 任務／設定 | ManiSkill3 StackCube（TD3，256 envs，3 seeds × 3M）、FetchPush（3 seeds × 500k）、PokeCube（只跑到 seed 0 的 2.75M） |
| 狀態 | 🔄 C2、C3、C5、C6 完成；C1、C4 暫停；C6-b（PokeCube）使用者停止 |
| 主要結果 | IBRL 強的原因是 **TD target 的 bootstrap**（TD target 也可以用老師的動作），不是選誰執行。StackCube 弱老師（C5）：Live Q-filter BC 0.944、E1 0.922、IBRL soft 0.902，E1 沒有贏。老師一次示範 2–3 步（C6）沒有比 1 步好。PokeCube（seed 0，2.75M）：只有 IBRL 學會（0.63），E1 和 Live BC 的 critic 塌到 Q≈0。 |
| 詳細 | [`../roadmap/roadmap_ibrl_compare.md`](../roadmap/roadmap_ibrl_compare.md)、[`../roadmap/roadmap_ibrl_compare_harder.md`](../roadmap/roadmap_ibrl_compare_harder.md)、[`exp4/summary.md`](exp4/summary.md) |

子實驗：

| 子實驗 | 內容 | 狀態 | 成果 |
|---|---|---|---|
| Part B | FetchPush，54% 老師：E1 vs IBRL hard／soft | ✅ | [`fetchpush/summary.md`](exp4/fetchpush/summary.md) |
| C1 | PickAndPlace | ⏸️ 尚未完成 | [`pickandplace_partial/partial.md`](exp4/pickandplace_partial/partial.md) |
| C2 | FetchPush 弱老師 | ✅ | [`fetchpush_weak/summary.md`](exp4/fetchpush_weak/summary.md) |
| C3 | FetchPush 相同老師詢問預算 | ✅ | [`fetchpush_c3/summary.md`](exp4/fetchpush_c3/summary.md) |
| C4 | 段落執行（老師一次執行 10 步或混合長度） | ⏸️ 尚未完成（程式和 StackCube smoke 完成） | — |
| C5 | StackCube 弱老師：IBRL soft vs Live Q-filter BC vs E1 | ✅ | [`stackcube_c5/summary.md`](exp4/stackcube_c5/summary.md) |
| C6 | StackCube：老師一次示範 k2、k3、geo2 步 | ✅ | [`stackcube_c6/summary.md`](exp4/stackcube_c6/summary.md) |
| C6-b | PokeCube（17.4% 老師） | ⏸️ 使用者停止，只有 seed 0 到 2.75M | [`pokecube_c6b_partial/partial.md`](exp4/pokecube_c6b_partial/partial.md) |

![exp4 C5](exp4/stackcube_c5/fig_c5.png)

![exp4 C6](exp4/stackcube_c6/fig_c6.png)

## EXP_B1：Dual-Critic IBRL

| 項目 | 內容 |
|---|---|
| 問題 | 逐步增加學生獨立 critic 的權重能否加快學習？ |
| 任務／設定 | StackCube sparse，200 demos，45.9% 老師，3 組 × 3 seeds × 1M |
| 狀態 | ✅ 2026-12-13 |
| 主要結果 | 3 seeds 終測成功率 hard、shadow 均為 0.9251 ± 0.0030，dual 為 0.8411 ± 0.0181。dual 的 AUC 配對差為 −0.0473 ± 0.0136，三項假設均未成立。 |
| 詳細 | [摘要](EXP_B1/summary.md)、[計畫](../roadmap/EXP_B1_dual_critic.md) |

![EXP_B1](EXP_B1/fig_EXP_B1.png)

## EXP_B2：TIGER＋IBRL 對 IBRL

| 項目 | 內容 |
|---|---|
| 問題 | TIGER 能否讓 IBRL 在 StackCube 學得更快，而且最終成功率不變差？ |
| 任務／設定 | StackCube sparse，200 demos，flow BC 老師（一次一個動作 0.62），5 組 × 3 seeds × 1M；另有 IBRL soft 的 3 個拆解實驗 × 3 seeds |
| 狀態 | ✅ 2026-12-15 |
| 主要結果 | TIGER 加速成立：soft 的 AUC 0–1M 0.837 ± 0.009 vs IBRL 0.766 ± 0.027，S50 少 50%；最終都約 0.96–0.97（n=3）。增益主要來自線上引導，預訓練只多一點。但 IBRL 的 RL 寬度改成 256 就有 0.850 ± 0.003，和 TIGER 一樣快；soft 選擇實際上接近 50/50 隨機。 |
| 詳細 | [摘要](EXP_B2/summary.md)、[計畫](../roadmap/EXP_B2_tiger_vs_ibrl.md) |

![EXP_B2](EXP_B2/fig_EXP_B2.png)

## EXP_X1：進度加權 Self-BC（尚未完成／NOT FINISHED）

| 項目 | 內容 |
|---|---|
| 問題 | 示範學到的五步進度能否篩出值得模仿的線上動作？ |
| 任務／設定 | StackCube sparse，200 demos，兩批老師 rollout 各 1,024 回合 |
| 狀態 | ⏸️ 2026-12-13，X3 停止，未進入 smoke 或正式訓練 |
| 主要結果 | G1–G3 通過。G4 成功回合平均權重 0.25765，低於失敗的 0.26898。兩批採集速度 7,718 與 7,315 SPS。 |
| 詳細 | [診斷報告](exp_x1/partial/summary.md)、[計畫](../roadmap/exp_x1_progress_self_bc.md) |

![EXP_X1 尚未完成](exp_x1/partial/fig_g4.png)

## EXP_X1.1：回升動作的模仿權重

| 項目 | 內容 |
|---|---|
| 問題 | 重複回到先前進度時，降低給分能否區分成功與失敗？ |
| 任務／設定 | StackCube，凍結老師，3 個新 seeds 共 3,072 回合，離線比較三種權重 |
| 狀態 | ✅ 2026-12-13 選樣驗證完成，未訓練學生 |
| 主要結果 | 成功減失敗分數差由 −0.00155 ± 0.00353 變為 +0.05675 ± 0.00351（回升給四分之一，n=3）。 |
| 詳細 | [報告](exp_x1/weighting/summary.md)、[計畫](../roadmap/exp_x1_1_weighting.md) |

![EXP_X1.1](exp_x1/weighting/fig_weights.png)
