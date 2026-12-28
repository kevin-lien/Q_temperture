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
| [EXP_B3](EXP_B3/partial/summary.md) | Q2RL 對 IBRL | StackCube | ⏸️ 3 / 6 個 run |
| [EXP_B4](EXP_B4/partial/summary.md) | 弱老師 0.35、100 demos 下 7 種方法 | StackCube | ⏸️ seed 0 |
| [EXP_B5](EXP_B5/partial/summary.md) | 很爛的老師 0.09、50 demos ＋ Explore；B5-2 MLP 老師 | StackCube | ⏸️ seed 0（B5-2 ✅） |
| [EXP_B6](EXP_B6/partial/summary.md) | 學生沒有 demo、只能查詢 25% / 50% 老師 | StackCube | 🔄 學習器試驗 |
| [EXP_B7](EXP_B7/summary.md) | demo 很少（10–50 條）：同一批 demo 訓練 MLP 老師、也放進 replay | StackCube | ✅ 2026-12-16 |
| [EXP_X1](exp_x1/partial/summary.md) | 進度加權 Self-BC | StackCube | ⏸️ G4 未過 |
| [EXP_X1.1](exp_x1/weighting/summary.md) | 回升動作計分驗證 | StackCube | ✅ |
| [exp6](#exp6sac-下的-hard--soft-live-q-filter-bc) | SAC 下的 Hard / Soft Live Q-filter BC 與 Accept Rate 分析 | StackCube | ✅ |
| [exp_001](#exp_001sac-骨幹下-soft--hard-lqbc-對-e1jsrltgrl) | 統一 SAC 骨幹：Soft/Hard LQBC 對 E1、JSRL、TGRL（n75 / n50） | StackCube | ✅ |
| [exp_002](#exp_002peginsertionside-v1-統一-sac-黑盒老師比較) | 統一 SAC 骨幹：Soft/Hard LQBC 對 E1、JSRL、TGRL（peg_bc25） | PegInsertionSide | ✅ |
| [EXP_M1-c](EXP_M1/td3_19pct/summary.md) | AntMaze 換成 RL（TD3）老師：只查詢老師的方法變好、讓老師執行的方法崩潰 | AntMaze-UMaze | ✅ 2026-12-20 |
| [exp_ibrl](exp_ibrl/summary.md) | IBRL soft 做進同一個 SAC 骨幹，放進第 19 頁 Results 表的六個設定 | StackCube、PegInsertionSide、AntMaze-UMaze | ✅ 2026-12-23 |
| [exp_prefill_2](exp_prefill/peg_rl/summary.md) | PegInsertion RL 19%：前 100K 步老師預填 + Soft Q-BC，追平 const BC、贏 Soft Q-BC 與 JSRL | PegInsertionSide | ✅ 2026-12-23 |
| [exp_teacher_robust](exp_teacher_robust/summary.md) | 老師動作被打斷後的保留率：操作任務上 BC 老師比 RL 老師脆弱得多，AntMaze 沒有差別 | StackCube、PegInsertionSide、AntMaze-UMaze | ✅ 2026-12-26 |
| [exp_prefill_4](exp_prefill/antmaze/summary.md) | AntMaze RL 23% + BC 19%：前 100K 步老師預填 + Soft Q-BC，BC 老師追平 const BC、RL 老師反而下降，兩者都贏 JSRL | AntMaze-UMaze | ✅ 2026-12-23 |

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

## EXP_B3：Q2RL 對 IBRL（尚未完成／NOT FINISHED）

| 項目 | 內容 |
|---|---|
| 問題 | Q2RL 是否比 IBRL 起步好、更快達到 BC 的水準？ |
| 任務／設定 | StackCube，200 demos，共用 BC-RNN-GMM 老師 0.32，2 組 × 3 seeds × 1M，16 envs |
| 狀態 | ⏸️ 2026-12-15 10:34 暫停，3 / 6 個 run 完成 |
| 主要結果 | Q2RL 第 0 步 0.16–0.27（IBRL 約 0），但 100K 時 0.42–0.53 低於 IBRL 的 0.62–0.67；1M 部署 0.55（n=1）vs IBRL 0.905 ± 0.007（n=2）。Q2RL 的 gate 偏向老師，學生單獨 0.83。H1、H2、H4 不成立（初步）。 |
| 詳細 | [摘要](EXP_B3/partial/summary.md)、[計畫](../roadmap/EXP_B3_q2rl_vs_ibrl.md) |

![EXP_B3 尚未完成](EXP_B3/partial/fig_success.png)

## EXP_B4：弱老師 0.35、100 demos（尚未完成／NOT FINISHED）

| 項目 | 內容 |
|---|---|
| 問題 | 老師只有 30–50% 時，IBRL soft、TIGER、隨機選擇、E1、LQBC 誰比較好？ |
| 任務／設定 | StackCube，flow BC 老師 0.35，replay 100 條 demo，寬度 256、UTD 0.5，7 組 × 1M（只跑 seed 0） |
| 狀態 | ⏸️ 2026-12-15 14:18 暫停，7 / 21 個 run 完成；插隊 67（不放 demo）完成 |
| 主要結果 | 7 組學生 AUC 0.79–0.85、最後都 0.95–0.99，沒有差別；Q soft 的 p(老師) 約 85% 落在 0.4–0.6。E1 0.844，老師只執行 A 的 24%。replay 不放 demo 時 IBRL soft 1M 只有 0.03。 |
| 詳細 | [摘要](EXP_B4/partial/summary.md)、[計畫](../roadmap/EXP_B4_weak_teacher.md) |

![EXP_B4 尚未完成](EXP_B4/partial/fig_EXP_B4.png)

## EXP_B5：很爛的老師 0.09、50 demos ＋ Explore（尚未完成／NOT FINISHED）

| 項目 | 內容 |
|---|---|
| 問題 | 老師約 0.1 時哪種方法最好？在老師附近探索（Explore）有沒有幫助？ |
| 任務／設定 | StackCube，flow BC 老師 0.09，replay 50 條 demo，10 組 × 1M（A–G 只跑 seed 0；H、I、J 沒跑） |
| 狀態 | ⏸️ 2026-12-15 16:49 暫停，7 / 30 個 run 完成 |
| 主要結果 | 7 組學生 AUC 0.70–0.77（E1 0.773 最高、LQBC 0.702 最低），最後都 0.95–0.98，n=1；Explore 沒有結果。子實驗 B5-2：老師換成 MLP BC 0.50，AUC 0.839 vs flow 0.846 ± 0.013，沒有差別。 |
| 詳細 | [摘要](EXP_B5/partial/summary.md)、[B5-2 摘要](EXP_B5/mlp_teacher/summary.md)、[計畫](../roadmap/EXP_B5_explore.md) |

![EXP_B5 尚未完成](EXP_B5/partial/fig_EXP_B5.png)

## EXP_B6：學生沒有 demo、只能查詢爛老師（尚未完成／NOT FINISHED）

| 項目 | 內容 |
|---|---|
| 問題 | 沒有 demo、只有 25% / 50% 的 BC 老師時，後期拋棄老師的 E1 是否比 IBRL 好？ |
| 任務／設定 | StackCube，同一次 flow BC 訓練的快照 p50 0.535、p25 0.291，replay 一開始是空的；學習器試驗 4 個 run，之後 6 組 × 2 老師 × 3 seeds × 1M |
| 狀態 | 🔄 2026-12-15 學習器試驗中，正式還沒開始 |
| 主要結果 | BC 老師 25% 的步驟換成隨機動作就 0 成功。試驗（p50，seed 0）：E1 625K 時學生 0.68，超過老師，老師執行比例降到 0.19；IBRL soft 525K 時仍 0–0.03。 |
| 詳細 | [摘要](EXP_B6/partial/summary.md)、[計畫](../roadmap/EXP_B6_no_demo.md) |

![EXP_B6 尚未完成](EXP_B6/partial/fig_EXP_B6.png)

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

## exp6：SAC 下的 Hard / Soft Live Q-filter BC

| 項目 | 內容 |
|---|---|
| 問題 | 在 SAC、零預載 demo、稀疏獎勵 `StackCube-v1` 上，橫跨 5 位 BC 老師（6.6%–48.8%），Hard / Soft Live Q-filter BC 效能與 BC Accept Rate 動態如何變化？ |
| 任務／設定 | ManiSkill3 `StackCube-v1` sparse，SAC（$\gamma=0.99$、`backup_entropy=False`、`log_std_max=-1.6`），5 老師 × 4 seeds × 3M 步，共 44 runs（`T=0.3`、`lambda2=1.0`） |
| 狀態 | ✅ 2026-12-17 完成（44/44 runs） |
| 主要結果 | `soft_lqbc`（`T=0.3`）在 5/5 老師的 AUC（`+0.172` 至 `+0.320`）與最終成功率（`+0.048` 至 `+0.677`）全面勝過 `lqbc`，19/20 runs 成功收斂（`n75..n200` 達 `0.925–0.935`，連 `n50` 6.6% 老師也達 `0.687 ± 0.425`；`sac` 為 `0.000`）。後期 hard accept rate 收斂至 `0.11–0.15` 且未隨老師強度遞增（Spearman $\rho = -1.00$）。 |
| 詳細 | [`exp6/summary.md`](exp6/summary.md)、[`exp6/results.md`](exp6/results.md)、[`../roadmap/exp6_sac_lqbc.md`](../roadmap/exp6_sac_lqbc.md) |

![exp6](exp6/fig_exp6_overview.png)

## exp_001：SAC 骨幹下 Soft / Hard LQBC 對 E1、JSRL、TGRL

| 項目 | 內容 |
|---|---|
| 問題 | 在 exp6 的同一設定（SAC、零 demo、稀疏 `StackCube-v1`、n75 15.0% 弱老師）下，只查詢老師、不讓老師執行的 `soft_lqbc` / `lqbc`，能不能打平或勝過讓老師執行的 `e1`、`jsrl`，以及全域權重的 `tgrl`？ |
| 任務／設定 | ManiSkill3 `StackCube-v1` sparse，SAC（$\gamma=0.99$），n75（15.0%）與 n50（6.6%）老師，3M 步 × 4 seeds；每個老師新跑 `e1`、`jsrl`、`tgrl` 12 runs，`soft_lqbc`、`lqbc`、`sac` 沿用 exp6 |
| 狀態 | ✅ 2026-12-18 完成（n75、n50 各 12/12 新 runs） |
| 主要結果 | **n75**：`jsrl` 最強：AUC `0.754 ± 0.017`、last-5 `0.945 ± 0.015`，4/4 學會，只用 0.33M 老師步；`soft_lqbc` AUC `0.689 ± 0.048`（輸 `jsrl` 0.065，3/4 seeds）、last-5 `0.930 ± 0.016`（平手），但每步都查詢老師（3.00M 次）。`soft_lqbc` 明顯勝過 `e1`（AUC `0.100`、1/4 學會）和 `tgrl`（AUC `0.195`、2/4 學會）。**n50**：差距擴大，`jsrl` AUC `0.664 ± 0.069`（4/4 學會、0.39M 老師步）vs `soft_lqbc` `0.324 ± 0.220`（3/4）；`e1`、`tgrl` 0/4。 |
| 詳細 | [`exp_001/summary.md`](exp_001/summary.md)、[`exp_001/results.md`](exp_001/results.md)、[`../roadmap/exp_001_sac_baselines.md`](../roadmap/exp_001_sac_baselines.md) |

![exp_001](exp_001/fig_exp_001.png)

## exp_002：PegInsertionSide-v1 統一 SAC 黑盒老師比較

| 項目 | 內容 |
|---|---|
| 問題 | 在 8 維關節控制、$H=100$ 的稀疏獎勵 `PegInsertionSide-v1`（`peg_bc25` 26.4%）上，統一 SAC 骨幹下的 `soft_lqbc`、`lqbc`、`e1`、`jsrl`、`tgrl` 表現如何？ |
| 任務／設定 | ManiSkill3 `PegInsertionSide-v1` sparse（`pd_joint_delta_pos`），SAC（$\gamma=0.99$、`log_std_max=-1.6`），5 組 × 4 seeds × 4M 步（共 20 runs） |
| 狀態 | ✅ 2026-12-18 完成（20/20 runs） |
| 主要結果 | `jsrl` AUC 最高（`0.664 ± 0.033`，last-5 `0.952 ± 0.022`，4/4 學會，0.44M 老師步）；`soft_lqbc` 以 **0% 老師執行**拿下 4/4 穩定收斂與最低 SD（AUC `0.525 ± 0.067`、last-5 **`0.957 ± 0.007`**），打平 `e1`（AUC `0.496`、last-5 `0.961`、0.81M 老師步）並大幅勝過 `lqbc`（AUC `0.271`、last-5 `0.741`、3/4）與 `tgrl`（`0.000`、0/4）。 |
| 詳細 | [`exp_002/summary.md`](exp_002/summary.md)、[`exp_002/results.md`](exp_002/results.md)、[`../roadmap/exp_002_peginsertionside.md`](../roadmap/exp_002_peginsertionside.md) |

![exp_002](exp_002/fig_exp_002.png)

## exp_002（td3_25pct）：PegInsertionSide-v1 換成 RL（TD3）老師

| 項目 | 內容 |
|---|---|
| 問題 | 同一任務、強度相近的老師下，只把老師從 BC（`peg_bc25` 26.4%）換成 RL（TD3 22.1%），5 種方法的排序會不會改變？特別是 `soft_lqbc` vs `jsrl` |
| 任務／設定 | ManiSkill3 `PegInsertionSide-v1` sparse（`pd_joint_delta_pos`），SAC，零 demo，老師 `peg_td3_25pct`（TD3＋dense 獎勵早停，22.1% end／25.0% once），5 組 × 4 seeds × 4M 步；另加純 `sac` 4 seeds（不用老師，BC 版與本版共用） |
| 狀態 | ✅ 2026-12-19 完成（20/20 runs＋`sac` 4/4） |
| 主要結果 | **排序翻轉**：`soft_lqbc` AUC `0.660 ± 0.019` 勝 `jsrl` `0.585 ± 0.010`（同 seed 配對 +0.076，4/4；BC 版是 `jsrl` 勝 0.139），最終成功率兩者相當（`0.959` vs `0.957`）。換成 RL 老師後 `soft_lqbc`、`lqbc`、`e1` 的 AUC 上升 0.14–0.27，只有 `jsrl` 下降 0.079；`soft_lqbc` 與 `e1`（`0.651`）相當，但老師執行 0 步 vs 0.49M 步。純 `sac` 0/4。與 StackCube（exp_001 n75 vs 18pctRL）的翻轉方向一致。 |
| 詳細 | [`exp_002/td3_25pct/summary.md`](exp_002/td3_25pct/summary.md)、[`exp_002/td3_25pct/results.md`](exp_002/td3_25pct/results.md)、[`../roadmap/exp_002_td3_teacher.md`](../roadmap/exp_002_td3_teacher.md) |

![exp_002 td3_25pct](exp_002/td3_25pct/fig_exp_002.png)

## EXP_M1-c：AntMaze-UMaze 換成 RL（TD3）老師

| 項目 | 內容 |
|---|---|
| 問題 | 同一任務、強度相近的老師下，只把老師從 BC（n100 19.1%）換成 RL（TD3 22.5%），排序會不會改變？特別是 `soft_lqbc` vs `jsrl`（H1）、`soft_lqbc` vs `const_bc`（H2） |
| 任務／設定 | D4RL AntMaze-UMaze sparse，SAC，零 demo，老師 `antmaze-umaze_td3_19pct`（TD3＋dense `geodesic_progress` 獎勵早停，22.5% end／28.1% once），6 組 × 3 seeds × 2M 步；純 `sac` 沿用 EXP_M1 |
| 狀態 | ✅ 2026-12-20 完成（18/18 runs，3080 Ti server） |
| 主要結果 | **H1 成立**：`soft_lqbc` AUC `0.629 ± 0.023` 勝 `jsrl` `0.042 ± 0.019`（+0.587，3/3；BC 老師時 +0.116 不分勝負）。換成 RL 老師後只查詢老師的 `const_bc`／`soft_lqbc`／`lqbc` AUC 上升 0.06／0.16／0.56（3/3 成功啟動，last-5 0.69–0.73，老師 0.225），讓老師執行的 `jsrl`／`e1` 下降 0.31／0.25（0/3）。**H2 不成立**：`const_bc` `0.662 ± 0.016` 仍略勝 `soft_lqbc`（−0.033，0/3；last-5 相同），差距比 BC 老師時（−0.133）縮小。 |
| 詳細 | [`EXP_M1/td3_19pct/summary.md`](EXP_M1/td3_19pct/summary.md)、[`EXP_M1/td3_19pct/results.md`](EXP_M1/td3_19pct/results.md)、[`../roadmap/EXP_M1_td3_teacher.md`](../roadmap/EXP_M1_td3_teacher.md) |

![EXP_M1-c](EXP_M1/td3_19pct/fig_EXP_M1c.png)

## EXP_B7：demo 很少時，IBRL soft 被幾乎 0 成功的老師拖垮，E1、LQBC 不會

| 項目 | 內容 |
|---|---|
| 問題 | 同一批 N 條 demo 訓練 BC 老師、也放進 replay（IBRL 論文的設定），N 很少時 IBRL 是否學不起來、E1／LQBC 仍學得起來？ |
| 任務／設定 | StackCube，MLP BC 老師（IBRL 配方），N = 10、20、25、50，IBRL soft／E1／LQBC × 3 seeds × 1M；N = 25 另加純 TD3 對照和 exp5 學習器版本 |
| 狀態 | ✅ 2026-12-16 08:20（48 個 run） |
| 主要結果 | N = 25（老師 0.004）：學生 AUC IBRL soft 0.05 ± 0.08（3 個 seed 有 2 個 1M 時 0.00），E1 0.31 ± 0.03、LQBC 0.38 ± 0.03（都學到 0.90 以上），但純 TD3 也有 0.31 ± 0.11：我們的方法不被爛老師拖累，沒有比不用老師更好。N ≤ 20 大家都學不起來，N = 50（老師 0.06）大家都學得起來。 |
| 詳細 | [摘要](EXP_B7/summary.md)、[計畫](../roadmap/EXP_B7_few_demo.md) |

![EXP_B7](EXP_B7/fig_auc_vs_n.png)

## exp_ibrl：IBRL soft（SAC 骨幹）對 Results 表的六個設定

| 項目 | 內容 |
|---|---|
| 問題 | 表格的 RL + const BC / Soft Q-filter / JSRL / SAC 都在同一個 SAC 骨幹上；IBRL soft（每步 σ(ΔQ/0.2) 選老師執行，TD target 也依同樣 soft 規則從老師動作 bootstrap）放進同樣的六個設定會排在哪裡？ |
| 任務／設定 | 表格原本的六個設定：StackCube rl14 / n75（3M）、PegInsertionSide peg_rl22 / peg_bc25（4M）、AntMaze-UMaze td3_19pct / n100（2M），同老師、同旗標、同評估排程，seeds 0–2 |
| 狀態 | ✅ 2026-12-23 完成（18/18 runs，RunPod A100） |
| 主要結果 | IBRL soft 平均 AUC **0.195**，對 const BC 0.647、Soft Q-filter 0.627、JSRL 0.511。只有 Peg RL 老師那格打平（0.633 ± 0.018）；StackCube BC 與 AntMaze RL 三個 seed 全 0。沒有成功時 ΔQ≈0，soft 規則退化成每步 50% 丟硬幣，弱老師的序列被打斷、學生看不到成功；run 不是早早起步就是整段 0，seed 間兩極。 |
| 詳細 | [`exp_ibrl/summary.md`](exp_ibrl/summary.md)、[`exp_ibrl/results.md`](exp_ibrl/results.md)、[`../roadmap/exp_ibrl.md`](../roadmap/exp_ibrl.md) |

![exp_ibrl](exp_ibrl/fig_exp_ibrl_table.png)

## exp_prefill_1：StackCube-v1（RL 15% + BC 12%）— 100k Teacher Prefill + Soft Q-BC

| 項目 | 內容 |
|---|---|
| 問題 | 先讓老師執行前 `100,000` 步預填進 replay buffer（計入 3M 總步數，之後 0% 老師執行）再跑 Soft Q-BC，在 StackCube 的 RL 15% 與 BC 12% 老師上能否超越 `const BC`、`Soft Q-BC` 與 `JSRL`？ |
| 任務／設定 | ManiSkill3 `StackCube-v1` sparse，RL 15%（`stackcube_18pct.pt`）與 BC 12%（`stackcube_n75.pt`），`--teacher-prefill-steps 100000`，3 seeds × 3M 步（共 6 runs） |
| 狀態 | ✅ 2026-12-23 完成（6/6 runs） |
| 主要結果 | **BC 12%（`n75`）大勝所有基線**：AUC **`0.819 ± 0.012`**、last-5 **`0.935 ± 0.016`**（3/3 達標），超越 `JSRL`（`0.756`，`0.33M` 老師步）、`Soft Q-BC`（`0.695`）與 `const BC`（`0.672`）。**RL 15%（`18pct`）反而退步**：AUC `0.629 ± 0.037`、last-5 `0.876 ± 0.031`（輸 0% exec 的 `Soft Q-BC 0.768` 與 `const BC 0.755`）。 |
| 詳細 | [`exp_prefill/stackcube/summary.md`](exp_prefill/stackcube/summary.md)、[`exp_prefill/stackcube/results.md`](exp_prefill/stackcube/results.md)、[`../roadmap/exp_prefill_1_stackcube.md`](../roadmap/exp_prefill_1_stackcube.md) |

![exp_prefill_1](exp_prefill/stackcube/fig_prefill_stackcube.png)

## exp_prefill_2：PegInsertion RL 19%，100K 老師預填 + Soft Q-BC

| 項目 | 內容 |
|---|---|
| 問題 | 先讓老師執行前 100K 步把資料填進 replay，之後 0% 老師執行的 Soft Q-BC，能否超越 const BC（0.700）、Soft Q-BC（0.651）、JSRL（0.586）？ |
| 任務／設定 | PegInsertionSide-v1 sparse，老師 peg_td3_25pct（19%），`--teacher-prefill-steps 100000`，4M 步，seeds 0–2，其餘與表格的 exp_002 / exp_final 設定相同 |
| 狀態 | ✅ 2026-12-23 完成（3/3 runs，RunPod A100） |
| 主要結果 | AUC **0.695 ± 0.025**，last-5 0.958 ± 0.014（三個 seed 都在 1.25M 步達 0.8）。事先定好的標準：對 Soft Q-BC +0.044（3/3）但對 const BC −0.005（1/3）→ 準則 1 不成立；對 JSRL +0.109（3/3，老師步數 0.10M 對 0.28M）→ 準則 2 成立。預填讓 Soft Q-BC 在這格追平 const BC，但沒有超過；缺「預填 + const BC」「預填 + SAC」對照，增益還不能歸因給 Q-filter。 |
| 詳細 | [`exp_prefill/peg_rl/summary.md`](exp_prefill/peg_rl/summary.md)、[`exp_prefill/peg_rl/results.md`](exp_prefill/peg_rl/results.md)、[`../roadmap/exp_prefill_2_peginsertion_rl.md`](../roadmap/exp_prefill_2_peginsertion_rl.md) |

![exp_prefill_2](exp_prefill/peg_rl/fig_prefill_peg_rl.png)

## exp_prefill_4：AntMaze-UMaze RL 23% + BC 19%，100K 老師預填 + Soft Q-BC

| 項目 | 內容 |
|---|---|
| 問題 | 先讓老師執行前 100K 步把資料填進 replay，之後 0% 老師執行的 Soft Q-BC，能否在兩個老師上都超越 const BC（0.662 / 0.601）、Soft Q-BC（0.629 / 0.468）並拉開與 JSRL（0.042 / 0.352）的差距？ |
| 任務／設定 | D4RL AntMaze-UMaze 稀疏獎勵，老師 td3_19pct（23%）與 n100（19%），`--teacher-prefill-steps 100000`，2M 步，UTD 0.5，seeds 0–2，其餘與 EXP_M1 相同 |
| 狀態 | ✅ 2026-12-23 完成（6/6 runs，3080 Ti server GPU 1） |
| 主要結果 | RL 老師 AUC **0.589 ± 0.018**（對 const BC −0.073、Soft Q-BC −0.040，0/3 seed 領先，預填期間不更新讓起步晚了約 0.2M 步）；BC 老師 AUC **0.610 ± 0.011**（對 Soft Q-BC +0.142，3/3；對 const BC +0.010，2/3）。準則 1 兩個老師都不成立；準則 2（贏 JSRL，+0.547 / +0.258，3/3）與準則 3（6/6 last-5 ≥ 0.5）成立。 |
| 詳細 | [`exp_prefill/antmaze/summary.md`](exp_prefill/antmaze/summary.md)、[`exp_prefill/antmaze/results.md`](exp_prefill/antmaze/results.md)、[`../roadmap/exp_prefill_4_antmaze.md`](../roadmap/exp_prefill_4_antmaze.md) |

![exp_prefill_4](exp_prefill/antmaze/fig_prefill_antmaze.png)

## exp_teacher_robust：老師的動作被打斷後還剩多少成功率

| 項目 | 內容 |
|---|---|
| 問題 | BC 老師是不是比強度相近的 RL 老師更怕動作序列被打斷？（檢驗報告 §6 對 Q2 的解釋） |
| 任務／設定 | 主表六位老師，只評估老師：每步 5–50% 換成隨機動作、高斯噪音 0.1、10 步段落隨機；ManiSkill 1024 回合、AntMaze 256 回合 |
| 狀態 | ✅ 2026-12-26 |
| 主要結果 | 每步 10% 隨機時保留率 RL／BC：StackCube 0.33／0.04、PegInsertion 1.54／0.27、AntMaze 0.91／1.10（差距在誤差內）。事先定好的標準判定為部分支持：操作任務成立，AntMaze 不成立。 |
| 詳細 | [`exp_teacher_robust/summary.md`](exp_teacher_robust/summary.md)、[`../roadmap/exp_teacher_robust.md`](../roadmap/exp_teacher_robust.md) |

![exp_teacher_robust](exp_teacher_robust/fig_exp_teacher_robust.png)
