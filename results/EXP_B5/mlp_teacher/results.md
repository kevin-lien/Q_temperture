# EXP_B5_2 results

MLP 老師：`runs/tmp2/maniskill-stackcube/teachers/bc_demos200.pt`（舊 IBRL 配方，本次 512 回合 0.500）；flow 老師 0.619（EXP_B2）。兩邊都是 IBRL soft、寬度 2×256、200 條 demo、UTD 0.5。



| 組 | seeds | 學生 AUC 50K–1M | SR@100K | SR@300K | S50 | S80 | 最後 3 次 | F512 | 最後的老師執行比例 | 老師執行（M） | 老師查詢（M） |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IBRL soft w256, MLP BC teacher (200 demos) | 1 | 0.839 | 0.32 | 0.84 | 150K | 250K | 0.966 | 0.969 | 0.48 | 0.487 | 1.000 |
| IBRL soft w256, flow BC teacher (EXP_B2 ablation) | 3 | 0.846 ± 0.013 | 0.29 ± 0.09 | 0.86 ± 0.02 | 175K / 150K / 175K | 225K / 275K / 225K | 0.971 ± 0.009 | 0.972 ± 0.023 | 0.49 ± 0.00 | — | — |

每個 seed：

| 組 | seed | 狀態 | 已跑 | AUC | SR100K | SR300K | S50 | S80 | last3 | F512 | teacher_frac_last | teacher_exec_M | teacher_queries_M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IBRL soft w256, MLP BC teacher (200 demos) | 0 | completed | 1000K | 0.839 | 0.320 | 0.836 | 150K | 250K | 0.966 | 0.969 | 0.483 | 0.487 | 1.000 |
| IBRL soft w256, flow BC teacher (EXP_B2 ablation) | 0 | completed | 1000K | 0.860 | 0.297 | 0.883 | 175K | 225K | 0.979 | 0.982 | 0.489 | — | — |
| IBRL soft w256, flow BC teacher (EXP_B2 ablation) | 1 | completed | 1000K | 0.841 | 0.375 | 0.844 | 150K | 275K | 0.974 | 0.988 | 0.493 | — | — |
| IBRL soft w256, flow BC teacher (EXP_B2 ablation) | 2 | completed | 1000K | 0.836 | 0.203 | 0.852 | 175K | 225K | 0.961 | 0.945 | 0.488 | — | — |

![EXP_B5_2](fig_EXP_B5_2.png)
