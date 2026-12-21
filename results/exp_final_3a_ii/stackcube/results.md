# exp_final_3a_ii results

AUC = mean of all eval success rates; last-5 = mean of the last 5. Seeds 0, 1, 2. SAC = exp6 anchors (teacher-free, seeds 0–2). Teacher alone = local 512-episode check. Task: sparse StackCube (exp6 setting, zero demo, SAC, 3M).

| teacher | teacher alone | arm | done | AUC | AUC per seed | last-5 | last-5 per seed | BC weight (mean / 2–3M) | teacher steps (M) |
|---|---|---|---|---|---|---|---|---|---|
| rl14 | 0.145 | soft LQBC (ours) | 3/3 | 0.768 ± 0.011 | 0.781, 0.762, 0.762 | 0.942 ± 0.010 | 0.953, 0.934, 0.939 | 0.19 / 0.10 | 0.00 |
| rl14 | 0.145 | RL + BC, no Q-filter (w 0.33) | 3/3 | 0.755 ± 0.017 | 0.751, 0.740, 0.773 | 0.915 ± 0.007 | 0.912, 0.909, 0.922 | 0.33 / 0.33 | 0.00 |
| rl14 | 0.145 | hard LQBC | 3/3 | 0.748 ± 0.020 | 0.730, 0.746, 0.769 | 0.936 ± 0.007 | 0.941, 0.928, 0.939 | 0.13 / 0.09 | 0.00 |
| rl14 | 0.145 | JSRL | 3/3 | 0.665 ± 0.037 | 0.637, 0.707, 0.652 | 0.897 ± 0.022 | 0.909, 0.909, 0.872 | — | 0.17 |
| rl14 | 0.145 | SAC (no teacher) | 3/3 | 0.000 ± 0.000 | 0.000, 0.000, 0.000 | 0.000 ± 0.000 | 0.000, 0.000, 0.000 | — | 0.00 |
| rl47 | — | soft LQBC (ours) | 0/3 | — | — | — | — | — | — |
| rl47 | — | RL + BC, no Q-filter (w 0.33) | 0/3 | — | — | — | — | — | — |
| rl47 | — | hard LQBC | 0/3 | — | — | — | — | — | — |
| rl47 | — | JSRL | 0/3 | — | — | — | — | — | — |
| rl47 | — | SAC (no teacher) | 3/3 | 0.000 ± 0.000 | 0.000, 0.000, 0.000 | 0.000 ± 0.000 | 0.000, 0.000, 0.000 | — | 0.00 |

## Pre-registered judgement (roadmap §6: mean paired diff ≥ 0.03 and ≥ 2 of 3 seeds same direction)

| teacher | soft LQBC vs | AUC | last-5 |
|---|---|---|---|
| rl14 | SAC (no teacher) | **win** (+0.768) | **win** (+0.942) |
| rl14 | JSRL | **win** (+0.103) | **win** (+0.045) |
| rl14 | RL + BC, no Q-filter (w 0.33) | tie (+0.014) | tie (+0.028) |
| rl14 | hard LQBC | tie (+0.020) | tie (+0.006) |
| rl47 | SAC (no teacher) | pending | pending |
| rl47 | JSRL | pending | pending |
| rl47 | RL + BC, no Q-filter (w 0.33) | pending | pending |
| rl47 | hard LQBC | pending | pending |

| 假設 | 判定 | 根據 |
|---|---|---|
| H1：兩位老師下 soft LQBC 都勝過 SAC（AUC） | pending | rl14: win; rl47: pending |
| H2：兩位老師下 soft LQBC 都沒被 JSRL / RL+BC / hard LQBC 打敗（AUC 和 last-5） | pending | rl14: 未被打敗; rl47: 未被打敗 |
| H3：(soft − RL+BC) AUC 差，rl14 比 rl47 大 ≥ 0.03 | pending | — |

## 2×2：老師種類 × 強度（AUC，描述性，不判定）

| arm | n75 | n200 | rl14 | rl47 |
|---|---|---|---|---|
| soft LQBC (ours) | 0.695 ± 0.030 (n=3) | 0.730 ± 0.030 (n=3) | 0.768 ± 0.011 (n=3) | — (n=0) |
| RL + BC, no Q-filter (w 0.33) | 0.672 ± 0.023 (n=3) | 0.752 ± 0.049 (n=3) | 0.755 ± 0.017 (n=3) | — (n=0) |
| hard LQBC | 0.381 ± 0.345 (n=3) | 0.551 ± 0.217 (n=3) | 0.748 ± 0.020 (n=3) | — (n=0) |
| JSRL | 0.756 ± 0.041 (n=3) | 0.809 ± 0.031 (n=3) | 0.665 ± 0.037 (n=3) | — (n=0) |
| SAC (no teacher) | 0.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) |

BC 那一側：soft LQBC、RL+BC 取自 exp_final_3b 的 λ₂ = 1；hard LQBC 取自 exp6（其他時間跑）；JSRL n75 = 本實驗 seed 0 + EXP_J1 seed 1–2；SAC 為 exp6 錨點。
