# exp_final_3a_ii results

AUC = mean of all eval success rates; last-5 = mean of the last 5. Seeds 0, 1, 2. SAC = exp_002 SAC, other machine (teacher-free, seeds 0–2). Teacher alone = local 512-episode check. Task: sparse PegInsertionSide (exp_002 setting, zero demo, SAC, 4M).

| teacher | teacher alone | arm | done | AUC | AUC per seed | last-5 | last-5 per seed | BC weight (mean / 2–3M) | teacher steps (M) |
|---|---|---|---|---|---|---|---|---|---|
| peg_rl22 | 0.186 | soft LQBC (ours) | 3/3 | 0.651 ± 0.019 | 0.673, 0.642, 0.639 | 0.944 ± 0.035 | 0.956, 0.972, 0.905 | 0.26 / 0.29 | 0.00 |
| peg_rl22 | 0.186 | RL + BC, no Q-filter (w 0.33) | 3/3 | 0.700 ± 0.024 | 0.706, 0.673, 0.720 | 0.942 ± 0.006 | 0.947, 0.944, 0.936 | 0.33 / 0.33 | 0.00 |
| peg_rl22 | 0.186 | hard LQBC | 3/3 | 0.553 ± 0.023 | 0.531, 0.578, 0.551 | 0.936 ± 0.043 | 0.889, 0.947, 0.973 | 0.12 / 0.10 | 0.00 |
| peg_rl22 | 0.186 | JSRL | 3/3 | 0.586 ± 0.021 | 0.562, 0.600, 0.597 | 0.930 ± 0.039 | 0.938, 0.887, 0.964 | — | 0.31 |
| peg_rl22 | 0.186 | SAC (no teacher) | 3/3 | 0.000 ± 0.000 | 0.000, 0.000, 0.000 | 0.000 ± 0.000 | 0.000, 0.000, 0.000 | — | 0.00 |
| peg_rl46 | — | soft LQBC (ours) | 0/3 | — | — | — | — | — | — |
| peg_rl46 | — | RL + BC, no Q-filter (w 0.33) | 0/3 | — | — | — | — | — | — |
| peg_rl46 | — | hard LQBC | 0/3 | — | — | — | — | — | — |
| peg_rl46 | — | JSRL | 0/3 | — | — | — | — | — | — |
| peg_rl46 | — | SAC (no teacher) | 3/3 | 0.000 ± 0.000 | 0.000, 0.000, 0.000 | 0.000 ± 0.000 | 0.000, 0.000, 0.000 | — | 0.00 |

## Pre-registered judgement (roadmap §6: mean paired diff ≥ 0.03 and ≥ 2 of 3 seeds same direction)

| teacher | soft LQBC vs | AUC | last-5 |
|---|---|---|---|
| peg_rl22 | SAC (no teacher) | **win** (+0.651) | **win** (+0.944) |
| peg_rl22 | JSRL | **win** (+0.065) | tie (+0.015) |
| peg_rl22 | RL + BC, no Q-filter (w 0.33) | **lose** (-0.049) | tie (+0.002) |
| peg_rl22 | hard LQBC | **win** (+0.098) | tie (+0.008) |
| peg_rl46 | SAC (no teacher) | pending | pending |
| peg_rl46 | JSRL | pending | pending |
| peg_rl46 | RL + BC, no Q-filter (w 0.33) | pending | pending |
| peg_rl46 | hard LQBC | pending | pending |

| 假設 | 判定 | 根據 |
|---|---|---|
| H1：兩位老師下 soft LQBC 都勝過 SAC（AUC） | pending | peg_rl22: win; peg_rl46: pending |
| H2：兩位老師下 soft LQBC 都沒被 JSRL / RL+BC / hard LQBC 打敗（AUC 和 last-5） | pending | peg_rl22: 被打敗; peg_rl46: 未被打敗 |
| H3：(soft − RL+BC) AUC 差，peg_rl22 比 peg_rl46 大 ≥ 0.03 | pending | — |

## 2×2：老師種類 × 強度（AUC，描述性，不判定）

| arm | peg_bc25 | peg_bc50 | peg_rl22 | peg_rl46 |
|---|---|---|---|---|
| soft LQBC (ours) | 0.549 ± 0.047 (n=2) | 0.598 ± 0.009 (n=2) | 0.651 ± 0.019 (n=3) | — (n=0) |
| RL + BC, no Q-filter (w 0.33) | 0.495 ± 0.072 (n=2) | 0.632 ± 0.053 (n=2) | 0.700 ± 0.024 (n=3) | — (n=0) |
| hard LQBC | 0.190 ± 0.174 (n=3) | — (n=0) | 0.553 ± 0.023 (n=3) | — (n=0) |
| JSRL | — (n=0) | — (n=0) | 0.586 ± 0.021 (n=3) | — (n=0) |
| SAC (no teacher) | 0.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) |

BC 那一側：soft LQBC、RL+BC 取自 exp_final_3b 的 λ₂ = 1；hard LQBC 只有 BC-25（exp_002，隊友機器）；JSRL 為本實驗；SAC 為 exp_002（隊友機器）。
