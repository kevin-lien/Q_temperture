# exp_final_3b results

Task: sparse PegInsertionSide (exp_002 setting, zero demo, SAC, 4M). AUC = mean of all eval success rates; last-5 = mean of the last 5. Seeds 0, 1, 2. RL + BC = const_bc (weight 0.33 at every state). Teacher alone = local 512-episode check: peg_bc25 0.242, peg_bc50 0.434.

| teacher | arm | λ₂ | done | AUC | AUC per seed | last-5 | last-5 per seed | BC weight (mean / 2–3M) |
|---|---|---|---|---|---|---|---|---|
| peg_bc25 | soft LQBC (ours) | 0.1 | 3/3 | 0.349 ± 0.218 | 0.097, 0.471, 0.480 | 0.815 ± 0.187 | 0.602, 0.889, 0.953 | 0.29 / 0.29 |
| peg_bc25 | soft LQBC (ours) | 0.3 | 2/3 | 0.438 ± 0.090 | 0.375, 0.502 | 0.941 ± 0.008 | 0.936, 0.947 | 0.28 / 0.31 |
| peg_bc25 | soft LQBC (ours) | 1 | 2/3 | 0.549 ± 0.047 | 0.582, 0.516 | 0.939 ± 0.015 | 0.950, 0.928 | 0.30 / 0.37 |
| peg_bc25 | soft LQBC (ours) | 3 | 2/3 | 0.526 ± 0.016 | 0.537, 0.515 | 0.954 ± 0.001 | 0.953, 0.955 | 0.28 / 0.35 |
| peg_bc25 | soft LQBC (ours) | 10 | 2/3 | 0.492 ± 0.017 | 0.480, 0.503 | 0.955 ± 0.014 | 0.945, 0.966 | 0.28 / 0.33 |
| peg_bc25 | RL + BC, no Q-filter (w 0.33) | 0.1 | 3/3 | 0.223 ± 0.206 | 0.450, 0.168, 0.050 | 0.765 ± 0.288 | 0.927, 0.936, 0.433 | 0.33 / 0.33 |
| peg_bc25 | RL + BC, no Q-filter (w 0.33) | 0.3 | 2/3 | 0.388 ± 0.069 | 0.340, 0.437 | 0.889 ± 0.062 | 0.845, 0.933 | 0.33 / 0.33 |
| peg_bc25 | RL + BC, no Q-filter (w 0.33) | 1 | 2/3 | 0.495 ± 0.072 | 0.545, 0.444 | 0.949 ± 0.028 | 0.969, 0.930 | 0.33 / 0.33 |
| peg_bc25 | RL + BC, no Q-filter (w 0.33) | 3 | 2/3 | 0.523 ± 0.054 | 0.485, 0.561 | 0.922 ± 0.015 | 0.911, 0.933 | 0.33 / 0.33 |
| peg_bc25 | RL + BC, no Q-filter (w 0.33) | 10 | 2/3 | 0.444 ± 0.002 | 0.445, 0.443 | 0.905 ± 0.001 | 0.906, 0.905 | 0.33 / 0.33 |
| peg_bc25 | soft weights shuffled in batch | 1 | 0/3 | — | — | — | — | — |
| peg_bc50 | soft LQBC (ours) | 0.1 | 2/3 | 0.415 ± 0.019 | 0.401, 0.428 | 0.906 ± 0.046 | 0.873, 0.939 | 0.29 / 0.31 |
| peg_bc50 | soft LQBC (ours) | 0.3 | 2/3 | 0.575 ± 0.049 | 0.609, 0.540 | 0.943 ± 0.012 | 0.934, 0.952 | 0.31 / 0.38 |
| peg_bc50 | soft LQBC (ours) | 1 | 2/3 | 0.598 ± 0.009 | 0.592, 0.604 | 0.952 ± 0.010 | 0.959, 0.945 | 0.31 / 0.39 |
| peg_bc50 | soft LQBC (ours) | 3 | 2/3 | 0.594 ± 0.042 | 0.565, 0.624 | 0.978 ± 0.007 | 0.973, 0.983 | 0.30 / 0.38 |
| peg_bc50 | soft LQBC (ours) | 10 | 2/3 | 0.600 ± 0.044 | 0.569, 0.631 | 0.941 ± 0.017 | 0.930, 0.953 | 0.30 / 0.36 |
| peg_bc50 | RL + BC, no Q-filter (w 0.33) | 0.1 | 2/3 | 0.468 ± 0.123 | 0.381, 0.555 | 0.936 ± 0.029 | 0.916, 0.956 | 0.33 / 0.33 |
| peg_bc50 | RL + BC, no Q-filter (w 0.33) | 0.3 | 2/3 | 0.404 ± 0.106 | 0.479, 0.328 | 0.936 ± 0.004 | 0.939, 0.933 | 0.33 / 0.33 |
| peg_bc50 | RL + BC, no Q-filter (w 0.33) | 1 | 2/3 | 0.632 ± 0.053 | 0.594, 0.670 | 0.931 ± 0.042 | 0.902, 0.961 | 0.33 / 0.33 |
| peg_bc50 | RL + BC, no Q-filter (w 0.33) | 3 | 2/3 | 0.628 ± 0.019 | 0.615, 0.642 | 0.934 ± 0.006 | 0.930, 0.938 | 0.33 / 0.33 |
| peg_bc50 | RL + BC, no Q-filter (w 0.33) | 10 | 2/3 | 0.523 ± 0.025 | 0.506, 0.541 | 0.920 ± 0.004 | 0.917, 0.923 | 0.33 / 0.33 |
| peg_bc50 | soft weights shuffled in batch | 1 | 0/3 | — | — | — | — | — |

## Pre-registered judgement (roadmap §6) — PARTIAL: not all 60 runs done

### AUC（主要）

| 量 | soft LQBC | RL + BC (no Q-filter) |
|---|---|---|
| 全距 R（peg_bc25） | 0.199 | 0.301 |
| 全距 R（peg_bc50） | 0.185 | 0.228 |
| 最佳 λ₂（peg_bc25） | 1 | 3 |
| 最佳 λ₂（peg_bc50） | 10 | 1 |
| 換老師損失 L（用另一位老師的最佳 λ 跑 peg_bc25） | 0.057 | 0.029 |
| 換老師損失 L（用另一位老師的最佳 λ 跑 peg_bc50） | 0.002 | 0.004 |
| 共用 λ 損失 C | 0.002 | 0.004 |

### last-5（次要）

| 量 | soft LQBC | RL + BC (no Q-filter) |
|---|---|---|
| 全距 R（peg_bc25） | 0.141 | 0.184 |
| 全距 R（peg_bc50） | 0.072 | 0.016 |
| 最佳 λ₂（peg_bc25） | 10 | 1 |
| 最佳 λ₂（peg_bc50） | 3 | 0.1 |
| 換老師損失 L（用另一位老師的最佳 λ 跑 peg_bc25） | 0.002 | 0.184 |
| 換老師損失 L（用另一位老師的最佳 λ 跑 peg_bc50） | 0.037 | 0.005 |
| 共用 λ 損失 C | 0.002 | 0.005 |

### 判定（部分資料）

| 假設 | 判定 | 根據 |
|---|---|---|
| H1：RL+BC 的最佳 λ 隨老師改變，或換老師損失 ≥ 0.05 | **成立** | 最佳 λ₂ peg_bc25 3、peg_bc50 1；L = peg_bc25 0.029, peg_bc50 0.004 |
| H2：soft 的全距比 RL+BC 小 ≥ 0.05（兩位老師都要） | **部分成立** | peg_bc25: soft 0.199 vs RL+BC 0.301; peg_bc50: soft 0.185 vs RL+BC 0.228 |
| H3：soft 的共用 λ 損失比 RL+BC 小 ≥ 0.03 | **不成立** | soft 0.002 vs RL+BC 0.004 |
| H4：λ₂ 越大 soft 後期權重越小（Spearman ρ ≤ −0.8） | peg_bc25: 不會; peg_bc50: 不會 | peg_bc25 ρ = +0.60; peg_bc50 ρ = +0.30 |

### 逐點：soft LQBC vs RL+BC（AUC；平均差 ≥ 0.03 且 3 個 seed 中至少 2 個同向）

| teacher | λ₂ 0.1 | λ₂ 0.3 | λ₂ 1 | λ₂ 3 | λ₂ 10 |
|---|---|---|---|---|---|
| peg_bc25 | win (+0.127) | pending | pending | pending | pending |
| peg_bc50 | pending | pending | pending | pending | pending |

### shuffled 對照組（λ₂ = 1）：soft LQBC vs 權重打亂（AUC）

| teacher | soft vs shuffled | soft vs RL+BC |
|---|---|---|
| peg_bc25 | pending | pending |
| peg_bc50 | pending | pending |

判讀方式（roadmap 筆記 2）：soft > shuffled → 挑 state 有用；soft ≈ shuffled > RL+BC → 是權重的時間排程；三者差不多 → 只是 BC 本身。
