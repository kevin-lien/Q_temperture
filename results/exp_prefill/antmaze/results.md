# exp_prefill antmaze: 100k teacher prefill + Soft Q-BC (D4RL AntMaze-UMaze, 2M steps, RL 23% and BC 19% teachers)

![fig](fig_prefill_antmaze.png)

## RL teacher 23% (TD3 td3_19pct)

| Arm | teacher exec | AUC | last-5 | source |
|---|---|---|---|---|
| RL + const BC (0% exec) | 0 | 0.662 | 0.729 | results/EXP_M1/td3_19pct (EXP_M1-c, n=3) |
| Soft Q-BC (0% exec) | 0 | 0.629 | 0.721 | results/EXP_M1/td3_19pct (EXP_M1-c, n=3) |
| Hard Q-BC | 0 | 0.563 | 0.688 | results/EXP_M1/td3_19pct (EXP_M1-c, n=3) |
| JSRL (teacher exec) | 0.44M | 0.042 | 0.101 | results/EXP_M1/td3_19pct (EXP_M1-c, n=3) |
| E1 | per-step mix | 0.025 | 0.033 | results/EXP_M1/td3_19pct (EXP_M1-c, n=3) |
| SAC | 0 | 0.000 | 0.000 | results/EXP_M1/td3_19pct (EXP_M1-c, n=3) |
| **Prefill-100k + Soft Q-BC (0.1M exec)** | 0.10M | **0.589 ± 0.017** | 0.667 ± 0.034 | this experiment (n=3) |

## BC teacher 19% (n100)

| Arm | teacher exec | AUC | last-5 | source |
|---|---|---|---|---|
| RL + const BC (0% exec) | 0 | 0.601 | 0.801 | results/EXP_M1 (n=3) |
| Soft Q-BC (0% exec) | 0 | 0.468 | 0.688 | results/EXP_M1 (n=3) |
| Hard Q-BC | 0 | 0.000 | 0.000 | results/EXP_M1 (n=3) |
| JSRL (teacher exec) | 0.28M | 0.352 | 0.507 | results/EXP_M1 (n=3) |
| E1 | per-step mix | 0.271 | 0.454 | results/EXP_M1 (n=3) |
| SAC | 0 | 0.000 | 0.000 | results/EXP_M1 (n=3) |
| **Prefill-100k + Soft Q-BC (0.1M exec)** | 0.10M | **0.610 ± 0.011** | 0.781 ± 0.023 | this experiment (n=3) |

## Per seed

| teacher | seed | status | steps | AUC | last-5 | once-5 | first eval ≥ 0.5 | const BC AUC (same seed) | Soft Q-BC AUC (same seed) |
|---|---|---|---|---|---|---|---|---|---|
| RL teacher 23% (TD3 td3_19pct) | 0 | completed | 2.00M | 0.609 | 0.706 | 0.744 | 0.35M | 0.659 | 0.631 |
| RL teacher 23% (TD3 td3_19pct) | 1 | completed | 2.00M | 0.578 | 0.647 | 0.713 | 0.35M | 0.679 | 0.650 |
| RL teacher 23% (TD3 td3_19pct) | 2 | completed | 2.00M | 0.579 | 0.647 | 0.691 | 0.45M | 0.648 | 0.605 |
| BC teacher 19% (n100) | 0 | completed | 2.00M | 0.605 | 0.756 | 0.781 | 0.35M | 0.644 | 0.571 |
| BC teacher 19% (n100) | 1 | completed | 2.00M | 0.623 | 0.787 | 0.822 | 0.35M | 0.608 | 0.301 |
| BC teacher 19% (n100) | 2 | completed | 2.00M | 0.604 | 0.800 | 0.822 | 0.50M | 0.550 | 0.532 |

## Early learning (mean AUC over evals ≤ 0.5M)

- RL teacher 23% (TD3 td3_19pct): prefill 0.292, const_bc 0.436, soft_lqbc 0.408, jsrl 0.000
- BC teacher 19% (n100): prefill 0.261

## Pre-registered criteria (roadmap/exp_prefill_4 §4)

**RL teacher 23% (TD3 td3_19pct)**

1. vs 0%-exec arms (paired by seed): ΔAUC vs const BC -0.073 (0/3 seeds), vs Soft Q-BC -0.040 (0/3); need ≥ +0.03 and 3/3 for both → **FAIL** (const BC **FAIL**, Soft Q-BC **FAIL**)
2. vs JSRL (0.10M vs 0.44M teacher steps): ΔAUC +0.547 (3/3) → **PASS**
3. started (last-5 ≥ 0.5): 3/3 seeds

**BC teacher 19% (n100)**

1. vs 0%-exec arms (paired by seed): ΔAUC vs const BC +0.010 (2/3 seeds), vs Soft Q-BC +0.142 (3/3); need ≥ +0.03 and 3/3 for both → **FAIL** (const BC **FAIL**, Soft Q-BC **PASS**)
2. vs JSRL (0.10M vs 0.28M teacher steps): ΔAUC +0.258 (3/3) → **PASS**
3. started (last-5 ≥ 0.5): 3/3 seeds

Runs read from `/home/kevinlien/Q_temperture/runs/tmp2/exp_prefill/antmaze`; RL-teacher reference curves from results/exp_plot/run_data/EXP_M1/td3_19pct (the table's runs).
