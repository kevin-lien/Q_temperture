# EXP_B3 results（尚未完成 NOT FINISHED）

BC teacher success (512 episodes): 0.318

| arm | seed | init | sr@100k | sr@300k | sr@500k | sr@1M | student@1M | auc_0_100k | auc_0_1M | s_bc | s90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A IBRL (control) | 0 | 0.00 | 0.67 | 0.81 | 0.84 | 0.91 | 0.86 | 0.47 | 0.78 | 60000 | 1000000 |
| A IBRL (control) | 1 | 0.01 | 0.62 | 0.80 | 0.88 | 0.90 | 0.86 | 0.46 | 0.78 | 40000 | — |
| A IBRL (control) | 2 | 0.00 | 0.66 | — | — | — | — | 0.45 | — | 60000 | — |
| B Q2RL (experiment) | 0 | 0.16 | 0.42 | 0.48 | 0.51 | 0.55 | 0.83 | 0.35 | 0.50 | 60000 | — |
| B Q2RL (experiment) | 1 | 0.27 | 0.53 | 0.69 | 0.70 | — | — | 0.31 | — | 100000 | — |
| B Q2RL (experiment) | 2 | 0.26 | — | — | — | — | — | 0.25 | — | — | — |

| criterion | pass | details |
|---|---|---|
| H1 | ❌ | `{"init_q2rl_mean": 0.22916666666666666, "need_init": 0.1591796875, "auc100k_diff_mean": -0.15559895833333334, "auc100k_diff_positive": 0, "n": 3}` |
| H2 | ❌ | `{"s_bc_ibrl": [60000, 40000], "s_bc_q2rl": [60000, 100000], "earlier": 0, "n": 2}` |
| H3 | ✅ | `{"sr500k_q2rl_mean": 0.60546875, "need": 0.418359375, "above_bc": 2, "n": 2}` |
| H4 | ❌ | `{"sr1M_diff_mean": -0.353515625, "n": 1, "sr500k_diff_mean": -0.25390625}` |

All 6 runs complete: False

![success](fig_success.png)
