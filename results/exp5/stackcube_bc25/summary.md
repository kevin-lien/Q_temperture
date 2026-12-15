# StackCube: method comparison

Seeds: [0, 1, 2, 3]. Mean ± sample SD over seeds. Teacher steps = steps the teacher executed. Demos, when supplied, are shared by all arms and not counted. Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted at the last step (see the Reached column).
Best IBRL (pre-registered comparator for Q1): ibrl_soft

| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | Teacher steps total (M) | Teacher steps at 0.9 (M) |
|---|---|---|---|---|---|---|---|---|
| JSRL-Curriculum (training returns) | 4 | 0.632 ± 0.028 | 0.767 ± 0.013 | 1.14 ± 0.11 | 5.00 ± 0.00 | 0/4 | 0.54 ± 0.16 | 0.54 ± 0.16 |
| IBRL (soft, T=0.2) | 4 | 0.878 ± 0.012 | 0.953 ± 0.003 | 0.45 ± 0.04 | 0.74 ± 0.05 | 4/4 | 3.19 ± 0.02 | 0.47 ± 0.04 |
| EMA linear (ours) | 4 | 0.612 ± 0.024 | 0.809 ± 0.025 | 1.13 ± 0.18 | 5.00 ± 0.00 | 0/4 | 1.56 ± 0.04 | 1.56 ± 0.04 |
| Live Q-filter BC | 4 | 0.576 ± 0.025 | 0.842 ± 0.017 | 2.08 ± 0.16 | 4.58 ± 0.85 | 1/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Paired comparisons (roadmap section 7)

| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |
|---|---|---|---|---|
| EMA linear (ours) − IBRL (soft, T=0.2) | 4 | -0.266 | 0/4 | [0.5, 0.48, 0.49, 0.48] |
