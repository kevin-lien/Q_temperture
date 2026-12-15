# StackCube: method comparison

Seeds: [0]. Mean ± sample SD over seeds. Teacher steps = steps the teacher executed. Demos, when supplied, are shared by all arms and not counted. Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted at the last step (see the Reached column).
Best IBRL (pre-registered comparator for Q1): ibrl_soft

| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | Teacher steps total (M) | Teacher steps at 0.9 (M) |
|---|---|---|---|---|---|---|---|---|
| JSRL-Curriculum (training returns) | 1 | 0.693 ± 0.000 | 0.989 ± 0.000 | 1.05 ± 0.00 | 1.20 ± 0.00 | 1/1 | 0.39 ± 0.00 | 0.39 ± 0.00 |
| IBRL (soft, T=0.2) | 1 | 0.872 ± 0.000 | 0.991 ± 0.000 | 0.45 ± 0.00 | 0.55 ± 0.00 | 1/1 | 1.57 ± 0.00 | 0.28 ± 0.00 |
| EMA linear (ours) | 1 | 0.869 ± 0.000 | 0.992 ± 0.000 | 0.50 ± 0.00 | 0.60 ± 0.00 | 1/1 | 0.79 ± 0.00 | 0.26 ± 0.00 |
| Live Q-filter BC | 1 | 0.758 ± 0.000 | 0.989 ± 0.000 | 0.85 ± 0.00 | 1.15 ± 0.00 | 1/1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| TD3 (no teacher) | 1 | 0.000 ± 0.000 | 0.000 ± 0.000 | 3.00 ± 0.00 | 3.00 ± 0.00 | 0/1 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Paired comparisons (roadmap section 7)

| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |
|---|---|---|---|---|
| EMA linear (ours) − IBRL (soft, T=0.2) | 1 | -0.003 | 0/1 | [0.5] |
