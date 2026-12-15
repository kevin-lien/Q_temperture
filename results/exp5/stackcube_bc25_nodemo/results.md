# StackCube: method comparison

Seeds: [0, 1]. Mean ± sample SD over seeds. Teacher steps = steps the teacher executed. Demos, when supplied, are shared by all arms and not counted. Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted at the last step (see the Reached column).
Best IBRL (pre-registered comparator for Q1): ibrl_soft

| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | Teacher steps total (M) | Teacher steps at 0.9 (M) |
|---|---|---|---|---|---|---|---|---|
| IBRL (soft, T=0.2) | 2 | 0.000 ± 0.000 | 0.001 ± 0.001 | 3.00 ± 0.00 | 3.00 ± 0.00 | 0/2 | 1.50 ± 0.00 | 1.50 ± 0.00 |
| EMA linear (ours) | 2 | 0.124 ± 0.030 | 0.514 ± 0.133 | 2.88 ± 0.18 | 3.00 ± 0.00 | 0/2 | 1.36 ± 0.03 | 1.36 ± 0.03 |
| Live Q-filter BC | 2 | 0.390 ± 0.028 | 0.760 ± 0.010 | 1.98 ± 0.04 | 3.00 ± 0.00 | 0/2 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Paired comparisons (roadmap section 7)

| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |
|---|---|---|---|---|
| EMA linear (ours) − IBRL (soft, T=0.2) | 2 | +0.124 | 2/2 | [0.92, 0.89] |
