# StackCube: method comparison

Seeds: [0]. Mean ± sample SD over seeds. Teacher steps = steps the teacher executed. Demos, when supplied, are shared by all arms and not counted. Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted at the last step (see the Reached column).
Best IBRL (pre-registered comparator for Q1): ibrl_soft

| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | Teacher steps total (M) | Teacher steps at 0.9 (M) |
|---|---|---|---|---|---|---|---|---|
| IBRL (soft, T=0.2) | 1 | 0.814 ± 0.000 | 0.955 ± 0.000 | 0.55 ± 0.00 | 0.95 ± 0.00 | 1/1 | 1.85 ± 0.00 | 0.58 ± 0.00 |
| EMA linear (ours) | 1 | 0.541 ± 0.000 | 0.778 ± 0.000 | 1.05 ± 0.00 | 3.00 ± 0.00 | 0/1 | 1.02 ± 0.00 | 1.02 ± 0.00 |
| Live Q-filter BC | 1 | 0.268 ± 0.000 | 0.623 ± 0.000 | 2.70 ± 0.00 | 3.00 ± 0.00 | 0/1 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Paired comparisons (roadmap section 7)

| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |
|---|---|---|---|---|
| EMA linear (ours) − IBRL (soft, T=0.2) | 1 | -0.273 | 0/1 | [0.55] |
