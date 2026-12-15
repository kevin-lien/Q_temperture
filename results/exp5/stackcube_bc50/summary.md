# StackCube: method comparison

Seeds: [0, 1, 2, 3]. Mean ± sample SD over seeds. Teacher steps = steps the teacher executed. Demos, when supplied, are shared by all arms and not counted. Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted at the last step (see the Reached column).
Best IBRL (pre-registered comparator for Q1): ibrl_soft

| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | Teacher steps total (M) | Teacher steps at 0.9 (M) |
|---|---|---|---|---|---|---|---|---|
| JSRL-Curriculum (training returns) | 4 | 0.427 ± 0.095 | 0.721 ± 0.156 | 1.65 ± 0.30 | 3.00 ± 0.00 | 0/4 | 0.88 ± 0.54 | 0.88 ± 0.54 |
| IBRL (soft, T=0.2) | 4 | 0.853 ± 0.004 | 0.938 ± 0.008 | 0.39 ± 0.02 | 0.76 ± 0.09 | 4/4 | 2.04 ± 0.01 | 0.51 ± 0.07 |
| EMA linear (ours) | 4 | 0.586 ± 0.029 | 0.779 ± 0.028 | 0.84 ± 0.03 | 3.00 ± 0.00 | 0/4 | 0.98 ± 0.01 | 0.98 ± 0.01 |
| Live Q-filter BC | 4 | 0.608 ± 0.029 | 0.857 ± 0.016 | 1.21 ± 0.17 | 3.00 ± 0.00 | 0/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Paired comparisons (roadmap section 7)

| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |
|---|---|---|---|---|
| EMA linear (ours) − IBRL (soft, T=0.2) | 4 | -0.266 | 0/4 | [0.47, 0.48, 0.49, 0.48] |
