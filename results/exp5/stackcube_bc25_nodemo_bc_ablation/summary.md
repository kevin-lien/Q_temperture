# StackCube: method comparison

Seeds: [0, 1, 2, 3]. Mean ± sample SD over seeds. Teacher steps = steps the teacher executed. Demos, when supplied, are shared by all arms and not counted. Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted at the last step (see the Reached column).
Best IBRL (pre-registered comparator for Q1): None

| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | Teacher steps total (M) | Teacher steps at 0.9 (M) |
|---|---|---|---|---|---|---|---|---|
| Live Q-filter BC (λ2=1.0) | 4 | 0.331 ± 0.071 | 0.705 ± 0.079 | 2.38 ± 0.46 | 3.00 ± 0.00 | 0/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Live Q-filter BC (λ2=1.5) | 4 | 0.296 ± 0.050 | 0.662 ± 0.117 | 2.53 ± 0.32 | 3.00 ± 0.00 | 0/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Live Q-filter BC (q_mean>=0.05) | 4 | 0.190 ± 0.035 | 0.348 ± 0.093 | 2.96 ± 0.07 | 3.00 ± 0.00 | 0/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Live BC Random 30% | 4 | 0.328 ± 0.085 | 0.637 ± 0.154 | 2.34 ± 0.59 | 3.00 ± 0.00 | 0/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Live BC Random 50% | 4 | 0.297 ± 0.041 | 0.582 ± 0.039 | 2.54 ± 0.30 | 3.00 ± 0.00 | 0/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Live BC Random 70% | 4 | 0.278 ± 0.050 | 0.549 ± 0.071 | 2.66 ± 0.29 | 3.00 ± 0.00 | 0/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Live BC All (100%, λ2=1.0) | 4 | 0.230 ± 0.086 | 0.406 ± 0.173 | 2.85 ± 0.21 | 3.00 ± 0.00 | 0/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Live BC All (100%, λ2=0.5) | 4 | 0.337 ± 0.037 | 0.622 ± 0.073 | 2.25 ± 0.24 | 3.00 ± 0.00 | 0/4 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## Paired comparisons (roadmap section 7)

| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |
|---|---|---|---|---|
