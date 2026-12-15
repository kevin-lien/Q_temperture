# FetchPush: method comparison (bc50, complete)

Seeds: [0, 1, 2, 3]. Mean ± sample SD over seeds. Teacher: `/home/kevinlien/Q_dev/teachers/fetchpush_bc50.npz` (50.8%); 100 expert demos preloaded into every arm's replay and not counted. Teacher steps = steps the teacher executed; teacher queries also count LQBC labels and IBRL TD-target answers. Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted at the last step (see the Reached column). Same definitions as results/exp5/stackcube_*.

| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | Teacher steps total (M) | Teacher steps at 0.9 (M) | Teacher queries total (M) |
|---|---|---|---|---|---|---|---|---|---|
| JSRL-Curriculum (training returns) | 4 | 0.779 ± 0.009 | 0.998 ± 0.004 | 0.23 ± 0.01 | 0.35 ± 0.02 | 4/4 | 0.04 ± 0.02 | 0.04 ± 0.02 | 0.04 ± 0.02 |
| IBRL (soft, T=0.2) | 4 | 0.761 ± 0.032 | 0.998 ± 0.004 | 0.25 ± 0.03 | 0.35 ± 0.04 | 4/4 | 0.43 ± 0.01 | 0.15 ± 0.02 | 41.75 ± 0.00 |
| EMA linear (ours) | 4 | 0.797 ± 0.021 | 1.000 ± 0.000 | 0.21 ± 0.03 | 0.30 ± 0.05 | 4/4 | 0.11 ± 0.02 | 0.10 ± 0.02 | 0.11 ± 0.02 |
| Live Q-filter BC | 4 | 0.850 ± 0.015 | 0.990 ± 0.008 | 0.15 ± 0.02 | 0.26 ± 0.03 | 4/4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |

## Paired comparisons

| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |
|---|---|---|---|---|
| EMA linear (ours) − IBRL (soft, T=0.2) | 4 | +0.036 | 3/4 | [0.3, 0.24, 0.22, 0.23] |
| EMA linear (ours) − Live Q-filter BC | 4 | -0.052 | 0/4 | n/a (no teacher) |
| EMA linear (ours) − JSRL-Curriculum (training returns) | 4 | +0.018 | 3/4 | [2.11, 2.98, 3.94, 2.87] |
