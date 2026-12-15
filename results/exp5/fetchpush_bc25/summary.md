# FetchPush: method comparison (bc25, complete)

Seeds: [0, 1, 2, 3]. Mean ± sample SD over seeds. Teacher: `/home/kevinlien/Q_dev/teachers/fetchpush_bc25.npz` (25.0%); 100 expert demos preloaded into every arm's replay and not counted. Teacher steps = steps the teacher executed; teacher queries also count LQBC labels and IBRL TD-target answers. Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted at the last step (see the Reached column). Same definitions as results/exp5/stackcube_*.

| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | Teacher steps total (M) | Teacher steps at 0.9 (M) | Teacher queries total (M) |
|---|---|---|---|---|---|---|---|---|---|
| JSRL-Curriculum (training returns) | 4 | 0.740 ± 0.045 | 0.992 ± 0.007 | 0.26 ± 0.04 | 0.43 ± 0.08 | 4/4 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 |
| IBRL (soft, T=0.2) | 4 | 0.763 ± 0.013 | 0.994 ± 0.004 | 0.25 ± 0.01 | 0.35 ± 0.01 | 4/4 | 0.42 ± 0.00 | 0.14 ± 0.00 | 41.75 ± 0.00 |
| EMA linear (ours) | 4 | 0.773 ± 0.022 | 0.996 ± 0.005 | 0.24 ± 0.03 | 0.34 ± 0.05 | 4/4 | 0.12 ± 0.02 | 0.11 ± 0.02 | 0.12 ± 0.02 |
| Live Q-filter BC | 4 | 0.823 ± 0.012 | 0.988 ± 0.010 | 0.18 ± 0.01 | 0.29 ± 0.01 | 4/4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.00 ± 0.00 |

## Paired comparisons

| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |
|---|---|---|---|---|
| EMA linear (ours) − IBRL (soft, T=0.2) | 4 | +0.009 | 3/4 | [0.35, 0.25, 0.25, 0.28] |
| EMA linear (ours) − Live Q-filter BC | 4 | -0.050 | 0/4 | n/a (no teacher) |
| EMA linear (ours) − JSRL-Curriculum (training returns) | 4 | +0.032 | 3/4 | [6.79, 4.62, 8.71, 7.91] |
