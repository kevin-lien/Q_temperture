# FetchPush, medium teacher (54%): C3 equal teacher-query budget: E1 vs IBRL (seeds 0, 1, 2)

Run root: `/tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare-assisted`. Length: 500,000 steps. Metrics as in Exp 3 (trailing-5 thresholds; unreached = censored at the run length / N^T_end). N^T = steps the teacher executed. Mean ± sample SD over seeds.

## E1 vs IBRL

| Arm | n | Average | Last 5 | Steps to 50% (k) | Steps to 90% (k) | Reached 90% | N^T to 90% (k) | N^T total (k) | Teacher share | Teacher queries (k) | TD-target teacher answers (M) | TD target picks teacher | Budget spent at (k steps) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 EMA linear p0=0.6 (ours) | 3 | 0.729 ± 0.026 | 0.987 ± 0.017 | 150 ± 9 | 207 ± 21 | 3/3 | 69.9 ± 5.1 | 72.9 ± 4.4 | 14.6 ± 0.9% | 72.9 ± 4.4 | 0.00 ± 0.00 | - | - |
| IBRL hard | 3 | 0.504 ± 0.061 | 0.979 ± 0.005 | 265 ± 18 | 373 ± 29 | 3/3 | 102.1 ± 6.5 | 138.7 ± 4.0 | 27.7 ± 0.8% | 500.0 ± 0.0 | 20.27 ± 0.00 | 31.0 ± 0.8% | - |
| IBRL soft (T=0.2) | 3 | 0.706 ± 0.025 | 1.000 ± 0.000 | 165 ± 13 | 208 ± 26 | 3/3 | 81.8 ± 9.3 | 187.1 ± 1.9 | 37.4 ± 0.4% | 500.0 ± 0.0 | 20.27 ± 0.00 | 39.8 ± 0.2% | - |
| IBRL hard, E1 query budget | 3 | 0.118 ± 0.093 | 0.237 ± 0.238 | 498 ± 3 | 500 ± 0 | 0/3 | 5.3 ± 0.7 | 5.3 ± 0.7 | 1.1 ± 0.1% | 72.9 ± 0.0 | 0.07 ± 0.00 | 6.2 ± 0.2% | 40, 40, 40 |
| IBRL soft, E1 query budget | 3 | 0.450 ± 0.077 | 0.963 ± 0.012 | 297 ± 45 | 407 ± 64 | 3/3 | 13.9 ± 0.4 | 13.9 ± 0.4 | 2.8 ± 0.1% | 72.9 ± 0.0 | 0.07 ± 0.00 | 10.9 ± 0.1% | 40, 40, 40 |

Teacher queries = `exec/teacher_queries`: acting queries for E1/IH/IS (E1 asks only when the teacher executes); for the budgeted arms (IHB/ISB) every paid answer, acting and TD target, each (state, goal) paid once. TD-target teacher answers: per sampled batch row for IH/IS (not deduplicated), paid answers for IHB/ISB.

### Paired by seed (E1 − IBRL)

| Comparison | seeds | Steps to 90% (k), per seed | E1 faster in | N^T to 90% (k), per seed | E1 uses less teacher in |
|---|---|---|---|---|---|
| E1 − IBRL hard | 3 | -140, -200, -160 | 3/3 | -24.5, -38.2, -33.9 | 3/3 |
| E1 − IBRL soft (T=0.2) | 3 | -30, +10, +15 | 1/3 | -19.0, -7.2, -9.5 | 3/3 |
| E1 − IBRL hard, E1 query budget | 3 | -300, -310, -270 | 3/3 | +64.9, +59.5, +69.5 | 0/3 |
| E1 − IBRL soft, E1 query budget | 3 | -180, -170, -250 | 3/3 | +56.9, +50.0, +60.9 | 0/3 |

## Student + teacher evaluation (fairness check D1)

Same 25 resets as the learner-only evaluation; at every step the arm's own online critic (min twin) picks the student or the teacher action, whichever has the larger Q. Training is unchanged. Thresholds on the trailing-5 curve, censored at the run length.

| Arm | n | Learner only: average | Student + teacher: average | Student + teacher: steps to 90% (k) | Student + teacher: last 5 | Teacher share in this evaluation, last 5 |
|---|---|---|---|---|---|---|
| E1 EMA linear p0=0.6 (ours) | 3 | 0.729 ± 0.026 | 0.747 ± 0.024 | 202 ± 26 | 0.995 ± 0.005 | 26.4 ± 1.2% |
| IBRL hard | 3 | 0.504 ± 0.061 | 0.551 ± 0.065 | 353 ± 44 | 0.965 ± 0.009 | 26.3 ± 4.6% |
| IBRL soft (T=0.2) | 3 | 0.706 ± 0.025 | 0.728 ± 0.014 | 213 ± 20 | 1.000 ± 0.000 | 25.4 ± 1.3% |
| IBRL hard, E1 query budget | 3 | 0.118 ± 0.093 | 0.191 ± 0.104 | 500 ± 0 | 0.349 ± 0.210 | 35.1 ± 2.3% |
| IBRL soft, E1 query budget | 3 | 0.450 ± 0.077 | 0.494 ± 0.063 | 410 ± 31 | 0.979 ± 0.017 | 30.0 ± 0.9% |

![student + teacher](fig_assisted.png)

Exp 3 seed SD of steps to 90% is about 8k.

![curves](fig_compare.png)
