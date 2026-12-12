# FetchPush, weak teacher (18%): E1 vs IBRL (seeds 0, 1, 2)

Run root: `/tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare-weak`. Length: 500,000 steps. Metrics as in Exp 3 (trailing-5 thresholds; unreached = censored at the run length / N^T_end). N^T = steps the teacher executed. Mean ± sample SD over seeds.

## E1 vs IBRL

| Arm | n | Average | Last 5 | Steps to 50% (k) | Steps to 90% (k) | Reached 90% | N^T to 90% (k) | N^T total (k) | Teacher share | Teacher queries (k) | TD-target teacher answers (M) | TD target picks teacher | Budget spent at (k steps) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 EMA linear p0=0.6 (ours) | 3 | 0.668 ± 0.022 | 1.000 ± 0.000 | 183 ± 6 | 238 ± 20 | 3/3 | 86.2 ± 1.8 | 89.6 ± 3.4 | 17.9 ± 0.7% | 89.6 ± 3.4 | 0.00 ± 0.00 | - | - |
| IBRL hard | 3 | 0.391 ± 0.056 | 0.965 ± 0.009 | 327 ± 19 | 438 ± 33 | 3/3 | 112.8 ± 9.4 | 129.4 ± 4.8 | 25.9 ± 1.0% | 500.0 ± 0.0 | 20.27 ± 0.00 | 28.1 ± 0.8% | - |
| IBRL soft (T=0.2) | 3 | 0.562 ± 0.045 | 0.981 ± 0.020 | 237 ± 14 | 322 ± 41 | 3/3 | 121.3 ± 11.4 | 179.3 ± 2.8 | 35.9 ± 0.6% | 500.0 ± 0.0 | 20.27 ± 0.00 | 39.2 ± 0.1% | - |

Teacher queries = `exec/teacher_queries`: acting queries for E1/IH/IS (E1 asks only when the teacher executes); for the budgeted arms (IHB/ISB) every paid answer, acting and TD target, each (state, goal) paid once. TD-target teacher answers: per sampled batch row for IH/IS (not deduplicated), paid answers for IHB/ISB.

### Paired by seed (E1 − IBRL)

| Comparison | seeds | Steps to 90% (k), per seed | E1 faster in | N^T to 90% (k), per seed | E1 uses less teacher in |
|---|---|---|---|---|---|
| E1 − IBRL hard | 3 | -210, -240, -150 | 3/3 | -28.6, -34.8, -16.4 | 3/3 |
| E1 − IBRL soft (T=0.2) | 3 | -55, -105, -90 | 3/3 | -20.0, -42.6, -42.7 | 3/3 |

## Student + teacher evaluation (fairness check D1)

Same 25 resets as the learner-only evaluation; at every step the arm's own online critic (min twin) picks the student or the teacher action, whichever has the larger Q. Training is unchanged. Thresholds on the trailing-5 curve, censored at the run length.

| Arm | n | Learner only: average | Student + teacher: average | Student + teacher: steps to 90% (k) | Student + teacher: last 5 | Teacher share in this evaluation, last 5 |
|---|---|---|---|---|---|---|
| E1 EMA linear p0=0.6 (ours) | 3 | 0.668 ± 0.022 | 0.681 ± 0.019 | 227 ± 8 | 0.992 ± 0.008 | 24.1 ± 1.4% |
| IBRL hard | 3 | 0.391 ± 0.056 | 0.415 ± 0.050 | 427 ± 43 | 0.949 ± 0.018 | 25.4 ± 1.6% |
| IBRL soft (T=0.2) | 3 | 0.562 ± 0.045 | 0.585 ± 0.044 | 295 ± 23 | 0.989 ± 0.018 | 23.7 ± 2.2% |

![student + teacher](fig_assisted.png)

Exp 3 seed SD of steps to 90% is about 8k.

![curves](fig_compare.png)
