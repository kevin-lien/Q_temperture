# FetchPush, medium teacher (54%), D1 rerun: E1 vs IBRL (seeds 0, 1, 2)

Run root: `/tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare-assisted`. Length: 500,000 steps. Metrics as in Exp 3 (trailing-5 thresholds; unreached = censored at the run length / N^T_end). N^T = steps the teacher executed. Mean ± sample SD over seeds.

## Reproduction check: E1 here vs Exp 3 E1 (medium teacher, 5 seeds)

Pre-registered rule: each value within the Exp 3 mean ± 2 SD.

| Metric | Here s0 | Here s1 | Here s2 | Here mean ± SD | Exp 3 mean ± SD | Exp 3 range (mean ± 2 SD) |
|---|---|---|---|---|---|---|
| Average success | 0.752 | 0.733 | 0.702 | 0.729 ± 0.026 | 0.739 ± 0.020 | 0.700–0.778 |
| Steps to 50% (k) | 145.0 | 145.0 | **160.0** | 150.0 ± 8.7 | 146.0 ± 6.5 | 133.0–159.0 |
| Steps to 90% (k) | **200.0** | 190.0 | **230.0** | 206.7 ± 20.8 | 183.0 ± 8.4 | 166.3–199.7 |
| N^T to 90% (k) | **70.9** | **64.4** | **74.4** | 69.9 ± 5.1 | 67.8 ± 1.2 | 65.5–70.1 |
| N^T total (k) | **74.1** | **68.0** | **76.5** | 72.9 ± 4.4 | 71.8 ± 1.0 | 69.9–73.8 |

Bold = outside the Exp 3 mean ± 2 SD. 6/15 values inside.

## E1 vs IBRL

| Arm | n | Average | Last 5 | Steps to 50% (k) | Steps to 90% (k) | Reached 90% | N^T to 90% (k) | N^T total (k) | Teacher share | Teacher queries (k) | TD-target teacher answers (M) | TD target picks teacher | Budget spent at (k steps) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 EMA linear p0=0.6 (ours) | 3 | 0.729 ± 0.026 | 0.987 ± 0.017 | 150 ± 9 | 207 ± 21 | 3/3 | 69.9 ± 5.1 | 72.9 ± 4.4 | 14.6 ± 0.9% | 72.9 ± 4.4 | 0.00 ± 0.00 | - | - |
| IBRL hard | 3 | 0.504 ± 0.061 | 0.979 ± 0.005 | 265 ± 18 | 373 ± 29 | 3/3 | 102.1 ± 6.5 | 138.7 ± 4.0 | 27.7 ± 0.8% | 500.0 ± 0.0 | 20.27 ± 0.00 | 31.0 ± 0.8% | - |
| IBRL soft (T=0.2) | 3 | 0.706 ± 0.025 | 1.000 ± 0.000 | 165 ± 13 | 208 ± 26 | 3/3 | 81.8 ± 9.3 | 187.1 ± 1.9 | 37.4 ± 0.4% | 500.0 ± 0.0 | 20.27 ± 0.00 | 39.8 ± 0.2% | - |

Teacher queries = `exec/teacher_queries`: acting queries for E1/IH/IS (E1 asks only when the teacher executes); for the budgeted arms (IHB/ISB) every paid answer, acting and TD target, each (state, goal) paid once. TD-target teacher answers: per sampled batch row for IH/IS (not deduplicated), paid answers for IHB/ISB.

### Paired by seed (E1 − IBRL)

| Comparison | seeds | Steps to 90% (k), per seed | E1 faster in | N^T to 90% (k), per seed | E1 uses less teacher in |
|---|---|---|---|---|---|
| E1 − IBRL hard | 3 | -140, -200, -160 | 3/3 | -24.5, -38.2, -33.9 | 3/3 |
| E1 − IBRL soft (T=0.2) | 3 | -30, +10, +15 | 1/3 | -19.0, -7.2, -9.5 | 3/3 |

## Student + teacher evaluation (fairness check D1)

Same 25 resets as the learner-only evaluation; at every step the arm's own online critic (min twin) picks the student or the teacher action, whichever has the larger Q. Training is unchanged. Thresholds on the trailing-5 curve, censored at the run length.

| Arm | n | Learner only: average | Student + teacher: average | Student + teacher: steps to 90% (k) | Student + teacher: last 5 | Teacher share in this evaluation, last 5 |
|---|---|---|---|---|---|---|
| E1 EMA linear p0=0.6 (ours) | 3 | 0.729 ± 0.026 | 0.747 ± 0.024 | 202 ± 26 | 0.995 ± 0.005 | 26.4 ± 1.2% |
| IBRL hard | 3 | 0.504 ± 0.061 | 0.551 ± 0.065 | 353 ± 44 | 0.965 ± 0.009 | 26.3 ± 4.6% |
| IBRL soft (T=0.2) | 3 | 0.706 ± 0.025 | 0.728 ± 0.014 | 213 ± 20 | 1.000 ± 0.000 | 25.4 ± 1.3% |

![student + teacher](fig_assisted.png)

Exp 3 seed SD of steps to 90% is about 8k.

![curves](fig_compare.png)
