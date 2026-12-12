# FetchPush: E1 reproduction and E1 vs IBRL (seed 0)

Run root: `/tmp2/kevinlien/Q_temperture/artifacts/fetchpush-ibrl-compare`. Length: 500,000 steps. Metrics as in Exp 3 (trailing-5 thresholds; unreached = censored at the run length / N^T_end). N^T = steps the teacher executed.

## Reproduction check: E1 here vs Exp 3 E1 (medium teacher, 5 seeds)

| Metric | Here (seed 0) | Exp 3 seed 0 | Exp 3 mean ± SD | Within mean ± 2 SD |
|---|---|---|---|---|
| Average success | 0.752 | 0.767 | 0.739 ± 0.020 | yes |
| Steps to 50% (k) | 145.0 | 140.0 | 146.0 ± 6.5 | yes |
| Steps to 90% (k) | 200.0 | 175.0 | 183.0 ± 8.4 | **no** |
| N^T to 90% (k) | 70.9 | 67.5 | 67.8 ± 1.2 | **no** |
| N^T total (k) | 74.1 | 71.3 | 71.8 ± 1.0 | **no** |

Reproduced: **no** (2/5 metrics within mean ± 2 SD).

## E1 vs IBRL

| Arm | Average | Last 5 | Steps to 50% (k) | Steps to 90% (k) | Reached 90% | N^T to 90% (k) | N^T total (k) | Teacher share | Teacher queries, acting (k) | Teacher queries, TD target (k) | TD target picks teacher |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 EMA linear p0=0.6 (ours) | 0.752 | 1.000 | 145 | 200 | yes | 70.9 | 74.1 | 14.8% | 74.1 | 0.0 | - |
| IBRL hard | 0.575 | 0.984 | 245 | 340 | yes | 95.4 | 141.7 | 28.3% | 500.0 | 20271.1 | 30.1% |
| IBRL soft (T=0.2) | 0.712 | 1.000 | 170 | 230 | yes | 89.9 | 185.9 | 37.2% | 500.0 | 20271.1 | 40.0% |

One seed only: read as a trend. Exp 3 seed SD of steps to 90% is about 8k.

![curves](fig_compare.png)
