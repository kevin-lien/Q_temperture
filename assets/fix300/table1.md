# FetchPush report: final (complete)

Runs: `artifacts/fix300/formal-seeds012-gpu1`, `artifacts/fix300/formal-seeds34-gpu0`

| Method | Seeds | Ours @1M (raw, mean ± SD) | Ours 95% CI | Paper Table 1 | Ours: first ≥0.5 (smoothed) | Paper: first ≥0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| SPReD-E | 5 | 1.000 ± 0.000 | [1.000, 1.000] | 0.984 ± 0.032 | 0.47M | 0.50M |
| RLPD | 5 | 0.952 ± 0.052 | [0.887, 1.017] | 0.968 ± 0.016 | 0.30M | 0.65M |
| Q-filter | 5 | 0.824 ± 0.122 | [0.673, 0.975] | 0.792 ± 0.016 | 0.73M | 0.72M |
| TD3 | 5 | 0.240 ± 0.293 | [-0.123, 0.603] | 0.304 ± 0.272 | — | — |
| AWAC-r | 5 | 0.224 ± 0.036 | [0.180, 0.268] | 0.280 ± 0.076 | — | — |

**Comparison with the paper** (reported only, not a gate; rule F6):
- PASS A1 SPReD-E within max(2·paper SD, 0.10) of paper
- PASS A1 RLPD within max(2·paper SD, 0.10) of paper
- PASS A1 Q-filter within max(2·paper SD, 0.10) of paper
- PASS A1 TD3 within max(2·paper SD, 0.10) of paper
- PASS A1 AWAC-r within max(2·paper SD, 0.10) of paper
- PASS A2 SPReD-E >= RLPD - 0.05
- PASS A2 RLPD > Q-filter
- PASS A2 Q-filter > TD3
- PASS A2 Q-filter > AWAC-r
- PASS A3 SPReD-E reaches 0.5 in 0.30-0.55M
- DIFF A3 RLPD reaches 0.5 in 0.45-0.85M
- DIFF A3 RLPD reaches 0.5 after SPReD-E

![fig1](fig1_fetchpush.png)

![vs paper](fig1_vs_paper.png)

![per seed](per_seed.png)
