# C5 partial (00:20) — 尚未完成

| Arm | seed | status | success (trailing-5) | first ≥ 0.6 | first ≥ 0.9 | teacher fraction (last window) | N^T |
|---|---|---|---|---|---|---|---|
| E1 EMA (ours) | 0 | done | 0.916 | 0.80M | 2.40M | 0.18 | 0.85M |
| E1 EMA (ours) | 1 | done | 0.936 | 0.80M | 1.45M | 0.18 | 0.79M |
| E1 EMA (ours) | 2 | 2.70M | 0.909 | 0.80M | 1.40M | 0.14 | 0.76M |
| Live Q-filter BC | 0 | done | 0.945 | 0.75M | 1.10M | 0.00 | 0.00M |
| Live Q-filter BC | 1 | done | 0.942 | 0.90M | 1.20M | 0.00 | 0.00M |
| Live Q-filter BC | 2 | 2.70M | 0.942 | 0.95M | 1.40M | 0.00 | 0.00M |
| IBRL soft (Q-filter + bootstrap) | 0 | done | 0.927 | 0.90M | 2.90M | 0.44 | 1.33M |
| IBRL soft (Q-filter + bootstrap) | 1 | done | 0.873 | 0.85M | not yet | 0.44 | 1.33M |
| IBRL soft (Q-filter + bootstrap) | 2 | 0.65M | 0.203 | not yet | not yet | 0.43 | 0.30M |

![partial](fig_partial.png)
