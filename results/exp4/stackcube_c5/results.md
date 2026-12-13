# C5 results — StackCube weak teacher (13.9%), no demos, 3 seeds × 3M

| Arm | last-5 success (mean ± SD) | curve avg | first ≥ 0.6 (mean) | first ≥ 0.9 (mean) | final teacher share | N^T |
|---|---|---|---|---|---|---|
| E1 EMA (ours) | 0.922 ± 0.012 | 0.702 | 0.80M | 1.75M | 0.18 | 0.81M |
| Live Q-filter BC | 0.944 ± 0.002 | 0.712 | 0.87M | 1.23M | 0.00 | 0.00M |
| IBRL soft (Q-filter T=0.2 + soft bootstrap) | 0.902 ± 0.027 | 0.630 | 0.88M | 2.93M (1/3 not reached) | 0.43 | 1.31M |

| Arm | seed | last-5 | final eval | first ≥ 0.6 | first ≥ 0.9 | final teacher share | N^T |
|---|---|---|---|---|---|---|---|
| E1 EMA (ours) | 0 | 0.916 | 0.914 | 0.80M | 2.40M | 0.18 | 0.85M |
| E1 EMA (ours) | 1 | 0.936 | 0.945 | 0.80M | 1.45M | 0.18 | 0.79M |
| E1 EMA (ours) | 2 | 0.916 | 0.930 | 0.80M | 1.40M | 0.18 | 0.81M |
| Live Q-filter BC | 0 | 0.945 | 0.938 | 0.75M | 1.10M | 0.00 | 0.00M |
| Live Q-filter BC | 1 | 0.942 | 0.914 | 0.90M | 1.20M | 0.00 | 0.00M |
| Live Q-filter BC | 2 | 0.944 | 0.961 | 0.95M | 1.40M | 0.00 | 0.00M |
| IBRL soft (Q-filter T=0.2 + soft bootstrap) | 0 | 0.927 | 0.938 | 0.90M | 2.90M | 0.44 | 1.33M |
| IBRL soft (Q-filter T=0.2 + soft bootstrap) | 1 | 0.873 | 0.891 | 0.85M | not reached | 0.44 | 1.33M |
| IBRL soft (Q-filter T=0.2 + soft bootstrap) | 2 | 0.905 | 0.906 | 0.90M | 2.95M | 0.40 | 1.26M |

![C5](fig_c5.png)
