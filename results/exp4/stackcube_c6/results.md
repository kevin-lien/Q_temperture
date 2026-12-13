# C6 results: E1 teacher segments, StackCube weak teacher (13.9%), no demos

Success = trailing-5 mean of the 128-episode student-only evaluation every 50k steps. Control `e1_k1` and reference `lqbc` are the C5 runs.

| Arm | n | last-5 success | curve avg | curve avg ≤ 1.5M | first ≥ 0.3 | first ≥ 0.6 | first ≥ 0.9 | final teacher share | N^T |
|---|---|---|---|---|---|---|---|---|---|
| E1, segment 1 (control, C5) | 3 | 0.922 ± 0.012 | 0.702 | 0.486 | 0.58M | 0.80M | 1.75M | 0.18 | 0.81M |
| E1, segment 2 | 3 | 0.919 ± 0.029 | 0.696 | 0.474 | 0.55M | 0.80M | 1.98M | 0.17 | 0.77M |
| E1, segment 3 | 3 | 0.909 ± 0.008 | 0.676 | 0.449 | 0.60M | 0.85M | 2.18M | 0.18 | 0.81M |
| E1, segment geometric mean 2 | 3 | 0.921 ± 0.009 | 0.699 | 0.486 | 0.58M | 0.77M | 1.70M | 0.18 | 0.78M |
| Live Q-filter BC (reference, C5) | 3 | 0.944 ± 0.002 | 0.712 | 0.465 | 0.67M | 0.87M | 1.23M | 0.00 | 0.00M |

## H6 criterion (§10.5): to 0.6 at least 10% sooner, or curve avg ≤ 1.5M at least 0.05 higher, than e1_k1 of the same seed; holds if 2 of 3 seeds

| Arm | per seed | seeds passing | H6 |
|---|---|---|---|
| E1, segment 2 | s0: to 0.6 0.80M vs 0.80M, avg≤1.5M -0.003; s1: to 0.6 0.85M vs 0.80M, avg≤1.5M -0.033; s2: to 0.6 0.75M vs 0.80M, avg≤1.5M -0.000 | 0/3 | no |
| E1, segment 3 | s0: to 0.6 0.85M vs 0.80M, avg≤1.5M -0.039; s1: to 0.6 0.85M vs 0.80M, avg≤1.5M -0.046; s2: to 0.6 0.85M vs 0.80M, avg≤1.5M -0.025 | 0/3 | no |
| E1, segment geometric mean 2 | s0: to 0.6 0.90M vs 0.80M, avg≤1.5M -0.061; s1: to 0.6 0.70M vs 0.80M, avg≤1.5M +0.030 ✓; s2: to 0.6 0.70M vs 0.80M, avg≤1.5M +0.030 ✓ | 2/3 | **H6 holds** |

## Per seed

| Arm | seed | status | last-5 | first ≥ 0.3 | first ≥ 0.6 | first ≥ 0.9 | curve avg ≤ 1.5M | final teacher share | N^T | mean segment length |
|---|---|---|---|---|---|---|---|---|---|---|
| E1, segment 1 (control, C5) | 0 | done | 0.916 | 0.60M | 0.80M | 2.40M | 0.470 | 0.18 | 0.85M | 1.00 |
| E1, segment 1 (control, C5) | 1 | done | 0.936 | 0.55M | 0.80M | 1.45M | 0.496 | 0.18 | 0.79M | 1.00 |
| E1, segment 1 (control, C5) | 2 | done | 0.916 | 0.60M | 0.80M | 1.40M | 0.493 | 0.18 | 0.81M | 1.00 |
| E1, segment 2 | 0 | done | 0.952 | 0.55M | 0.80M | 1.85M | 0.466 | 0.16 | 0.77M | 2.00 |
| E1, segment 2 | 1 | done | 0.909 | 0.55M | 0.85M | 1.85M | 0.463 | 0.17 | 0.75M | 2.00 |
| E1, segment 2 | 2 | done | 0.897 | 0.55M | 0.75M | 2.25M | 0.493 | 0.18 | 0.80M | 2.00 |
| E1, segment 3 | 0 | done | 0.902 | 0.65M | 0.85M | 1.75M | 0.431 | 0.17 | 0.85M | 2.94 |
| E1, segment 3 | 1 | done | 0.917 | 0.60M | 0.85M | 2.10M | 0.450 | 0.18 | 0.80M | 2.94 |
| E1, segment 3 | 2 | done | 0.908 | 0.55M | 0.85M | 2.70M | 0.468 | 0.18 | 0.78M | 2.94 |
| E1, segment geometric mean 2 | 0 | done | 0.922 | 0.65M | 0.90M | 2.45M | 0.409 | 0.19 | 0.86M | 1.95 |
| E1, segment geometric mean 2 | 1 | done | 0.930 | 0.55M | 0.70M | 1.15M | 0.526 | 0.16 | 0.72M | 1.95 |
| E1, segment geometric mean 2 | 2 | done | 0.912 | 0.55M | 0.70M | 1.50M | 0.523 | 0.18 | 0.74M | 1.95 |
| Live Q-filter BC (reference, C5) | 0 | done | 0.945 | 0.60M | 0.75M | 1.10M | 0.525 | 0.00 | 0.00M | nan |
| Live Q-filter BC (reference, C5) | 1 | done | 0.942 | 0.65M | 0.90M | 1.20M | 0.468 | 0.00 | 0.00M | nan |
| Live Q-filter BC (reference, C5) | 2 | done | 0.944 | 0.75M | 0.95M | 1.40M | 0.403 | 0.00 | 0.00M | nan |

![C6](fig_c6.png)
