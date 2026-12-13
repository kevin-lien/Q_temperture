# C6-b partial — 尚未完成: PokeCube-v1, teacher 17.4%, sparse, no demos, 6M

Success and stage rates = trailing-5 of the 128-episode student-only evaluation every 50k steps.

| Arm | n done | last-5 success | curve avg | first ≥ 0.1 | first ≥ 0.3 | first ≥ 0.6 | aligned (last) | placed (last) | final teacher share | N^T |
|---|---|---|---|---|---|---|---|---|---|---|

## Per seed

| Arm | seed | status | success | first ≥ 0.1 | first ≥ 0.3 | first ≥ 0.6 | grasped | aligned | placed | teacher share | N^T |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 EMA (ours) | 0 | 2.75M | 0.028 | 1.25M | not reached | not reached | 0.02 | 0.00 | 0.07 | 0.48 | 1.32M |
| Live Q-filter BC | 0 | 2.75M | 0.123 | 0.30M | not reached | not reached | 1.00 | 0.63 | 0.13 | 0.00 | 0.00M |
| IBRL soft (Q-filter T=0.2 + soft bootstrap) | 0 | 2.75M | 0.631 | 0.35M | 0.85M | 2.65M | 0.81 | 0.36 | 0.72 | 0.71 | 1.78M |

![C6-b](fig_partial.png)
