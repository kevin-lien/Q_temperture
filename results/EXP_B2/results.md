# EXP_B2 results

Deployed policy = IBRL selection between student and BC (each arm's own rule). Rolling mean of 3 evals for S50/S90.

F = mean of the last 3 evals at 1M (950k/975k/1M, 384 episodes); F512 = 512-episode final eval (missing for the seed-0 runs of A/B/C, which were 3M runs stopped after 1M).

| 組 | seeds | 0 步 | S50 | S90 | AUC 0–1M | F（部署） | F（學生） | F512（部署） |
|---|---|---|---|---|---|---|---|---|
| A IBRL soft | 0,1,2 | 0.000 ± 0.000 | 300k / 250k / 200k | 425k / 425k / 375k | 0.766 ± 0.027 | 0.962 ± 0.008 | 0.953 ± 0.012 | 0.955 ± 0.011 |
| B TIGER+IBRL soft | 0,1,2 | 0.122 ± 0.020 | 125k / 125k / 125k | 350k / 400k / 350k | 0.837 ± 0.009 | 0.969 ± 0.005 | 0.978 ± 0.011 | 0.961 ± 0.006 |
| C IBRL hard | 0,1,2 | 0.021 ± 0.020 | 450k / 250k / 300k | 575k / 675k / 550k | 0.691 ± 0.019 | 0.948 ± 0.005 | 0.938 ± 0.005 | 0.958 ± 0.004 |
| D TIGER+IBRL hard | 0,1,2 | 0.008 ± 0.000 | 150k / 150k / 175k | 425k / 450k / 475k | 0.797 ± 0.012 | 0.960 ± 0.011 | 0.964 ± 0.013 | 0.960 ± 0.003 |
| E TIGER+IBRL soft, no pretraining | 0,1,2 | 0.016 ± 0.021 | 175k / 150k / 150k | 375k / 450k / 375k | 0.810 ± 0.009 | 0.970 ± 0.008 | 0.970 ± 0.007 | 0.964 ± 0.010 |

## 判讀（roadmap §6）

- H1/H2 soft：B TIGER+IBRL soft vs A IBRL soft，S50 平均 125k vs 250k（少 50%，3/3 seeds 較早），AUC 0–1M 差 +0.071，F 差 0.007 → H1 加速 成立，H2 最終不變差 成立
- H1/H2 hard：D TIGER+IBRL hard vs C IBRL hard，S50 平均 158k vs 333k（少 52%，3/3 seeds 較早），AUC 0–1M 差 +0.106，F 差 0.012 → H1 加速 成立，H2 最終不變差 成立
- H4 pretraining：B TIGER+IBRL soft vs E TIGER+IBRL soft, no pretraining，S50 平均 125k vs 158k（少 21%，3/3 seeds 較早），AUC 0–1M 差 +0.027，F 差 -0.002 → H1 加速 不成立，H2 最終不變差 成立
- H5 online guidance：E TIGER+IBRL soft, no pretraining vs A IBRL soft，S50 平均 158k vs 250k（少 37%，3/3 seeds 較早），AUC 0–1M 差 +0.045，F 差 0.009 → H1 加速 成立，H2 最終不變差 成立

BC 參考：chunk 模式 0.281、逐步模式 0.619（512 回合）。

![EXP_B2](fig_EXP_B2.png)
