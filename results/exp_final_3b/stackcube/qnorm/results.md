# exp_final_3b_qnorm results

StackCube, BC teacher n75 (local 0.123), sparse reward, zero demos, SAC, 3M steps, seeds 0–2. AUC = mean of all eval success rates; last-5 = mean of the last 5. Q-norm = the actor's RL term divided by max(mean|Q(s,a_π)|, 1) (TD3+BC style). const_bc λ₂ 0.1–10 and soft LQBC are from exp_final_3b.

| group | λ₂ | done | AUC | last-5 | Q at end |
|---|---|---|---|---|---|
| RL + BC (const 0.33), no Q-norm | 0.1 | 3/3 | 0.094 ± 0.151 (n=3) | 0.211 ± 0.323 (n=3) | 19.990 ± 26.682 (n=3) |
| RL + BC (const 0.33), no Q-norm | 0.3 | 3/3 | 0.513 ± 0.232 (n=3) | 0.797 ± 0.207 (n=3) | 77.477 ± 25.412 (n=3) |
| RL + BC (const 0.33), no Q-norm | 1 | 3/3 | 0.672 ± 0.023 (n=3) | 0.944 ± 0.011 (n=3) | 91.473 ± 0.382 (n=3) |
| RL + BC (const 0.33), no Q-norm | 3 | 3/3 | 0.663 ± 0.107 (n=3) | 0.926 ± 0.017 (n=3) | 89.211 ± 1.761 (n=3) |
| RL + BC (const 0.33), no Q-norm | 10 | 3/3 | 0.721 ± 0.031 (n=3) | 0.946 ± 0.009 (n=3) | 84.612 ± 2.905 (n=3) |
| RL + BC (const 0.33), no Q-norm | 30 | 3/3 | 0.150 ± 0.022 (n=3) | 0.174 ± 0.021 (n=3) | -1.510 ± 0.260 (n=3) |
| RL + BC (const 0.33), no Q-norm | 100 | 3/3 | 0.114 ± 0.015 (n=3) | 0.117 ± 0.017 (n=3) | -1.553 ± 1.111 (n=3) |
| RL + BC (const 0.33) + Q-norm (TD3+BC style) | 1 | 3/3 | 0.730 ± 0.053 (n=3) | 0.942 ± 0.022 (n=3) | 63.823 ± 1.182 (n=3) |
| RL + BC (const 0.33) + Q-norm (TD3+BC style) | 10 | 3/3 | 0.265 ± 0.016 (n=3) | 0.322 ± 0.013 (n=3) | -3.071 ± 0.371 (n=3) |
| soft LQBC (reference) | 0.1 | 3/3 | 0.326 ± 0.324 (n=3) | 0.513 ± 0.444 (n=3) | 50.766 ± 38.848 (n=3) |
| soft LQBC (reference) | 0.3 | 3/3 | 0.228 ± 0.344 (n=3) | 0.371 ± 0.436 (n=3) | 44.348 ± 42.719 (n=3) |
| soft LQBC (reference) | 1 | 3/3 | 0.695 ± 0.030 (n=3) | 0.923 ± 0.013 (n=3) | 92.009 ± 2.070 (n=3) |
| soft LQBC (reference) | 3 | 3/3 | 0.643 ± 0.006 (n=3) | 0.926 ± 0.015 (n=3) | 91.454 ± 1.371 (n=3) |
| soft LQBC (reference) | 10 | 3/3 | 0.686 ± 0.010 (n=3) | 0.946 ± 0.008 (n=3) | 86.427 ± 1.737 (n=3) |
| soft LQBC + Q-norm (phase 2) | 1 | 3/3 | 0.718 ± 0.028 (n=3) | 0.941 ± 0.010 (n=3) | 69.790 ± 5.128 (n=3) |
| soft LQBC + Q-norm (phase 2) | 3 | 3/3 | 0.705 ± 0.016 (n=3) | 0.949 ± 0.010 (n=3) | 43.376 ± 11.187 (n=3) |
| soft LQBC + Q-norm (phase 2) | 10 | 3/3 | 0.629 ± 0.035 (n=3) | 0.930 ± 0.015 (n=3) | 20.085 ± 15.348 (n=3) |

## Pre-registered judgement (roadmap §1)

| 假設 | 判定 | 根據 |
|---|---|---|
| Q1：Q 正規化在 λ₂ 10 讓 AUC 和 last-5 都低 ≥ 0.10 | 成立 | 原本 − 正規化：AUC +0.455（3/3 seeds 為正），last-5 +0.623（3/3 seeds 為正） |
| Q2（描述）：last-5 差 λ₂ 10 > λ₂ 1 | 是 | λ₂ 1：+0.002（1/3 seeds 為正）；λ₂ 10：+0.623（3/3 seeds 為正） |
| Q3（描述）：不正規化時 λ₂ 30 和 10 差 < 0.05，λ₂ 100 才掉 | λ₂ 30 − λ₂ 10 = -0.571；λ₂ 100 − λ₂ 10 = -0.607 | AUC 平均 |
| Q4（描述）：BC 佔 actor loss 的比例，原本隨 Q 長大下降、正規化後不降 | 看圖右下 | 損失大小的近似，不是梯度 |
| Q5：Q 正規化下 soft LQBC 在 λ₂ 1 或 10 的 AUC 比 RL+BC 高 ≥ 0.05（≥ 2/3 seeds） | 成立（λ₂ 10） | soft − const（都加 Q 正規化）：λ₂ 1 -0.012（1/3 seeds 為正）；λ₂ 10 +0.363（3/3 seeds 為正） |
| Q6（描述）：soft + Q 正規化 λ₂ 10 也卡住（last-5 < 0.5） | 否 | last-5 0.930 ± 0.015 (n=3) |
| Q7（描述）：各組最好的 λ₂ 的 AUC | — | const λ₂ 10 0.721；qnorm λ₂ 1 0.730；soft λ₂ 1 0.695；softqn λ₂ 1 0.718 |
