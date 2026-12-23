# exp_prefill peg_rl: 100k teacher prefill + Soft Q-BC (PegInsertion RL 19%, PegInsertionSide-v1 (sparse, pd_joint_delta_pos), 4M steps)

![fig](fig_prefill_peg_rl.png)

| Arm | teacher exec | AUC | last-5 | source |
|---|---|---|---|---|
| RL + const BC | 0 | 0.700 | | table (exp_final_3a_ii, n=3) |
| Soft Q-BC | 0 | 0.651 | | table (exp_final_3a_ii, n=3) |
| JSRL | 0.28M | 0.586 | | table (exp_final_3a_ii, n=3) |
| SAC | 0 | 0.000 | | table (exp_002 anchors, n=4) |
| IBRL soft | per-step | 0.633 | | results/exp_ibrl (n=3) |
| **Prefill-100k + Soft Q-BC** | 0.10M | **0.695 ± 0.025** | 0.958 ± 0.014 | this experiment (n=3) |

## Per seed

| seed | status | steps | AUC | last-5 | first eval ≥ 0.8 | soft weight (2M+) | Q end |
|---|---|---|---|---|---|---|---|
| 0 | completed | 4.00M | 0.719 | 0.942 | 1.25M | 0.351 | 95.7 |
| 1 | completed | 4.00M | 0.670 | 0.970 | 1.25M | 0.356 | 96.4 |
| 2 | completed | 4.00M | 0.697 | 0.961 | 1.25M | 0.365 | 94.4 |

## Pre-registered criteria (roadmap/exp_prefill_2 §4)

1. vs 0%-exec arms: ΔAUC vs const BC -0.005 (1/3 seeds above), vs Soft Q-BC +0.044 (3/3 above); need ≥ +0.03 and 3/3 for both → **FAIL**
2. vs JSRL (0.10M vs 0.28M teacher steps): ΔAUC +0.109 (3/3 above); need ≥ +0.03 and 3/3 → **PASS**
3. last-5 ≥ 0.90: 3/3 seeds; last-5 SD 0.014

Runs read from `/home/chichigod/rl/final_project/q_temperature_ibrl/results/exp_prefill/peg_rl/run_data`; Soft Q-BC / JSRL curves from results/exp_plot/run_data/exp_final_3a_ii/peg_rl22 (the table's runs), const BC curves from the shared W&B project exp_002 td3_25pct (run_data/ref/, n=4).
