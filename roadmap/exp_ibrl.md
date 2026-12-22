# exp_ibrl: IBRL soft on the SAC backbone, in the six settings of the Results table (talk slide 19)

Purpose: a fifth column for the table "RL + const BC | Soft Q-filter | JSRL | SAC" (AUC, mean of 3 seeds):
IBRL (Hu et al. 2023) with the soft Q comparison, so IBRL soft can be compared with those numbers in the
very same setting (same teachers, env flags, SAC backbone, eval schedule, seeds).

## What IBRL soft is here
- Backbone: the exp6 SAC (`SACLQBCAgent`, arm `sac`): TanhGaussian actor, twin LayerNorm critic, auto-alpha,
  backup_entropy False, zero demos, no BC term.
- Execution (as the TD3 `ibrl_soft` arm of `experiments/maniskill_compare.py`): every step the teacher's action
  is executed with probability sigma((Q(s, a_T) - Q(s, a_L)) / T), T = 0.2 (`ActionSelector(mode="soft")`).
- TD target (new, `SACLQBCAgent(boot_rule="soft")`): at s' the target critic also scores the teacher's action;
  the bootstrap value is Q'(s', a_T) with probability sigma((Q'(s', a_T) - Q'(s', a_L)) / T), else Q'(s', a_L),
  where a_L ~ pi(.|s'). No entropy term in the target, so it is a pure Q comparison (as EXP_B8 did for TD3).
  Both the eager and the CUDA-graph update paths apply it. `--ibrl-boot hard` / `none` are available as ablations.
- Metrics: the selector's `exec/teacher_fraction*`, `exec/q_gap_*`, plus `exec/boot_teacher_fraction` (last
  update batch), `exec/boot_teacher_fraction_total`, `exec/teacher_boot_queries`.

## Code
- `experiments/exp6_sac_lqbc.py`: `BOOT_RULES`, ctor args `boot_teacher`, `boot_rule`, `boot_temperature`,
  `_bootstrap_q`, `boot_metrics`; eager `_critic_step` and the graph `body()` use `_bootstrap_q`.
- `experiments/exp_001_sac_baselines.py`: arm `ibrl_soft`, flags `--ibrl-temperature 0.2`, `--ibrl-boot soft`.
- `experiments/test_exp_001_sac_baselines.py`: `test_ibrl_soft_selector_and_bootstrap_with_sac_agent` (hard
  target = r + gamma m max(Q'_T, Q'_L); soft extremes; metrics; selector), `test_ibrl_soft_arm_is_registered`.
- `scripts/run_exp_ibrl.sh`: test | list | smoke | run | status | results. 18 jobs = 6 settings x seeds 0 1 2.
- `experiments/exp_ibrl_results.py`: AUC / last-5 per run (as exp_final_results), table next to the slide's
  numbers, `results/exp_ibrl/{results.md,results.json,fig_exp_ibrl_table.png,fig_exp_ibrl_curves.png}`;
  `--wandb` logs the table and figures to one W&B figure run (project / entity from the env, as the workers).

## Settings (teacher file, worker flags)
| Row of the table | teacher tag | file | flags (plus worker defaults) | steps |
|---|---|---|---|---|
| StackCube RL 15% | rl14 | teachers/stackcube_18pct.pt | StackCube-v1, pd_ee_delta_pos, sparse | 3M |
| StackCube BC 12% | n75 | teachers/exp5_demo_count/stackcube_n75.pt | same | 3M |
| PegInsertion RL 19% | peg_rl22 | teachers/peginsertionside/peg_td3_25pct.pt | PegInsertionSide-v1, pd_joint_delta_pos, sparse | 4M |
| PegInsertion BC 26% | peg_bc25 | teachers/peginsertionside/peg_bc25.pt | same | 4M |
| AntMaze RL 23% | td3_19pct | teachers/maze/antmaze-umaze_td3_19pct.pt | maze/antmaze-umaze, 32 envs, eval 32x64, UTD 0.5 | 2M |
| AntMaze BC 19% | n100 | teachers/maze/antmaze-umaze_n100.pt | same | 2M |

Reference numbers (table cells) come from results/exp_final_3a_ii, results/exp_final_3b, results/EXP_M1 and
results/exp_002 (listed in `exp_ibrl_results.SOURCES`).

## Status
- 2026-12-23: code + CPU unit tests (27 pass) + a 300-step CPU smoke of the worker (sim_backend cpu, W&B offline)
  done on the laptop. No formal run yet (no GPU allotted: the H100 pod is paused for cost, the lab GPU-1 chains
  are the teammates'). Run with `bash scripts/run_exp_ibrl.sh run` on a GPU machine with the maniskill3 env
  (`EXP_IBRL_PYTHON`, `EXP_IBRL_GPU`, `MINARI_DATASETS_PATH` for AntMaze).
