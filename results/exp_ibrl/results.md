# exp_ibrl: IBRL soft vs the talk's Results table (AUC, mean of 3 seeds)

IBRL soft = `experiments/exp_001_sac_baselines.py --arm ibrl_soft` (exp6 SAC backbone; per step the teacher acts with probability sigma(dQ/0.2); the TD target bootstraps from the teacher's action under the same soft rule; no BC term, no demos). Reference columns are the table's own numbers (sources below); the SAC column is teacher-free SAC. Settings and flags: `scripts/run_exp_ibrl.sh`.

| Setting | teacher | RL + const BC | Soft Q-filter | JSRL | SAC | **IBRL soft** | last-5 | seeds done |
|---|---|---|---|---|---|---|---|---|
| StackCube RL 15% | 14.5% | 0.755 | 0.768 | 0.665 | 0.000 | 0.293 ± 0.231 | 0.535 ± 0.380 | 3/3 |
| StackCube BC 12% | 12.3% | 0.672 | 0.695 | 0.756 | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 3/3 |
| PegInsertion RL 19% | 18.6% | 0.700 | 0.651 | 0.586 | 0.000 | 0.633 ± 0.018 | 0.935 ± 0.012 | 3/3 |
| PegInsertion BC 26% | 24.2% | 0.495 | 0.549 | 0.664 | 0.000 | 0.099 ± 0.140 | 0.286 ± 0.405 | 3/3 |
| AntMaze RL 23% | 22.5% | 0.662 | 0.629 | 0.042 | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 3/3 |
| AntMaze BC 19% | 19.1% | 0.601 | 0.468 | 0.352 | 0.000 | 0.149 ± 0.084 | 0.317 ± 0.186 | 3/3 |
| **Average (6 settings)** | | 0.647 | 0.627 | 0.511 | 0.000 | 0.195 (6/6 settings) | | |

## Per seed

| Setting | seed | status | steps | AUC | last-5 | exec teacher frac | boot teacher frac |
|---|---|---|---|---|---|---|---|
| StackCube RL 15% | 0 | completed | 3.00M | 0.312 | 0.755 | 0.209 | 0.262 |
| StackCube RL 15% | 1 | completed | 3.00M | 0.000 | 0.000 | 0.385 | 0.403 |
| StackCube RL 15% | 2 | completed | 3.00M | 0.565 | 0.850 | 0.166 | 0.204 |
| StackCube BC 12% | 0 | completed | 3.00M | 0.000 | 0.000 | 0.405 | 0.405 |
| StackCube BC 12% | 1 | completed | 3.00M | 0.000 | 0.000 | 0.441 | 0.442 |
| StackCube BC 12% | 2 | completed | 3.00M | 0.000 | 0.000 | 0.463 | 0.463 |
| PegInsertion RL 19% | 0 | completed | 4.00M | 0.612 | 0.939 | 0.325 | 0.334 |
| PegInsertion RL 19% | 1 | completed | 4.00M | 0.630 | 0.947 | 0.313 | 0.324 |
| PegInsertion RL 19% | 2 | completed | 4.00M | 0.656 | 0.919 | 0.336 | 0.349 |
| PegInsertion BC 26% | 0 | completed | 4.00M | 0.000 | 0.000 | 0.368 | 0.337 |
| PegInsertion BC 26% | 1 | completed | 4.00M | 0.000 | 0.000 | 0.389 | 0.360 |
| PegInsertion BC 26% | 2 | completed | 4.00M | 0.296 | 0.859 | 0.324 | 0.302 |
| AntMaze RL 23% | 0 | completed | 2.00M | 0.000 | 0.000 | 0.340 | 0.363 |
| AntMaze RL 23% | 1 | completed | 2.00M | 0.000 | 0.000 | 0.319 | 0.340 |
| AntMaze RL 23% | 2 | completed | 2.00M | 0.000 | 0.000 | 0.334 | 0.349 |
| AntMaze BC 19% | 0 | completed | 2.00M | 0.251 | 0.478 | 0.361 | 0.347 |
| AntMaze BC 19% | 1 | completed | 2.00M | 0.150 | 0.416 | 0.352 | 0.344 |
| AntMaze BC 19% | 2 | completed | 2.00M | 0.045 | 0.056 | 0.335 | 0.329 |

## Sources of the reference numbers

- StackCube RL 15%: `results/exp_final_3a_ii/stackcube/results.json (summary rl14:*)`
- StackCube BC 12%: `results/exp_final_3b/stackcube/results.json (n75:*:1) + exp_final_3a_ii grid_2x2 (jsrl)`
- PegInsertion RL 19%: `results/exp_final_3a_ii/peginsertion/results.json (peg_rl22:*)`
- PegInsertion BC 26%: `results/exp_final_3b/peginsertion/results.json (peg_bc25:*:1) + results/exp_002/results.md (jsrl)`
- AntMaze RL 23%: `results/EXP_M1/td3_19pct/results.json (runs_td3)`
- AntMaze BC 19%: `results/EXP_M1/results.json (runs.n100)`

Runs read from `results/exp_ibrl/run_data`.
