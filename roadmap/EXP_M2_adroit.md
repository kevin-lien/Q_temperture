# EXP_M2: the EXP_M1 comparison on D4RL Adroit Pen (sparse)

Status: 2026-12-19, written 01:50 before any formal result; set up and run by Claude on GPU 1
(launcher `scripts/run_exp_m2.sh`). Tuning comes later (user, 2026-12-19): every arm uses its EXP_M1 setting.

## Why

EXP_M1 (AntMaze-UMaze) gave soft LQBC the best AUC under both teachers. One domain is not enough: AntMaze rewards
locomotion that per-state imitation teaches well. EXP_M2 asks the same question on a different kind of task, a
dexterous in-hand rotation with a 24-DoF hand, where the teacher comes from 25 human demos (D4RL `pen/human-v2`).
EXP_M1-b's `const_bc` arm (SAC + constant-weight BC, no Q-filter) is included from the start.

## Environment (new code)

- `experiments/maze_env.py`, task `adroit/pen`: gymnasium-robotics `AdroitHandPenSparse-v1` (MuJoCo) behind the
  same ManiSkill vector-env interface as EXP_M1; `maniskill_core` routes `adroit/<task>` to it, so the
  `exp6_sac_lqbc.py` and `exp_001_sac_baselines.py` workers run unchanged with `--env-id adroit/pen`.
  - obs 45, action 24 in [−1, 1], horizon 200 (the D4RL pen horizon; the env never terminates early).
  - Sparse reward: 10 when the pen is within 0.075 of the goal position and its orientation similarity > 0.95,
    else −0.1. Goal orientation random each episode.
    The adapter returns (r + 0.1) / 10.1 = **1 when solved, else 0**, the maze / StackCube scale (a positive affine
    map with no termination: same optimal policy; keeps soft LQBC's T 0.3 and SAC's α₀ comparable across domains).
  - Success = `info["success"]` at the last step (`success_at_end`, the main metric, as in exp_001 / EXP_M1);
    `success_once` reported as secondary.
- Data: Minari `D4RL/pen/human-v2`, 25 human episodes × 200 steps.
- Test: `experiments/test_maze_env.py::test_adroit_pen_interface`.

## Teacher (`experiments/exp_m1_teacher.py --maze pen`)

Same recipe as EXP_M1 (MLP 1024×3, dropout 0.5, lr 1e-4, batch 256) on N of the 25 human episodes, trained on CPU.
Selection target: a weak teacher, success_at_end ≈ 0.15–0.25 (exp_001 n75 = 0.15, EXP_M1 n100 = 0.19).

Screen (100 episodes):

| N | step | end | once |
|---|---|---|---|
| 25 | 10K | 0.47 | 0.62 |
| 10 | 10K | 0.42 | 0.61 |
| 5 | 2K / 4K / 6K / 8K / 10K | 0.29 / 0.29 / 0.28 / 0.27 / 0.29 | 0.43 / 0.40 / 0.42 / 0.41 / 0.37 |
| 2 | 2K / 4K / 6K / 8K / 10K | 0.10 / 0.11 / 0.09 / 0.07 / 0.08 | 0.22 / 0.26 / 0.25 / 0.25 / 0.25 |

Success hardly moves after 2K steps (5 episodes = 1000 transitions are fitted fast). Re-check on 256 new
episodes (seed 4242): N=5 @2K **0.27** (once 0.43), N=5 @10K 0.31, N=2 @4K 0.09; a zero-action policy scores
0.00 (once 0.07), so the teacher's 0.27 is real skill, not goals that start already solved.

Chosen: **N=5, 2K steps, success_at_end 0.27** (256 episodes) → `teachers/adroit/pen_n5.{pt,json}`, tag `n5`;
between EXP_M1's n100 (0.19) and n300 (0.34). N=2 (0.09) is weaker than any teacher we have used; not run.

## Design

| | EXP_M1 (AntMaze) | EXP_M2 (Pen) |
|---|---|---|
| Learner | SAC, actor 256×256, twin LayerNorm critic, γ 0.99, τ 0.005, lr 3e-4, batch 256, α₀ 0.05 | same |
| Envs / UTD | 32 CPU MuJoCo envs, UTD 0.5 | same |
| Steps | 2M (H 700) | **1M** (H 200: 5000 episodes of training data, vs 2860 in EXP_M1) |
| Eval | every 50K, 64 episodes | same |
| Demos for the learner | 0 | 0 |
| Teacher | MLP BC, n100 (0.19), n300 (0.34) | MLP BC on human demos, one setting (above) |
| soft LQBC | T 0.3, λ₂ 1.0 | same |
| `const_bc` | w 0.33, λ₂ 1.0 | same (w not re-measured on Pen: it is soft LQBC's AntMaze mean) |
| E1 / JSRL / TGRL | exp_001 defaults | same (JSRL horizon step ⌈H/10⌉ = 20) |

Arms: `sac`, `const_bc`, `lqbc`, `soft_lqbc` (exp6 worker), `e1`, `jsrl`, `tgrl` (exp_001 worker). Seeds 0–2.
7 arms × 3 seeds = 21 runs × 1M steps (~35 min each, 3 at a time).

## Judgement (fixed now, before any result)

Same rule as EXP_M1-b. Pair seeds by number; "A beats B" on a metric (AUC = mean eval success_at_end over all
evals; last-5 = mean of the last 5 evals) if the mean difference is ≥ 0.03 and A is ahead in all 3 seeds;
otherwise a tie.

1. **Replication of EXP_M1:** soft LQBC beats SAC, JSRL, E1 and TGRL on AUC → EXP_M1's ranking holds on a second
   domain. If JSRL or E1 beats soft LQBC → the AntMaze result does not generalize; report which arm wins.
2. **Q-filter (with EXP_M1-b):** soft LQBC beats `const_bc` on AUC → the Q-filter matters on Pen; tie or
   `const_bc` ahead → BC regularization explains the gain on Pen.
3. **soft vs hard:** soft LQBC vs LQBC, same rule.
4. Plain SAC near 0 is expected (sparse reward, 24-D action); if SAC itself solves Pen, the task is too easy for
   the question and the comparison is reported as uninformative.

## Run order

1. CPU tests: `bash scripts/run_exp_m2.sh test` (`test_maze_env.py`, `test_exp6_sac_lqbc.py`).
2. `bash scripts/run_exp_m2.sh run` (setting `pen:n5`) (detached, status `runs/tmp2/EXP_M2/status`).
   The chain waits until all 6 EXP_M1-b runs have started (user: M1-b first), then shares EXP_M1's slot lock and the
   one 3-slot GPU-1 pool. Smoke = the 7 arms, seed 0, 30K steps, W&B offline; passes when every run completes with
   finite metrics; then the 21 formal runs seed-major (seed → arm).
3. Status page: `results/running.md` (EXP_M2 table + `running_fig_m2.png`).
4. Results: `python experiments/exp_m1_results.py m2` → `results/EXP_M2/`.

## Progress

- 2026-12-19 01:15–02:00: Adroit adapter + test, teacher screen on CPU (`taskset -c 10-13`, GPU hidden), teacher
  `pen_n5` chosen, launcher `scripts/run_exp_m2.sh`. CPU mini-smoke of all 7 workers on `adroit/pen` (1.6K
  steps, GPU hidden): all complete, finite.
- 01:45 chain launched; 01:50 stopped before any run and relaunched after the 0/1 reward mapping (above).
