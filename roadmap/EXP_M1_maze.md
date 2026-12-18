# EXP_M1: the exp_001 SAC comparison on D4RL mazes (PointMaze / AntMaze)

Status: 2026-12-18, set up and run by Claude on GPU 1 (launcher `scripts/run_exp_m1.sh`).

## Why

Teammates' suggestion (2026-12-17): try the maze series as a second domain besides ManiSkill StackCube. exp_001 is
being run by someone else; EXP_M1 asks the same question on a different domain: with a weak frozen BC teacher and
zero demos for the learner, do our methods (E1, LQBC, soft LQBC) beat plain SAC and the teacher-guided baselines
(JSRL, TGRL)?

## Environment (new code)

- `experiments/maze_env.py`: gymnasium-robotics 1.2.4 PointMaze-v3 / AntMaze-v4 (MuJoCo 2.3.7) behind the
  ManiSkill vector-env interface the workers use. `maniskill_core.make_stackcube_env(env_id="maze/<name>")` returns
  it, so `exp6_sac_lqbc.py` and `exp_001_sac_baselines.py` run unchanged with `--env-id maze/<name>`.
  - obs = observation + achieved_goal + desired_goal (PointMaze 8, AntMaze 31); actions in [−1, 1].
  - Sparse reward: 1 while within 0.45 of the goal. `continuing_task=True`: the episode does not end at the goal,
    so `success_at_end` (main metric, as in exp_001) means "at the goal at the last step".
  - All envs end together at the horizon (as ManiSkill), with `final_info.episode` {success_at_end, success_once, return}.
  - Python loop over N MuJoCo envs on CPU (PointMaze ~20K SPS, AntMaze ~2.7K SPS per core with 64 envs).
- D4RL data (Minari 0.5.3) in `/tmp2/kevinlien/Q_temperture/artifacts/minari`: pointmaze umaze-v2 / medium-v2,
  antmaze umaze-v1 / umaze-diverse-v1 / medium-play-v1. Open-loop replay of dataset actions in our env reproduces
  the dataset xy exactly (0.000 error over 50 steps), so the MuJoCo 2.3.7 vs 3.1 warning does not matter.
- Tasks (D4RL evaluation tasks, fixed goal cell, goal jittered ±0.25 cell):

  | env id | horizon | start | goal |
  |---|---|---|---|
  | maze/pointmaze-umaze | 300 | random cell | (1,1) |
  | maze/pointmaze-medium | 600 | random cell | (6,6) |
  | maze/antmaze-umaze | 700 | (3,1) | (1,1) (around the U) |
  | maze/antmaze-medium | 1000 | (1,1) | (6,6) |

  Minari's `eval_env` spec for antmaze/umaze-v1 says start (1,3) → goal (3,3), a 2-cell straight path that the data
  never travels (every umaze-v1 episode goes (3,1) → (1,1)); we use the data's task (the D4RL one). A test pins it.

## Pilot findings (2026-12-18 01:00–02:00)

- PointMaze is too easy for this question: plain SAC, zero demos, 32 envs, UTD 0.5, reaches 100% on
  PointMaze-Medium by 100K steps (random start cells; the goal is reached often by chance). Dropped.
- BC teachers on PointMaze reach the goal (success_once 0.7–0.9) but do not stay (success_at_end ≤ 0.15): the
  PointMaze data moves on to a new goal after reaching one.
- AntMaze: plain SAC stays at 0 (pilot). BC teachers: see below.

## Teachers (`experiments/exp_m1_teacher.py`)

BC on N randomly chosen D4RL episodes, MLP 1024×3, dropout 0.5, lr 1e-4, batch 256 (the exp5 / IBRL recipe of the
StackCube n75 teacher), checkpoint every 20K steps, each checkpoint evaluated on the task above (100 episodes).
Saved in the `FrozenTeacher` format. Selection: a weak teacher, success_at_end near 0.15–0.30 (exp_001's n75
teacher is 0.15), copied to `teachers/maze/<maze>_bc.pt`.

Results (100-episode screen; the chosen two re-checked on 256 new episodes, seed 4242):

| maze | N | 20K | 60K | 100K | 120K | chosen |
|---|---|---|---|---|---|---|
| antmaze-umaze | 10 | 0 | 0 | 0 | — | |
| antmaze-umaze | 30 | 0 | 0 | 0 | 0 | |
| antmaze-umaze | 100 | 0 | 0.02 | 0.10 | 0.16 | **n100 = 0.19** (256 ep) |
| antmaze-umaze | 300 | 0 | 0.03 | 0.18 | 0.45 | **n300 = 0.34** (256 ep) |
| antmaze-medium | 10 / 100 / 300 | 0 | 0 | 0 | 0 (to 140K) | none: dropped |
| antmaze-umaze, all 1430 episodes, 256×256, no dropout (sanity) | 1430 | — | 0.60 at 50K | | | (BC ceiling check) |

Teachers: `teachers/maze/antmaze-umaze_n100.pt` (0.19, like exp_001's n75 = 0.15) and `antmaze-umaze_n300.pt`
(0.34), each with a `.json` record. AntMaze-Medium is dropped: BC on medium-play stays at 0 (as in D4RL).

## Design

| | exp_001 / exp6 (StackCube) | EXP_M1 (AntMaze) |
|---|---|---|
| Learner | SAC, actor 256×256 (log σ init −2, max −1.6), twin LayerNorm critic | same |
| γ / τ / lr / batch / α₀ | 0.99 / 0.005 / 3e-4 / 256 / 0.05, target entropy −act_dim | same |
| Envs | 256 GPU envs | **32 CPU MuJoCo envs** (an episode round = 32 × H steps) |
| UTD | 0.125 | **0.5** (fewer envs; plain SAC at 0.125 makes too few updates) |
| Steps | 3M | **2M** |
| Eval | every 50K, 128 episodes | every 50K, **64** episodes (32 envs × 2) |
| Demos for the learner | 0 | 0 |
| Teacher | MLP BC n75 (0.15) | MLP BC on N D4RL episodes: **n100 (0.19)** and **n300 (0.34)** = 2 settings |
| soft LQBC | T 0.3, λ₂ 1.0 | same |
| E1 / JSRL / TGRL | exp_001 defaults | same (JSRL horizon step ⌈H/10⌉) |

Arms: `sac`, `lqbc`, `soft_lqbc` (exp6 worker), `e1`, `jsrl`, `tgrl` (exp_001 worker). Seeds 0–2.
Plain SAC ignores the teacher, so it runs once per seed (under n100) and is shared by both settings:
3 seeds × (6 + 5) = 33 runs × 2M steps (~65 min each at ~600 SPS, 3 at a time: ~12 h).

## Run order

1. CPU tests: `bash scripts/run_exp_m1.sh test` (`experiments/test_maze_env.py`).
2. `bash scripts/run_exp_m1.sh run` (detached, status `runs/tmp2/EXP_M1/status`):
   smoke = the 6 arms on the first setting (n100), seed 0, 30K steps, W&B offline; passes when every run completes with
   finite metrics; then the formal runs seed-major (seed → setting → arm), at most 3 GPU-1 jobs at once (shared pool).
3. Status page: `results/running.md` (EXP_M1 table + `running_fig_m1.png`).

Metrics: AUC = mean eval success_at_end over all evals; last-5 mean; success_once as a secondary metric.

## Progress

- 2026-12-18 01:00–01:30: adapter, tests (6 pass), teachers, pilots (above).
- 01:30 chain started (`bash scripts/run_exp_m1.sh run`); smoke rows 298–303 PASSED 01:35 (all 6 arms complete,
  finite; ~520–680 SPS; E1 teacher fraction 0.49, JSRL 1.0 at the start as designed).
- 01:36 formal runs started (rows 304–336 of `results/running.md`).
