# EXP_J1: teacher roll-in + Q-filtered BC (methods A and B′) vs JSRL, exp_001 setting

Status: 2026-12-19, written before any result; set up and run by Claude on GPU 1 (launcher `scripts/run_exp_j1.sh`).
User request (2026-12-19): run both methods on the n50 and n75 teachers, seeds 1 and 2, with figures.

## Why

In exp_001 (sparse StackCube, zero demos, SAC), JSRL beats soft LQBC on AUC: 0.754 vs 0.689 with n75 (15%) and
0.664 vs 0.324 with n50 (6.6%). Diagnosis from the run data (`results/exp_001/exp6_anchors`):
1. soft LQBC's teacher never executes. Its critic only sees student actions, so Q(s, aᵀ) is extrapolated. At 0.4M
   steps (student 0.05, teacher 0.15) the critic already rates the student higher on 89% of states, and the BC
   weight drops 0.49 → 0.32 (premature release; the curve dips at 0.35–0.4M).
2. While Q ≈ 0 (no reward yet), σ(ΔQ/T) ≈ 0.5: plain BC toward a 6.6–15% teacher, which rarely produces successes.
3. JSRL's teacher prefix puts the student in late-task states, and the teacher's executed transitions, rewards
   included, go into the SAC replay buffer (`exp_001_sac_baselines.py`, `replay.add_batch(obs, exec_act, ...)`).

Also measured: soft LQBC's mean BC weight hardly tracks teacher quality (AntMaze n100 0.33 vs n300 0.31; StackCube
stays 0.25 while the student is at 0.95 vs a 0.15 teacher), and JSRL uses the weaker teacher longer (n50: prefix 0
at 0.85M, 0.39M teacher steps; n75: 0.65M, 0.33M). The user's hypothesis to test: our method should use a
weak teacher less and a good teacher more.

## Methods (both: teacher executes a prefix, its transitions go into replay; live teacher labels every step)

| | method A `roll_soft` | method B′ `qhand` |
|---|---|---|
| Who acts | JSRL-Curriculum prefix: first h steps teacher, h from 50, −5 when the 20-episode training return ≥ 90% of the best (same code and settings as `jsrl`) | Per lane and episode: the teacher acts from the start until **both critics agree the student is better**: max_i [Q_i(s,aᵀ) − Q_i(s,μ(s))] < −ε for 2 steps in a row; then the student acts to the end (never back). 20% of lanes per episode are student-only. No handover during warm-up (10K steps) |
| BC term | soft LQBC: λ₂ σ(ΔQ/T) ‖μ(s) − aᵀ‖², ΔQ = min Q(s,aᵀ) − min Q(s,μ(s)) | λ₂ σ(min_i [Q_i(s,aᵀ) − Q_i(s,μ(s))] / T) ‖μ(s) − aᵀ‖²: imitate only where both critics agree the teacher is better (arm `soft_lcb`) |
| Fixed values | T 0.3, λ₂ 1.0, labels every step (buffer 1M, BC batch 128) | same; ε 0.05, patience 2, student-only 0.2 |

Everything else = exp_001 (SAC 256×256, LayerNorm twin critic, γ 0.99, τ 0.005, lr 3e-4, UTD 0.125, batch 256,
α₀ 0.05, 256 envs, 3M steps, eval every 50K × 128 episodes, student-only deterministic eval).
Code: `experiments/exp_001_sac_baselines.py` (`--arm roll_soft|qhand`, class `QHandover`),
`experiments/exp6_sac_lqbc.py` (arm `soft_lcb`, `compute_arm_q_gap`); tests `test_qhand_*`, `test_soft_lcb_*`.

Why B′ should adapt to the teacher: while the critics are unsure (early), the teacher keeps the whole episode
(like JSRL's first stage). As soon as both critics agree the student is better in a state, the teacher stops
acting there. A weak teacher is overtaken early, so it acts less; a good teacher acts longer. The same per-critic
gaps decide imitation: no BC where the critics disagree.

## Runs

Teachers `teachers/exp5_demo_count/stackcube_n50.pt` (6.6%) and `stackcube_n75.pt` (15.0%); seeds 1, 2.
- Smoke: both arms, n50, seed 1, 60K steps, W&B offline. Passes if both complete with ≥ 2 finite evals, BC
  diagnostics present, and teacher steps > 0.
- Formal: 2 arms × 2 teachers × 2 seeds = 8 runs, seed-major (seed → teacher → arm).
- References on the same machine (exp_001 has no local curves for them), after the formal runs: `jsrl` n75 and
  `soft_lqbc` n50 (T 0.3, λ₂ 1), seeds 1–2 = 4 runs. Curves for `jsrl` / `e1` / `tgrl` n50 and
  `soft_lqbc` / `lqbc` / `sac` n75 come from `results/exp_001` (other machines).
- At most 3 GPU-1 runs at once (shared pool); status `runs/tmp2/EXP_J1/status`; rows in `results/running.md`.

## Judgement (fixed now, before any result)

AUC = mean eval success_at_end over the 60 evals; last-5 = mean of the last 5 evals. With 2 seeds, "X beats Y"
= mean difference ≥ 0.03 **and** X ahead in both seeds (paired by seed number, same-machine runs only);
otherwise a tie. exp_001's 4-seed means (other machines) are reported next to them, not used in the rule.

1. **Performance:** A (and B′) beat JSRL on AUC with the n50 teacher and with the n75 teacher → "beats JSRL".
   JSRL comparison: n75 vs the local `jsrl` s1–s2 references; n50 vs exp_001's `jsrl_n50_s1/s2` (other machine:
   reported as indicative).
2. **Roll-in helps soft LQBC:** A and B′ vs soft LQBC (n50: local reference s1–s2; n75: exp6 anchors s1–s2).
3. **The user's hypothesis (adaptivity):** a method "adapts to the teacher" if it executes the better teacher more
   (teacher steps total, n75 > n50 in both seeds) **and** imitates it more (mean BC weight over training,
   n75 > n50 in both seeds). Expected: B′ yes; A no on execution (it inherits JSRL's schedule, which used n50 more).
   Two teachers is a weak test; the teacher ladder (n25 1%, n200 49%) is the next step if B′ passes.

## Progress

- 2026-12-19: analysis, code, CPU tests (26 pass: `test_exp_001_sac_baselines.py`, `test_exp6_sac_lqbc.py`,
  `test_maze_env.py`).
- 10:58 chain started (`bash scripts/run_exp_j1.sh run`); smoke PASSED 11:00 (both complete, finite, ~2860 SPS alone;
  ~1500 SPS with 3 runs at once → ~33 min per 3M run). Formal rows 374–385 of `results/running.md`.
- Early observation (n50 s1, not a result): B′ hands over at step ~4–5 of 50 from 0.15M on, while the student's
  success is still 0; both critics rate μ(s) above aᵀ in early-episode states.推測: the SAC actor is trained to
  maximise the critic, so μ(s) sits at a maximum of the critic's own errors and Q(s, μ(s)) ≥ Q(s, aᵀ) almost
  everywhere; any ΔQ that compares against μ(s) is biased toward the student (this would also explain soft LQBC's
  premature release in exp_001). Not changed mid-run (rules are fixed); a fix would compare the teacher against
  realised returns instead of the actor's own Q.
