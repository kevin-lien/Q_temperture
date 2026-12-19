# EXP_B8: EXP_B7 settings 1–4 with SAC (n-step 1)

Status: started 2026-12-16 14:30 (Claude runs it on GPU 1; launcher `scripts/run_exp_b8.sh`).

## Why

After the 2026-12-16 meeting, the professor's view was that a TD3 learner is an odd choice here; the standard choice
for this comparison is SAC. EXP_B7 also used n-step 3; EXP_B8 uses 1-step targets. Everything else stays as in
EXP_B7 settings 1–4, so B8 vs B7 isolates the learner (TD3 n-step 3 → SAC n-step 1).

## Design

| | EXP_B7 settings 1–4 | EXP_B8 |
|---|---|---|
| Learner | TD3-style (deterministic actor, dropout 0.5, noise 0.1, target actor) | SAC (tanh-Gaussian actor, learned α, no target actor) |
| n-step | 3 | **1** |
| γ / UTD / lr | 0.99 / 0.5 / 1e-4 | same |
| Width / batch / envs | 256 / 256 / 256 | same |
| Steps | 1M (+ 2M extensions in B7-2) | **2M** |
| Replay | 1M (2M in B7-2) | 2M (the demos are never overwritten) |
| Demos N | 10, 20, 25, 50 | same files |
| Teacher | MLP BC (IBRL recipe), trained on the same N demos | **the same B7 teacher files** (success 0.002, 0.004, 0.004, 0.059) |
| Arms | IBRL soft, E1, LQBC, TD3 + demos | IBRL soft, E1, LQBC, **SAC + demos** (no teacher) |
| Seeds | 0, 1, 2 | 0, 1, 2 |

4 N × 4 arms × 3 seeds = 48 runs × 2M steps.

### SAC details (`experiments/exp_b8_sac.py`, `exp_b4_run.py --algo sac`)

- Actor: trunk Linear-LayerNorm-ReLU × 2 (width 256, no dropout), heads μ and log σ (log σ squashed into [−5, 2]),
  a = tanh(μ + σε). Acting samples; evaluation ("student alone, no noise") uses tanh(μ).
- Critic: the same twin critic as B7, Polyak target (τ 0.01); no target actor.
- TD target: y = r + γ (Q_t(s', a*) − α log π(a_L'|s')), a_L' ~ π(·|s'); a* = a_L' or the teacher's a_T(s') by the
  arm's bootstrap rule (IBRL soft: P(T) = σ(10 ΔQ / Q_max)). The entropy bonus is always the student's at s', so the
  IBRL choice stays a pure Q comparison.
- Actor loss: α log π(a|s) − min Q(s, a). LQBC adds its Q-filtered BC term on tanh(μ(s)) (unchanged).
- α: learned, start 1, target entropy −act_dim (CleanRL / ManiSkill baseline), same lr 1e-4.
- Arms are unchanged: who executes (IBRL soft Q choice; E1 p = 0.6(1−EMA) with probe envs; LQBC and SAC student only)
  and which next action the TD target uses (IBRL: soft choice; E1 / LQBC / SAC: student).

## Hypotheses

- H1: with SAC too, IBRL soft is hurt by a near-zero teacher at N = 20/25 (it executes the teacher ~50% of steps),
  while E1 / LQBC are not.
- H2: at N = 50 (teacher 0.059) all arms learn.
- H3 (open, from B7): do E1 / LQBC beat plain SAC + demos, or only match it?

## Run order

1. CPU tests (`bash scripts/run_exp_b8.sh test`: 20 tests, incl. 4 new SAC tests).
2. Smoke, cut-in (rows 245–249): the 4 arms × N = 25, seed 0, 30K steps (checkpoint every 12.8K), then LQBC resumed
   to 45K. Passes when every run completes with finite metrics, α < 1 and the resume works; the chain stops otherwise.
3. Formal (rows 250–297), normal queue, seed-major: seed 0 → 1 → 2; within a seed N = 20, 25, 50, 10 (N = 10 last:
   every arm was 0 in B7); within an N: IBRL, E1, LQBC, SAC.
4. At the end the chain runs `exp_b_results.py b8` → `results/EXP_B8/` (per-N figures, AUC vs N, tables).

Metrics: AUC = mean student success over the evals at 50K–2M (and 50K–1M for B7 comparison), F512 after 2M.

## Progress

- 2026-12-16 14:20: EXP_B7 paused (scheduler stopped; its 3 running 2M runs finish). B7 tables → `results/running_storage.md`.
- 2026-12-16 14:25 chain start; 14:28–14:38 smoke (rows 245–249) PASSED: all 4 arms finite, α 1 → 0.35 by 30K
  (LQBC 0.17 by 45K), LQBC resume 25.6K → 45K OK. Early soft Q ≈ 95 = α·H/(1−γ) (entropy bonus dominates until α drops).
- 14:38 formal start. 14:46 row 252 (LQBC d20 s0) failed: CUDA out of memory at the CUDA-graph capture (two B8 runs at
  3.8 GB + LQBC with a 2M label buffer ≈ 4.2 GB > 12 GB). Fix (14:49, chain restarted, running runs untouched):
  LQBC label buffer back to the B7 default 1M (the most recent 1M visited states; replay stays 2M for every arm),
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, a start needs ≥ 4.3 GB free on GPU 1 (checked after the previous
  run has captured its graph), and runs that fail with out-of-memory are moved aside (`*.oom-*`) and re-queued.
