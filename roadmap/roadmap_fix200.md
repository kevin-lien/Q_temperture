# Roadmap fix200: make the FetchPush curves match the SPReD paper

> **2026-12-07: S5–S7 superseded by `roadmap_fix300.md`** (pre-registered fair-comparison rules; the S5 curve-matching variants are not used).
> **2026-12-08:** the configs named below (`fetchpush-paperloop*.yaml`, `fix200-s5/`, `fetchpush-rlpd-utd20*.yaml`) were removed; the paper loop continues unchanged as `configs/fetchpush-fair*.yaml`. Old files: git history.

Date: 2026-12-07. Target: Figure 1 (FetchPush panel) and Table 1 (FetchPush row) of
`docs/spred2509.15981v2.pdf` (text copy: `docs/spred2509.15981v2.txt`).

## 1. What went wrong

### 1.1 Four of five methods already look like the paper; RLPD is the outlier

Pilot `artifacts/s3/concurrent-gpu0-01` (seed 1001, 1M steps, 32 envs, W&B project
`spred-fetchpush-concurrent`) compared with the paper:

| Method | Paper, 1M (Table 1, 5 seeds) | Paper curve: first reaches 0.5 (Fig. 1, read by eye) | Ours, 1M (1 seed) | Ours: first reaches 0.5 |
| --- | --- | --- | --- | --- |
| SPReD-E | 0.984 ± 0.032 | ~0.42M | 1.00 | ~0.40M |
| RLPD | 0.968 ± 0.016 | ~0.65M | 1.00 (still running) | **~0.04M** |
| Q-filter | 0.792 ± 0.016 | ~0.80M | 0.92 | ~0.80M |
| TD3 | 0.304 ± 0.272 | not reached (mean) | 0.04 | not reached |
| AWAC-r | 0.280 ± 0.076 | not reached | 0.16 | not reached |

SPReD-E, Q-filter, TD3 and AWAC-r fall within the spread you would expect from one seed.
RLPD learns about 15× earlier than in the paper. So the job is to fix RLPD (and check
AWAC-r), not SPReD.

### 1.2 Cause: RLPD gets 50× more gradient updates than it did in the paper

The author's training loop (`Standard_test.py:175-178`) updates **once per 50-step
episode**, with `agent.train(..., iterations=2)`. TD3, Q-filter and SPReD-E in our config
follow that loop. RLPD and AWAC-r instead update **after every environment step**:

| Method | Our schedule | Critic updates in 1M steps (measured) | × SPReD-E |
| --- | --- | --- | --- |
| TD3, Q-filter, SPReD-E | 2 per episode, after 10,240 replay rows | 39,796 | 1× |
| AWAC-r | 1 per env step | 999,001 | 25× |
| RLPD | 20 per env step (official UTD = 20) | ~19,900,000 (13.6M at 685k steps) | **500×** |

The paper's own timing (Figure 4, FetchPickAndPlace, 4M steps, same loop for all methods)
shows it did **not** run RLPD at 20 updates per env step:

| Method | Paper time for 4M steps | Extra time over TD3, per env step | Our measured PyTorch cost | Fits "per episode" | Fits "per env step" |
| --- | --- | --- | --- | --- | --- |
| TD3 | 2.5 h | — | — | — | — |
| AWAC-r | 3.0 h | 0.45 ms | 13.4 ms per update | 2 per episode → 0.54 ms ✔ | 1 per step → 13.4 ms ✘ (+15 h) |
| RLPD | 4.75 h | 2.0 ms | 130 ms per G=20 trigger | 20 per episode → 2.6 ms ✔ | 20 per step → 130 ms ✘ (≈ 144 h) |

(PyTorch costs are from `jax_migration_plan.md`, measured on this machine. The paper's
author code is PyTorch.)

"20 per env step" is about 30× too slow to fit 4.75 h; no hardware difference explains
that. The best-supported reading is that the paper ran every baseline in the same
episode loop: after each episode, `iterations=2` for AWAC-r and `iterations=20` for RLPD
(RLPD's recommended UTD of 20 applied per episode, not per step). That gives RLPD
≈ 398k critic updates per 1M steps, versus our ≈ 19.9M.

RLPD with 50× more updates learns much earlier. That fully explains the gap in the
graph.

This is an inference from published timings, not a confirmed author setting (fidelity
gap G04 stays open). The roadmap freezes the choice **before** looking at any new
results, so we are not tuning RLPD until it matches the paper.

### 1.3 Smaller differences (they don't explain the RLPD gap; record them, don't change them)

- Parallel collection (32 lanes) updates the policy in bursts when lanes finish
  episodes together. SPReD-E still matches the paper, so this is minor. The formal run
  (S6) uses the serial collector, which removes it.
- One seed only: TD3's paper SD is 0.27. A flat TD3 seed is normal.
- `tau = 0.005` (author code) vs `1e-3` (paper text); RLPD/AWAC `gamma = 0.99` vs
  `0.98`. Keep these as they are. Only revisit them in S5 if needed.
- Note: the W&B curves come from `artifacts/s3/concurrent-gpu0-01`;
  `artifacts/s3/concurrent-gpu0-02` was never created.

## 2. Acceptance criteria (fixed now, before any new run)

They apply to the formal 5 seeds × 1M run. Smoothing as in `configs/fetchpush.yaml`
`statistics` (trailing 5-point moving average per seed, then mean ± SD with ddof 1).

- **A1 (endpoint):** for each method, our 1M mean is within
  `max(2 × paper SD, 0.10)` of the Table 1 value.
- **A2 (ordering at 1M):** SPReD-E ≥ RLPD − 0.05; RLPD > Q-filter; Q-filter > TD3 and
  Q-filter > AWAC-r.
- **A3 (curve shape, the original complaint):** the smoothed mean first reaches 0.5:
  SPReD-E in 0.30–0.55M, and RLPD **later than SPReD-E** and in 0.45–0.85M.

A run that misses A3 for RLPD goes to S5. We don't loosen the criteria.

## 3. Steps

### S0: Freeze the baseline and the target (no code)
1. Mark `artifacts/s3/concurrent-gpu0-01` as "RLPD official UTD 20 / AWAC per-step"
   reference results. Don't delete them; they become the extra baseline in S8.
2. Digitise the FetchPush panel of Figure 1 (WebPlotDigitizer or by hand on
   `pdftoppm -r 300 -f 7 -l 8`) into `docs/paper_fig1_fetchpush.csv`
   (`method,env_steps,mean,sd`, about every 50k steps for the five methods). Also write
   `docs/paper_table1_fetchpush.json` with the Table 1 row.
3. Copy section 2 (the criteria) into `docs/fix200_acceptance.md` and commit before S4
   starts.
- **Done when:** the three files are committed.

### S1: Re-measure the cost evidence on this machine
1. Run `python -m repro.bench_learners --methods rlpd,awac_r --torch-reference --out artifacts/fix200/bench.json`.
2. Add a small script `repro/schedule_cost.py`. It takes the per-trigger costs and
   predicts the 4M-step time for each candidate schedule: RLPD 20/step, 1/step,
   20/episode, 2/episode; AWAC-r 1/step, 2/episode. It writes
   `artifacts/fix200/schedule-cost.json` with the Figure 4 values next to the
   predictions.
3. Update `repro/fidelity-gaps.md` G03/G04: "schedule inferred from Fig. 4 timing
   (per-episode, k = 2 AWAC-r, k = 20 RLPD); still not an author-confirmed value".
- **Done when:** the per-episode candidates fall within ~±50% of Figure 4 and the
  per-step candidates are more than 5× off. If not, stop and re-plan.

### S2: Add the "paper loop" config (new version, old config unchanged)
1. Create `configs/fetchpush-paperloop.yaml` as a copy of `configs/fetchpush.yaml` with:
   - `experiment.version: s3-parallel32-jax-paperloop-v1`
   - `methods.rlpd.schedule`: `mode: episode_end`,
     `warmup_unit: replay_rows_including_her`, `warmup_threshold: 10240`,
     `warmup_comparison: gt`, `critic_rounds_per_trigger: 20`,
     `actor_every_critic_rounds: 20` (one actor + temperature step per episode),
     `target_every: critic_update`. Keep everything else (10 critics, LayerNorm,
     128+128, gamma 0.99, random warmup 5000 steps).
   - `methods.awac_r.schedule`: `mode: episode_end`, `replay_rows_including_her`,
     `10240`, `gt`, `critic_rounds_per_trigger: 2`, `actor_every_critic_rounds: 1`,
     `target_every: critic_update`. Keep everything else.
2. `repro/agents/awac_jax.py`: remove the `critic_rounds_per_trigger != 1` guard
   (line 39). Run k full AWAC updates in one `jax.lax.scan` (same pattern as RLPD's
   `draw(..., rounds)`), and add k to the counters.
3. `repro/protocol.yaml`: add bindings for the changed selectors with status
   `paper_reconstruction` and source "SPReD paper Fig. 4 timing + Standard_test.py
   episode loop".
4. Tests: add `repro/test_paperloop.py`:
   - `expected_counters(rlpd, 1M)` = 397,960 critic rounds and 19,898 actor/temperature
     updates
   - `expected_counters(awac_r, 1M)` = 39,796 critic rounds and 39,796 actor updates
   - AWAC k = 2 in one call gives the same parameters as two k = 1 calls with the same
     batches and noise
   - `ready_for_update` fires only at episode end.

   Re-run all existing suites (`test_s2`, `test_parallel`, `test_jax_learners`): the
   old config must still pass unchanged.
5. Interface run: `bash scripts/train.sh --config configs/fetchpush-paperloop.yaml --stage interface --method rlpd,awac_r --run-root artifacts/fix200/interface-01`.
- **Done when:** all tests are green and the interface counters equal `expected_counters`.

### S3: Cut recording overhead (all methods; recording only, not the algorithm)
Measured in the gpu0-01 pilot, TD3 spent 4,677 s in total. Of that, 1,334 s was evaluation,
892 s checkpoints and 480 s logging. Only 1,230 s went to updates and 552 s to the
environment.
1. `recording.checkpoint.every_env_steps: 10000 → 50000`. Each checkpoint includes the
   1M-row replay, about 9 s each.
2. Add `recording.log_every_env_steps: 1000`. Currently W&B and `progress.json` are
   written every 50 steps. Training metrics are logged only on that grid; evaluation
   steps are always logged.
3. Optional: batch the 25 evaluation episodes over 25 env copies, but only if the
   per-seed evaluation bank (`repro/eval-bank.json`) can be reproduced exactly.
   Otherwise skip it.
- **Done when:** a 20k short run has identical counters and evaluation results to
  before, and SPS improves. Expected: about 1.3× for TD3/SPReD-E/Q-filter.

### S4: Pilot with the paper loop (1 seed, 1M, all methods, same seed 1001)
```bash
WANDB_PROJECT=spred-fetchpush-paperloop bash scripts/train_concurrent.sh --gpu 0 \
  --config configs/fetchpush-paperloop.yaml --stage pilot --method all \
  --run-root artifacts/fix200/pilot-paperloop-gpu0-01 --video
```
(Only RLPD and AWAC-r change. You can run `--method rlpd,awac_r` and reuse gpu0-01 for the
other three, as long as S3 didn't change their algorithm.)
- **Expected:** RLPD reaches 0.5 well after 0.3M, and SPReD-E learns first. RLPD
  SPS rises to roughly TD3/SPReD-E speed (see §4).
- **Done when (diagnostic only):** counters match S2, and RLPD reaches 0.9 no earlier
  than 0.3M. If it is still early → S5. If it never learns by 1M → S5, branch B.

### S5: Only if S4 misses. One-at-a-time checks, in this fixed order, 1 seed each
- Branch A (RLPD still too fast): (1) `gamma 0.99 → 0.98` (the shared loop's value);
  (2) no random warmup (the author loop has none); (3) 2 hidden layers instead of 3
  (RLPD's locomotion default).
- Branch B (RLPD too slow / never learns): use 1 update per env step (the other
  schedule that roughly fits Figure 4, if per-update cost were ~2 ms).
- Stop at the first setting that passes S4. Record every attempt in
  `repro/fidelity-gaps.md`, failed ones included. Don't combine changes.

### S6: Formal run (5 seeds × 5 methods × 1M, serial collector)
`launch.py` allows `formal` only with `num_envs: 1`, a `frozen_for_formal` status and a
matching S3 acceptance.
1. `configs/fetchpush-paperloop-serial.yaml`: the S4/S5 config with
   `environment.num_envs: 1` (the paper's serial loop; removes the parallel-collection
   difference).
2. Run the S3-style acceptance for this config (short run + resume check) →
   `artifacts/s3/acceptance.json` with its `config_sha256`. Then set
   `experiment.status: frozen_for_formal`.
3. Launch. With per-episode updates, every method is cheap. The paper measured about
   430 SPS serial, so about 1–1.5 h per run. Spread the 25 runs over GPU0 and GPU1, at
   most ~8 at a time (20 CPU cores). Expect about 4–6 h wall time.
   ```bash
   bash scripts/train.sh --config configs/fetchpush-paperloop-serial.yaml --stage formal --method all
   ```
   (Pick the GPU through `.env`, or add `--gpu` handling the way `train_concurrent.sh` does.)
- **Done when:** 25 completed runs, no incidents, counters match.

### S7: Analysis and report
1. Write `repro/plot_fix200.py`: per-seed trailing 5-point smoothing → mean ± SD band.
   Overlay the digitised paper curves (dashed) and the demo success rate of 0.20.
   Save `artifacts/fix200/fetchpush_vs_paper.png`.
2. Make a table of our 1M mean ± SD next to Table 1. Check A1–A3.
3. Write `docs/fix200_report.md`. Include the result, which criteria passed, and the
   claim level: "reconstruction with the schedule inferred from the paper's timing",
   not "faithful reproduction".

### S8: Optional. Keep "RLPD (official UTD 20)" as a separately labelled extra baseline
It is a valid, stronger RLPD. Report it next to the paper-loop RLPD, never in its
place. Use §4.2 to make it affordable.

## 4. Can RLPD be faster? Yes

### 4.1 The fix itself makes it fast
In gpu0-01, RLPD spent 9,837 of its 11,894 s (83%) in updates. The update rate was
about 1,380 critic rounds/s, or 0.72 ms per round with the GPU shared by 5 runs.
The paper loop does 20 rounds per **episode** instead of per **step**, so update work
drops 50×. One G=20 JAX trigger is ~11 ms per 50 steps ≈ 0.22 ms per step. RLPD then
runs at about the speed of TD3/SPReD-E: ~190–210 SPS with 5 concurrent runs, and
~500+ SPS alone with 32 envs (the 20k short-run numbers were 546–601). That is about
3–6× faster than today's 57–81 SPS.

### 4.2 If you also keep official UTD 20 (S8), ranked by gain per effort
All gains are estimates, apart from a, d and e, which use measured numbers.

| # | Change | Expected gain | Cost / caveat |
| --- | --- | --- | --- |
| a | Run RLPD alone on a GPU, not next to 4 other runs | 57 → 81 SPS (measured) | none |
| b | Recording overhead (S3): checkpoint 50k, log every 1k steps | ~7% (eval + log + checkpoint were 11% of RLPD time) | none |
| c | GPU-resident replay; sample and normalise inside `jit` ("stage B" in `jax_migration_plan.md`) | removes most of the 3.9 ms host draw per 11.1 ms trigger → ~+20–30% | new RNG stream and float32 normalisation → new version |
| d | TF32 matmuls | +22% (measured) | numbers differ from the fp32 reference; only if you accept that |
| e | Fuse all updates of one collector tick (32 steps × 20 rounds) into one `jit` call | +5–15% (less Python/dispatch) | updates see the whole tick's data; new version |
| f | `vmap` over seeds: 5 seeds of RLPD in one process and one `jit` | the GPU is ~11% utilised (launch-bound), so 5 seeds ≈ 1.5–2× one seed → **2.5–3× throughput** for the formal 5-seed set | biggest engineering job (5 × 32 env workers → use fewer envs per seed) |

Realistic outcome: a+b+c gives ~110–130 SPS per run (~2.2–2.6 h per 1M); adding f
runs the 5 seeds in ~5–7 h instead of ~17 h. The limit is ~0.47 ms per update
round, set by kernel launches. Beyond that you need XLA CUDA-graph command buffers,
which require a newer JAX (Python ≥ 3.9, i.e. a separate learner environment). Not
worth it here.

## 4b. Status (updated 2026-12-07)

| Step | State | Output |
| --- | --- | --- |
| S0 | done | `docs/paper_fig1_fetchpush.{png,csv}` (digitised by `repro/digitize_fig1.py`), `docs/paper_table1_fetchpush.json`, `docs/fix200_acceptance.md` |
| S1 | done (recorded P1 costs; GPUs were busy) | `repro/schedule_cost.py` → `artifacts/fix200/schedule-cost.json`; `repro/fidelity-gaps.md` G03/G04 updated |
| S2 | done | `repro/make_fix200_configs.py` → `configs/fetchpush-paperloop.yaml`; multi-round AWAC-r (`agents/awac_jax.py`); runtime contract allows the paper-loop alternatives; `repro/protocol.yaml` bindings; `repro/test_paperloop.py` |
| S3 | done | `recording.log_every_env_steps` (train.py, parallel_train.py), checkpoint every 50k in all fix200 configs |
| S4 | **ready to run (you)** | command in section 3/S4; judge with `python -m repro.fix200_analyze --run-root <root> --label pilot` |
| S5 | prepared, run only if S4 misses | `configs/fix200-s5/{a1,a2,a3,b1}-*.yaml` |
| S6 | prepared | `configs/fetchpush-paperloop-serial.yaml`; `repro/accept_fix200.py`; formal gate shared by `train.sh` and `train_concurrent.sh` (`repro.launch.formal_gate`) |
| S7 | tool done; report needs S6 data | `repro/fix200_analyze.py` (tested on gpu0-01: pilot rule FAIL, as expected for UTD 20) |
| S8 | partly done | `configs/fetchpush-rlpd-utd20.yaml` (labelled extra baseline), `...-tf32.yaml` (item d); items a, b done; c, e, f not implemented |

## 5. Order of work
S0 → S1 → S2 → S3 → S4 → (S5 if needed) → S6 → S7 → S8 (optional).
S1–S3 are about a day of engineering. S4 takes about 1.5 h on one GPU (RLPD is no
longer the bottleneck), and S6 about 4–6 h on two GPUs.
