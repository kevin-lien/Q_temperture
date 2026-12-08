# Current Issues and Usage

Updated: 2026-12-07

Experimental FetchPush reproduction branch (`wip/jax-learners`). Five methods run; RLPD and AWAC-r now use JAX learners. Paper-level reproduction is not yet verified.

## Status of the previous issues

1. **RLPD/AWAC-r on the JAX execution path: done.** `repro/agents/rlpd_jax.py` follows the pinned official RLPD learner (one `jax.jit` call performs the 20 critic rounds, the actor step and the temperature step). `repro/agents/awac_jax.py` is the RLKit AWAC update with persistent demo resampling. G20, losses, critic counts, batch sizes, data ratios and all other YAML values are unchanged. SPReD-E, TD3 and Q-filter stay on PyTorch (SPReD-E uses the author's networks). The old PyTorch RLPD/AWAC-r learners live in `repro/agents/reference_torch/` and serve only as a test oracle: with identical weights, minibatch and noise, gradients agree within 1e-6 relative error. Details: `jax_migration_plan.md`, `repro/deviations.md`.

2. **Throughput.** FetchPush, 32 training environments, one GPU learner (physical GPU 1), seed 1000, 20,000 interactions per method; late-run SPS is measured over steps 10k–20k and includes evaluation and checkpoint time.

   | Method | Late-run SPS before (PyTorch) | Late-run SPS now | Speed-up | Estimated formal time (5 seeds x 1M) |
   | --- | ---: | ---: | ---: | ---: |
   | SPReD-E | 532.0 | 550.1 | — | 2.5 h |
   | AWAC-r | 67.0 | 245.6 | 3.7x | 5.7 h |
   | Q-filter | 551.1 | 545.7 | — | 2.5 h |
   | TD3 | 592.0 | 600.8 | — | 2.3 h |
   | RLPD | 8.7 | 81.0 | 9.3x | 17.1 h |

   Total for all 25 formal runs, run sequentially: about 30 hours, down from about 190 hours. These are short-run extrapolations (`5,000,000 / late_SPS`); larger replay buffers can change throughput. RLPD now spends about 92% of its time in the jitted update, which is GPU compute for the 10-critic ensemble. Sources: `artifacts/s3/parallel32-test01/` (before) and `artifacts/s3/parallel32-jax-short-01/` (after); both are local and Git-ignored.

3. **Still open.**
   - Baseline fidelity: the SPReD release does not include its RLPD/AWAC-r/Q-filter/TD3 baseline code or FetchPush settings (gaps G01–G08 in `repro/fidelity-gaps.md`).
   - The formal stage is still gated. `launch.py` rejects `num_envs > 1` for formal runs, and the configuration is not frozen.
   - A fresh clone must regenerate `artifacts/s2/acceptance.json` before short or pilot runs.

## How to run the current FetchPush version

- Configure `.env` (paths, Python environment, GPU UUID, headless rendering, W&B project). Use `.env.example` on a new machine. W&B must be logged in and online.
- Edit **`configs/fetchpush.yaml`** for algorithm parameters and step budgets. `environment.num_envs: 32` sets the number of parallel training environments; evaluation uses one separate environment.
- Run **`scripts/train.sh`**. It sources `.env`, sets the XLA variables needed by the JAX learners, and uses the project Python; no manual activation is needed.

```bash
cd /home/kevinlien/Q_temperture
bash scripts/train.sh --config configs/fetchpush.yaml \
  --stage short --method all \
  --run-root artifacts/s3/parallel32-jax-team-01 --video
```

Choose a fresh `--run-root` for each attempt (completed runs with the same code and config are skipped). `--method` accepts `all` or a comma-separated subset of `sprede,awac_r,qfilter,td3,rlpd`; methods run one after another on the selected GPU. `short` = 20k interactions per method, `pilot` = 200k; evaluation every 5k interactions over 25 episodes. `--video` records the scheduled evaluation episodes. Progress prints every 10 seconds. Ctrl+C pauses at the end of the current collector batch and saves a full checkpoint (resume with `--resume <run>/checkpoints/latest.pt`, one method and seed). The formal protocol (1M interactions x 5 seeds per method) remains gated.

### Running several methods at the same time on one GPU (interface/short/pilot)

**`scripts/train_concurrent.sh --gpu INDEX`** starts every selected method/seed as its own worker process at the same time on the physical GPU `INDEX`. Each run uses the same training code, config and seeds as `scripts/train.sh`; only the scheduling differs.

The script finds the GPU UUID through `nvidia-smi`. `repro/runtime.py` (`VERIFIED_EGL_DEVICE`) accepts only the GPU/EGL pairs that `repro.checks.egl_identity` has verified: GPU0 is EGL 0 and GPU1 is EGL 1. A `WANDB_PROJECT=...` set in front of the command overrides `.env`.

```bash
WANDB_PROJECT=spred-fetchpush-concurrent bash scripts/train_concurrent.sh --gpu 0 \
  --config configs/fetchpush.yaml --stage pilot --method all \
  --run-root artifacts/s3/concurrent-gpu0-01 --video
```

- **Output.** A status table prints every 30 s (`--status-interval`). Each run writes `<run-root>/<method>-seed<seed>/worker.log`, and the batch is recorded in `<run-root>/concurrent-manifest.json`.
- **Pause and resume.** Ctrl+C pauses all runs at a collector boundary. Rerun the same command with `--resume` to continue the paused runs and skip the completed ones.
- **Limiting concurrency.** `--max-concurrent N` caps how many runs execute at once; the slowest methods start first.
- **Restrictions.** The launcher refuses to start when the GPU already runs compute processes, unless `--allow-busy-gpu` is given. Formal runs are not available here.

Measured on GPU0 with 5 x 32 environments, `short` stage, while a serial pilot ran on GPU1:

| Measure | Result |
| --- | --- |
| Wall-clock time | 240 s, vs 377 s for the five runs one after another |
| GPU memory | 1.7 GB peak |
| CPU load | 15-23 on 20 cores |
| RLPD speed | 55-65 SPS while other runs were active, vs 81 alone |
| TD3, SPReD-E and Q-filter speed | about 300 SPS under shared CPU |

RLPD sets the total time. Adding more runs mainly slows the others, because RLPD keeps the GPU at 85-93 % and the deterministic methods are CPU-bound. Per-run SPS from concurrent batches is not comparable with serial SPS.

## Original README entry point

`python Standard_test.py --env FetchPickAndPlace-v2` remains the author's standalone training/evaluation entry point. It defaults to **SPReD-P (`SPReDP`), seed 1, and 4M interactions**; it does not run all five methods or use the new YAML, parallel collector, W&B integration, or video recorder.

Checks performed without training: `--help` works in the locked project environment, the Gymnasium environment is registered, and its Main demonstration file exists. The default output directory `Results/FetchPickAndPlace-v2/SPReDP/` is currently missing, and the original script does not create it. Create it before a future run to avoid a save failure at the end. No long-run result was verified in this inspection.

For reference only; this starts a new 4M-step training run:

```bash
set -a
source .env
set +a
mkdir -p Results/FetchPickAndPlace-v2/SPReDP
"$SPRED_ENV_PREFIX/bin/python" Standard_test.py --env FetchPickAndPlace-v2
```

The script saves NumPy arrays for evaluation returns, success rates, and imitation weights under that directory. It does not return a pretrained policy or guarantee the paper's reported score. See `repro/README.md` for the reproduction tooling and environment setup.
