# Current Issues and Usage

Updated: 2026-12-04

This is an experimental FetchPush reproduction branch. Five methods run, but paper-level reproduction and the RLPD runtime configuration are not yet verified.

## Current issues

1. **Move the RLPD learner to the official JAX/JIT execution path.** The current PyTorch port spends about 98% of its 32-environment short run inside updates. The planned change is to integrate the pinned official RLPD learner through a new adapter and `repro/agents/__init__.py`, prepare all G20 minibatches together, and reduce repeated host/device transfers and metric synchronization. Keep G20, loss definitions, critic count, and data ratios fixed during this comparison. JAX support is **not implemented yet**; this is not a migration of every method.

2. **RLPD remains too slow for long runs.** Measurements below come from completed FetchPush runs with 32 training environments, one GPU learner, seed 1000, and 20,000 real training interactions per method.

   | Method | Average SPS, entire 20k run | Late-run SPS, 10k–20k | Estimated time for 10M interactions |
   | --- | ---: | ---: | ---: |
   | SPReD-E | 576.04 | 532.04 | 5.2 hours |
   | AWAC-r | 70.36 | 66.96 | 41.5 hours / 1.7 days |
   | Q-filter | 582.41 | 551.09 | 5.0 hours |
   | TD3 | 626.01 | 591.98 | 4.7 hours |
   | RLPD | 11.39 | 8.70 | 319.2 hours / 13.3 days |

   Estimates use `10,000,000 / late_run_SPS / 3600`, using unrounded measurements. Late-run throughput avoids the fast initial warmup, which particularly inflates RLPD's whole-run average. Timing includes evaluation and checkpoint work, but excludes initial worker/W&B setup. These are short-run extrapolations, not measured 10M runtimes; larger replay buffers and checkpoint I/O can change throughput. Source records: `artifacts/s3/parallel32-test01/<method>-seed1000/{run.json,metrics.jsonl}` (local, Git-ignored).

   SPReD Appendix C reports about 4.8 hours for RLPD over 4M **FetchPickAndPlace** interactions, implying roughly 231 SPS. This is a reference from a different task/hardware setup, not proof of achievable FetchPush speed. The current gap remains unresolved. [Paper](https://arxiv.org/html/2509.15981v1#S0.SS3).

3. **Baseline fidelity and clean-clone setup need work.** The SPReD release does not include its full RLPD baseline implementation or FetchPush launch configuration. Our G20 has an official RLPD source, but its use in SPReD's comparison is unconfirmed. A JAX backend alone will not settle that question. Also, training currently checks a local `artifacts/s2/acceptance.json`; a fresh clone must regenerate the required setup/acceptance artifacts before training. Portable bootstrap remains a handoff issue.

## How to run the current FetchPush version

- Configure `.env`: repository/data/output paths, Python environment path, GPU UUID, headless rendering, and W&B project. Use `.env.example` as the template on a new machine; keep an existing `.env` intact. W&B must be logged in and online.
- Edit **`configs/fetchpush.yaml`** for algorithm parameters and step budgets. `environment.num_envs: 32` controls parallel training environments; evaluation uses one separate environment.
- Use **`scripts/train.sh`**. It automatically sources `.env` and selects the Python interpreter from `SPRED_ENV_PREFIX`; manual activation or `source .env` is unnecessary for this entry point.

```bash
cd /home/kevinlien/Q_temperture
bash scripts/train.sh --config configs/fetchpush.yaml \
  --stage short --method all \
  --run-root artifacts/s3/parallel32-team-01 --video
```

Choose a fresh `--run-root` for each new attempt. Replace `all` with `rlpd`, `td3`, `sprede`, `awac_r`, or `qfilter` to run one method. Methods run sequentially on the selected GPU.

`short` means **20k total interactions per method**, not per environment; `pilot` means 200k. Evaluation runs every 5k training interactions over 25 episodes. `--video` records the scheduled/final evaluation episode. Terminal progress appears every 10 seconds. The formal FetchPush protocol is **1M interactions × 5 seeds per method** and remains gated; the 10M estimates above are budgeting examples.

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
