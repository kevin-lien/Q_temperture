# Reproducing SPReD on FetchPush

This repository reproduces the FetchPush results (Figure 1 and Table 1) of
*Uncertainty-Based Smooth Policy Regularisation for Reinforcement Learning with Few Demonstrations*
(SPReD, NeurIPS 2025; [arXiv 2509.15981](https://arxiv.org/abs/2509.15981), local copy in `docs/`).
It compares five methods under one pre-registered, fair protocol: SPReD-E, RLPD, Q-filter, TD3 and AWAC-r.

The authors' original code is in [`third_party/spred_author/`](third_party/spred_author/NOTE.md).
`SPReD.py` stays at the root because training imports it.

JSRL-Random and JSRL-Curriculum (training returns) are available for the live-teacher
Fetch and StackCube comparisons. See [implementation, fairness protocol, validation and run commands](docs/jsrl_baseline.md).

## Result (5 seeds × 1M environment steps)

![FetchPush, 5 methods, 5 seeds](results/exp0/fig_fetchpush_styled.png)

| Method | Ours at 1M (mean ± SD, 5 seeds) | Paper Table 1 |
| --- | --- | --- |
| SPReD-E | **1.000 ± 0.000** | 0.984 ± 0.032 |
| RLPD | 0.952 ± 0.052 | 0.968 ± 0.016 |
| Q-filter | 0.824 ± 0.122 | 0.792 ± 0.016 |
| TD3 | 0.240 ± 0.293 | 0.304 ± 0.272 |
| AWAC-r | 0.224 ± 0.036 | 0.280 ± 0.076 |

- All five 1M values are within max(2 × paper SD, 0.10) of the paper, and the ranking matches.
- One known difference: RLPD rises earlier than in the paper (success 0.5 at 0.30M vs about 0.65M).
  The most likely cause is that we give every method the same hindsight relabelling (HER); the paper
  does not say whether its RLPD used HER. Details: [`repro/fidelity-gaps.md`](repro/fidelity-gaps.md) (G04, G09).

Short summary: [`roadmap/roadmap_fix300_human.md`](roadmap/roadmap_fix300_human.md).
The full protocol, with the source of every setting, is in [`roadmap/roadmap_fix300.md`](roadmap/roadmap_fix300.md).

## Layout

| Path | Contents |
| --- | --- |
| `configs/` | `fetchpush.yaml` (single source), `fetchpush-fair-serial.yaml` (formal, frozen), `fetchpush-fair.yaml` (32 parallel envs, quick checks) |
| `repro/` | Training runtime, agents (PyTorch and JAX), tests, fairness audit (`audit_fairness.py`), report and figures (`report_fix300.py`) |
| `scripts/` | `train_concurrent.sh` (many runs on one GPU), `train.sh`, environment setup and checks |
| `SPReD.py` | Author agent code, imported by training (unchanged) |
| `third_party/spred_author/` | Other author files, unchanged and not executed |
| `Demonstrations/` | The authors' demonstration data |
| `docs/` | Paper PDF and text, digitised Figure 1, Table 1 values |
| `roadmap/` | Plans and work logs (fix200, fix300, earlier plans) |
| `results/` | **All experiment results**: `results/README.md` (index: one section per experiment, with figures) and `results/expN/` (figures + `summary.md`); exp0 = this reproduction |
| `runs/` | Raw run data (metrics, checkpoints, logs), not in git; `artifacts` is a link to it so old paths still work |
| `AGENTS.md` | Rules for agents and people: GPU/CPU limits, folder meanings, experiment workflow, fixed `summary.md` format, git |

## Running

Environment setup (Python 3.8.20 with pinned packages, `.env` from `.env.example`): see [`repro/README.md`](repro/README.md).

```bash
# Formal runs: 5 methods × 5 seeds, serial collector, two GPUs (one tmux each)
WANDB_PROJECT=spred-fetchpush-fix300 bash scripts/train_concurrent.sh --gpu 1 \
  --config configs/fetchpush-fair-serial.yaml --stage formal --seed 0 --seed 1 --seed 2 --method all \
  --run-root artifacts/fix300/formal-seeds012-gpu1
WANDB_PROJECT=spred-fetchpush-fix300 bash scripts/train_concurrent.sh --gpu 0 \
  --config configs/fetchpush-fair-serial.yaml --stage formal --seed 3 --seed 4 --method all \
  --run-root artifacts/fix300/formal-seeds34-gpu0

# Figures and Table-1 style report from the local metrics (add --wandb to upload them)
.envs/spred-fetchpush/bin/python -m repro.report_fix300 \
  --run-root artifacts/fix300/formal-seeds012-gpu1 --run-root artifacts/fix300/formal-seeds34-gpu0 --label final
```

On this machine (20 CPU cores, 2× RTX 4070 Ti) all 25 runs took 3 h 46 min. They are CPU-bound:
MuJoCo simulation takes about half of each run's time and gradient updates 6–11%.
