# JSRL baseline: implementation and comparison protocol

Implemented on 2026-12-13 (Asia/Taipei). No training, simulator smoke, timing
experiment, or GPU evaluation was run during implementation. There are no new
learning-curve results or completed experimental seeds to report.

## What was inspected

The original five-method Fetch reproduction is frozen (`configs/fetchpush-fair-serial.yaml`).
The live-teacher comparisons use `experiments/exp3_adaptive.py` → `repro/run_exp2.py`
→ `repro/train.py`, and `experiments/maniskill_compare.py` →
`experiments/maniskill_exp2_run.py` → `experiments/maniskill_core.py`.
JSRL belongs in these live-teacher comparisons. It is an execution schedule around
their existing TD3 learners, rather than a sixth learner inside the frozen historical protocol.

References: [requested implementation, pinned at e5f690f](https://github.com/steventango/jumpstart-rl/tree/e5f690fe0a766558be9455eff605078597285e51)
and [JSRL paper, Algorithm 1 / sections 4.2 and 5.4](https://arxiv.org/html/2204.02372v2).
JSRL rolls in with a frozen guide, then switches to the learner for the remainder
of an episode. Random switching samples the handover; curriculum switching
progressively shortens it using performance feedback. The linked repository wraps
Stable Baselines3 and contains both strategies.

This implementation is a local algorithm adapter, **not a byte-for-byte reproduction
of that SB3 package or its published benchmark scores**. No upstream code was copied
or vendored, and no dependencies or upstream licenses were changed.

## Exact implementation

`repro/jsrl.py:PrefixSchedule` is shared by both tasks. For a task horizon H and
prefix h, the teacher executes exactly steps t = 0,...,h−1; the learner executes
t = h,...,H−1. There is one switch, and the schedule resets every episode. Thus
h=0 really means zero guide actions, and h=H means a full guide episode. Prefix
actions use the frozen teacher; learner actions retain the comparator's exploration.
Only the action actually executed goes to replay. Guide transitions and learner
transitions both train the learner. HER remains enabled on Fetch, including guide
transitions, and does not add environmental interactions.

The guide is queried only on its executed rows. JSRL performs no Q comparison, live
imitation, actor initialization from the guide, offline pretraining, or guide
proposal in Bellman targets. Its TD target is the existing learner-only TD3 target.
The Fetch teacher retains its own observation normalizer; the learner normalizer
continues to follow the shared online/HER protocol.

| Setting | Implemented value |
| --- | --- |
| Fetch arm codes | `JSR`, `JSC` |
| ManiSkill arm codes / worker modes | `jsrl_random`, `jsrl_curriculum` |
| Maximum prefix | H by default; validated in [0,H] |
| Random variant | Independent uniform integer h in **{0,...,H}**, per episode and vector lane |
| Random generator | Dedicated NumPy generator seeded by `[20261213, training_seed, 73]`; no global training RNG draws |
| Curriculum initial prefix | H |
| Curriculum decrement | ceil(H/10), bounded below by 1; subtract until zero |
| Curriculum feedback | Undiscounted, original-goal training episode returns |
| Minimum feedback window | 20 complete training episodes |
| Tolerance | 0.1 |

Curriculum decisions use non-overlapping windows. Let m be their mean return and
b the best previous window mean. The first window establishes b. A later window
shortens the prefix once iff `m >= b - 0.1 * abs(b)`; then `b = max(b,m)`.
Negative sparse returns are handled by the absolute value. Zero is absorbing for
the prefix. Windows are cleared after every decision, including failures, so old
evidence cannot advance a new stage. Constant zero rewards also satisfy this rule;
it does not imply that the task has been solved.

ManiSkill has synchronous vector episodes. Each vector round contributes all its
returns, and at most one curriculum decision occurs per round. If the round has
more than 20 lanes, its entire mean is used (no preference for the last 20 lanes).
Every lane gets an independent random prefix in JSRL-Random; curriculum lanes share
the stage. The actual horizon comes from the environment wrapper. Unexpected
asynchronous or incomplete episodes fail explicitly.

**Adaptations to disclose:** the upstream package drives curriculum from extra
combined-policy evaluation callbacks and uses its own moving-window logic. Here
the feedback is budgeted, noisy training experience and windows are non-overlapping,
which avoids extra evaluation interactions and feedback from the reported evaluation
bank. Report this arm as **“JSRL-Curriculum (training returns)”**. Random switching
uses inclusive endpoints and exact prefix lengths; it does not inherit the upstream
`timesteps <= horizon` boundary. These choices were set before any new performance
results. They need validation on the target tasks; do not describe the curriculum
adapter as an exact reproduction of the upstream evaluation-based variant.

Worker overrides are `--jsrl-max-horizon`, `--jsrl-horizon-step`, `--jsrl-window`, and
`--jsrl-tolerance`. Their resolved values and source reference are stored in
`execution_selection`. The new campaign launcher uses the defaults above.

## What makes the comparison comparable

Every arm in a campaign uses the same task, sparse reward, frozen teacher bytes,
seed set, environmental-step budget, evaluation resets, network initialization
recipe, replay capacity, minibatches, warmup, optimizer and update schedule.
The learner is freshly initialized with the same seed, without guide weights.
Run the comparators again alongside JSRL under this code and environment; do not
combine numbers from the two different physical servers as a matched comparison.

| Shared quantity | FetchPush / PickAndPlace | StackCube |
| --- | --- | --- |
| Learner | Existing Q-filter agent with BC coefficient zero (TD3 update) | Existing TD3Agent with BC coefficient zero |
| Hidden layers | [256,256], ReLU; two critics | [256,256], ReLU; two critics with LayerNorm |
| Actor / critic learning rates | 0.001 / 0.001 | 0.0003 / 0.0003 |
| Discount / Polyak tau | 0.98 / 0.005 | 0.9 / 0.005 |
| Target noise / clip / actor delay | 0.2 / 0.5 / 2 | 0.2 / 0.5 / 2 |
| Training batch / update schedule | 1024 online; 2 critic rounds at episode end after >10,240 replay rows including HER | 256; 0.125 critic updates per new transition; starts at 10,000 interactions |
| Exploration | Gaussian sigma=0.1, action clip | Gaussian sigma=0.15 plus epsilon random=0.2, action clip |
| Default environmental budget | Push 500k; PickAndPlace 1M | 5M; choose 3M for the existing weak-teacher setting |
| Collector / horizon | Serial / 50 | 256 parallel lanes / 50 |
| Replay data | No fixed demos, in **all** arms | Explicit `--no-demos`, or the exact same `--demos` file preloaded in **all** arms |
| Evaluation | Every 5k; 25 episodes; final-state success | Every 50k; 128 episodes in 64 lanes; final-state success |

The ManiSkill worker completes a vector step of 256 transitions, so an arbitrary
requested budget rounds up to the next multiple of 256, equally for all arms. Its
evaluation occurs on the first vector step crossing each interval, plus the final
step. Fetch early comparison stops at 500k are recorded as an episode-boundary
pause within the existing 1M pilot config; that is a completed 500k comparison,
not a completed 1M pilot.

The schedule is the intended algorithmic difference. IBRL additionally retains its
own teacher-assisted TD targets. E1 retains its learner-only probe episodes.
JSRL uses its prefix on every episode. This is an **environment-budget-matched**
comparison, not a teacher-query-budget-matched or wall-time-matched comparison.
Guide training/data preparation is the common prior cost and is excluded equally.

All reported evaluation is the deterministic **learner alone from original resets**.
Neither JSRL variant reads these scores. No teacher prefix is supplied during
evaluation. Treat repeated evaluation-bank curves as benchmark evaluation; they
are not an independently established, untouched final test set. A separate final
test bank is required if tuning is performed against those curves.

Accounting includes guide-executed steps within `train_env_steps`,
`exec/teacher_steps_total`, `exec/teacher_queries`, and JSRL horizon/stage/return
diagnostics. JSRL queries equal executed guide steps; there are no bootstrap queries.
Existing reports also show teacher cost. They use the existing task-specific
curve-average, last-five, threshold/censoring definitions and sample SD (`ddof=1`).
`experiments/jsrl_results.py` requires the full campaign and the identical requested
seed set in every arm before producing a completed comparison. Partial runs must
be reported separately, with completed-seed counts.

## Running on this server

The implementation-session host reported `hostname=user`, with two RTX 3080 Ti
cards. Physical GPU 1 is `GPU-47502714-7697-fd8b-5049-e1d212ef36a7`. The legacy
comparison shell wrappers hard-code another server's UUIDs. Use the new launcher:
it maps `LAB_GPU_INDEX` to this host's UUID and masks child processes to one card.
It runs jobs sequentially, uses one CPU thread per numerical library, refuses a
busy selected GPU or insufficient CPU/RAM/disk headroom, and monitors resource
headroom every 30 seconds. It terminates only its own worker if CPU/RAM headroom
falls below half. Such a campaign is partial. No exact JSRL resume is implemented;
use a fresh output root after interruption.

First inspect resources (exit htop with `q`):

```bash
hostname
nvidia-smi
htop
df -h /home /tmp2
du -sh /home/ronaldou /tmp2/ronaldou
```

These commands use existing virtualenvs, not system installation. By default the
launcher only prints a plan and commands, with **no training or W&B run**. Add
`--run` to execute it yourself. W&B is online by default; `--wandb-mode offline`
explicitly records offline runs with pending sync. Set `WANDB_ENTITY` if needed.
Every experiment run, including a short smoke, initializes W&B.

```bash
# FetchPush: five arms, matched seeds 0–4, 500k interactions each.
LAB_GPU_INDEX=1 python3 -m experiments.jsrl_compare \
  --task fetchpush --teacher teachers/medium.npz \
  --python /tmp2/ronaldou/Q_temperture/environments/spred-fetchpush/bin/python \
  --seeds 0,1,2,3,4 --run-root /tmp2/ronaldou/Q_temperture/artifacts/jsrl-fetchpush-v1

# Short GPU smoke: use the same command with --arms jsrl_random,jsrl_curriculum
# --seeds 0 --steps 20000 --run-root <fresh-smoke-root> --run.
# For PickAndPlace: --task pickandplace --teacher teachers/pickandplace_medium.npz.

# StackCube weak teacher: same no-demo prior and 3M budget as that comparison.
LAB_GPU_INDEX=1 python3 -m experiments.jsrl_compare \
  --task stackcube --teacher teachers/stackcube_18pct.pt --no-demos --steps 3000000 \
  --python /tmp2/ronaldou/Q_temperture/environments/maniskill3/bin/python \
  --seeds 0,1,2,3,4 --run-root /tmp2/ronaldou/Q_temperture/artifacts/jsrl-stackcube-weak-v1

# After a full campaign; CPU only, existing task reporting code.
CUDA_VISIBLE_DEVICES='' VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  /tmp2/ronaldou/Q_temperture/environments/maniskill3/bin/python -m experiments.jsrl_results \
  --root /tmp2/ronaldou/Q_temperture/artifacts/jsrl-fetchpush-v1 \
  --out assets/jsrl/fetchpush
```

`jsrl-campaign.json` records host, Taipei time, commands, HEAD commit, current source
hashes, teacher hash, device, workload and seeds. Worker `run.json` records its W&B
ID, URL or offline run directory and sync status. The launcher prints waiting,
training and evaluation progress separately, including the first evaluation. Full
weights, replay, logs and runtime manifests remain in the ignored output location.
Do not add them to Git. Existing Fetch runtime/package and evaluation-bank checks
remain mandatory; this change does not bypass them or install missing packages.

## Validation performed

All 12 new CPU tests passed, including semantic checks for exact zero/full prefixes, one switch,
reset, uniform independent lane draws, reproducibility and isolated global RNG,
signed curriculum thresholds, fresh windows, absorbing zero, vector return
aggregation, query counts and absence of critic calls in both adapters. Campaign
tests check all three task plans, refusal of partial campaigns, and both task
reports against synthetic two-seed fixtures with a known mean and sample SD.
Those fixtures are unit-test data, not experiment results.

CPU invocation (no pytest dependency):

```bash
CUDA_VISIBLE_DEVICES='' VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /tmp2/ronaldou/Q_temperture/environments/maniskill3/bin/python \
  -m unittest experiments.test_jsrl -v
```

The existing Fetch/ManiSkill semantic suites passed 39/41 checks. The two failures
(`test_wrapper_refuses_gpu0`, `test_wrappers_refuse_gpu0_and_unknown_teachers`) hit
the unchanged legacy wrapper UUID check before their expected error on this host.
No GPU/environment rollout was used to work around them. CPU dry runs were also
checked for both tasks. Simulator integration, learning performance, wall time,
GPU memory and exact resumes have not been validated by these CPU checks.
