# Exp 2 Ablation — Live BC Acceptance Gating on Sparse StackCube-v1 (13.9% Weak Teacher)

**Date**: 2026-12-12 → 2026-12-13 (Asia/Taipei)  
**Branch**: `stackcube-triple`  
**W&B Group**: `maniskill-stackcube-exp2-sparse-weak-3m-bc-ablation` (`Brasil_volleyball/RL-finalproject`)  
**Artifacts Root**: `/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/exp2-nodemo-sparse-weak-3m-bc-ablation`

## Research Question
In our previous 5-seed sparse `StackCube-v1` (13.9% weak teacher) run, `Live Q-filter BC` dominated all execution-based arms (`0.953 ± 0.016` final, `0.777 ± 0.027` curve avg) with an overall BC accept rate of `~19.7%` (dipping to `12.2%` during the zero-reward phase at `300k`, rebounding to `33.3%` at `500k`, then settling at `15.0%`).

Is Q-filter's state-level selection actually driving that gain, or is it just acting as a soft BC weight — and does disabling Q-filter during the zero-reward phase (`q_mean < 0.05`) help?

## Setup & Modifications
- Added 3 BC-gating modes to `TD3Agent` in `experiments/maniskill_core.py` (CUDA-graph compatible):
  - `random` (`bc_rand30`, `bc_rand50`, `bc_rand70`): per-transition Bernoulli acceptance mask (`p = 0.30, 0.50, 0.70`) — no Q-filter.
  - `qgate` (`bc_qgate`): disables Q-filter (`mask = 1.0`, 100% BC) whenever `q_mean < 0.05`, and activates `min(Q1, Q2)(s, a_T) > min(Q1, Q2)(s, π(s))` once `q_mean >= 0.05`.
  - Baseline reference (`bc`): always-on Q-filter from `exp2-nodemo-sparse-weak-3m`.
- **Matrix**: 4 new arms × 5 seeds (`0–4`) × **3,000,000** env steps (`20` runs, `reward_mode=sparse`, `teacher_18pct.pt` = 13.9% verified SR, `λ1 = λ2 = 1.0`, `K=2` on GPU 1).

## Results (20/20 Completed, 5 seeds `0–4`, mean ± sample SD)

![StackCube-v1 BC Gating Ablation](../results/exp2/stackcube_weak/fig_sparse_weak_3m_bc_ablation.png)

| Arm | Final `sr` (`3M`) | Final `once` (`3M`) | Last-5 Mean | Curve Avg `sr` | Per-seed Final `sr` (`s0..s4`) |
| --- | :---: | :---: | :---: | :---: | --- |
| **`Live BC Random 30%`** | **`0.972 ± 0.018`** | `0.988 ± 0.009` | **`0.971 ± 0.013`** | **`0.830 ± 0.016`** | `[0.969, 0.953, 1.000, 0.977, 0.961]` |
| **`Live Q-filter BC (q_mean>=0.05)`** | **`0.969 ± 0.025`** | **`0.989 ± 0.007`** | `0.958 ± 0.009` | **`0.824 ± 0.011`** | `[0.984, 0.938, 0.953, 0.969, 1.000]` |
| `Live BC Random 50%` | `0.953 ± 0.015` | `0.970 ± 0.003` | `0.962 ± 0.013` | `0.795 ± 0.018` | `[0.953, 0.930, 0.961, 0.953, 0.969]` |
| *Ref: `Live Q-filter BC` (always-on)* | *`0.953 ± 0.016`* | *`0.986 ± 0.007`* | *`0.949 ± 0.010`* | *`0.777 ± 0.027`* | *`[0.945, 0.977, 0.961, 0.938, 0.945]`* |
| `Live BC Random 70%` | `0.888 ± 0.032` | `0.923 ± 0.026` | `0.880 ± 0.024` | `0.742 ± 0.022` | `[0.852, 0.859, 0.930, 0.891, 0.906]` |

## Key Takeaways
1. **Disabling Q-filter during the zero-reward phase (`q_mean < 0.05`) delivers a huge early-ignition & stability boost**: `bc_qgate` improves curve average by **+4.7 pp** (`0.777 → 0.824`) and cuts cross-seed SD by **2.4×** (`0.027 → 0.011`) over always-on Q-filter `bc`, hitting ~`0.90` nearly `300k` steps earlier.
2. **State-selective Q-filtering does NOT beat a well-tuned constant small BC weight (`bc_rand30`)**: `Live BC Random 30%` (equivalent to constant `effective λ2 = 0.3` with zero Q-filtering) achieves **`0.830 ± 0.016`** curve avg and **`0.972 ± 0.018`** final — tying/slightly edging `bc_qgate` (`0.824` avg, `0.969` final) and beating always-on Q-filter `bc` by **+5.3 pp** curve avg.
3. **Clear BC-weight trade-off on a weak (13.9%) teacher**: `Random 30%` (`0.830` avg, `0.972` final) > `Random 50%` (`0.795` avg, `0.953` final) > `Random 70%` (`0.742` avg, `0.888` final). Too much constant BC pulls the student down toward the 13.9% teacher; too little early BC (always-on Q-filter's `12%` dip at `300k`) slows ignition.
