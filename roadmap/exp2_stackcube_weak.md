# Exp 2 (No Fixed Demos) — Sparse StackCube-v1 with Weak Teacher (13.9%)

**Date**: 2026-12-11 → 2026-12-12 (Asia/Taipei)  
**Branch / Base Commit**: `exp2-execution-nodemo` (`972d9b6`)  
**W&B Group**: `maniskill-stackcube-exp2-nodemo-sparse-weak-3m` (`Brasil_volleyball/RL-finalproject`)  
**Artifacts Root**: `/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/exp2-nodemo-sparse-weak-3m`

## Setup & Modifications
- **Environment**: ManiSkill3 `StackCube-v1`, `control_mode=pd_ee_delta_pos`, `reward_mode=sparse`, `no fixed demos`.
- **Weak Teacher**: Trained a new standalone TD3 teacher (`experiments/maniskill_teacher.py` with configurable `--min-candidate-success` / `--max-candidate-success` snapshot window) targeting ~18%:
  - Checkpoint: `/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/teachers/teacher_18pct.pt` (`step=2,100,224`, seed `42`).
  - Verified (512 episodes, seed `90000`): **`eval/success_rate = 0.1387` (13.9%)**, `eval/success_once = 0.4727` (47.3%).
  - W&B run: https://forge.coreweave.com/wandb/Brasil_volleyball/RL-finalproject/runs/feih83gm
- **Experiment Matrix**: 6 arms (`rand30, rand50, rand70, soft, hard, bc`) × 5 seeds (`0–4`) × **3,000,000** env steps (`30` runs total, `K=2` on GPU 1).
- **Pipeline Script**: `scripts/queue_maniskill_weak_3m.sh`

## Results (30/30 Completed, 5 seeds, mean ± sample SD)

![Sparse StackCube-v1 Weak Teacher 3M](../results/exp2/stackcube_weak/fig_sparse_weak_3m.png)

| Arm | Final `sr` (`3M`) | Final `once` (`3M`) | Last-5 Mean | Curve Avg `sr` | Mean Teacher Share | Per-seed Final `sr` (`s0..s4`) |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **`Live Q-filter BC`** | **`0.953 ± 0.016`** | **`0.986 ± 0.007`** | **`0.949 ± 0.010`** | **`0.777 ± 0.027`** | **`0.000`** | `[0.945, 0.977, 0.961, 0.938, 0.945]` |
| `Random 50%` | `0.883 ± 0.039` | `0.920 ± 0.032` | `0.890 ± 0.030` | `0.664 ± 0.024` | `0.500` | `[0.922, 0.914, 0.828, 0.891, 0.859]` |
| `Random 70%` | `0.794 ± 0.051` | `0.836 ± 0.037` | `0.773 ± 0.067` | `0.504 ± 0.028` | `0.700` | `[0.797, 0.812, 0.797, 0.852, 0.711]` |
| `Q-filter (soft, T=0.2)` | `0.770 ± 0.078` | `0.805 ± 0.065` | `0.771 ± 0.067` | `0.600 ± 0.060` | `0.397` | `[0.680, 0.781, 0.703, 0.828, 0.859]` |
| `Q-filter (hard)` | `0.652 ± 0.096` | `0.675 ± 0.105` | `0.678 ± 0.067` | `0.465 ± 0.012` | `0.316` | `[0.680, 0.516, 0.609, 0.773, 0.680]` |
| `Random 30%` | `0.420 ± 0.344` | `0.442 ± 0.351` | `0.380 ± 0.331` | `0.148 ± 0.248` | `0.300` | `[0.000, 0.891, 0.180, 0.531, 0.500]` |

## Live Q-filter BC Accept-Rate Dynamics (`train/accepted_demo_fraction`, seeds `0–2`)
- **Pre-reward (`50k–200k`, `eval/sr = 0.000`)**: `24.7%–29.2%` accepted (random critic tie-breaking pulls the student onto the teacher's reaching/grasping manifold).
- **Takeoff (`500k`, `eval/sr ≈ 0.30`)**: spikes to **`37.2% ± 7.1%`** once sparse rewards propagate and the critic recognizes useful teacher actions.
- **Post-mastery (`1M → 3M`, `eval/sr = 0.91 → 0.96`)**: drops to **`13.5% ± 3.9%`** as the student surpasses the 13.9% teacher; overall run mean **`19.6% ± 0.4%`**.

## Key Takeaways
1. **`Live Q-filter BC` (`λ1 = λ2 = 1.0`) dominates** even with a 13.9% weak teacher: reaches `~0.90` by `850k` steps, finishes at **`0.953 ± 0.016`** (`0.986` `once`), beating runner-up `Random 50%` by **+7.0 pp final** and **+11.3 pp curve avg**, with **0% teacher execution** and **2.5× lower SD**.
2. **Execution-based arms are vulnerable to weak teachers**:
   - `Random 30%` rarely ignites (`0.148` curve avg, huge seed variance).
   - `Random 70%` is dragged down by 70% weak-teacher actions (`0.504` curve avg).
   - `Q-filter (soft)` (`0.600` avg) and `Q-filter (hard)` (`0.465` avg) keep executing the weak teacher ~32–40% of the time throughout training and plateau below `0.80`.
3. **Consistent with FetchPush `bc_eq` (`1:1`)**: equal `λ1 = λ2 = 1.0` weighting lets Live Q-filter BC get fast early shaping without plateauing at the teacher's level.
