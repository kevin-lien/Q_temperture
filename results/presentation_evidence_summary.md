# Presentation Evidence Verification & Synthesis (`1Ml8nCzWMKeUNMak12ZoQDcyP708LF1m-aI6TJwZx0Xg`)

> **Status**: Verified against repository files (`results/`, `runs/tmp2/`, `teachers/`), `origin/dev` commit `1caa555` (`results/exp_ibrl/`), and 11 completed local `runs/tmp2/exp_ibrl_sac/main/` diagnostic runs.
> **Scope**: Empirical audit of Team 10 presentation Slides 5–15 across **Claim 1 (Teacher Action Selection)** and **Claim 2 (BC Teacher vs. RL Teacher vs. No Teacher)** under the unified SAC + zero-demo protocol.

---

## 1. Executive Summary & Provenance Ledger

| Claim / Slide | Verdict | Core Empirical Finding (Verified) |
|---|---|---|
| **Slide 5** (Soft vs. Hard Q-filter, `StackCube` SAC) | **Supported** | `soft_lqbc` (`T=0.3`) beats hard `lqbc` on **5/5** BC teachers in AUC (`+0.172` to `+0.320`, 3–4/4 seeds) and last-5 (`+0.048` to `+0.677`); 19/20 runs converge vs. 14/20 (`n50` `0/4` for `lqbc`). Late hard accept rate (`2–3M`) is `0.113–0.155` and correlates **negatively** with teacher strength ($\rho = -1.00$). |
| **Slides 6–7, Q1** ("Can soft Q-filter screen good actions?") | **Refuted as per-state screening; explained by Q-scale annealing** | `exp_MC_oracle` (`k=1` CRN, 4,096 states) shows weak per-state discrimination (`AUROC = 0.563–0.636`, partial $\rho(\Delta Q_\theta, \Delta\text{MC} \mid d_a) = 0.090–0.138`), dominated by OOD action-distance penalty ($\rho(\Delta Q_\theta, d_a) = -0.42$ to $-0.80$) and negative bias ($\Delta Q_\theta = -2.68, -1.83$ when true $\Delta\text{MC} = +0.26, +0.29$). In `exp_final_3b`, `soft_lqbc` ties `const_bc` and `soft_shuffle` at $\lambda_2=1$, whereas `exp_final_3b_qnorm` proves Q-scale attenuation is why `soft_lqbc + Q-norm` survives at $\lambda_2=10$ (`AUC 0.629`, last-5 `0.930`) while `const_bc + Q-norm` collapses (`0.721 -> 0.265`). |
| **Slides 6–7, Q2** ("Teacher acts vs. BC term; with vs. without soft Q-filter") | **Supported with regime split** | Under unified SAC + zero-demo, **`Soft IBRL`** averages **`0.195`** AUC across 6 settings (`1caa555`, `T=0.2`) and **`0.225`** indicative 7-setting average with local `Adroit Pen` (`T=0.3`, `0.403`, `n=2`), dramatically trailing BC-term methods (`const_bc 0.651–0.658`, `Soft Q-BC 0.595`) and `JSRL` (`0.513`). Per-step Q-filter mixing disrupts weak teachers before reward signal emerges and learns teacher-dependent policies on `AntMaze` (`0.000` student vs. `0.368` deployed). `JSRL` (`No Q-filter + Teacher acts`) excels with weak BC manipulation teachers (`0.664–0.756`) via coherent roll-in prefixes, then collapses on RL teachers and `AntMaze` (`0.042`). |
| **Slides 8–10** (`Soft Q-BC` vs. `const BC` & "傲驕的學生") | **Mixed / Nuanced** | `const_bc (w=0.33)` beats `Soft Q-BC (T=0.3)` on `AntMaze BC` (`0.601 vs. 0.468`), `Adroit Pen BC` (`0.670 vs. 0.427`), and `PegInsertion BC` (`0.549 vs. 0.525`, `exp_002` `n=4`), while `const_bc` is sensitive to $\lambda_2$ (`0.002` at `w=0.10` to `0.427` at `w=0.50` on `StackCube n50`, collapsing at $\lambda_2 \ge 3$ in `exp_003`). `exp_MC_oracle` directly provides the missing quantitative story for Slide 10 ("傲驕的學生"): the zero-demo critic rejects ~80% of teacher actions due to OOD negative bias even while the teacher is still better (`+0.26/+0.29` MC return). |
| **Slides 11–14** (Claim 2: `BC` vs. `RL` teacher vs. `SAC`) | **Supported** | Weak BC and weak RL teachers (~12–26% SR) both dramatically outperform teacher-free `SAC` (`0.000` on 6/7 settings; `0.207` on `Adroit Pen`). Switching from BC to strength-matched RL teachers **improves all BC-term methods across every task** (`+0.06` to `+0.56` AUC) and **degrades execution-based `JSRL`** (`StackCube 0.756 -> 0.665`, `PegInsertion 0.664 -> 0.586`, `AntMaze 0.352 -> 0.042`), flipping the top-ranked family from `JSRL` (BC manipulation) to BC-term methods (RL teachers & `AntMaze`). |

---

## 2. Unified SAC + Zero-Demo `Soft IBRL` (`ibrl_soft`) Results (`origin/dev` `1caa555` + Local Diagnostics)

All runs share the unified `exp6` SAC backbone (`SACLQBCAgent`, `TanhGaussianActor` 256×256, `log_std_init=-2.0`, `log_std_max=-1.6`, `TwinCritic` 256×256 LayerNorm, $\gamma=0.99$, $\tau=0.005$, `lr=3e-4`, `initial_alpha=0.05`, `backup_entropy=False`, zero-demo, `utd=0.125` on ManiSkill / `0.5` on MuJoCo). `Soft IBRL` uses `ActionSelector(mode="soft")` for execution and `bootstrap_rule="soft"` for TD target bootstrapping, evaluated primarily via strictly student-only deterministic $\mu_\pi(s)$ (`eval/success_rate`).

### 2.1 Complete 18-Run `origin/dev` Benchmark (`1caa555`, `T = 0.2`, 6 Settings × 3 Seeds)

Source: `git show 1caa555:results/exp_ibrl/summary.md` & `git show 1caa555:results/exp_ibrl/results.json` (RunPod A100, 18/18 completed, seeds `0, 1, 2`).

| Setting | Teacher SR (Pod Check) | Student AUC (mean ± SD) | Student Last-5 (mean ± SD) | Per-Seed Student AUC (`s0, s1, s2`) | Per-Seed Student Last-5 (`s0, s1, s2`) | Exec Teacher Frac | Boot Teacher Frac |
|---|---:|---|---|---|---|---:|---:|
| `StackCube \| RL, 15%` (`rl14`) | `0.129` | `0.293 ± 0.231` | `0.535 ± 0.380` | `0.3125, 0.0003, 0.5651` | `0.7547, 0.0000, 0.8500` | `0.254` | `0.290` |
| `StackCube \| BC, 12%` (`n75`) | `0.119` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0000, 0.0000, 0.0000` | `0.0000, 0.0000, 0.0000` | `0.436` | `0.437` |
| `PegInsertion \| RL, 19%` (`peg_rl22`) | `0.180` | `0.633 ± 0.018` | `0.935 ± 0.012` | `0.6117, 0.6300, 0.6562` | `0.9391, 0.9469, 0.9188` | `0.325` | `0.336` |
| `PegInsertion \| BC, 26%` (`peg_bc25`) | `0.242` | `0.099 ± 0.140` | `0.286 ± 0.405` | `0.0000, 0.0000, 0.2961` | `0.0000, 0.0000, 0.8594` | `0.361` | `0.333` |
| `AntMaze \| RL, 23%` (`td3_19pct`) | `0.230` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0000, 0.0000, 0.0000` | `0.0000, 0.0000, 0.0000` | `0.331` | `0.351` |
| `AntMaze \| BC, 19%` (`n100`) | `0.148` | `0.149 ± 0.084` | `0.317 ± 0.186` | `0.2512, 0.1496, 0.0453` | `0.4781, 0.4156, 0.0563` | `0.349` | `0.340` |
| **6-Setting Average** | — | **`0.195`** (`0.1954`) | `0.345` | — | — | — | — |

### 2.2 Local Completed Diagnostic Runs (`runs/tmp2/exp_ibrl_sac/main/`, 11 Completed Runs)

Source: `runs/tmp2/exp_ibrl_sac/main/*/*/run.json` & `metrics.jsonl` (RTX 3080 Ti GPU 1, `status == "completed"`, `0` NaNs across all eval rows; 3 incomplete/stopped `s1` runs — `antmaze_n100/T0.3_s1`, `antmaze_td3_19pct/T0.3_s1`, `stackcube_rl14/T0.3_s1` — are excluded).

| Setting & Run | $T$ | Steps | Student AUC | Student Last-5 | Deployed AUC | Deployed Last-5 | Deployed Teacher Frac | Exec Teacher Frac | Boot Teacher Frac | End $Q_{\text{mean}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adroit_pen_n5` (`s0`) | `0.3` | 1,000,000 | `0.4492` | `0.6406` | `0.4703` | `0.6562` | `0.1979` | `0.2167` | `0.1459` | `71.88` |
| `adroit_pen_n5` (`s1`) | `0.3` | 1,000,000 | `0.3563` | `0.5719` | `0.3539` | `0.5719` | `0.1693` | `0.1915` | `0.1364` | `62.28` |
| **`Adroit Pen` Mean ± SD (`n=2`)** | **`0.3`** | 1,000,000 | **`0.403 ± 0.066`** | **`0.606 ± 0.049`** | **`0.412 ± 0.082`** | **`0.614 ± 0.060`** | `0.1836` | `0.2041` | `0.1412` | `67.08` |
| `antmaze_td3_19pct` (`s0`) | `0.3` | 2,000,000 | **`0.0000`** | **`0.0000`** | **`0.3676`** | **`0.4281`** | `0.3427` | `0.3660` | `0.3764` | `30.64` |
| `antmaze_n100` (`s0`) | `0.3` | 2,000,000 | **`0.0602`** | **`0.1812`** | **`0.5598`** | **`0.7375`** | `0.3909` | `0.3999` | `0.3878` | `59.91` |
| `peginsertion_peg_rl22` (`s0`) | `0.3` | 4,000,000 | `0.6453` | `0.9281` | **`0.8026`** | **`0.9781`** | `0.3412` | `0.3465` | `0.3512` | `97.35` |
| `peginsertion_peg_bc25` (`s0`) | `0.3` | 4,000,000 | `0.0651` | `0.5062` | `0.0777` | `0.5703` | `0.4069` | `0.4024` | `0.3892` | `50.28` |
| `stackcube_n75` (`s0`) | `0.3` | 3,000,064 | `0.0000` | `0.0000` | `0.0001` | `0.0000` | `0.4536` | `0.4462` | `0.4474` | `-1.34` |
| `stackcube_n75` (`s1`) | `0.3` | 3,000,064 | `0.0000` | `0.0000` | `0.0005` | `0.0000` | `0.4579` | `0.4628` | `0.4647` | `-0.81` |
| **`stackcube_n75` (`s0`, Q-scaled)** | **`10.0`** | 3,000,064 | **`0.1919`** | **`0.8063`** | **`0.2141`** | **`0.8281`** | `0.4958` | `0.4912` | `0.4907` | `34.93` |
| `stackcube_rl14` (`s0`) | `0.3` | 3,000,064 | `0.0884` | `0.3187` | `0.1303` | `0.4156` | `0.2177` | `0.2452` | `0.2844` | `46.93` |
| **`stackcube_rl14` (`s0`, Q-scaled)** | **`10.0`** | 3,000,064 | **`0.4564`** | **`0.7281`** | **`0.4878`** | **`0.6609`** | `0.4848` | `0.4813` | `0.4817` | `40.87` |

### 2.3 Key Diagnostic Findings from Local Runs

1. **7th Setting (`Adroit Pen | BC, 27%`) Filled (`0.403 ± 0.066`, `n=2`)**:
   - Unlike `StackCube BC` (`0.000`) and `PegInsertion BC` (`0.099`), `Soft IBRL` succeeds on `Adroit Pen` (`0.4492, 0.3563` AUC; `0.6406, 0.5719` last-5), likely because `SAC` alone already achieves `0.207 ± 0.009` (`EXP_M2`), providing early reward signal that breaks the cold-start 50/50 coin-flip deadlock. Even so, `Soft IBRL` (`0.403`) trails `const_bc` (`0.670`), `JSRL` (`0.523`), and `Soft Q-BC` (`0.427`).
2. **Teacher-Dependent Deployment ("靠老師帶路") Directly Verified via `eval_deployed/success_rate`**:
   - On `AntMaze | RL (23%)` `s0`, `1caa555` observed student SR `0.000` alongside high critic values (`Q = 35–47`) and hypothesized the student relies on the teacher during training rollouts. Our `eval_deployed` probe confirms this directly: **student-only AUC = `0.0000` (last-5 `0.0000`), while deployed IBRL (`mu_pi` + `a^T` via soft Q-filter) achieves `0.3676` AUC / `0.4281` last-5** (`Q_end = 30.64`, `dep_tf = 0.3427`).
   - On `AntMaze | BC (19%)` `s0`, the gap is even starker: **student-only `0.0602` AUC (`0.1812` last-5) vs. deployed `0.5598` AUC (`0.7375` last-5)**.
   - On `PegInsertion | RL (19%)` `s0`, deployed evaluation boosts `Soft IBRL` from `0.6453` to **`0.8026`** AUC (`0.9281` -> `0.9781` last-5).
3. **Temperature Sensitivity (`T = 10.0` Hu et al. 2024 Equivalent vs. `T = 0.3`)**:
   - Under `β = 10, Q_max = 1/(1-γ) = 100` for `{0,1}` sparse reward, `β ΔQ / Q_max = ΔQ / 10.0`. Raising `T` from `0.3` to `10.0` on `StackCube` `s0` rescues cold-start bootstrapping (`n75`: `0.0000 -> 0.1919` AUC, `0.0000 -> 0.8063` last-5; `rl14`: `0.0884 -> 0.4564` AUC, `0.3187 -> 0.7281` last-5) by keeping $\sigma(\Delta Q / T) \approx 0.48–0.49$ smooth instead of saturating prematurely on early noisy $Q$.
   - Crucially, **even at paper-scaled `T = 10.0`, `Soft IBRL` (`0.192` on `n75`, `0.456` on `rl14`) still substantially underperforms `Soft Q-BC` (`0.695` / `0.768`), `Constant BC` (`0.672` / `0.755`), and `JSRL` (`0.756` / `0.665`)** under zero-demo SAC.

---

## 3. Slide-by-Slide Verification & Claim Mapping (Slides 5–15)

### 3.1 Slide 5 — Soft vs. Hard Q-Filter (`StackCube-v1`, SAC, Zero-Demo, 4 Seeds)

- **Source**: `results/exp6/summary.md`, `results/exp6/results.md`, `results/exp6/results.json` (44 runs = 4 seeds × [1 `sac` + 5 BC teachers × {`lqbc`, `soft_lqbc`}], 3M steps, `T=0.3`, `lambda2=1.0`).
- **Verified Figures**:

| Teacher | Teacher SR | `soft_lqbc` AUC | `soft_lqbc` Last-5 | `soft_lqbc` Solved | `lqbc` AUC | `lqbc` Last-5 | `lqbc` Solved | Paired Win (`soft − lqbc`) |
|---|---:|---|---|---|---|---|---|---|
| `sac` (no teacher) | — | `0.000 ± 0.000` | `0.000 ± 0.000` | `0/4` | — | — | — | — |
| `n50` | `6.6%` | `0.324 ± 0.220` | `0.687 ± 0.425` | `3/4` | `0.004 ± 0.003` | `0.011 ± 0.018` | `0/4` | AUC `+0.320` (4/4), L5 `+0.677` (4/4) |
| `n75` | `15.0%` | `0.689 ± 0.048` | `0.930 ± 0.016` | `4/4` | `0.406 ± 0.286` | `0.682 ± 0.455` | `3/4` | AUC `+0.283` (4/4), L5 `+0.248` (3/4) |
| `n100` | `24.0%` | `0.688 ± 0.067` | `0.925 ± 0.023` | `4/4` | `0.405 ± 0.293` | `0.656 ± 0.439` | `3/4` | AUC `+0.284` (3/4), L5 `+0.269` (3/4) |
| `n150` | `37.7%` | `0.715 ± 0.047` | `0.927 ± 0.016` | `4/4` | `0.454 ± 0.048` | `0.878 ± 0.024` | `4/4` | AUC `+0.261` (4/4), L5 `+0.048` (4/4) |
| `n200` | `48.8%` | `0.734 ± 0.040` | `0.935 ± 0.011` | `4/4` | `0.561 ± 0.178` | `0.868 ± 0.093` | `4/4` | AUC `+0.172` (3/4), L5 `+0.067` (4/4) |

- **Accept-Rate Dynamics**:
  - Early (`≤200k` steps): `soft_lqbc` `soft_weight_mean ≈ 0.49–0.50` across all 5 teachers (because $|\Delta Q| \ll T$), whereas `lqbc` hard accept rate $\mathbb{E}[\mathbf{1}[\Delta Q > 0]]$ is only `0.224–0.281` (`n200` to `n50`), rejecting >70% of teacher actions during cold start.
  - Late (`2–3M` steps): Hard accept rate drops to `0.113–0.155` and **does not increase** with teacher strength (`Spearman ρ = -1.00`: `n50 0.140 > n75 0.130 > n100 0.129 > n150 0.128 > n200 0.123`); late `soft_weight_mean` drops to `0.180–0.244` (`ρ = -0.80`).

### 3.2 Slides 6–7 — Claim 1: Teacher Action Selection 2×2 Matrix & Research Questions (Q1, Q2)

#### Slide 6: 2×2 Matrix (Unified SAC + Zero-Demo, 6-Setting / 7-Setting Averages)

| | **Teacher Acts** ($N^T > 0$) | **BC Term** ($N^T = 0$) |
|---|---|---|
| **With Soft Q-filter** | **`Soft IBRL`** (`ibrl_soft`, `T=0.2` / `0.3`): `0.195` (6-setting `1caa555`, `n=3`) / `0.225` (7-setting incl. local `Adroit Pen` `n=2`) | **`Soft Q-BC`** (`soft_lqbc`, `T=0.3`): `0.627` (6-setting) / `0.595` (7-setting, `exp_002` `n=4` Peg BC) |
| **No Soft Q-filter** | **`JSRL`** (`No Q-filter`, prefix roll-in): `0.511` (6-setting) / `0.513` (7-setting) | **`Constant BC`** (`const_bc`, `w=0.33`): `0.648` (6-setting) / `0.651` (7-setting `3b` `n=2`) or `0.658` (`exp_002` `n=4` Peg BC) |

#### Slide 7, Q1: "Can soft Q-filter screen good actions?" — **NO (Mechanism is Q-Scale Annealing)**

1. **Direct Oracle Falsification (`results/exp_MC_oracle/summary.md`)**:
   - `StackCube n200`, 2 seeds × 4 checkpoints (`0.25M, 0.50M, 1.00M, 2.00M`), 512 stratified states/ckpt (4,096 total), `set_state_dict` restore error `2.1e-6`, `k=1` CRN ($M=16$, $\gamma=0.99$).
   - **Fails pre-registered discrimination threshold (`AUROC ≥ 0.65, partial ρ ≥ 0.15`)**:

| Checkpoint | Eval SR | Decisive % ($\|\Delta\text{MC}\| \ge 0.5$) | AUROC | Spearman $\rho$ | Partial $\rho(\Delta Q_\theta, \Delta\text{MC} \mid d_a)$ | Hard Prec / Rec | Mean $\Delta Q_\theta$ | Mean $\Delta\text{MC}$ |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `0.25M` | `0.012 ± 0.017` | `0.006 ± 0.008` | `0.333` (`n=1`) | `-0.143` | `0.309` | `— / 0.000` | `-0.465 ± 0.153` | `+0.003 ± 0.004` |
| `0.50M` | `0.262 ± 0.149` | `0.386 ± 0.012` | `0.593 ± 0.098` | `0.113 ± 0.110` | `0.110 ± 0.112` | `0.651 / 0.263` | **`-2.683 ± 0.165`** | **`+0.262 ± 0.127`** |
| `1.00M` | `0.766 ± 0.011` | `0.384 ± 0.007` | `0.563 ± 0.013` | `0.101 ± 0.125` | `0.138 ± 0.084` | `0.642 / 0.217` | **`-1.830 ± 0.107`** | **`+0.285 ± 0.086`** |
| `2.00M` | `0.871 ± 0.083` | `0.433 ± 0.001` | `0.636 ± 0.072` | `0.278 ± 0.194` | `0.090 ± 0.058` | `0.550 / 0.284` | `-2.535 ± 0.254` | `-0.473 ± 0.382` |

   - **OOD Action-Distance Confounding**: $\Delta Q_\theta$ correlates strongly negatively with $d_a = \|a^T - \mu_\pi\|_2$ ($\rho = -0.417$ to $-0.798$ across `0.50M–2.00M`), so controlling for $d_a$ collapses partial correlation to `0.090–0.138`. At `0.50M` and `1.00M`, the teacher still wins `58% / 57%` of decisive states ($\Delta\text{MC} = +0.26 / +0.29$), yet the critic assigns $\Delta Q_\theta = -2.68 / -1.83$, rejecting ~80% of teacher actions (hard precision `0.65 / 0.64` barely above the `0.58 / 0.57` random baseline; quintile lift is flat).
2. **State-Shuffle & $\lambda_2$ Sweeps (`results/exp_final_3b/stackcube/results.md`)**:
   - At $\lambda_2 = 1.0$, `soft_lqbc` ties `const_bc` (`n75`: `0.695 vs. 0.672`; `n200`: `0.730 vs. 0.752`) and ties `soft_shuffle` where weights are randomly permuted across batch states (`n75`: `0.695 vs. 0.666`; `n200`: `0.730 vs. 0.745`).
   - Pre-registered H4 (larger $\lambda_2$ causes soft Q-filter to anneal more strongly, $\rho \le -0.8$) fails (`n75`: $\rho = -0.20$; `n200`: $\rho = +0.40$; `PegInsertion`: $\rho = +0.60, +0.30$).
3. **Q-Normalization Isolation (`results/exp_final_3b/stackcube/qnorm/results.md`)**:
   - Unnormalized `const_bc` succeeds at $\lambda_2=10$ (`AUC 0.721 ± 0.031`, last-5 `0.946 ± 0.009`) only because $Q$ grows to `~85–92`, naturally shrinking the unnormalized BC loss share relative to $-Q$.
   - Adding TD3+BC Q-normalization (`RL_loss / max(mean|Q|, 1)`) destroys `const_bc` at $\lambda_2=10$ (`AUC 0.721 -> 0.265`, last-5 `0.946 -> 0.322`, `Q_end = -3.07`), whereas `soft_lqbc + Q-norm` survives (`AUC 0.629 ± 0.035`, last-5 `0.930 ± 0.015`, paired advantage `+0.363` on 3/3 seeds).
   - Likewise, unnormalized `const_bc` is sensitive to $\lambda_2$: in `exp_003` (`StackCube rl14`, seed 0), `const_bc` collapses at $\lambda_2 \ge 3$ (`λ₂=3`: `0.266` / `0.344`; `λ₂=10`: `0.173` / `0.191`), whereas `soft_lqbc` stays `0.676` / `0.920` at $\lambda_2=3$.

#### Slide 7, Q2: "How does teacher execution affect performance?"

1. **Zero-demo Soft Q-filter Execution (`Soft IBRL`)**: Per-step Bernoulli mixing ($\approx 0.45–0.50$ before rewards) breaks weak teacher trajectories (`EXP_B6` shows 25% random step noise drops a `57%` BC teacher to `0%`), yielding `0.000` on `StackCube BC` and `AntMaze RL`, `0.099` on `PegInsertion BC`, and teacher-dependent navigation on `AntMaze` (`0.000` student vs. `0.368` deployed).
2. **Coherent Prefix Execution (`JSRL`)**: Executing the first $h$ steps consecutively avoids breaking multi-step BC consistency (`StackCube BC 0.756`, `PegInsertion BC 0.664`, using only `0.17M–0.44M` teacher steps), and combining `JSRL` prefix with `soft_lqbc` (`EXP_J1` `roll_soft`) reaches `0.754 ± 0.017` on `n50` (`n=2`) and `0.791 ± 0.046` on `n75` (`n=2`). However, `JSRL` degrades sharply on RL teachers and fails on `AntMaze` (`0.352` BC, `0.042` RL).
3. **Adaptive Execution (`E1`) & Global Weight (`TGRL`)**: `E1` (`EMA` schedule) excels on `FetchPush` (`exp3` `0.739`, `4×` fewer teacher steps than `Random 60%`; `exp4 C2` `0.668 > IBRL soft 0.562`) and `StackCube` RL (`exp_001/18pctRL` `0.499`, `exp4 C5` TD3 `0.702`), and `PegInsertion` (`0.496` BC, `0.651` RL), but fails on weak BC `StackCube` (`n75 0.100`, `n50 0.000`) and `AntMaze RL` (`0.025`). `TGRL` fails on `PegInsertion BC` (`0.000`) and `AntMaze` (`0.000`), reaching `0.568` only on `Adroit Pen`.
4. **With-Demo vs. Zero-Demo Context (`EXP_B1`–`EXP_B7`, `exp4`)**: When demos ARE pre-loaded in replay, IBRL succeeds (`EXP_B2` `0.766–0.850`, `EXP_B4` `0.79–0.85`, `EXP_B1` `0.718` — degrading to `0.671` when mixing a shadow critic) via TD-target bootstrapping (`exp4` ablation: removing bootstrap drops IBRL from `0.85/0.91` to `0.00`), unless demos/teachers are near-zero (`EXP_B7` $N=25$, `0.004` teacher: `IBRL soft 0.047 ± 0.082` < `TD3 0.313 ± 0.107`, `E1 0.305 ± 0.032`, `LQBC 0.378 ± 0.025`). Without demos (`EXP_B6` pilot `p50` `s0`: `IBRL 0.00–0.03` vs. `E1 0.68`; `exp_ibrl` `0.195`), IBRL collapses on weak BC teachers.

### 3.3 Slides 8, 9, 10 — `Soft Q-BC` vs. `Constant BC` & "傲驕的學生"

- **Slide 8 (3-panel learning curves, `results/talk/fig_curves_other_two_lines.png`, `experiments/plot_talk_curves_two_lines.py`)**:
  1. `PegInsertion | BC (26%)` (`exp_002`, `n=4`, truncated to 4.0M / 80 evals): `const_bc (w=0.33)` AUC `0.549 ± 0.016` (last-5 `0.931 ± 0.030`, raw `runs/tmp2/exp_002/main/const_bc_s{0..3}`, `manifest.json` `0.5492`) vs. `soft_lqbc (T=0.3)` AUC `0.525 ± 0.067` (last-5 `0.957 ± 0.007`).
  2. `AntMaze | BC (19%)` (`EXP_M1`, `n=3`, 2.0M): `const_bc` AUC `0.601 ± 0.048` (last-5 `0.801 ± 0.029`) vs. `soft_lqbc` AUC `0.468 ± 0.146` (last-5 `0.688 ± 0.097`).
  3. `Adroit Pen | BC (27%)` (`EXP_M2`, `n=3`, 1.0M): `const_bc` AUC `0.670 ± 0.051` (last-5 `0.847 ± 0.031`) vs. `soft_lqbc` AUC `0.427 ± 0.025` (last-5 `0.538 ± 0.017`).
- **Slide 9 (`StackCube-v1` `n50` 6.6% BC teacher, `results/exp6/const_bc_n50/results.json` & raw `runs/tmp2/exp_001_n50/main/const_bc_n50_s{0..3}`)**:
  - `RL + const BC (w=0.50)` (`n=5`): AUC `0.427 ± 0.128`, last-5 `0.877 ± 0.069` (`5/5` solved).
  - `Soft Q-filter (T=0.3)` (`n=4`): AUC `0.324 ± 0.220`, last-5 `0.687 ± 0.425` (`3/4` solved).
  - `RL + const BC (w=0.33)` (`n=4`, verified from raw JSONL): `aucs = [0.4647, 0.0059, 0.3583, 0.0326]` -> AUC **`0.215 ± 0.231`** (`0.2154`), last-5 `0.487` (`2/4` solved).
  - `RL + const BC (w=0.30)` (`n=5`): AUC `0.110 ± 0.156`, last-5 `0.320 ± 0.419` (`2/5` solved).
  - `RL + const BC (w=0.10)` (`n=5`): AUC `0.002 ± 0.001`, last-5 `0.002 ± 0.003` (`0/5` solved).
  - Right panel: `Soft Q-filter` $\mathbb{E}[\sigma(\Delta Q/T)]$ starts at `~0.50` (`<200k`) and anneals to `0.241` (`2–3M` on `n50`; `0.180–0.244` across `n50..n200`), while $\mathbb{E}[\mathbf{1}[\Delta Q > 0]]$ drops to `0.113–0.155`.
- **Slide 10 ("傲驕的學生", currently blank body)**:
  - **Recommended Evidence**: `exp_MC_oracle` directly explains why the student critic acts "arrogant" ("傲驕"): even at `0.50M` (`eval SR = 0.262`) and `1.00M` (`0.766` vs. `48.8%` teacher, where the teacher is still better on `58%/57%` of decisive states, $\Delta\text{MC} = +0.262 / +0.285$), the critic assigns systematic negative bias ($\Delta Q_\theta = -2.683 / -1.830$) driven by OOD distance penalty ($\rho(\Delta Q_\theta, d_a) = -0.42$ to $-0.80$) and rejects ~80% of teacher actions.

### 3.4 Slides 11–14 — Claim 2: Teacher Source, BC vs. RL Teacher, & Updated Results Table

#### Slide 11: Teacher Source Provenance (Slide Values vs. Stored `.json` vs. Local 512-ep Checks)

| Task | Slide 11 BC Teacher | Verified BC Checkpoint & SR | Slide 11 RL Teacher | Verified RL Checkpoint & SR |
|---|---|---|---|---|
| `StackCube` | `12% (75 demos)` | `teachers/exp5_demo_count/stackcube_n75.pt` (75 demos; stored 512-ep `0.150`, local `exp_final` 512-ep `0.123`, `1caa555` pod `0.119`) | `15% (2.1M steps)` | `teachers/stackcube_18pct.pt` (TD3 step `2,100,224`; stored `0.139`, local `exp_final` 512-ep `0.145`, `1caa555` pod `0.129`) |
| `PegInsertion` | `26% (900 demos)` | `teachers/peginsertionside/peg_bc25.pt` (900 demos; stored 512-ep `0.264`, local `exp_final` 512-ep `0.242`, `exp_002` `0.271`, pod `0.242`) | `19% (3.65M steps)` | `teachers/peginsertionside/peg_td3_25pct.pt` (TD3 step `3,650,048`; stored 512-ep `0.221`, local `exp_final` 512-ep `0.186`, pod `0.180`) |
| `AntMaze` | `19% (100 demos)` | `teachers/maze/antmaze-umaze_n100.pt` (100 D4RL eps; stored 256-ep `0.191`, pod 128-ep `0.148`) | `23% (2.85M steps)` | `teachers/maze/antmaze-umaze_td3_19pct.pt` (TD3 `geodesic_progress` step `2,850,016`; stored 512-ep `0.225`, pod `0.230`) |
| `Adroit Pen` | `27% (5 demos)` | `teachers/adroit/pen_n5.pt` (5 D4RL `human-v2` eps; stored 256-ep `0.273`) | `–` | No Adroit Pen RL teacher exists in repo |

#### Slide 12 & Slide 14: Consolidated Main Results Table (Student-Only Eval AUC, Unified SAC + Zero-Demo)

> **Table Notes**:
> - `PegInsertion | BC, 26%`: Slide 14 displays `exp_final_3b` partial **`n=2`** (`0.495 / 0.549`); consolidated **`n=4`** (`exp_002`) is `const_bc = 0.549 ± 0.016`, `soft_lqbc = 0.525 ± 0.067`. Both are reported below.
> - `Soft IBRL`: Rows 1–6 come from `1caa555` (`T=0.2`, `n=3`); Row 7 (`Adroit Pen`) comes from our local `runs/tmp2/exp_ibrl_sac/main/adroit_pen_n5/` (`T=0.3`, `n=2`, seeds `0, 1`: `0.449, 0.356`).

| Setting | `const BC` (w=0.33) | `Soft Q-BC` (T=0.3) | **`Soft IBRL`** | `JSRL` | `SAC` (no teacher) | Exact Sources (`n`) |
|---|---:|---:|---:|---:|---:|---|
| `StackCube \| RL, 15%` | `0.755 ± 0.017` (3) | **`0.768 ± 0.011`** (3) | `0.293 ± 0.231` (3, `T=0.2`) | `0.665 ± 0.037` (3) | `0.000 ± 0.000` (4) | `exp_final_3a_ii` (`rl14`), `1caa555`, `exp6`. Alt `exp_001_18pctRL` (`n=4`): `0.760 / 0.767 / 0.652`. |
| `StackCube \| BC, 12%` | `0.672 ± 0.023` (3) | `0.695 ± 0.030` (3) | `0.000 ± 0.000` (3, `T=0.2`) | **`0.756 ± 0.041`** (3) | `0.000 ± 0.000` (4) | `exp_final_3b` (`n75, λ₂=1`), `3a_ii+J1`, `1caa555`, `exp6`. Alt `exp_001` (`n=4`): `0.605 / 0.689 / 0.754`. |
| `PegInsertion \| RL, 19%` | **`0.700 ± 0.024`** (3) | `0.651 ± 0.019` (3) | `0.633 ± 0.018` (3, `T=0.2`) | `0.586 ± 0.021` (3) | `0.000 ± 0.000` (4) | `exp_final_3a_ii` (`peg_rl22`), `1caa555`, `exp_002`. Alt `exp_002_td3_25pct` (`n=4`): `0.693 / 0.660 / 0.585`. |
| `PegInsertion \| BC, 26%` *(Slide 14 `n=2`)* | `0.495 ± 0.072` (**2**) | `0.549 ± 0.047` (**2**) | `0.099 ± 0.140` (3, `T=0.2`) | **`0.664 ± 0.033`** (4) | `0.000 ± 0.000` (4) | `exp_final_3b` (`n=2`, missing s2), `exp_002` (`jsrl`, `sac`), `1caa555`. |
| `PegInsertion \| BC, 26%` *(Consolidated `n=4`)* | `0.549 ± 0.016` (**4**) | `0.525 ± 0.067` (**4**) | `0.099 ± 0.140` (3, `T=0.2`) | **`0.664 ± 0.033`** (4) | `0.000 ± 0.000` (4) | `runs/tmp2/exp_002/main/const_bc_s{0..3}`, `results/exp_002/results.json`, `1caa555`. |
| `AntMaze \| RL, 23%` | **`0.662 ± 0.016`** (3) | `0.629 ± 0.023` (3) | `0.000 ± 0.000` (3, `T=0.2`) | `0.042 ± 0.019` (3) | `0.000 ± 0.000` (3) | `results/EXP_M1/td3_19pct/results.json`, `1caa555`. |
| `AntMaze \| BC, 19%` | **`0.601 ± 0.048`** (3) | `0.468 ± 0.146` (3) | `0.149 ± 0.084` (3, `T=0.2`) | `0.352 ± 0.087` (3) | `0.000 ± 0.000` (3) | `results/EXP_M1/results.json`, `1caa555`. |
| `Adroit Pen \| BC, 27%` *(Hidden 7th row on Slide 14)* | **`0.670 ± 0.051`** (3) | `0.427 ± 0.025` (3) | `0.403 ± 0.066` (**2**, `T=0.3`) | `0.523 ± 0.062` (3) | `0.207 ± 0.009` (3) | `results/EXP_M2/results.json`, local `runs/tmp2/exp_ibrl_sac/main/adroit_pen_n5/T0.3_s{0,1}`. |
| **Avg (6 visible settings)** | `0.648` *(3b)* / `0.657` *(n=4)* | `0.627` *(3b)* / `0.623` *(n=4)* | **`0.195`** (`1caa555`) | `0.511` | `0.000` | Excludes `Adroit Pen`. |
| **Avg (7 settings — Slide 14)** | **`0.651`** *(3b)* / **`0.658`** *(n=4)* | **`0.598`** *(3b)* / **`0.595`** *(n=4)* | **`0.225`** *(indicative, `1caa555`+local)* | **`0.513`** | **`0.030`** | Slide 14's `0.595` used `exp_002` `0.525` in the mean despite displaying `0.549` in the Peg BC cell (`0.598`). |

#### Why BC vs. RL Teacher Flips Method Rankings (Claim 2 Synthesis)

1. **Both weak BC and weak RL teachers vastly beat teacher-free `SAC`**: Pure `SAC` fails (`0.000`) on 6/7 sparse-reward settings (`0.207` only on `Adroit Pen`).
2. **RL teachers boost all BC-term methods across every task**: Switching from BC to strength-matched RL teachers raises `const_bc` (`0.672 -> 0.755` StackCube, `0.549 -> 0.700` PegInsertion, `0.601 -> 0.662` AntMaze), `Soft Q-BC` (`0.695 -> 0.768`, `0.525 -> 0.651`, `0.468 -> 0.629`), and hard `lqbc` (`0.406 -> 0.564`, `0.271 -> 0.542`, `0.000 -> 0.563`), because RL teachers produce smoother, critic-consistent actions with lower state-wise noise (also lifting `Soft IBRL` on `StackCube` `0.000 -> 0.293` and `PegInsertion` `0.099 -> 0.633`).
3. **RL teachers & `AntMaze` break `JSRL` (Teacher-Execution Collapse)**: `JSRL` leads on weak BC manipulation teachers (`StackCube 0.756`, `PegInsertion 0.664`) by rolling out coherent multi-step prefixes to reachable sub-goals, but drops on RL teachers (`0.756 -> 0.665`, `0.664 -> 0.586`, `0.352 -> 0.042`). On `AntMaze` with an RL teacher, executing imperfect prefixes lands the ant in dead-end corridors or flipped states where the student cannot recover, collapsing `JSRL` to `0.042` (`E1` to `0.025`).

---

## 4. Slide 15 Conclusions Support & Explicit Caveats / Out-of-Scope Register

### Recommended Slide 15 Conclusions (Directly Supported by Verified Evidence)

1. **Soft Q-filter beats Hard Q-filter (`exp6`), not via per-state action screening, but via Q-scale annealing (`exp_MC_oracle`, `exp_final_3b_qnorm`)**: Hard gating collapses on cold-start critics, while `σ(ΔQ/T)` provides a smooth `~0.5` warm-start and naturally decays as $|Q|$ grows.
2. **In zero-demo sparse-reward RL, BC-term supervision (`Constant BC` / `Soft Q-BC`) dominates Teacher-Execution (`Soft IBRL` / `JSRL`) on average (`0.651–0.658` / `0.595` vs. `0.225` / `0.513`)**: Per-step `Soft IBRL` breaks multi-step weak-teacher trajectories (`0.195` across 6 settings) and can learn teacher-dependent policies (`AntMaze` `0.000` student vs. `0.368` deployed); `JSRL` relies on BC trajectory consistency and collapses on RL teachers (`AntMaze 0.042`).
3. **Weak RL teachers outperform matched-SR weak BC teachers for BC-term learners (`+0.06` to `+0.56` AUC across all tasks)**, reversing the ranking against `JSRL` on manipulation tasks.

### Explicit Caveats, Discrepancies & Unsupported / Out-of-Scope Items

1. **Slide 14 Hidden 7th Row & Arithmetic Mismatch**: `Adroit Pen | BC, 27%` is omitted from the 6 visible rows on Slide 14 yet included in the `"Average (7 settings)"` row (`SAC 0.207 / 7 = 0.030`; `JSRL 3.588 / 7 = 0.513`; `const BC 4.555 / 7 = 0.651`). Slide 14 also displays `exp_final_3b` partial `n=2` `PegInsertion BC` (`0.495 / 0.549`) while its `0.595` average uses `exp_002` completed `n=4` `0.525` (`0.598` if `0.549` is summed).
2. **`Soft IBRL` Temperature & Seed-Count Caveat**: `1caa555` ran 6 settings (`n=3`) at `T=0.2` (matching TD3 `ActionSelector` default), whereas local `Adroit Pen` (`n=2`) and diagnostics ran at `T=0.3` (matching Slide 6's shared `τ=0.3`). Raising `T` to `10.0` (Hu et al. 2024 Q-scaled equivalent) improves `StackCube` `s0` (`0.000 -> 0.192`, `0.088 -> 0.456`), though it remains below `Soft Q-BC` and `const_bc`.
3. **Cross-Machine Anchors**: Several tables compare runs across RTX 3080 Ti hosts (`exp6`, `exp_001`, `exp_002`, `exp_final`) and RunPod A100 (`1caa555`); ManiSkill GPU physics is not bitwise identical across hardware, though teacher checks (`runs/tmp2/exp_final/teacher_check*`, `1caa555:run_data/teacher_check/`) verified consistent teacher SRs.
4. **Out-of-Scope / Absent Cells**: Good RL teachers `rl47` & `peg_rl46` (`exp_final_3a_ii` `0/3`, never completed) and `Adroit Pen` RL teacher (`–` on Slide 11, never trained) are absent and explicitly excluded from weak-teacher comparisons.
