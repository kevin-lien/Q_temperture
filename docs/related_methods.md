# Related methods: few demos + online interaction

Compact reference for five methods that combine demonstrations / prior data with online off-policy RL.
Sources: arXiv full texts (JSRL v2, IBRL v6, RLPD v4, AWAC v6) and local `spred2509.15981v2.pdf`.
Numbers are copied as reported; "steps" = environment interaction steps unless noted.

---

## 1. JSRL — Jump-Start RL (Uchendu et al., ICML 2023, arXiv 2204.02372)

### Core mechanism
- Two policies: fixed **guide policy** π_g (BC, offline RL, or scripted) and learned **exploration policy** π_e. Episode of horizon H: roll out π_g for the first h steps, then π_e for the remaining H−h. All transitions (including the π_g prefix) go into the dataset D used to train π_e with any off-policy learner (`TrainPolicy`).
- **Curriculum (JSRL):** guide-step sequence H_1 > H_2 > … > H_n (H_1 = H initially; in practice H_1 = mean episode length of π_g when it succeeds; stages spaced H_1/n). Move to the next stage when `EvaluatePolicy(combined π)` moving average is within a tolerance of the best previous moving average (eval every 10k steps for D4RL, every 1k for grasping; MA window 5 D4RL / 3 grasping).
- **JSRL-Random:** sample h uniformly from {H_1..H_n} every episode. Converges to the same final performance, slightly slower early. Authors conclude the gain comes mostly from *good start-state visitation*, not the ordering.
- No BC loss, no change to the RL update; prior data enters only via (a) the guide policy's rollouts and (b) optionally a preloaded offline buffer. IQL+JSRL: two buffers, 25 % offline / 75 % online per minibatch (FIFO online buffer 100k). QT-Opt+JSRL: demos **not** added to the replay buffer.
- Warm-start (copy actor/critic/value from π_g) vs cold-start (fresh π_e): cold-start better with poor/small datasets, warm-start better with dense high-quality data. Table 1 uses cold-start.
- Theory: with ε-greedy exploration and a guide policy that covers the optimal state distribution (ratio ≤ C), sample complexity goes from exp(H) to poly(H).

### Benchmarks (normalized D4RL score / success, mean ± std; 1M online fine-tuning steps after offline pretraining)
Adroit sparse (binary rewards), IQL vs IQL+JSRL(curriculum) vs IQL+JSRL-Random; dataset = #offline transitions:

| task | data | IQL | +JSRL | +JSRL-Rand |
|---|---|---|---|---|
| pen-binary | 100 | 18.8±11.6 | 24.3±12.1 | 29.1±7.6 |
| pen-binary | 1k | 30.1±10.2 | 36.7±7.9 | 46.3±6.3 |
| pen-binary | 10k | 38.4±11.2 | 44.3±6.2 | 52.1±3.3 |
| pen-binary | 100k | 65.0±2.9 | 62.6±3.6 | 60.6±2.7 |
| door-binary | 10k | 10.6±14.1 | 4.3±8.4 | 22.3±11.6 |
| door-binary | 100k | 50.2±2.5 | 28.5±19.5 | 24.3±11.5 |
| relocate-binary | 100k | 8.6±7.7 | 0.0±0.1 | 4.7±4.2 |

AntMaze (1M transitions standard): umaze 97.6→98.1, umaze-diverse 53.0→88.6, medium-play 92.8→91.1, large-play 62.4→62.9. With 100k transitions: medium-play 32.8→86.7, large-diverse 4.1→34.4. AWAC/CQL/BC ≈0 on medium/large in all data regimes.
Simulated vision grasping (QT-Opt backbone, BC guide, 100k online steps): Indiscriminate grasping with **20 demos**: QT-Opt 0.00, AW-Opt 0.33, BC 0.19, QT-Opt+JSRL **0.91**. Instance grasping 20 demos: 0.29 / 0.44 / 0.05 / **0.54**. With 2k demos all methods ≈0.92 (indiscriminate).

### Known weaknesses / failure modes
- Helps mostly in the **small-data / exploration-bound regime**; on 100k-transition Adroit, JSRL-curriculum is *worse* than plain IQL on door (28.5 vs 50.2) and relocate (0.0 vs 8.6). With abundant demos (20k) benefit disappears.
- Curriculum sensitivity: tolerance β matters (Table 11, antmaze-large-diverse: 0 % tol → 79.7, 15 % tol → 47–60); too-large tolerance advances before a stage is mastered. Number of stages n must be hand-chosen (minimal n for which agent doesn't get stuck).
- Warm vs cold start is task dependent; no rule given.
- Inherits guide-policy bias; an adversarial/static guide can be slower than random exploration (authors' limitation section).
- Not evaluated on Robomimic/Meta-World/Fetch/ManiSkill; later papers (IBRL) compare instead with PEX, a close relative.

### Hyperparameters
IQL+JSRL: IQL defaults; 25 % offline / 75 % online sampling; online FIFO buffer 100k; eval every 10k steps, MA window 5; 20 seeds. QT-Opt+JSRL: QT-Opt defaults, eval every 1k steps, MA window 3, 3 seeds. H_1 = empirical mean solve length of π_g; n = 10 in the ablation; tolerance 0–15 %.

---

## 2. IBRL — Imitation Bootstrapped RL (Hu, Mirchandani, Sadigh; RSS 2024, arXiv 2311.02198)

### Core mechanism
- Train a **standalone BC policy** μ_ψ first (ResNet-18 w/ GroupNorm for pixels; 4×1024 MLP, dropout 0.5, 3-frame state stack for state obs; Adam 1e-4, batch 256, random-shift aug). It is frozen afterward; separate architecture from RL.
- RL backbone **TD3** (+ RED-Q for state). Replay buffer pre-filled with demos, **no oversampling**.
- **Actor proposal (acting):** a_IL ~ μ_ψ(s), a_RL = π_θ(s)+N(0,σ²); execute argmax_{a∈{a_IL,a_RL}} min_{i∈K} Q'_{φ_i}(s,a), K = 2 random critics from E, using *target* critics.
- **Bootstrap proposal (TD target):** y = r + γ max_{a'∈{a_IL, a_RL}} min_{i∈K} Q'_{φ_i}(s',a'), a_RL = π_θ'(s')+clip(ε,−c,c). Actor loss is vanilla TD3: maximize mean_i Q_{φ_i}(s, π_θ(s)) (min over all E critics in the pseudocode).
- **Soft IBRL:** replace argmax by sampling from softmax(βQ) over the two candidates (β = 10) in both places; used for state-based experiments (greedy can mask the optimal action in tabular analysis); greedy for pixels.
- **Actor dropout** p = 0.5 in the policy MLP (LayerNorm in critic MLP). Big win for stability; also rescues RLPD/RFT baselines on state-based Square.
- Final deployed policy is the hybrid argmax policy, not π_θ alone; the IL-action selection ratio never goes to zero.

### Benchmarks (sparse 0/1 reward, state or pixel; curves, not tables, in the paper)
- **Meta-World** (Assembly, BoxClose, CoffeePush, StickPull; **3 scripted demos**; DrQ ConvNet, no actor dropout): IBRL and RFT solve all four within **~40k steps**; RLPD and MoDem clearly worse; 60k-step budget.
- **Robomimic PickPlaceCan (10 PH demos)**: pixel — all three (IBRL/RLPD/RFT) reach ~1.0 within ~200k steps, IBRL fastest/most stable; **state** — RLPD and RFT (without actor dropout) fail completely; IBRL solves it (budget ~200k).
- **Robomimic NutAssemblySquare (50 PH demos)**: pixel — IBRL is the only method solving it within 0.5M steps; RLPD/RFT < 60 %. state (300k budget) — baselines fail; with actor dropout added they learn but remain below IBRL.
- Ablations on Square: removing bootstrap proposal hurts more than removing actor proposal; both hurt even with actor dropout. With a worse BC (Multi-Human data, <½ success) IBRL starts lower but reaches the same final performance.
- **Real robot** (Table I): Lift 10 demos/8k steps — BC 50 %, RLPD 95 %, RFT 90 %, IBRL 100 %; Drawer 30 demos/16k — 55/85/50/95 % (IBRL 100 % at 10k early stop vs <15 % baselines); Hang (cloth) 30 demos/30k — BC 65 %, RLPD 15 %, RFT 35 %, IBRL 85 %.

### Known weaknesses / failure modes
- Depends on BC quality: worse BC → slower initial progress (authors' Fig. 14); if BC proposes systematically bad actions early, the critic must first learn to reject them (IL-selection ratio dips then rises).
- Greedy argmax can lock out the optimal action (tabular argument) → need soft variant & β in state-based tasks; extra hyperparameter.
- Meta-World is too easy to separate methods (3 demos suffice for all strong baselines).
- Final policy is a two-network ensemble at inference (two forward passes + critic queries).
- Sparse-reward accuracy critical; adding OT reward hurt.

### Hyperparameters (Table II)
Adam, lr 1e-4, batch 256, γ 0.99, exploration σ 0.1, noise clip 0.3, target EMA ρ 0.99, update freq U = 2, actor dropout 0.5, γ 0.99. Pixel (Meta-World/Robomimic/real): E = 2 critics, G = 1 update, image 84×84 (MW) / 96×96, proprio stack 3, action repeat 2 (MW) / 1. **Robomimic state**: E = 5, G = 5 (UTD 5), soft-IBRL β = 10, state stack 3; critic 3×1024 MLP with LayerNorm; actor 3×1024 with dropout 0.5. RFT baseline: BC pretrain + αλ(π)·‖a−π(s)‖² with α = 0.1 and soft Q-filter λ.

---

## 3. RLPD — Efficient Online RL with Offline Data (Ball, Smith, Kostrikov, Levine; ICML 2023, arXiv 2302.02948)

### Core mechanism
- Plain **SAC from scratch**, no pretraining, no BC term, no constraint. Offline data in a separate buffer D; **symmetric sampling**: every batch = 50 % online replay + 50 % offline (128 + 128).
- **LayerNorm in the critic** (bounds Q by ‖w‖, prevents catastrophic extrapolation/divergence on OOD actions; essential on Adroit, AntMaze, pixel Humanoid).
- **Ensemble of E = 10 critics**; target uses min over a random subset of Z ∈ {1, 2} critics (Z = 2 is clipped double-Q, Z = 1 = no pessimism). Actor maximizes mean over all E critics minus α log π.
- **UTD G = 20** gradient steps per env step (state); random-shift aug for pixels.
- Per-environment switches: CDQ on/off, entropy term in the TD backup on/off, 2 vs 3 hidden layers. Recommended starting point: subset 2 critics, **remove entropy backup**, 3-layer MLP; ablate in that order.

### Benchmarks (10 seeds; D4RL normalized return; Adroit metric = % of timesteps solved, not success rate)
- **Sparse Adroit** (pen/door/relocate; offline data = 25 human demos + 500 BC rollouts ≈ 500 trajectories): RLPD matches/exceeds IQL+finetune within ~10k online steps; **door 2.5× prior SoTA**; relocate is the hardest and most sensitive. Expert-only subset (**22 of 500 trajectories**): RLPD still beats prior work; **without LayerNorm performance collapses to zero on all three tasks**.
- **AntMaze** (6 tasks): first method to "solve" all; converges within **300k** steps vs 1M for IQL; CDQ *hurts* on large-diverse (needs Z = 1).
- **D4RL locomotion**: beats Off2On; LayerNorm effect small (not exploration-bound).
- **V-D4RL pixels** (10 % of DrQ-v2 budget): consistent gains over online-only and BC; UTD 10 on cheetah-run-expert gives large gain; 10-critic ensemble > 2 critics even from pixels.
- Sampling ratio ablation: not sensitive (25–75 % offline similar); 50 % best trade-off; 100 % offline fails (RLPD is not an offline method); plain buffer-seeding (no symmetric sampling) explores as well on Door but is higher variance and stalls asymptotically with large sub-optimal datasets.
- As a baseline elsewhere: IBRL Robomimic state Can/Square — fails without actor dropout; SPReD Fetch/Hand (100 demos, 1M steps) — FetchPush 0.968, PickAndPlace 0.640, FetchStack2 0.064, FetchStack3 0.080, ManipulateBlock 0.016, Egg 0.000, Pen 0.000.

### Known weaknesses / failure modes
- Treats demo and online data symmetrically → with **very few demos** (5k transitions) and sparse reward, the demo half of the batch is tiny and quickly overfit; SPReD reports near-zero success on Shadow-Hand tasks and 0.064 on FetchStack2 where SPReD gets 0.92.
- No explicit mechanism to exploit *action* information from demos (only via TD backups) → slow when demos are narrow and reward sparse (Robomimic state, IBRL's finding; Hang real-robot task 15 %).
- Environment-specific choices (CDQ, entropy backup, depth) must be ablated per domain; LayerNorm slightly hurts mean on Relocate.
- Compute: UTD 20 with 10 critics is ≈2× SPReD's wall-clock (SPReD Fig. 4: 4.8 h vs 2.6 h / 4M steps).

### Hyperparameters (Tables 1–2)
Online batch 128 + offline batch 128; γ 0.99; Adam lr 3e-4; E = 10; critic EMA ρ 0.005; UTD 20 (state); width 256; init temperature 1.0; target entropy −dim(A)/2. Pixels: action repeat 2, 64×64, shift 4. Per env: Locomotion CDQ=T, EntBackup=T, 2 layers; AntMaze F/F/3; **Adroit CDQ=T, EntBackup=F, 3 layers**; DMC pixels F/F/2.

---

## 4. AWAC — Advantage-Weighted Actor-Critic (Nair, Gupta, Dalal, Levine; 2020, arXiv 2006.09359)

### Core mechanism
- Off-policy actor-critic (built on twin-Q SAC skeleton, no entropy in the actor objective). Replay buffer β initialised with the full offline dataset D; online transitions appended (uniform sampling, **no** demo oversampling).
- Critic: standard TD, y = r + γ E_{a'~π}[Q_{φ_{k-1}}(s',a')] on batches from β.
- Actor: forward-KL projection of the closed-form constrained solution π* ∝ π_β exp(A/λ):
  θ ← argmax E_{(s,a)~β}[ log π_θ(a|s) · exp(A^{π_k}(s,a)/λ) ], A = Q(s,a) − E_{a~π}Q(s,a). Weighted max-likelihood on *buffer* actions → implicit KL constraint without fitting a behaviour model. Normalizer Z(s) deliberately omitted (estimating it hurts: door 0 % vs 95 %).
- Two phases: 25k offline gradient steps (pretraining) then online fine-tuning with 1 gradient step per env step.
- λ fixed (0.3 manipulation, 1.0 locomotion); Q clamped ≤ 0 on the negative-reward Adroit tasks.

### Benchmarks
- **Adroit sparse** (28-DoF hand; **25 human demos + 500 BC rollouts** as prior data; binary reward; success-rate metric): pen solved (~0.8–0.9 success) in **~120k** online steps; door and relocate solved within 800k and 4M steps respectively, while BEAR/BRAC/ABM/BCQ/SAC+BC/SACfD/DAPG/AWR/MARWIL largely fail on door/relocate. AWAC with Z omitted: pen 98 %, door 95 %, relocate 54 % (Table I).
- **Gym MuJoCo** (15 expert demos + 100 BC rollouts; 500k steps): AWAC best or tied; SAC+BC and BRAC tie on HalfCheetah, ABM ties on Ant, AWAC alone wins Walker2d.
- **D4RL locomotion offline→online** (500k online): hopper-medium 72.0→91.0, hopper-medium-expert 80.9→111.9, walker-medium 30.1→79.1, halfcheetah-random 2.2→52.9.
- Real robot: valve turn (10 kinesthetic demos + 200 BC traj), drawer (10 + 500), hand reposition (19 + 50): offline init comparable to best baseline, then steady improvement; SACfD / SAC+BC / BC do not improve.

### Known weaknesses / failure modes
- Assumes a **large** prior dataset (≥ 500 trajectories) for pretraining and for the advantage-weighted ML update to have coverage. SPReD (5k demo transitions, sparse goal-conditioned Fetch/Hand): AWAC 0.00–0.11 success on every task; demos get diluted in the uniform buffer and the method degrades to plain RL. JSRL Table 1: AWAC ≈ 0 on all AntMaze tasks and ≤ 17 % on door with 100k transitions.
- **Conservatism**: policy improvement is bounded by exp(A/λ) weighting on *buffer* actions; cannot propose actions outside the data; λ is task-specific and hard to tune (authors' stated limitation).
- Fully offline AWAC is roughly on par with BEAR, i.e. not SoTA offline; its value is in fine-tuning.
- Twin-Q, no LayerNorm, no ensemble → Q over-extrapolation possible with narrow data (Q clamping needed on Adroit).

### Hyperparameters (Table II)
1 gradient step/env step; stochastic policy, no extra exploration noise; **batch 1024**; γ 0.99; reward scale 1; buffer 1e6; 25k pretraining steps; policy & Q MLP [256,256,256,256] ReLU; policy weight decay 1e-4, Q weight decay 0; lr 3e-4 both; target τ 5e-3; λ = 0.3 (manipulation) / 1.0 (MuJoCo).

---

## 5. SPReD — Smooth Policy Regularisation from Demonstrations (Zhu, Hepburn, Thorpe, Montana; arXiv 2509.15981v2, 2025)

### Core mechanism
- **TD3 + HER**, two buffers: replay B (batch N_R = 1024) and demo buffer B_D (batch N_D = 128), both used for critic updates (Q-filter-style "coordinated sampling", ~11 % demo per batch).
- **Ensemble of m = 10 critics** (vectorised); TD target uses min over 2 randomly chosen target critics (REDQ style); all m critics regressed to the same target; target-policy smoothing clip(N(0,0.2),−0.5,0.5).
- Actor loss: L(φ) = −λ_1 E_B[ mean_i Q_i(s, π(s)) ] + λ_2 E_{B_D}[ p(s_d,a_d) ‖π(s_d) − a_d‖² ], λ_1 = 1e-3, λ_2 = 1/128.
- Weight p from the two ensemble Q-distributions at a demo state:
  - **SPReD-P:** p_P = Φ( (Q̂(s_d,a_d) − Q̂(s_d,π(s_d))) / sqrt(σ̂_d² + σ̂²) ) — probability demo action beats policy action under Gaussian fit.
  - **SPReD-E:** A = mean_i Q_i(s_d,a_d) − mean_i Q_i(s_d,π(s_d)); β = α · (IQR_d + IQR_π)/2 with α = 10; p_E = clip(e^{A/β} − 1, 0, 1) (zero for A ≤ 0, saturates at A/β ≥ ln 2).
- Q-filter (binary indicator on single Q) is the special case as uncertainty → 0. Theory: continuous weights strictly reduce BC-gradient variance; weights on sub-optimal demos → 0 as policy converges.
- Observation normalisation: running mean/std (Welford), clip to ±5, stats initialised from demos. Exploration noise N(0,0.1) clipped to action range. Critic updated 2× per actor update (d = 2); τ = 1e-3; start training after 10·N_R transitions.

### Benchmarks (success rate, 5 seeds, **100 demo episodes** per task (1000 for FetchStack3), demo success 0.2–0.86 (1.0 stacking); evaluated at 1M steps, 10M for stacking)

| task (demo succ.) | TD3 | Q-filter | EnsQ-filter | RLPD | AWAC / -p / -r | SPReD-P | SPReD-E |
|---|---|---|---|---|---|---|---|
| FetchPush (0.20) | 0.304 | 0.792 | 0.880 | 0.968 | 0.112/0.064/0.280 | 0.976 | **0.984** |
| FetchSlide (0.53) | 0.040 | 0.072 | 0.104 | 0.160 | 0.112/0.032/0.072 | 0.112 | **0.240** |
| FetchPickAndPlace (0.49) | 0.080 | 0.608 | 0.688 | 0.640 | 0.048/0.256/0.488 | 0.832 | **0.888** |
| FetchStack2 (1.0, 10M) | 0.008 | 0.048 | 0.144 | 0.064 | 0.008/0.008/0.008 | 0.840 | **0.920** |
| FetchStack3 (1.0, 10M, 1000 demos) | 0.000 | 0.048 | 0.040 | 0.080 | 0/0/0 | 0.248 | **0.384** |
| HandManipulateBlock (0.86) | 0.072 | 0.760 | 0.856 | 0.016 | 0.008/0.008/0.144 | **0.864** | 0.832 |
| HandManipulateEgg (0.39) | 0.000 | 0.056 | 0.096 | 0.000 | 0/0/0 | **0.208** | 0.160 |
| HandManipulatePen (0.37) | 0.000 | 0.208 | 0.264 | 0.000 | 0/0.008/0 | 0.216 | **0.288** |

- Demo-count sweep (FetchPickAndPlace, 5/10/20/50 episodes): SPReD still best at 10 demos; at 5 demos EnsQ-filter reasonable but high variance; SPReD-P more robust to few demos, SPReD-E better asymptotically with more/better demos.
- Demo-quality sweep (expert / noisy / 1 expert + 99 random): Q-filter falls below TD3 in the 99 %-random case; RLPD neither exploits experts nor discards junk; both SPReD variants flat across quality.
- Ablation (PickAndPlace, 1M): Q-filter 0.608, EnsQ-filter 0.688, SPReD-P m=2 0.776, SPReD-E m=2 **0.152** (IQR too noisy), SPReD-P m=10 0.832, SPReD-E m=10 0.888. Ensemble size ≥ 10 saturates (Egg); PickAndPlace insensitive. Dropout uncertainty (500 passes) is 8× slower and 0.600.
- Locomotion (dense, 200k steps): SPReD-P HalfCheetah 8060 vs RLPD 6721 vs EnsQ-filter 7188; RLPD best on Walker2d 4519 and Ant 6068 at 200k but lower asymptotically.
- Compute: 427 steps/s vs TD3 444 (−3.8 %); RLPD ≈ 2× slower.

### Known weaknesses / failure modes
- Authors: demonstration influence can **slow late-stage learning** on dexterous Hand tasks (no automatic annealing of λ_2); hyperparameter sensitivity; only simulation.
- SPReD-E collapses with small ensembles (needs reliable IQR); α is task-dependent though "not very sensitive".
- Gaussian assumption on ensemble Q (nonparametric alternatives tested worse, not better, so this is a modelling convenience rather than a failure).
- Fixed demo-batch ratio (128/1024) and fixed λ_2 inherited from Nair et al. 2018; no study of these ratios.
- Evaluated only on goal-conditioned Fetch/Hand with HER and dense locomotion; no Robomimic/Meta-World/Adroit/ManiSkill numbers.

### Hyperparameters (App. C)
N_R 1024, N_D 128, γ 0.98, λ_1 1e-3, λ_2 1/128, actor & critic 2×256 ReLU (tanh output), Adam 1e-3 all nets, α = 10 (SPReD-E), m = 10 critics, exploration σ 0.1, smoothing noise N(0,0.2) clip 0.5, buffer 1e6, warm-up 10·N_R, critic:actor update 2:1, τ 1e-3, obs normalisation clip (±200 raw, ±5 normalised), eval 25 episodes, 5 seeds.

---

## What they have in common / the design space

**Shared backbone:** all five are off-policy actor-critic (TD3 or SAC; IQL/QT-Opt in JSRL); all except AWAC use an ensemble or twin-Q with min-of-subset targets; RLPD, IBRL (state) and SPReD use **≥5 critics + LayerNorm (RLPD/IBRL) or 10-critic REDQ (SPReD)**; none of them learns a behaviour model.

**Axes along which prior data enters the learner**

| axis | JSRL | IBRL | RLPD | AWAC | SPReD |
|---|---|---|---|---|---|
| A. Replay preload (demos in main buffer, uniform sampling) | IQL variant only | yes | — (separate buffer) | yes (whole dataset) | — (separate buffer) |
| B. Fixed-ratio sampling from a separate demo buffer | 25 % offline (IQL+JSRL) | no | **50 % symmetric** | no | 128/1024 ≈ 11 % |
| C. BC / imitation loss on the actor | no | no (RFT baseline: yes) | no | implicit: adv.-weighted ML on buffer actions | **uncertainty-weighted BC** |
| D. Action proposal from a frozen IL policy at acting time | guide prefix rollout (time-based switch) | **Q-argmax / softmax between a_IL and a_RL** | no | no | no |
| E. IL action inside the TD bootstrap target | no | **max over {a_IL, a_RL}** | no | no | no |
| F. Guide-policy rollouts / curriculum of start states | **yes** | no | no | no | no |
| G. Offline pretraining of actor/critic | guide only (IQL/BC) | BC policy only | none | **25k steps** | none |
| H. Critic regularisation | IQL | LayerNorm, actor dropout, E=5 | LayerNorm, E=10, UTD 20 | Q clamp, 4-layer MLP | E=10 REDQ |
| I. Uncertainty used to gate imitation | no | no (point estimate min over 2) | no | no | **yes (ensemble variance)** |

**Combinations not covered by any of the five**
1. **Uncertainty-aware action proposal / bootstrap** — IBRL picks a_IL vs a_RL by a point-estimate min-of-2 Q; nobody uses ensemble spread (SPReD's p_P) to decide *acting* or *target* selection, nor a temperature on the IBRL softmax that adapts to critic uncertainty (IBRL's β is fixed at 10).
2. **BC-weighted regularisation + IL action in the TD target** — SPReD regularises the actor only; IBRL changes the target only. No method does both, nor compares them head-to-head on the same backbone.
3. **Guide-policy roll-in (JSRL) combined with any demo-aware loss or target** — JSRL is only tested with plain IQL/QT-Opt updates; JSRL + symmetric sampling, JSRL + weighted BC, or JSRL + IBRL-style targets are unexplored.
4. **Teacher/IL action that is itself scheduled or annealed by learner progress** — JSRL anneals *where* the guide acts (time index), SPReD anneals *how much* to imitate per state, IBRL lets the critic decide. None anneals the *mixture probability* of taking the IL action as a function of a learned performance estimate, and none studies a temperature schedule on the Q comparison.
5. **Symmetric sampling with very few demos (<10 episodes)** — RLPD's smallest set is 22 trajectories (Adroit expert subset); SPReD goes to 5 demos but only with its own method; the 50 % ratio has never been ablated in the 5–20 demo regime.
6. **AWAC-style advantage weighting applied to the *demo buffer only* (not the mixed buffer), or with an ensemble/LayerNorm critic** — AWAC's conservatism and RLPD's critic regularisation have not been combined.
7. **Benchmarks:** none of the five reports ManiSkill; Robomimic state-obs appears only in IBRL (Can 10 demos, Square 50 demos); Fetch/Hand only in SPReD; Adroit in JSRL/RLPD/AWAC with 25–500 trajectories; Meta-World only in IBRL with 3 scripted demos. A unified evaluation across these suites with matched demo counts (e.g. 5/10/50) does not exist.
8. **Final-policy form:** IBRL deploys the hybrid argmax policy; all others deploy the RL actor alone. Distilling the hybrid back into a single actor, or using the hybrid only during training, is not studied.
