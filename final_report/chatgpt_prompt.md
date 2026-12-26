# Prompt for ChatGPT: write the final report from the outline

Paste everything below the line into ChatGPT, and attach `main.tex` and `references.bib` from this folder. Replace the author placeholder in the LaTeX preamble yourself.

---

You are helping a four-person student team write the final report of a reinforcement-learning course project. The experiments are finished. Your job is to write the full text of the paper in LaTeX, following the outline and using only the facts given in this message.

## 1. What the paper is

The paper is an empirical investigation, not a new-method paper. It asks how an online RL agent should use a weak, frozen teacher policy when rewards are sparse and the agent has no demonstrations. It compares four ways to use the teacher, arranged as a 2×2 design, and answers two research questions:

- Q1: Can a soft Q-filter screen good teacher actions? Answer: no. A constant-weight BC term is good enough.
- Q2: Should the teacher act in the environment? Answer: no. Adding a BC term is good enough.

Readers are the course instructor and teaching assistants. They know RL well (SAC, TD3, behaviour cloning) but have not seen our experiments and do not know our internal run names. Write for a reader who is seeing this work for the first time.

## 2. Rules you must follow

1. Use only the numbers in the fact sheet (Section 7). Never invent, round differently, or extrapolate a number. If a sentence needs a number that is not in the fact sheet, write `\todo{...}` describing what is missing.
2. Cite only works in the reference list (Section 9). Do not add other citations. If a bibliographic field is uncertain, put `% TODO verify` next to it in the BibTeX.
3. Keep each claim as strong as the evidence and no stronger. Section 7 marks which statements are measured results and which are hypotheses. Write hypotheses as hypotheses ("one possible explanation is", "we did not test this").
4. State the exceptions to the two headline answers wherever the answers appear in the body: JSRL is the best method on the two manipulation tasks with a BC teacher, and constant BC fails with a very weak teacher and a small weight. The abstract may give the headline answers with the words "on average".
5. Report results as mean ± sample standard deviation over seeds, and give the number of seeds.
6. Use the method names in Section 5. Do not use our internal code names (`soft_lqbc`, `lqbc`, `const_bc`, `exp6`, `n75`, and so on) anywhere in the paper.
7. Write plain academic English. Define every term and symbol at first use. No marketing words ("novel", "remarkable", "significantly" without a test). We ran no significance tests, so do not use the word "significant" in the statistical sense.
8. The paper must be understandable without the appendix.

## 3. Format: NeurIPS 2026

Follow "Formatting Instructions For NeurIPS 2026".

- Style file `neurips_2026.sty`, unchanged. Do not alter margins, fonts, or spacing, and do not use `\vspace` tricks to save room.
- At most 9 pages of main text, including all figures and tables. References, acknowledgments, and appendices do not count.
- Abstract: one paragraph.
- Headings: sentence case (capitalise only the first word and proper nouns). Use `\section`, `\subsection`, and `\paragraph`.
- Citations: `natbib`, with `\citet{}` in running text and `\citep{}` in parentheses.
- Figures: caption below the figure. Width as a multiple of `\linewidth`.
- Tables: caption above the table. Use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`). No vertical rules.
- Captions say what the figure or table shows and give its take-away. Captions are sentence case.
- Math: `equation` or `align` environments. Never `$$ ... $$`.
- References: unnumbered section after the main text. Appendix after the references, in the same file.

Use this preamble:

```latex
\documentclass{article}
\usepackage[preprint]{neurips_2026}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{hyperref}
\usepackage{url}
\usepackage{booktabs}
\usepackage{amsfonts}
\usepackage{amsmath}
\usepackage{nicefrac}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{subcaption}
\newcommand{\todo}[1]{\textcolor{red}{[TODO: #1]}}

\title{An Investigation of Leveraging Weak Teacher Policies in Sparse-Reward Reinforcement Learning}
\author{[AUTHOR NAMES AND AFFILIATION: filled in by the team]}
```

Length budget for the main text, in words (figures and tables take about 3 of the 9 pages):

| Section | Words |
|---|---|
| Abstract | 180 |
| 1 Introduction | 600 |
| 2 Related work | 350 |
| 3 Problem setting and methods | 700 |
| 4 Experimental setup | 400 |
| 5 Results | 1500 |
| 6 Discussion and limitations | 350 |
| 7 Conclusion | 150 |

## 4. How to deliver

Send the paper in three messages and wait for me to say "continue" between them:

1. Preamble, title, abstract, Sections 1–3.
2. Sections 4–5, with all main-text tables and figures.
3. Sections 6–7, the appendix, and `references.bib`.

If I attach or paste a `main.tex` skeleton, fill it in: keep its preamble, section order, labels, tables, figures, and captions as they are, replace every `\todo{...}` with text, and delete the `%` guidance comments once the text is written. If I also attach `references.bib`, use its keys and do not rewrite it.

Give each part as one LaTeX code block. After each block, list any `\todo` items you left and any place where you were unsure how to phrase a claim. Do not ask me questions before starting.

## 5. Names and notation

| Name in the paper | What it is |
|---|---|
| SAC | Soft actor-critic with no teacher (lower bound) |
| Constant BC | SAC + BC term with a fixed weight |
| Hard Q-filter | SAC + BC term gated by the indicator $\mathbf{1}[\Delta Q > 0]$ |
| Soft Q-BC | SAC + BC term weighted by $\sigma(\Delta Q / T)$ (the soft Q-filter) |
| Soft IBRL | Teacher executes actions with probability $\sigma(\Delta Q / T)$ and is also used in the TD target; no BC term |
| JSRL | Teacher executes a prefix of every episode on a shrinking curriculum; no BC term |

Symbols: state $s$, student policy $\pi$ with mean action $\mu_\pi(s)$, frozen teacher $\pi^T$ with action $a^T = \pi^T(s)$, twin critics $Q_1, Q_2$, discount $\gamma$, temperature $T$, BC coefficient $\lambda$, horizon $H$.

"Teacher success rate" always means the teacher acting alone, evaluated without the student.

## 6. Outline

### Abstract
One paragraph: the setting (sparse reward, weak frozen teacher, no demonstrations, SAC alone scores 0); the 2×2 design; the two questions; the two answers with the average AUCs (0.647, 0.627, 0.511, 0.195, 0.000); one sentence on why the soft Q-filter helps over the hard one without screening actions per state.

### 1 Introduction
- Paragraph 1: sparse-reward exploration is hard. On StackCube, SAC reaches 0% success after 3M steps.
- Paragraph 2: often an imperfect policy is available (a BC policy from a few demonstrations, or a partly trained RL policy) but not the data behind it. We study this setting: a black-box, frozen, weak teacher (12–27% success) that can be queried online, and a student that starts with an empty replay buffer.
- Paragraph 3: two families of approaches. (i) Use teacher actions as labels in a BC term, optionally weighted by a Q-filter \citep{nair2018overcoming}. (ii) Let the teacher act in the environment, as in IBRL \citep{hu2024imitation} and JSRL \citep{uchendu2023jump}. Crossing "teacher acts vs. BC term" with "with vs. without soft Q-filter" gives the 2×2 design. Refer to Table 1.
- Paragraph 4: the two research questions.
- Paragraph 5: contributions as a short list.
  1. A controlled comparison of the four methods on one SAC backbone with zero demonstrations, across three tasks and two teacher sources (six settings).
  2. The soft Q-filter clearly beats the hard Q-filter, but a Monte-Carlo oracle, a weight-shuffling control, and a Q-normalisation experiment show that the gain does not come from per-state screening. It comes from the BC weight falling as the Q-values grow.
  3. On average, BC-term methods (0.647 and 0.627 AUC) beat teacher-execution methods (0.511 and 0.195), and we describe how each teacher-execution method fails.
  4. The teacher source changes the ranking: replacing a BC teacher with an RL teacher of similar success rate helps BC-term methods and hurts JSRL.
- Table 1: the 2×2 design (rows: with / without soft Q-filter; columns: teacher acts / BC term; cells: Soft IBRL, Soft Q-BC, JSRL, Constant BC).

### 2 Related work
Four short paragraphs with `\paragraph{}` headings:
- RL with a BC regulariser: DDPGfD, DAPG, DQfD, TD3+BC, and the Q-filter of Nair et al.
- Letting a prior policy act: IBRL, JSRL.
- Teacher-guided RL and distillation: TGRL, Kickstarting, DAgger.
- Online RL with offline data: RLPD, AWAC, SPReD. State how our setting differs: no demonstrations are available to the student, only a queryable teacher.

### 3 Problem setting and methods
- 3.1 Setting. MDP with sparse reward $r \in \{0, 1\}$. The teacher is frozen and deterministic; the student may query $a^T = \pi^T(s)$ at any state it visits. No demonstrations are preloaded. All methods share the SAC backbone with actor loss $\mathcal{L}_{\mathrm{RL}} = \mathbb{E}\,[\alpha \log \pi(a \mid s) - \min_i Q_i(s, a)]$.
- 3.2 Constant BC. $\mathcal{L} = \mathcal{L}_{\mathrm{RL}} + \lambda\, w\, \lVert \mu_\pi(s) - a^T \rVert_2^2$ with constant $w$. Teacher labels are collected on the states the student visits and stored in a label buffer. The teacher never acts.
- 3.3 Hard and soft Q-filter. Define $\Delta Q(s) = \min_i Q_i(s, a^T) - \min_i Q_i(s, \mu_\pi(s))$. Hard Q-filter: $w(s) = \mathbf{1}[\Delta Q(s) > 0]$. Soft Q-BC: $w(s) = \sigma(\Delta Q(s) / T)$. The weight is computed without gradient. Explain the intended behaviour: imitate where the critic says the teacher's action is better. Explain the sigmoid: $w \approx 0.5$ when $|\Delta Q| \ll T$. Refer to Figure 2.
- 3.4 Soft IBRL. At every environment step the teacher's action is executed with probability $\sigma(\Delta Q / T)$, otherwise the student's. The TD target applies the same soft rule at $s'$ to choose between the teacher's and the student's action for bootstrapping. No BC term. Note that we implemented it on our SAC backbone and evaluate the student alone.
- 3.5 JSRL. The teacher executes the first $h$ steps of each episode and the student the rest. $h$ starts at $H$ and is reduced by $\lceil H/10 \rceil$ whenever the mean training return over the last 20 episodes is within a tolerance of 0.1 of the best so far. No BC term.
- Figure 2: `figures/fig_sigmoid.png`, the weight $\sigma(\Delta Q/T)$ as a function of $\Delta Q$ at $T = 0.3$.

### 4 Experimental setup
- Tasks (Table 2), teachers (Table 3), shared backbone and hyperparameters (one paragraph; full table in Appendix A), evaluation protocol, metrics.
- Metrics: AUC = mean of the evaluation success rate over all evaluation points of a run (rewards fast learning); last-5 = mean over the last five evaluations (final performance). Success is measured at the last step of the episode. The student is always evaluated alone with its deterministic mean action; the teacher is never used at evaluation.
- Seeds and compute.

### 5 Results
- 5.1 Soft versus hard Q-filter. Figure 3 (`figures/fig_soft_vs_hard.png`). Facts in 7.4.
- 5.2 Q1: can the soft Q-filter screen good actions?
  - (a) Soft Q-BC against Constant BC across settings. Figure 4 (`figures/fig_softqbc_vs_constbc_curves.png`) and Table 4.
  - (b) Monte-Carlo oracle. Figure 5 with three panels: `figures/fig_n200_curves.png`, `figures/fig_n200_accept_rate.png`, `figures/fig_mc_oracle_scatter.png`. Facts in 7.6.
  - (c) Weight-shuffling control. Facts in 7.7.
  - (d) What the soft weight does instead: Q-scale annealing. Figure 6 (`figures/fig_qscale_mechanism.png`). Facts in 7.8.
  - End with a one-sentence answer to Q1.
- 5.3 Q2: should the teacher act? Table 4 (main results). Then one paragraph on why Soft IBRL fails and one on where JSRL wins and where it collapses. Facts in 7.5, 7.9, 7.10. End with a one-sentence answer to Q2.
- 5.4 Effect of the teacher source (BC versus RL). Facts in 7.11.

### 6 Discussion and limitations
- Why a falling BC weight is enough: early on, the BC term supplies the only learning signal; once sparse rewards are found, Q grows and the RL term takes over.
- Practical recommendation: start with a constant-weight BC term; use the soft Q-filter when the loss scale makes a constant weight fragile; do not let a weak teacher act step by step.
- Limitations: list in 7.12.

### 7 Conclusion
Restate the two answers with their exceptions, and one direction for future work (giving the critic data on teacher actions so that $\Delta Q$ becomes informative; this is a suggestion, not a result).

### Appendix
- A Hyperparameters (table from 7.1 and 7.2).
- B Teacher training and verification (7.3).
- C Additional results: Adroit Pen (7.5), the full $\lambda$ sweep (7.7) with `figures/fig_lambda_sweep.png`, the full Q-normalisation table (7.8) with `figures/fig_qnorm_full.png`, Soft IBRL learning curves `figures/fig_ibrl_curves.png` and diagnostics (7.9), the all-teacher soft-versus-hard figure `figures/fig_exp6_overview.png`, the oracle overview `figures/fig_mc_oracle_summary.png`, per-setting learning curves `figures/fig_curves_01_stackcube_rl.png` to `figures/fig_curves_07_adroit_pen_bc.png`, and the extra experiments in 7.13.
- D Contribution statement: leave as `\todo{team fills in}`.

## 7. Fact sheet

### 7.1 Shared SAC backbone
- Actor: tanh-Gaussian MLP, 2 hidden layers of 256 units; log-std initialised at −2.0 and capped at −1.6 (standard deviation at most 0.20).
- Critic: twin Q-networks, 2 hidden layers of 256 units, with layer normalisation.
- $\gamma = 0.99$, target update rate 0.005, learning rate $3 \times 10^{-4}$, batch size 256, BC batch size 128, replay size $10^6$.
- Automatic entropy temperature, initial $\alpha = 0.05$, target entropy $= -\dim(\mathcal{A})$. The TD target has no entropy term.
- The first 10,000 environment steps use uniformly random actions.
- Reason for the log-std cap (measured in a pilot): with the usual cap of 2.0, entropy maximisation while $Q \approx 0$ pushed the policy standard deviation to 1.28 and training rollouts almost never reached the sparse reward.
- Method settings: Constant BC $w = 0.33$, $\lambda = 1$; Soft Q-BC $T = 0.3$, $\lambda = 1$; Hard Q-filter $\lambda = 1$; Soft IBRL $T = 0.2$; JSRL as in Section 6 (3.5). $T = 0.3$ was chosen in a calibration run on StackCube with a 24% teacher (single seed: $T = 0.3$ gave AUC 0.701, $T = 0.8$ gave 0.714) and then fixed for all tasks.
- $w = 0.33$ was chosen as the mean weight Soft Q-BC used on AntMaze.

### 7.2 Tasks (Table 2)

| Task | Simulator | Obs. dim | Action dim | Horizon $H$ | Parallel envs | Training steps | Update-to-data ratio |
|---|---|---|---|---|---|---|---|
| StackCube-v1 | ManiSkill3 | 48 | 4 (end-effector delta position) | 50 | 256 | 3M | 0.125 |
| PegInsertionSide-v1 | ManiSkill3 | 43 | 8 (joint delta position) | 100 | 256 | 4M | 0.125 |
| AntMaze-UMaze | D4RL task, MuJoCo | 31 | 8 | 700 | 32 | 2M | 0.5 |
| Adroit Pen (appendix only) | D4RL task, MuJoCo | 45 | 24 | 200 | `\todo{}` | 1M | `\todo{}` |

- All rewards are sparse: 1 when the success condition holds, else 0. Episodes do not terminate early.
- ManiSkill tasks: evaluation every 50,000 steps on 128 episodes.
- AntMaze: reward 1 while the ant is within 0.45 of the goal; success means being at the goal at the last step.
- Adroit Pen: the original sparse reward is rescaled to 1 when solved and 0 otherwise.
- Software: ManiSkill 3.0.0b21, PyTorch. Hardware: RTX 3080 Ti servers and a cloud A100.

### 7.3 Teachers (Table 3)

| Task | BC teacher | RL teacher |
|---|---|---|
| StackCube | 12% (BC on 75 demonstrations) | 15% (TD3 with dense reward, stopped at 2.1M steps) |
| PegInsertion | 26% (BC on 900 demonstrations) | 19% (TD3 with dense reward, stopped at 3.65M steps) |
| AntMaze | 19% (BC on 100 D4RL episodes) | 23% (TD3 with dense reward, stopped at 2.85M steps) |
| Adroit Pen | 27% (BC on 5 human demonstrations) | none |

- BC teachers are MLPs trained by behaviour cloning. RL teachers are TD3 agents trained on a dense reward and stopped early so that their success rate matches the BC teacher's range.
- All teachers are deterministic and frozen. Success rates are measured over 256–512 episodes; repeated evaluations of the same teacher differ by about ±3 percentage points.
- The soft-versus-hard experiment (7.4) uses five BC teachers on StackCube trained on 50, 75, 100, 150, 200 demonstrations, with success rates 6.6%, 15.0%, 24.0%, 37.7%, 48.8%. (The 75-demonstration teacher is the same network as the "12%" StackCube BC teacher above; 15.0% and 12% are two evaluations of it. Mention this once.)

### 7.4 Soft versus hard Q-filter (StackCube, 5 BC teachers, 4 seeds, 3M steps)

| Teacher success | Hard: AUC | Hard: last-5 | Hard: runs solved | Soft: AUC | Soft: last-5 | Soft: runs solved |
|---|---|---|---|---|---|---|
| 6.6% | 0.004 ± 0.003 | 0.011 ± 0.018 | 0/4 | 0.324 ± 0.220 | 0.687 ± 0.425 | 3/4 |
| 15.0% | 0.406 ± 0.286 | 0.682 ± 0.455 | 3/4 | 0.689 ± 0.048 | 0.930 ± 0.016 | 4/4 |
| 24.0% | 0.405 ± 0.293 | 0.656 ± 0.439 | 3/4 | 0.688 ± 0.067 | 0.925 ± 0.023 | 4/4 |
| 37.7% | 0.454 ± 0.048 | 0.878 ± 0.024 | 4/4 | 0.715 ± 0.047 | 0.927 ± 0.016 | 4/4 |
| 48.8% | 0.561 ± 0.178 | 0.868 ± 0.093 | 4/4 | 0.734 ± 0.040 | 0.935 ± 0.011 | 4/4 |

- "Solved" means last-5 ≥ 0.5. SAC without a teacher: AUC 0.000, 0/4.
- Soft beats hard for all five teachers: AUC gap +0.172 to +0.320, last-5 gap +0.048 to +0.677. 19 of 20 soft runs solve the task, against 14 of 20 hard runs.
- Measured: in the first 200,000 steps the mean soft weight is 0.49–0.50 for every teacher, while the hard filter accepts only 22–28% of teacher labels.
- Measured: late in training (2M–3M steps) the hard acceptance rate is 0.11–0.15 and the mean soft weight is 0.18–0.24. The acceptance rate does not increase with teacher strength (Spearman $\rho = -1.00$ across the five teachers).
- Interpretation supported by these measurements: before any reward is seen, $|\Delta Q|$ is near zero, so the soft weight is about 0.5 and gives a steady imitation signal, while the hard gate discards most labels and some seeds never start.

### 7.5 Main results (Table 4): AUC, student evaluated alone

| Task | Teacher | Constant BC | Soft Q-BC | Soft IBRL | JSRL | SAC |
|---|---|---|---|---|---|---|
| StackCube | RL, 15% | 0.755 ± 0.017 | **0.768 ± 0.011** | 0.293 ± 0.231 | 0.665 ± 0.037 | 0.000 |
| StackCube | BC, 12% | 0.672 ± 0.023 | 0.695 ± 0.030 | 0.000 ± 0.000 | **0.756 ± 0.041** | 0.000 |
| PegInsertion | RL, 19% | **0.700 ± 0.024** | 0.651 ± 0.019 | 0.633 ± 0.018 | 0.586 ± 0.021 | 0.000 |
| PegInsertion | BC, 26% | 0.495 ± 0.072 (n=2) | 0.549 ± 0.047 (n=2) | 0.099 ± 0.140 | **0.664 ± 0.033** (n=4) | 0.000 |
| AntMaze | RL, 23% | **0.662 ± 0.016** | 0.629 ± 0.023 | 0.000 ± 0.000 | 0.042 ± 0.019 | 0.000 |
| AntMaze | BC, 19% | **0.601 ± 0.048** | 0.468 ± 0.146 | 0.149 ± 0.084 | 0.352 ± 0.087 | 0.000 |
| Average (6 settings) | | **0.647** | 0.627 | 0.195 | 0.511 | 0.000 |

- 3 seeds per cell unless marked. SAC cells use 3 or 4 seeds and are all exactly 0.
- A second, complete set of 4 seeds exists for the PegInsertion BC-teacher cell: Constant BC 0.549 ± 0.016, Soft Q-BC 0.525 ± 0.067. With these, the averages are 0.657 and 0.623. Report the n=2 values in Table 4, say so in the caption, and give the n=4 values in a footnote or the appendix.
- Final performance (last-5), where a method learns, is similar across methods:
  - StackCube RL teacher: Constant BC 0.915, Soft Q-BC 0.942, JSRL 0.897, Soft IBRL 0.535.
  - StackCube BC teacher: Constant BC 0.944, Soft Q-BC 0.923, JSRL 0.945 (4 seeds), Soft IBRL 0.000.
  - PegInsertion RL teacher: Constant BC 0.942, Soft Q-BC 0.944, JSRL 0.930, Soft IBRL 0.935.
  - PegInsertion BC teacher: Constant BC 0.949 (n=2), Soft Q-BC 0.939 (n=2), JSRL 0.952, Soft IBRL 0.286.
  - AntMaze RL teacher: Constant BC 0.729, Soft Q-BC 0.721, JSRL 0.101, Soft IBRL 0.000.
  - AntMaze BC teacher: Constant BC 0.801, Soft Q-BC 0.688, JSRL 0.507, Soft IBRL 0.317.
- So the methods differ mainly in how fast and how reliably they start learning, which is what AUC measures.
- Adroit Pen, BC teacher 27% (appendix, 3 seeds, 1M steps): Constant BC 0.670 ± 0.051, Soft Q-BC 0.427 ± 0.025, JSRL 0.523 ± 0.062, SAC 0.207 ± 0.009, Soft IBRL 0.403 ± 0.066 (2 seeds, run at $T = 0.3$). This is the only task where SAC alone makes progress.
- Curves in Figure 4 (Soft Q-BC against Constant BC, BC teachers): PegInsertion 0.525 ± 0.067 vs 0.549 ± 0.016 (4 seeds); AntMaze 0.468 ± 0.146 vs 0.601 ± 0.048; Adroit Pen 0.427 ± 0.025 vs 0.670 ± 0.051.

### 7.6 Monte-Carlo oracle (StackCube, 48.8% BC teacher, Soft Q-BC)
Design:
- Train Soft Q-BC for 2M steps with 2 seeds and save actor and critic at 0.25M, 0.5M, 1M, 2M steps.
- At each checkpoint, sample 512 states from on-policy rollouts (stratified over time steps). 2 seeds × 4 checkpoints × 512 = 4,096 probe states.
- For each state, restore the exact simulator state and branch twice: take the teacher's action or the student's action for one step, then follow the student's policy to the end of the episode. Each branch is rolled out 16 times with common random numbers, $\gamma = 0.99$. The difference in mean discounted return is the true advantage of the teacher's action, $\Delta\mathrm{MC}(s)$.
- "Decisive" states are those with $|\Delta\mathrm{MC}| \ge 0.5$. Discrimination statistics are computed on decisive states.

Measured results (mean over the 2 seeds):

| Checkpoint | Student success | Decisive states | AUROC of $\Delta Q$ for sign of $\Delta\mathrm{MC}$ | Partial correlation of $\Delta Q$ and $\Delta\mathrm{MC}$ given action distance | Mean $\Delta Q$ | Mean $\Delta\mathrm{MC}$ |
|---|---|---|---|---|---|---|
| 0.5M | 0.262 ± 0.149 | 38.6% | 0.593 ± 0.098 | 0.110 | −2.683 | +0.262 |
| 1M | 0.766 ± 0.011 | 38.4% | 0.563 ± 0.013 | 0.138 | −1.830 | +0.285 |
| 2M | 0.871 ± 0.083 | 43.3% | 0.636 ± 0.072 | 0.090 | −2.535 | −0.473 |

- At 0.25M the student almost never succeeds (0.012), so almost no state is decisive; leave that checkpoint out of the main-text table.
- At 0.5M and 1M the teacher's action is truly better in 58% and 57% of decisive states, yet the critic gives a strongly negative mean $\Delta Q$ and the hard gate would reject about 80% of teacher actions. Precision of the hard gate is 0.65 and 0.64, barely above the base rates 0.58 and 0.57; recall is 0.22–0.26.
- $\Delta Q$ correlates strongly and negatively with the action distance $d = \lVert a^T - \mu_\pi(s) \rVert_2$: Spearman $\rho$ between −0.42 and −0.80 across checkpoints.
- Pre-registered threshold for "the critic discriminates" (AUROC ≥ 0.65 and partial correlation ≥ 0.15) is not met at any checkpoint.
- In the 4-seed training runs for this teacher (Figure 5, left and middle panels): at 0.5M steps the student's success rate is 35.4%, still below the teacher's 48.8%, but the mean soft weight has already fallen to 0.18. The hard acceptance rate $\Pr[\Delta Q > 0]$ drops from about 0.4 to about 0.1–0.15 within the first 0.25M steps and stays there.
- Figure 5, right panel (seed 0 at 0.5M, student success 36.7%): of 512 probe states, 417 have $\Delta Q \le 0$ (rejected) and 95 have $\Delta Q > 0$ (accepted); AUROC 0.524.
- Final performance for this teacher (4 seeds): Soft Q-BC AUC 0.734, last-5 0.935; Constant BC with $w = 0.5$ AUC 0.779, last-5 0.931.
- Conclusion supported: $\Delta Q$ mostly measures how far the teacher's action is from the student's, with a systematic negative bias, and carries little information about which action is better in a given state. Teacher actions are never executed in Soft Q-BC, so they are out of distribution for the critic. That this is the cause of the bias is a hypothesis we did not test.

### 7.7 Weight-shuffling control and $\lambda$ sweep (StackCube, BC teachers, 3 seeds)
- Shuffled control: the soft weights of each batch are randomly reassigned among the states of that batch. This keeps the mean weight and its schedule over training but breaks the pairing between state and weight.
- At $\lambda = 1$, AUC:

| Teacher | Soft Q-BC | Shuffled weights | Constant BC |
|---|---|---|---|
| 12% (75 demos) | 0.695 ± 0.030 | 0.666 ± 0.032 | 0.672 ± 0.023 |
| 48.8% (200 demos) | 0.730 ± 0.030 | 0.745 ± 0.038 | 0.752 ± 0.049 |

- All differences are below our pre-registered threshold of 0.03 or not consistent across seeds: the three are tied. Pairing weights with states does not matter.
- $\lambda$ sweep, AUC for $\lambda \in \{0.1, 0.3, 1, 3, 10\}$:
  - 12% teacher, Soft Q-BC: 0.326, 0.228, 0.695, 0.643, 0.686. Constant BC: 0.094, 0.513, 0.672, 0.663, 0.721.
  - 48.8% teacher, Soft Q-BC: 0.357, 0.707, 0.730, 0.763, 0.817. Constant BC: 0.456, 0.579, 0.752, 0.827, 0.832.
- Both methods are unreliable for $\lambda \le 0.3$ and good for $\lambda \ge 1$. Neither is clearly more robust to $\lambda$ in this range.
- With the weakest teacher (6.6%), Constant BC depends strongly on its weight: $w = 0.50$ gives AUC 0.427 ± 0.128 (5/5 runs solved), $w = 0.33$ gives 0.215 ± 0.231 (2/4), $w = 0.30$ gives 0.110 ± 0.156 (2/5), $w = 0.10$ gives 0.002 (0/5). Soft Q-BC gives 0.324 ± 0.220 (3/4).

### 7.8 Q-scale annealing and Q-normalisation (StackCube, 12% BC teacher, 3 seeds)
- Observation: the sparse reward is 1 per step in the success state, so Q grows from about 0 to about 85–92 during training. In the actor loss $-Q + \lambda w \lVert \mu_\pi - a^T \rVert^2$, the BC term's share therefore shrinks on its own as Q grows, even with a constant weight.
- Test: divide the RL term of the actor loss by $\max(\text{mean}|Q|, 1)$, as in TD3+BC. This removes the automatic shrinking.

| Method | $\lambda$ | AUC | Last-5 |
|---|---|---|---|
| Constant BC | 1 | 0.672 ± 0.023 | 0.944 ± 0.011 |
| Constant BC | 10 | 0.721 ± 0.031 | 0.946 ± 0.009 |
| Constant BC | 30 | 0.150 ± 0.022 | 0.174 ± 0.021 |
| Constant BC | 100 | 0.114 ± 0.015 | 0.117 ± 0.017 |
| Constant BC + Q-norm | 1 | 0.730 ± 0.053 | 0.942 ± 0.022 |
| Constant BC + Q-norm | 10 | 0.265 ± 0.016 | 0.322 ± 0.013 |
| Soft Q-BC + Q-norm | 1 | 0.718 ± 0.028 | 0.941 ± 0.010 |
| Soft Q-BC + Q-norm | 3 | 0.705 ± 0.016 | 0.949 ± 0.010 |
| Soft Q-BC + Q-norm | 10 | 0.629 ± 0.035 | 0.930 ± 0.015 |

- With Q-normalisation and $\lambda = 10$, Constant BC stays stuck near the teacher's level (final Q is −3.07), while Soft Q-BC still learns (last-5 0.930). The paired advantage of Soft Q-BC is +0.363 AUC, in 3 of 3 seeds.
- Reading: the useful thing the soft weight does is lower the BC weight as the student improves. Without Q-normalisation the growth of Q already does this for Constant BC, which is why the two tie in Table 4. When that effect is removed, the soft weight provides it.
- Figure 6: left panel shows the BC share of the actor loss over training at $\lambda = 10$; right panel shows AUC against $\lambda$ for the four variants.

### 7.9 Soft IBRL: failure analysis
- Average AUC 0.195. It matches the other methods only on PegInsertion with the RL teacher (0.633 ± 0.018). All three seeds score 0 on StackCube with the BC teacher and on AntMaze with the RL teacher.
- Per-seed AUC shows an all-or-nothing pattern: StackCube RL teacher 0.312, 0.000, 0.565; PegInsertion BC teacher 0.000, 0.000, 0.296.
- Measured: in failed runs the fraction of steps executed by the teacher stays at 0.37–0.48 for the whole run. In runs that learn, it falls to 0.13–0.35 after the first successes.
- Explanation supported by these measurements: before any reward is seen, $\Delta Q \approx 0$, so the rule executes the teacher with probability about 0.5 at every step. Interleaving teacher and student actions step by step breaks the weak teacher's action sequences, the mixture succeeds less often than the teacher alone, and the student never sees a reward.
- Supporting observation from a separate pilot: replacing 25% of the steps of a 57% BC teacher with random actions reduced its success to 0%.
- AntMaze, single-seed diagnostic at $T = 0.3$ (appendix): with the RL teacher, the student alone scores AUC 0.000 while student and teacher deployed together under the same Q-rule score 0.368. With the BC teacher: 0.060 alone against 0.560 together. The student learns a policy that relies on the teacher being present.
- Temperature check, single seed on StackCube (appendix): raising $T$ from 0.3 to 10 improves AUC from 0.000 to 0.192 (BC teacher) and from 0.088 to 0.456 (RL teacher), still below Constant BC and Soft Q-BC.
- Context to state clearly: the original IBRL preloads demonstrations into the replay buffer and evaluates with the teacher in the loop. Our setting has no demonstrations and evaluates the student alone, so these results do not contradict the original paper.

### 7.10 JSRL: where it wins and where it fails
- Best method on the two manipulation tasks with a BC teacher: StackCube 0.756 ± 0.041, PegInsertion 0.664 ± 0.033.
- It executes the teacher for only a small part of training: 0.17M–0.44M teacher steps out of 2M–4M. BC-term methods query the teacher at every step but never execute it.
- It degrades with RL teachers and on AntMaze: StackCube 0.665, PegInsertion 0.586, AntMaze 0.352 (BC teacher) and 0.042 (RL teacher).
- Hypothesis, not tested: a prefix executed by the teacher keeps the teacher's multi-step behaviour intact, which helps in manipulation where the prefix reaches useful intermediate states. In AntMaze, an imperfect prefix may leave the ant in states from which the student cannot recover.

### 7.11 Effect of the teacher source (BC → RL teacher of similar success rate), AUC

| Method | StackCube | PegInsertion | AntMaze |
|---|---|---|---|
| Constant BC | 0.672 → 0.755 | 0.495 → 0.700 | 0.601 → 0.662 |
| Soft Q-BC | 0.695 → 0.768 | 0.549 → 0.651 | 0.468 → 0.629 |
| JSRL | 0.756 → 0.665 | 0.664 → 0.586 | 0.352 → 0.042 |
| Soft IBRL | 0.000 → 0.293 | 0.099 → 0.633 | 0.149 → 0.000 |

- BC-term methods improve on all three tasks. JSRL gets worse on all three. The best method changes from JSRL (BC teacher, manipulation) to a BC-term method (RL teacher).
- The teachers are matched in success rate only roughly (12% vs 15%, 26% vs 19%, 19% vs 23%), so part of the difference could come from teacher strength.
- Hypothesis, not tested: RL teachers were trained on a broader state distribution and give more consistent labels on the states the student visits.

### 7.12 Limitations
- Three seeds per cell in the main table, two in two cells. Several differences between Constant BC and Soft Q-BC are within one standard deviation.
- Three tasks (plus one in the appendix), all with low-dimensional state observations.
- Teacher success rates only between 12% and 27% in the main table. Results with strong teachers were not obtained.
- Soft IBRL was run at $T = 0.2$ and Soft Q-BC at $T = 0.3$. No method was tuned per task.
- The Monte-Carlo oracle, shuffling control, and Q-normalisation experiments were run on StackCube only.
- Constant BC still needs a suitable weight; it failed with the 6.6% teacher at small weights.
- Runs were spread over different GPUs; GPU physics simulation is not bit-identical across hardware. Teacher success rates were re-checked on each machine and agreed within sampling error.
- The student is evaluated alone. Methods designed to deploy the teacher at test time are at a disadvantage under this protocol.

### 7.13 Extra experiments (appendix only)
- Teacher prefill: the teacher executes the first 100,000 steps, then Soft Q-BC with no teacher execution. AUC: PegInsertion RL teacher 0.695 ± 0.025; AntMaze RL teacher 0.589 ± 0.018; AntMaze BC teacher 0.610 ± 0.011 (3 seeds each). It matches Constant BC on two of the three settings and never clearly beats it.
- JSRL prefix combined with Soft Q-BC on StackCube: AUC 0.791 ± 0.046 with the 75-demonstration BC teacher and 0.754 ± 0.017 with the 50-demonstration teacher (2 seeds each).

## 8. Figures available

All files are in `figures/`. Use these exact file names.

| Figure | File | Shows |
|---|---|---|
| 2 | `fig_sigmoid.png` | Soft weight $\sigma(\Delta Q / T)$ at $T = 0.3$ |
| 3 | `fig_soft_vs_hard.png` | Soft vs hard Q-filter learning curves on StackCube, teachers 6.6% and 48.8%, 4 seeds, mean ± SD |
| 4 | `fig_softqbc_vs_constbc_curves.png` | Soft Q-BC vs Constant BC learning curves on PegInsertion, AntMaze, Adroit Pen (BC teachers) |
| 5a | `fig_n200_curves.png` | StackCube, 48.8% teacher: Soft Q-BC vs Constant BC ($w = 0.5$) learning curves |
| 5b | `fig_n200_accept_rate.png` | Same runs: hard acceptance rate $\Pr[\Delta Q > 0]$ over training |
| 5c | `fig_mc_oracle_scatter.png` | Critic $\Delta Q$ against true $\Delta\mathrm{MC}$ at 0.5M steps, 512 states |
| 6 | `fig_qscale_mechanism.png` | BC share of the actor loss over training; AUC against $\lambda$ with and without Q-normalisation |
| Appendix | `fig_main_bars.png`, `fig_lambda_sweep.png`, `fig_qnorm_full.png`, `fig_ibrl_curves.png`, `fig_exp6_overview.png`, `fig_mc_oracle_summary.png`, `fig_stackcube_curves.png`, `fig_curves_01_stackcube_rl.png` … `fig_curves_07_adroit_pen_bc.png` | Supporting figures |

Some figures contain our internal labels (for example "soft LQBC", "RL + const BC", "n200"). In each caption, map those labels to the paper's method names.

Figure 5 is three panels side by side with `subcaption`.

## 9. References you may cite

Write `references.bib` from this list only. Use these citation keys.

- `haarnoja2018soft`: Haarnoja, Zhou, Abbeel, Levine. Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. ICML 2018.
- `fujimoto2018addressing`: Fujimoto, van Hoof, Meger. Addressing Function Approximation Error in Actor-Critic Methods. ICML 2018. (TD3)
- `fujimoto2021minimalist`: Fujimoto, Gu. A Minimalist Approach to Offline Reinforcement Learning. NeurIPS 2021. (TD3+BC)
- `nair2018overcoming`: Nair, McGrew, Andrychowicz, Zaremba, Abbeel. Overcoming Exploration in Reinforcement Learning with Demonstrations. ICRA 2018. (Q-filter)
- `hu2024imitation`: Hu, Mirchandani, Sadigh. Imitation Bootstrapped Reinforcement Learning. RSS 2024. arXiv:2311.02198. (IBRL)
- `uchendu2023jump`: Uchendu et al. Jump-Start Reinforcement Learning. ICML 2023. (JSRL)
- `ball2023efficient`: Ball, Smith, Kostrikov, Levine. Efficient Online Reinforcement Learning with Offline Data. ICML 2023. (RLPD)
- `shenfeld2023tgrl`: Shenfeld, Hong, Tamar, Agrawal. TGRL: An Algorithm for Teacher Guided Reinforcement Learning. ICML 2023.
- `zhu2025spred`: Zhu, Hepburn, Thorpe, Montana. Uncertainty-Based Smooth Policy Regularisation for Reinforcement Learning with Few Demonstrations. arXiv:2509.15981, 2025. (SPReD)
- `vecerik2017leveraging`: Vecerik et al. Leveraging Demonstrations for Deep Reinforcement Learning on Robotics Problems with Sparse Rewards. arXiv:1707.08817, 2017. (DDPGfD)
- `rajeswaran2018learning`: Rajeswaran et al. Learning Complex Dexterous Manipulation with Deep Reinforcement Learning and Demonstrations. RSS 2018. (DAPG; also the Adroit tasks)
- `hester2018deep`: Hester et al. Deep Q-learning from Demonstrations. AAAI 2018. (DQfD)
- `nair2020awac`: Nair, Gupta, Dalal, Levine. AWAC: Accelerating Online Reinforcement Learning with Offline Datasets. arXiv:2006.09359, 2020.
- `ross2011reduction`: Ross, Gordon, Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS 2011. (DAgger)
- `schmitt2018kickstarting`: Schmitt et al. Kickstarting Deep Reinforcement Learning. arXiv:1803.03835, 2018.
- `tao2024maniskill3`: Tao et al. ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI. arXiv:2410.00425, 2024.
- `fu2020d4rl`: Fu, Kumar, Nachum, Tucker, Levine. D4RL: Datasets for Deep Data-Driven Reinforcement Learning. arXiv:2004.07219, 2020.

Start now with part 1.
