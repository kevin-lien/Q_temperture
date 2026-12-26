# Prompt for ChatGPT: review and revise our draft

The course rule is that an LLM must not write the first draft. Write each section yourselves from the guidance comments in `main.tex` and the fact sheet below, then use this prompt to check and polish it.

Paste everything below the line into ChatGPT, then paste the section(s) of your draft you want reviewed.

---

You are helping a four-person student team revise the final report of a reinforcement-learning course project. The team has written the draft themselves. Your job is to check it against the facts in this message and improve its wording. You do not write new content.

## 1. What the paper is

The paper is an empirical investigation, not a new-method paper. It asks how an online RL agent should use a weak, frozen teacher policy when rewards are sparse and the agent has no demonstrations. It compares four ways to use the teacher, arranged as a 2×2 design, and answers two research questions:

- Q1: Can a soft Q-filter screen good teacher actions? Answer: no. A constant-weight BC term is good enough.
- Q2: Should the teacher act in the environment? Answer: no. Adding a BC term is good enough.

Its contribution is empirical insight: existing ways to use a teacher are re-implemented on one backbone and compared fairly, and further experiments explain why they work or fail. What is new is the setting (a black-box weak teacher and zero demonstrations) and the finding, from a Monte-Carlo oracle, that the Q-filter does not screen actions per state.

Readers are the course instructor and teaching assistants. The report is graded on novelty, relevance, significance, coherence, presentation, technical contribution, soundness, and clarity. Clarity means a reader who is not an expert in this sub-area can follow it.

## 2. What to do with each section I paste

Return four things, in this order:

1. **Fact check.** List every number, method setting, or claim in the draft that disagrees with the fact sheet (Section 7), or that is not in the fact sheet at all. Quote the sentence and give the correct value. Do not fix silently.
2. **Overclaims.** List sentences that claim more than the evidence supports. Section 7 marks which statements are measured results and which are hypotheses.
3. **Revised text.** The section in LaTeX with grammar, word choice, and flow improved. Keep the authors' structure, arguments, and sentences where they are already clear. Change as little as needed.
4. **Open points.** Terms used before they are defined, results reported without interpretation, captions that cannot be read on their own, and places where the logic from motivation to method to result breaks.

## 3. Rules you must follow

1. Never add a number, result, or citation that is not in this message. If something is missing, say so in "Open points".
2. Do not introduce new terms. Use the method names in Section 5 and the wording the authors already use. Flag any internal code name left in the draft (`soft_lqbc`, `lqbc`, `const_bc`, `exp6`, `n75`, and so on).
3. Keep each claim as strong as the evidence and no stronger. The two headline answers hold on average and have exceptions: JSRL is the best method on the two manipulation tasks with a BC teacher, and constant BC fails with a very weak teacher and a small weight. Flag any place in the body where an answer appears without its exception.
4. We ran no significance tests. Flag the word "significant" used in the statistical sense.
5. Write plain academic English. Remove filler, hype words ("novel", "remarkable"), and sentences that restate the previous one.
6. Cite only works in the reference list (Section 9), using `\citet{}` in running text and `\citep{}` in parentheses.
7. The paper must be understandable without the appendix. Flag any main-text argument that depends on appendix material.

## 4. Format: NeurIPS 2026

- Style file `neurips_2026.sty` with the `preprint` option, unchanged margins and fonts. No checklist.
- At most 9 pages of main text including figures and tables. References and appendix do not count.
- Abstract: one paragraph.
- Headings in sentence case.
- Figure captions below the figure, table captions above the table, `booktabs` rules, no vertical rules.
- Display math in `equation` or `align`, never `$$ ... $$`.
- Main table reports the mean and the 95% confidence interval over seeds. Other tables report mean ± sample standard deviation with the number of seeds.

Target lengths for the main text, in words:

| Section | Words |
|---|---|
| Abstract | 180 |
| 1 Introduction | 600 |
| 2 Related work | 350 |
| 3 Problem formulation | 200 |
| 4 Preliminaries | 150 |
| 5 Methods | 450 |
| 6 Experimental results | 1800 |
| 7 Discussion and conclusion | 350 |

If a section I paste is well over its target, say which sentences could go.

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

## 6. Outline of the paper

Use this to check that each section does its job.

- **Abstract.** A compressed introduction: setting, 2×2 design, the two questions, the two answers "on average" with the average AUCs (0.656, 0.623, 0.511, 0.195, 0.000), one sentence on why the soft Q-filter helps without screening actions per state.
- **1 Introduction.** Why sparse-reward exploration is hard (SAC scores 0% on StackCube after 3M steps); the setting (black-box, frozen, weak teacher; no demonstrations); the two families of approaches and the 2×2 design (Table 1, Figure 1); the two research questions; contributions; headline results.
- **2 Related work.** RL with a BC regulariser; letting a prior policy act; teacher-guided RL and distillation; online RL with offline data. Each paragraph states how our setting differs.
- **3 Problem formulation.** The MDP (state space, action space, sparse reward, horizon), the objective (success rate of the student acting alone), the teacher (frozen, deterministic, queryable at visited states), and the constraints (no demonstrations, teacher unavailable at test time).
- **4 Preliminaries.** SAC; the BC regulariser and the Q-filter of Nair et al.
- **5 Methods.** Intuition for the 2×2, then Constant BC, hard and soft Q-filter (Soft Q-BC), Soft IBRL, JSRL. For each: the idea and why it could solve the exploration problem.
- **6 Experimental results.**
  - 6.1 Setup: tasks (Table 2), teachers (Table 3), backbone, evaluation, fairness of the comparison.
  - 6.2 Soft versus hard Q-filter (Figure 3; facts in 7.4).
  - 6.3 Q1: Soft Q-BC against Constant BC (Figures 4 and 7, Table 4), Monte Carlo probe (Figure 8, 7.6), weight shuffling (7.7), Q-scale (Figure 9, 7.8); one-sentence answer.
  - 6.4 Q2: main results (Table 4; 7.5); why Soft IBRL fails (7.9); where JSRL wins and fails (7.10); one-sentence answer.
  - 6.5 Effect of the teacher source (7.11).
- **7 Discussion and conclusion.** The two answers with their exceptions; why a falling BC weight is enough; a practical recommendation; the main limitations in two or three sentences; one direction for future work (a suggestion, not a result).
- **Appendix.** Limitations (7.12), hyperparameters (7.1, 7.2), teacher training (7.3), additional results (7.13 and the full tables), contribution statement.

## 7. Fact sheet

### 7.1 Shared SAC backbone
- Actor: tanh-Gaussian MLP, 2 hidden layers of 256 units; log-std initialised at −2.0 and capped at −1.6 (standard deviation at most 0.20).
- Critic: twin Q-networks, 2 hidden layers of 256 units, with layer normalisation.
- $\gamma = 0.99$, target update rate 0.005, learning rate $3 \times 10^{-4}$, batch size 256, BC batch size 128, replay size $10^6$.
- Automatic entropy temperature, initial $\alpha = 0.05$, target entropy $= -\dim(\mathcal{A})$. The TD target has no entropy term.
- The first 10,000 steps use uniform random student proposals. Teacher execution rules still apply.
- Reason for the log-std cap (measured in a pilot): with the usual cap of 2.0, entropy maximisation while $Q \approx 0$ pushed the policy standard deviation to 1.28 and training rollouts almost never reached the sparse reward.
- Method settings: Constant BC $w = 0.33$, $\lambda = 1$; Soft Q-BC $T = 0.3$, $\lambda = 1$; Hard Q-filter $\lambda = 1$; Soft IBRL $T = 0.2$; JSRL: prefix reduced by $\lceil H/10 \rceil$ when a subsequent non-overlapping window of at least 20 episodes averages at least 90% of the best return so far, with parallel rounds kept intact. $T = 0.3$ was chosen in a calibration run on StackCube with a 24% teacher (single seed: $T = 0.3$ gave AUC 0.701, $T = 0.8$ gave 0.714) and then fixed for all tasks.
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

Mean ± half-width of the 95% confidence interval (Student t). 3 seeds per cell, except the PegInsertion BC-teacher row, where Constant BC, Soft Q-BC, and JSRL have 4 seeds.

| Task | Teacher | Constant BC | Soft Q-BC | Soft IBRL | JSRL | SAC |
|---|---|---|---|---|---|---|
| StackCube | RL, 15% | 0.755 ± 0.042 | **0.768 ± 0.028** | 0.293 ± 0.703 | 0.665 ± 0.092 | 0.000 |
| StackCube | BC, 12% | 0.672 ± 0.056 | 0.695 ± 0.074 | 0.000 ± 0.000 | **0.756 ± 0.103** | 0.000 |
| PegInsertion | RL, 19% | **0.700 ± 0.061** | 0.651 ± 0.046 | 0.633 ± 0.055 | 0.586 ± 0.053 | 0.000 |
| PegInsertion | BC, 26% | 0.549 ± 0.025 | 0.525 ± 0.107 | 0.099 ± 0.425 | **0.664 ± 0.053** | 0.000 |
| AntMaze | RL, 23% | **0.662 ± 0.039** | 0.629 ± 0.057 | 0.000 ± 0.000 | 0.042 ± 0.047 | 0.000 |
| AntMaze | BC, 19% | **0.601 ± 0.119** | 0.468 ± 0.363 | 0.149 ± 0.256 | 0.352 ± 0.215 | 0.000 |
| Average (6 settings) | | **0.656** | 0.623 | 0.195 | 0.511 | 0.000 |

- Recompute with experiments/plot_report_results.py. Average before rounding (Constant BC 0.656285). Soft IBRL uses sample SD from the individual seeds. For PegInsertion BC, the four-seed Constant BC interval is approximate (archived mean 0.5492 and sample SD 0.016).
- Figure 5 uses three seeds per curve. Its PegInsertion BC comparison has AUC 0.508 ± 0.055, 0.558 ± 0.037 and 0.661 ± 0.040 (sample SD) for Constant BC, Soft Q-BC and JSRL. Figure 6 uses Table 4.
- The same cells as mean ± sample standard deviation, for use in running text:
  - StackCube RL: 0.755 ± 0.017, 0.768 ± 0.011, 0.293 ± 0.283, 0.665 ± 0.037.
  - StackCube BC: 0.672 ± 0.023, 0.695 ± 0.030, 0.000 ± 0.000, 0.756 ± 0.041.
  - PegInsertion RL: 0.700 ± 0.024, 0.651 ± 0.019, 0.633 ± 0.022, 0.586 ± 0.021.
  - PegInsertion BC: 0.549 ± 0.016, 0.525 ± 0.067, 0.099 ± 0.171, 0.664 ± 0.033.
  - AntMaze RL: 0.662 ± 0.016, 0.629 ± 0.023, 0.000 ± 0.000, 0.042 ± 0.019.
  - AntMaze BC: 0.601 ± 0.048, 0.468 ± 0.146, 0.149 ± 0.103, 0.352 ± 0.087.
- The shared SAC baseline uses seeds 0–2 and are all exactly 0.
- With 3 seeds the confidence intervals are wide. The intervals of Constant BC and Soft Q-BC overlap in every row, so the paper may say the two are comparable, not that one is better.
- The final presentation showed 0.647 and 0.627 as the averages of Constant BC and Soft Q-BC, using 2 seeds for the PegInsertion BC-teacher cell (0.495 and 0.549). The report uses a separate complete 4-seed comparison for that cell.
- Final performance (last-5), where a method learns, is similar across methods:
  - StackCube RL teacher: Constant BC 0.915, Soft Q-BC 0.942, JSRL 0.897, Soft IBRL 0.535.
  - StackCube BC teacher: Constant BC 0.944, Soft Q-BC 0.923, JSRL 0.925 (3 seeds), Soft IBRL 0.000.
  - PegInsertion RL teacher: Constant BC 0.942, Soft Q-BC 0.944, JSRL 0.930, Soft IBRL 0.935.
  - PegInsertion BC teacher: Constant BC 0.931, Soft Q-BC 0.957, JSRL 0.952 (4 seeds each), Soft IBRL 0.286.
  - AntMaze RL teacher: Constant BC 0.729, Soft Q-BC 0.721, JSRL 0.101, Soft IBRL 0.000.
  - AntMaze BC teacher: Constant BC 0.801, Soft Q-BC 0.688, JSRL 0.507, Soft IBRL 0.317.
- So the methods differ mainly in how fast and how reliably they start learning, which is what AUC measures.
- Adroit Pen, BC teacher 27% (appendix, 3 seeds, 1M steps): Constant BC 0.670 ± 0.051, Soft Q-BC 0.427 ± 0.025, JSRL 0.523 ± 0.062, SAC 0.207 ± 0.009, Soft IBRL 0.403 ± 0.066 (2 seeds, run at $T = 0.3$). This is the only task where SAC alone makes progress.
- Curves in Figure 7 (Soft Q-BC against Constant BC, BC teachers): PegInsertion 0.525 ± 0.067 vs 0.549 ± 0.016 (4 seeds); AntMaze 0.468 ± 0.146 vs 0.601 ± 0.048; Adroit Pen 0.427 ± 0.025 vs 0.670 ± 0.051.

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
- In the 4-seed training runs for this teacher (Figure 8, top and lower left panels): at 0.5M steps the student's success rate is 35.4%, still below the teacher's 48.8%, but the mean soft weight has already fallen to 0.18. The hard acceptance rate $\Pr[\Delta Q > 0]$ drops from about 0.4 to about 0.1–0.15 within the first 0.25M steps and stays there.
- Figure 8, lower right panel (seed 0 at 0.5M, student success 36.7%): of 512 probe states, 417 have $\Delta Q \le 0$ (rejected) and 95 have $\Delta Q > 0$ (accepted); AUROC 0.524.
- Final performance for this teacher (4 seeds): Soft Q-BC AUC 0.734, last-5 0.935; Constant BC with $w = 0.5$ AUC 0.779, last-5 0.931.
- Conclusion supported: $\Delta Q$ mostly measures how far the teacher's action is from the student's, with a systematic negative bias, and carries little information about which action is better in a given state. Teacher actions are never executed in Soft Q-BC, so they are out of distribution for the critic. That this is the cause of the bias is a hypothesis we did not test.

### 7.7 Weight-shuffling control and $\lambda$ sweep (StackCube, BC teachers, 3 seeds)
- Shuffled control: the soft weights of each batch are randomly reassigned among the states of that batch. This keeps the mean weight and its schedule over training but breaks the pairing between state and weight.
- At $\lambda = 1$, AUC:

| Teacher | Soft Q-BC | Shuffled weights | Constant BC |
|---|---|---|---|
| 12% (75 demos) | 0.695 ± 0.030 | 0.666 ± 0.032 | 0.672 ± 0.023 |
| 48.8% (200 demos) | 0.730 ± 0.030 | 0.745 ± 0.038 | 0.752 ± 0.049 |

- All differences are below our pre-registered threshold of 0.03 or not consistent across seeds: the three are tied. This is limited evidence for a benefit of state-dependent pairing on StackCube. With PegInsertion BC teachers, soft versus shuffled gave 0.558 vs 0.525 and 0.574 vs 0.605 (three seeds).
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
- Figure 9: left panel shows the BC share of the actor loss over training at $\lambda = 10$; right panel shows AUC against $\lambda$ for the four variants.

### 7.9 Soft IBRL: failure analysis
- Average AUC 0.195. It matches the other methods only on PegInsertion with the RL teacher (0.633 ± 0.022). All three seeds score 0 on StackCube with the BC teacher and on AntMaze with the RL teacher.
- Per-seed AUC shows an all-or-nothing pattern: StackCube RL teacher 0.312, 0.000, 0.565; PegInsertion BC teacher 0.000, 0.000, 0.296.
- Measured: in failed runs the fraction of steps executed by the teacher stays at 0.37–0.48 for the whole run. In runs that learn, it falls to 0.13–0.35 after the first successes.
- Explanation supported by these measurements: before any reward is seen, $\Delta Q \approx 0$, so the rule executes the teacher with probability about 0.5 at every step. Interleaving teacher and student actions step by step breaks the weak teacher's action sequences, the mixture succeeds less often than the teacher alone, and the student never sees a reward.
- Supporting observation from a separate pilot: replacing 25% of the steps of a 57% BC teacher with random actions reduced its success to 0%.
- AntMaze, single-seed diagnostic at $T = 0.3$ (appendix): with the RL teacher, the student alone scores AUC 0.000 while student and teacher deployed together under the same Q-rule score 0.368. With the BC teacher: 0.060 alone against 0.560 together. These single-seed checks suggest dependence on teacher availability.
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
| Constant BC | 0.672 → 0.755 | 0.549 → 0.700 | 0.601 → 0.662 |
| Soft Q-BC | 0.695 → 0.768 | 0.525 → 0.651 | 0.468 → 0.629 |
| JSRL | 0.756 → 0.665 | 0.664 → 0.586 | 0.352 → 0.042 |
| Soft IBRL | 0.000 → 0.293 | 0.099 → 0.633 | 0.149 → 0.000 |

- BC-term methods improve on all three tasks. JSRL gets worse on all three. The best method changes from JSRL (BC teacher, manipulation) to a BC-term method (RL teacher).
- The teachers are matched in success rate only roughly (12% vs 15%, 26% vs 19%, 19% vs 23%), so part of the difference could come from teacher strength.
- Hypothesis, not tested: RL teachers were trained on a broader state distribution and give more consistent labels on the states the student visits.

### 7.12 Limitations
- Three seeds per cell in the main table (four in one row). The confidence intervals of Constant BC and Soft Q-BC overlap in every row.
- Three tasks (plus one in the appendix), all with low-dimensional state observations.
- Teacher success rates only between 12% and 27% in the main table. Results with strong teachers were not obtained.
- Soft IBRL was run at $T = 0.2$ and Soft Q-BC at $T = 0.3$. No method was tuned per task. Every method used the same number of environment steps per task, the same evaluation schedule, and the same teacher checkpoint.
- The Monte Carlo and Q-normalisation experiments were run on StackCube only. Weight shuffling was also tested on PegInsertion.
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
| 4 | `fig_early_weight.pdf` | Three-seed curves and four-seed Soft Q-BC checkpoints on StackCube |
| 5 | `fig_benchmark_curves.pdf` | Three-seed learning curves for all six settings |
| 6 | `fig_source_auc.pdf` | AUC by teacher source from Table 4 |
| 7 | `fig_softqbc_vs_constbc_curves.png` | Soft Q-BC vs Constant BC learning curves on PegInsertion, AntMaze, Adroit Pen (BC teachers) |
| 8a | `fig_n200_curves.png` | StackCube, 48.8% teacher: Soft Q-BC vs Constant BC ($w = 0.5$) learning curves |
| 8b | `fig_n200_accept_rate.png` | Same runs: hard acceptance rate $\Pr[\Delta Q > 0]$ over training |
| 8c | `fig_mc_oracle_scatter.png` | Critic $\Delta Q$ against true $\Delta\mathrm{MC}$ at 0.5M steps, 512 states |
| 9 | `fig_qscale_mechanism.png` | BC share of the actor loss over training; AUC against $\lambda$ with and without Q-normalisation |
| 10 | `fig_lambda_sweep.png` | BC coefficient sweep |
| 11 | `fig_pen.pdf` | Adroit Pen learning curves |

Figure 1 is still a placeholder. Figure 4 uses an additional set of three runs with constant w = 0.33. At 0.5M their Soft Q-BC means were 39.1% success and 0.183 weight. The teacher re-evaluation gave 44.1%. The diamonds are the original four-seed observations in §7.6.

## 9. References you may cite

`references.bib` already contains these entries. Use these citation keys and no others.

- `haarnoja2018soft`: Haarnoja, Zhou, Abbeel, Levine. Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. ICML 2018.
- `fujimoto2018addressing`: Fujimoto, van Hoof, Meger. Addressing Function Approximation Error in Actor-Critic Methods. ICML 2018. (TD3)
- `fujimoto2021minimalist`: Fujimoto, Gu. A Minimalist Approach to Offline Reinforcement Learning. NeurIPS 2021. (TD3+BC)
- `nair2018overcoming`: Nair, McGrew, Andrychowicz, Zaremba, Abbeel. Overcoming Exploration in Reinforcement Learning with Demonstrations. ICRA 2018. (Q-filter)
- `hu2024imitation`: Hu, Mirchandani, Sadigh. Imitation Bootstrapped Reinforcement Learning. RSS 2024. arXiv:2311.02198. (IBRL)
- `uchendu2023jump`: Uchendu et al. Jump-Start Reinforcement Learning. ICML 2023. (JSRL)
- `ball2023efficient`: Ball, Smith, Kostrikov, Levine. Efficient Online Reinforcement Learning with Offline Data. ICML 2023. (RLPD)
- `shenfeld2023tgrl`: Shenfeld, Hong, Tamar, Agrawal. TGRL: An Algorithm for Teacher Guided Reinforcement Learning. ICML 2023.
- `zhu2025spred`: Zhu, Hepburn, Thorpe, Montana. Uncertainty-Based Smooth Policy Regularisation for Reinforcement Learning with Few Demonstrations. NeurIPS 2025. (SPReD)
- `vecerik2017leveraging`: Vecerik et al. Leveraging Demonstrations for Deep Reinforcement Learning on Robotics Problems with Sparse Rewards. arXiv:1707.08817, 2017. (DDPGfD)
- `rajeswaran2018learning`: Rajeswaran et al. Learning Complex Dexterous Manipulation with Deep Reinforcement Learning and Demonstrations. RSS 2018. (DAPG; also the Adroit tasks)
- `hester2018deep`: Hester et al. Deep Q-learning from Demonstrations. AAAI 2018. (DQfD)
- `nair2020awac`: Nair, Gupta, Dalal, Levine. AWAC: Accelerating Online Reinforcement Learning with Offline Datasets. arXiv:2006.09359, 2020.
- `ross2011reduction`: Ross, Gordon, Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS 2011. (DAgger)
- `schmitt2018kickstarting`: Schmitt et al. Kickstarting Deep Reinforcement Learning. arXiv:1803.03835, 2018.
- `tao2024maniskill3`: Tao et al. Demonstrating GPU Parallelized Robot Simulation and Rendering for Generalizable Embodied AI with ManiSkill3. RSS 2025.
- `fu2020d4rl`: Fu, Kumar, Nachum, Tucker, Levine. D4RL: Datasets for Deep Data-Driven Reinforcement Learning. arXiv:2004.07219, 2020.

Wait for me to paste a section of the draft.
