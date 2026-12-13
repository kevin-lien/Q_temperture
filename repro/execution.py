"""Experiment 2: who executes each training step, the learner or a live teacher?

Both proposals are made at the same state; exactly one is executed and only that
transition enters the replay buffer. Evaluation never uses the teacher.

  learner  arm A  learner only (reference, no queries)
  random   arm B  teacher with a fixed probability (control: help without Q)
  hard     arm C  teacher if min(Q1,Q2) ranks its action strictly higher
  soft     arm D  teacher with probability sigmoid(Q gap / temperature)
  yoked    control for hard: random, but with the teacher fraction that the hard run
           of the same seed had at the same point of training

Experiment 3 (roadmap/exp3_adaptive.md; serial collector only, one row per call). These
modes ask the teacher only on steps it executes, so teacher queries = teacher steps N^T:
  block_random  blocks of k steps, z ~ Bernoulli(probability) per block           (C1)
  linear        p(n) = probability * max(0, 1 - n / decay_steps); per step, or per
                block when block_size is set                                     (C2, C3)
  aeg           blocks of k steps, z ~ Bernoulli(lambda); lambda follows the block
                advantage gradient (adapted from arXiv 2610.06019)               (A1-A5)
  ema           every probe_every-th episode the learner acts alone; the others use
                p = p0 * f(EMA of the probe successes), per step                 (E1-E4)
Segments (roadmap_ibrl_compare_harder.md C4; ema, hard and soft): segment=K or 'mix' decides who
executes once per segment of K steps (mix: K ~ uniform{1..10} per segment, own random generator),
cut at the episode end. ema flips its coin with p per segment; hard/soft compare Q at the segment
start and ask the teacher inside the segment only on teacher segments. segment=1 makes exactly the
same draws as the per-step code.
With lazy=True the random mode also asks the teacher only when it executes; its draws
are unchanged, so it executes on exactly the same steps as the eager random mode.

Optional imitation (labels=LabelBuffer): the teacher is asked at every visited state,
also in learner mode, and the answers are the BC targets of the Q-filter loss. They
keep their original state and desired goal (no HER) and never reach the critic.

The learner proposal already contains its exploration noise. The teacher uses its
own normaliser (raw inputs); the critic uses the learner's normalised inputs. The
selector has its own random generator, so it never shifts the training RNG stream.
"""
import json

import numpy as np

from repro.jsrl import JSRL_MODES, PrefixSchedule

ADAPTIVE_MODES = ('block_random', 'linear', 'aeg', 'ema')
MODES = ('learner', 'random', 'hard', 'soft', 'yoked') + ADAPTIVE_MODES + JSRL_MODES
SEGMENT_MODES = ('ema', 'hard', 'soft')
MIX_LENGTHS = (1, 10)  # mix: segment length uniform on {1, ..., 10}


def parse_segment(value):
    """None, a positive int, or 'mix'."""
    if value is None or value == 'mix':
        return value
    k = int(value)
    if k < 1:
        raise ValueError('segment length must be a positive integer or mix')
    return k
EMA_FORMS = ('linear', 'square', 'teacher')


class LabelBuffer:
    """Teacher answers at visited states; keeps every answer of a 1M-step run."""
    def __init__(self, seed=0, capacity=1000000, state_dim=25, goal_dim=3, action_dim=4):
        self.state = np.empty((capacity, state_dim))
        self.goal = np.empty((capacity, goal_dim))
        self.action = np.empty((capacity, action_dim))
        self.capacity, self.size = capacity, 0
        self.rng = np.random.default_rng([20261209, seed])  # Never shifts the training RNG stream.

    def add(self, states, goals, actions):
        end = self.size + len(states)
        if end > self.capacity:
            raise ValueError('Label buffer is full')
        self.state[self.size:end], self.goal[self.size:end], self.action[self.size:end] = states, goals, actions
        self.size = end

    def sample(self, count):
        i = self.rng.choice(self.size, count, replace=False)
        return self.state[i], self.goal[i], self.action[i]

    def __len__(self):
        return self.size


class RecentLabels:
    """Teacher answers at the steps the teacher executed in the last `window` episodes (A5).

    Old episodes fall out, so the imitation term fades once the teacher stops acting, as the
    on-policy imitation term of the AEG paper does. No Q-filter (q_filter = False).
    """
    q_filter = False

    def __init__(self, seed=0, window=50):
        if window < 1:
            raise ValueError('The imitation window needs at least one episode')
        self.window = window
        self.episodes = [[]]
        self.rng = np.random.default_rng([20261210, seed])

    def add(self, states, goals, actions):
        for row in zip(states, goals, actions):
            self.episodes[-1].append(tuple(np.array(v, dtype=np.float64) for v in row))

    def end_episode(self):
        self.episodes.append([])
        self.episodes = self.episodes[-(self.window + 1):]  # window finished + the one being filled

    def rows(self):
        return [row for episode in self.episodes for row in episode]

    def __len__(self):
        return sum(len(e) for e in self.episodes)

    def sample(self, count):
        rows = self.rows()
        if not rows:
            raise ValueError('No recent teacher steps to imitate')
        i = self.rng.choice(len(rows), count, replace=len(rows) < count)
        return tuple(np.stack([rows[k][c] for k in i]) for c in range(3))


def ema_factor(form, success, teacher_success=None):
    """f(s) of the EMA modes: linear 1-s, square (1-s)^2, teacher clip((s_T-s)/s_T, 0, 1)."""
    if form == 'linear':
        return 1.0 - success
    if form == 'square':
        return (1.0 - success) ** 2
    if form == 'teacher':
        return float(np.clip((teacher_success - success) / teacher_success, 0.0, 1.0))
    raise ValueError('Unknown EMA form: ' + str(form))


def block_advantages(values, rewards, block_size, gamma):
    """A_j = sum_i gamma^i r_{b_j+i} + gamma^k V(x_{b_j+k}) - V(x_{b_j}).

    values: V at the block boundaries x_0, x_k, ..., x_H (length H/k + 1); the last one
    bootstraps the time-limit cut at H, which is not a real termination.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    blocks = len(rewards) // block_size
    if blocks * block_size != len(rewards) or len(values) != blocks + 1:
        raise ValueError('Episode length must be a multiple of the block size')
    discounts = gamma ** np.arange(block_size)
    returns = (rewards.reshape(blocks, block_size) * discounts).sum(axis=1)
    return returns + gamma ** block_size * values[1:] - values[:-1]


def aeg_gradient(z, advantages, lam, price):
    """G = (mean teacher-block A - mean learner-block A) / sigma - c_E, sigma = sample SD of A.

    This is the right-hand side of Prop. 1 of the AEG paper estimated with group means. The
    paper's score-function form mean((z - lam) / (lam (1 - lam)) * A) has the same expectation,
    but A here is not centred (V is the learner's value, not the mixture's), so that form swings
    with the sampled share of teacher blocks: in the 20k-step check a 4-point change of that share
    moved G by about 0.3. Group means do not depend on the share and ignore any constant in A.
    No teacher block in the batch (lambda already small): G = -c_E, the price alone, so the
    teacher keeps leaving instead of lambda freezing just above 0. No learner block (cannot
    happen with lambda_max < 1 and enough blocks) or sigma = 0: G is None, no update.
    Returns (G, sigma). `lam` is kept for the interface and checked only.
    """
    z, advantages = np.asarray(z, dtype=np.float64), np.asarray(advantages, dtype=np.float64)
    if not 0 < lam < 1:
        raise ValueError('lambda must be inside (0, 1) for an update')
    teacher, learner = z == 1, z == 0
    if len(advantages) < 2 or not learner.any():
        return None, float('nan')
    sigma = float(advantages.std(ddof=1))
    if not teacher.any():
        return -float(price), sigma
    if not np.isfinite(sigma) or sigma <= 1e-8:
        return None, sigma
    gap = advantages[teacher].mean() - advantages[learner].mean()
    return float(gap / sigma - price), sigma


def load_schedule(path, bin_steps=10000, total_steps=1000000):
    """Teacher fraction per 10k-step bin of a finished run, from its metrics.jsonl."""
    bins = [[] for _ in range(total_steps // bin_steps)]
    with open(str(path)) as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('exec/teacher_fraction') is not None:
                bins[(row['train_env_steps'] - 1) // bin_steps].append(row['exec/teacher_fraction'])
    if not all(bins):
        raise ValueError('The reference run is incomplete: ' + str(path))
    return np.asarray([np.mean(b) for b in bins]), bin_steps


class ActionSelector:
    def __init__(self, mode, teacher=None, seed=0, probability=0.5, temperature=0.2, label=None,
                 labels=None, schedule=None, *, lazy=False, block_size=None, decay_steps=None,
                 lambda0=0.5, lambda_max=0.7, lambda_lr=0.03, price=0.3, update_episodes=50, gamma=0.98,
                 probe_every=5, ema_alpha=0.02, p0=0.6, ema_form='linear', teacher_success=None,
                 segment=None, jsrl=None):
        if mode not in MODES:
            raise ValueError('Unknown execution mode: ' + mode)
        if (mode != 'learner' or labels is not None) and teacher is None:
            raise ValueError('This execution mode needs a teacher')
        if not 0 <= probability <= 1 or temperature <= 0:
            raise ValueError('Need 0 <= probability <= 1 and temperature > 0')
        if (mode == 'yoked') != (schedule is not None):
            raise ValueError('A schedule is needed for, and only for, yoked mode')
        self.mode, self.teacher, self.label = mode, teacher, label or mode
        if mode in JSRL_MODES and (labels is not None or segment is not None):
            raise ValueError('JSRL uses prefix execution without imitation or segments')
        self.jsrl = PrefixSchedule(mode, seed=seed, **(jsrl or {})) if mode in JSRL_MODES else None
        self.labels, self.schedule = labels, schedule
        self.probability, self.temperature = probability, temperature
        self.rng = np.random.default_rng([20261208, seed])
        self.total = self.teacher_total = 0
        self.budget_skipped = 0  # steps where a spent teacher-query budget left the learner alone
        self._window = []
        self.lazy = bool(lazy) or mode in ADAPTIVE_MODES
        if self.lazy and mode in ('hard', 'soft'):
            raise ValueError('hard/soft need the teacher action at every step to compare Q')
        if labels is not None and mode in ADAPTIVE_MODES and not isinstance(labels, RecentLabels):
            raise ValueError('Adaptive modes imitate only the recent teacher steps (RecentLabels)')
        self.block_size, self.decay_steps = block_size, decay_steps
        if mode in ('block_random', 'aeg') and not block_size:
            raise ValueError(mode + ' needs a block size')
        if block_size is not None and block_size < 1:
            raise ValueError('Block size must be positive')
        if mode == 'linear' and not (decay_steps and decay_steps > 0):
            raise ValueError('linear mode needs decay_steps > 0')
        if mode == 'aeg' and not 0 < lambda0 <= lambda_max < 1:
            raise ValueError('Need 0 < lambda0 <= lambda_max < 1')
        if mode == 'aeg' and (lambda_lr <= 0 or price < 0 or update_episodes < 1 or not 0 < gamma <= 1):
            raise ValueError('Invalid AEG settings')
        if mode == 'ema':
            if ema_form not in EMA_FORMS or probe_every < 2 or not 0 < ema_alpha <= 1 or not 0 <= p0 <= 1:
                raise ValueError('Invalid EMA settings')
            if ema_form == 'teacher' and not (teacher_success and 0 < teacher_success <= 1):
                raise ValueError('The teacher EMA form needs the teacher success rate')
        self.lam, self.lambda0, self.lambda_max, self.lambda_lr = lambda0, lambda0, lambda_max, lambda_lr
        self.price, self.update_episodes, self.gamma = price, update_episodes, gamma
        self.probe_every, self.ema_alpha, self.p0 = probe_every, ema_alpha, p0
        self.ema_form, self.teacher_success = ema_form, teacher_success
        # Segments (C4): who executes is decided once per segment.
        self.segment = parse_segment(segment)
        if self.segment is not None:
            if mode not in SEGMENT_MODES:
                raise ValueError('segments are defined for ema, hard and soft')
            if labels is not None:
                raise ValueError('segments do not imitate')
        self.seg_rng = np.random.default_rng([20261212, seed, 4])  # lengths only (mix)
        self.seg_left, self.seg_use = 0, False
        self.seg_count = self.seg_teacher = self.seg_steps = 0
        self.seg_hist = np.zeros(MIX_LENGTHS[1] + 1, dtype=np.int64) if self.segment == 'mix' else None
        # Episode state of the adaptive modes.
        self.t = self.episode = 0
        self.block_use = False
        self.episode_blocks = []          # z of each block of the current episode
        self.probe = False
        self.episode_p = 0.0
        self.success_ema, self.probes = 0.0, 0
        self.aeg_z, self.aeg_adv, self.aeg_episodes = [], [], 0
        self.lambda_updates, self.last_update = 0, {}
        self._rates = []

    def describe(self):
        info = {'mode': self.mode, 'label': self.label}
        if self.jsrl is not None:
            info.update(self.jsrl.describe())
        if self.mode == 'random':
            info['teacher_probability'] = self.probability
        if self.mode == 'soft':
            info['temperature'] = self.temperature
        if self.schedule is not None:
            info['teacher_fraction_schedule'] = [round(float(p), 4) for p in self.schedule[0]]
        if self.mode in ('block_random', 'linear'):
            info['teacher_probability'] = self.probability
        if self.block_size:
            info['block_size'] = self.block_size
        if self.mode == 'linear':
            info['decay_steps'] = self.decay_steps
        if self.mode == 'aeg':
            info.update(lambda0=self.lambda0, lambda_max=self.lambda_max, lambda_lr=self.lambda_lr,
                        price=self.price, update_episodes=self.update_episodes, gamma=self.gamma,
                        value='min_twin_q_of_learner_action', gradient='group_mean_gap_over_sample_sd_minus_price')
        if self.mode == 'ema':
            info.update(probe_every=self.probe_every, ema_alpha=self.ema_alpha, p0=self.p0,
                        ema_form=self.ema_form, teacher_success=self.teacher_success)
        if self.segment is not None:
            info['segment'] = self.segment if self.segment != 'mix' else 'uniform_1_to_10'
            info['segment_rule'] = ('coin_with_p_per_segment' if self.mode == 'ema'
                                    else 'q_comparison_at_segment_start')
        if self.lazy:
            info['teacher_queried'] = 'only_when_executing'
        if isinstance(self.labels, RecentLabels):
            info['imitation'] = 'unfiltered_bc_on_teacher_executed_steps_last_{}_episodes'.format(self.labels.window)
        elif self.labels is not None:
            info['imitation'] = 'q_filtered_bc_on_live_teacher_labels_min_twin_q'
        if self.teacher is not None and (self.mode != 'learner' or self.labels is not None):
            info['teacher'] = self.teacher.meta
        return info

    def choose(self, agent, inputs, states, goals, learner_actions):
        """Batches of equal length; learner_actions are already noisy and clipped."""
        n = len(learner_actions)
        if self.jsrl is not None:
            if n != 1:
                raise ValueError('Fetch JSRL supports the serial collector only')
            return self._execute(self.jsrl.teacher_mask(), states, goals, learner_actions)
        if self.mode in ADAPTIVE_MODES:
            return self._choose_adaptive(states, goals, learner_actions)
        if self.mode == 'learner' and self.labels is None:
            self.total += n
            return learner_actions
        if self.mode == 'random' and self.lazy:
            if self.labels is not None:
                raise ValueError('Lazy random mode does not imitate')
            use = self.rng.random(n) < self.probability  # Same draws as the eager random mode.
            return self._execute(use, states, goals, learner_actions)
        if self.segment is not None and self.mode in ('hard', 'soft'):
            return self._choose_segment_q(agent, inputs, states, goals, learner_actions)
        if (self.mode in ('hard', 'soft') and hasattr(self.teacher, 'can_answer')
                and not self.teacher.can_answer(states, goals)):
            # Teacher-query budget spent (roadmap_ibrl_compare_harder.md C3): the learner acts alone.
            self.total += n
            self.budget_skipped += n
            nan = np.full(n, np.nan)
            self._window.append(np.stack([np.zeros(n), nan, nan, nan]))
            return learner_actions
        teacher_actions = self.teacher.query(states, goals)
        if self.labels is not None:
            self.labels.add(states, goals, teacher_actions)
        # Logged in every teacher arm; only hard/soft act on it.
        gap = agent.min_q(inputs, teacher_actions) - agent.min_q(inputs, learner_actions)
        if not np.isfinite(gap).all():
            raise FloatingPointError('Nonfinite Q gap')
        draw = self.rng.random(n)
        if self.mode == 'learner':
            use = np.zeros(n, dtype=bool)
        elif self.mode == 'hard':
            use = gap > 0
        elif self.mode == 'yoked':
            fractions, bin_steps = self.schedule
            use = draw < fractions[min(self.total // bin_steps, len(fractions) - 1)]
        elif self.mode == 'random':
            use = draw < self.probability
        else:
            use = draw < 1 / (1 + np.exp(-np.clip(gap / self.temperature, -50, 50)))
        self.total += n
        self.teacher_total += int(use.sum())
        self._window.append(np.stack([use, gap, np.abs(gap), gap > 0]).astype(float))
        return np.where(use[:, None], teacher_actions, learner_actions)

    # ----- Segments (C4) ---------------------------------------------------------------
    def _new_segment(self, use):
        length = (int(self.seg_rng.integers(MIX_LENGTHS[0], MIX_LENGTHS[1] + 1)) if self.segment == 'mix'
                  else self.segment)
        self.seg_use, self.seg_left = bool(use), length
        self.seg_count += 1
        self.seg_teacher += int(bool(use))
        if self.seg_hist is not None:
            self.seg_hist[length] += 1

    def _choose_segment_q(self, agent, inputs, states, goals, learner_actions):
        """hard/soft with segments: Q comparison at the segment start; the teacher is asked inside
        a segment only when it executes."""
        if len(learner_actions) != 1:
            raise ValueError('segments support the serial collector only')
        if self.seg_left == 0:
            teacher_actions = self.teacher.query(states, goals)
            gap = agent.min_q(inputs, teacher_actions) - agent.min_q(inputs, learner_actions)
            if not np.isfinite(gap).all():
                raise FloatingPointError('Nonfinite Q gap')
            draw = self.rng.random(1)
            if self.mode == 'hard':
                use = gap > 0
            else:
                use = draw < 1 / (1 + np.exp(-np.clip(gap / self.temperature, -50, 50)))
            self._new_segment(use[0])
            self._window.append(np.stack([use, gap, np.abs(gap), gap > 0]).astype(float))
        else:
            use = np.array([self.seg_use])
            teacher_actions = self.teacher.query(states, goals) if self.seg_use else None
            self._window.append(np.array([[float(self.seg_use)], [np.nan], [np.nan], [np.nan]]))
        self.seg_left -= 1
        self.seg_steps += 1
        self.total += 1
        self.teacher_total += int(use[0])
        return teacher_actions if use[0] else learner_actions

    # ----- Experiment 3 -----------------------------------------------------------------
    def current_probability(self):
        """Teacher probability used for the next draw (lambda for aeg)."""
        if self.mode == 'aeg':
            return self.lam
        if self.mode == 'block_random':
            return self.probability
        if self.mode == 'linear':
            return self.probability * max(0.0, 1.0 - self.total / self.decay_steps)
        if self.mode == 'ema':
            return self.episode_p
        return self.probability

    def _execute(self, use, states, goals, learner_actions):
        """Ask the teacher only on rows it executes; count N^T; store A5 labels."""
        use = np.asarray(use, dtype=bool)
        actions = np.array(learner_actions, copy=True)
        if use.any():
            answers = self.teacher.query(states[use], goals[use])
            actions[use] = answers
            if self.labels is not None:
                self.labels.add(states[use], goals[use], answers)
        n = len(use)
        self.total += n
        self.teacher_total += int(use.sum())
        self._window.append(use.astype(float)[None])
        return actions

    def _choose_adaptive(self, states, goals, learner_actions):
        if len(learner_actions) != 1:
            raise ValueError('Experiment 3 modes support the serial collector only')
        k = self.block_size
        if self.mode == 'ema' or (self.mode == 'linear' and not k):
            if self.mode == 'ema' and self.t == 0:
                self.probe = self.episode % self.probe_every == 0
                self.episode_p = 0.0 if self.probe else self.p0 * ema_factor(
                    self.ema_form, self.success_ema, self.teacher_success)
            p = self.current_probability()
            if self.segment is not None:
                # One coin per segment; segment=1 makes the same draws as the per-step code.
                if self.seg_left == 0:
                    use = self.rng.random() < p
                    if self.probe:
                        use = False
                    self._new_segment(use)
                use = self.seg_use
                self.seg_left -= 1
                self.seg_steps += 1
            else:
                use = self.rng.random() < p
                if self.mode == 'ema' and self.probe:
                    use = False
        else:
            if self.t % k == 0:
                p = self.current_probability()
                self.block_use = bool(self.rng.random() < p)
                self.episode_blocks.append(self.block_use)
            p, use = self.current_probability(), self.block_use
        self._rates.append(p)
        self.t += 1
        return self._execute(np.array([use]), states, goals, learner_actions)

    def end_episode(self, agent, normalizer, states, goal, rewards, success):
        """Call once per episode, after its last step and BEFORE the episode-end update.

        states: raw observations x_0..x_H (H+1 rows); goal: the desired goal; rewards: r_0..r_{H-1}.
        """
        if self.jsrl is not None:
            self.jsrl.end_episodes([np.sum(rewards)])
        if self.mode in ADAPTIVE_MODES:
            if self.t != len(rewards) or len(states) != len(rewards) + 1:
                raise ValueError('end_episode got an episode of the wrong length')
            if self.mode == 'ema' and self.probe:
                self.success_ema = (1 - self.ema_alpha) * self.success_ema + self.ema_alpha * float(success)
                self.probes += 1
            if self.mode == 'aeg':
                self._aeg_episode(agent, normalizer, states, goal, rewards)
            self.t, self.block_use, self.episode_blocks = 0, False, []
            self.episode += 1
        if self.segment is not None:
            self.seg_left, self.seg_use = 0, False  # segments never cross an episode boundary
        if isinstance(self.labels, RecentLabels):
            self.labels.end_episode()

    def _aeg_episode(self, agent, normalizer, states, goal, rewards):
        k = self.block_size
        if self.lam <= 0:
            return  # Absorbed: the teacher has left for good.
        if agent.counters.get('critic_updates', 0) == 0:
            return  # Warm-up: V is still an untrained network; lambda stays at lambda0.
        boundary = np.asarray(states)[::k]
        goals = np.repeat(np.asarray(goal)[None], len(boundary), axis=0)
        values = agent.value(normalizer.transform(boundary, goals))
        self.aeg_adv.extend(block_advantages(values, rewards, k, self.gamma).tolist())
        self.aeg_z.extend(float(z) for z in self.episode_blocks)
        self.aeg_episodes += 1
        if self.aeg_episodes < self.update_episodes:
            return
        z, adv = np.asarray(self.aeg_z), np.asarray(self.aeg_adv)
        gradient, sigma = aeg_gradient(z, adv, self.lam, self.price)
        # Only finite numbers: metrics.jsonl is strict JSON (a NaN here stopped A4 seed 0 at 216k).
        update = {'exec/adv_teacher_blocks': int((z == 1).sum()), 'exec/adv_learner_blocks': int((z == 0).sum()),
                  'exec/adv_std': sigma, 'exec/lambda_grad': gradient}
        if (z == 1).any():
            update['exec/adv_teacher_mean'] = float(adv[z == 1].mean())
        if (z == 0).any():
            update['exec/adv_learner_mean'] = float(adv[z == 0].mean())
        self.last_update = {k: v for k, v in update.items() if v is not None and np.isfinite(v)}
        if gradient is not None:
            self.lam = float(np.clip(self.lam + self.lambda_lr * gradient, 0.0, self.lambda_max))
            self.lambda_updates += 1
        self.aeg_z, self.aeg_adv, self.aeg_episodes = [], [], 0

    def metrics(self):
        """Averages since the previous call, plus running totals."""
        values = {'exec/teacher_fraction_total': self.teacher_total / max(self.total, 1),
                  'exec/teacher_steps_total': self.teacher_total,
                  'exec/teacher_queries': self.teacher.queries if self.teacher else 0}
        if self.jsrl is not None:
            values.update(self.jsrl.metrics())
        if self.segment is not None:
            values.update({'exec/segments': self.seg_count,
                           'exec/segment_mean_length': self.seg_steps / max(self.seg_count, 1),
                           'exec/segment_teacher_fraction': self.seg_teacher / max(self.seg_count, 1)})
        if self.jsrl is not None or self.mode in ADAPTIVE_MODES or (self.mode == 'random' and self.lazy):
            if self._window:
                values['exec/teacher_fraction'] = float(np.concatenate(self._window, axis=1).mean())
                self._window = []
            if self.mode == 'aeg':
                values.update({'exec/lambda': self.lam, 'exec/lambda_updates': self.lambda_updates,
                               **self.last_update})
            if self.mode == 'linear' or self.mode == 'ema':
                values['exec/p'] = float(np.mean(self._rates)) if self._rates else self.current_probability()
            if self.mode == 'linear' and self.block_size:
                values['exec/lambda'] = self.current_probability()
            if self.mode == 'ema':
                values.update({'exec/student_success_ema': self.success_ema, 'exec/probe_episodes': self.probes})
            self._rates = []
            return {k: v for k, v in values.items() if np.isfinite(v)}
        if self._window:
            window = np.concatenate(self._window, axis=1)
            values['exec/teacher_fraction'] = float(window[0].mean())
            gaps = window[1:, np.isfinite(window[1])]  # budget-skipped steps have no Q gap
            if gaps.shape[1]:
                values.update(zip(('exec/q_gap_mean', 'exec/q_gap_abs_mean', 'exec/q_gap_positive_fraction'),
                                  map(float, gaps.mean(axis=1))))
            self._window = []
        if hasattr(self.teacher, 'can_answer'):
            values.update({'exec/teacher_budget': self.teacher.budget,
                           'exec/teacher_budget_remaining': self.teacher.remaining,
                           'exec/teacher_budget_skipped_steps': self.budget_skipped})
        return values
