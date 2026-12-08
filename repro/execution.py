"""Experiment 2: who executes each training step, the learner or a live teacher?

Both proposals are made at the same state; exactly one is executed and only that
transition enters the replay buffer. Evaluation never uses the teacher.

  learner  arm A  learner only (reference, no queries)
  random   arm B  teacher with a fixed probability (control: help without Q)
  hard     arm C  teacher if min(Q1,Q2) ranks its action strictly higher
  soft     arm D  teacher with probability sigmoid(Q gap / temperature)
  yoked    control for hard: random, but with the teacher fraction that the hard run
           of the same seed had at the same point of training

Optional imitation (labels=LabelBuffer): the teacher is asked at every visited state,
also in learner mode, and the answers are the BC targets of the Q-filter loss. They
keep their original state and desired goal (no HER) and never reach the critic.

The learner proposal already contains its exploration noise. The teacher uses its
own normaliser (raw inputs); the critic uses the learner's normalised inputs. The
selector has its own random generator, so it never shifts the training RNG stream.
"""
import json

import numpy as np

MODES = ('learner', 'random', 'hard', 'soft', 'yoked')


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
                 labels=None, schedule=None):
        if mode not in MODES:
            raise ValueError('Unknown execution mode: ' + mode)
        if (mode != 'learner' or labels is not None) and teacher is None:
            raise ValueError('This execution mode needs a teacher')
        if not 0 <= probability <= 1 or temperature <= 0:
            raise ValueError('Need 0 <= probability <= 1 and temperature > 0')
        if (mode == 'yoked') != (schedule is not None):
            raise ValueError('A schedule is needed for, and only for, yoked mode')
        self.mode, self.teacher, self.label = mode, teacher, label or mode
        self.labels, self.schedule = labels, schedule
        self.probability, self.temperature = probability, temperature
        self.rng = np.random.default_rng([20261208, seed])
        self.total = self.teacher_total = 0
        self._window = []

    def describe(self):
        info = {'mode': self.mode, 'label': self.label}
        if self.mode == 'random':
            info['teacher_probability'] = self.probability
        if self.mode == 'soft':
            info['temperature'] = self.temperature
        if self.schedule is not None:
            info['teacher_fraction_schedule'] = [round(float(p), 4) for p in self.schedule[0]]
        if self.labels is not None:
            info['imitation'] = 'q_filtered_bc_on_live_teacher_labels_min_twin_q'
        if self.teacher is not None and (self.mode != 'learner' or self.labels is not None):
            info['teacher'] = self.teacher.meta
        return info

    def choose(self, agent, inputs, states, goals, learner_actions):
        """Batches of equal length; learner_actions are already noisy and clipped."""
        n = len(learner_actions)
        if self.mode == 'learner' and self.labels is None:
            self.total += n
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

    def metrics(self):
        """Averages since the previous call, plus running totals."""
        values = {'exec/teacher_fraction_total': self.teacher_total / max(self.total, 1),
                  'exec/teacher_queries': self.teacher.queries if self.teacher else 0}
        if self._window:
            means = np.concatenate(self._window, axis=1).mean(axis=1)
            values.update(zip(('exec/teacher_fraction', 'exec/q_gap_mean', 'exec/q_gap_abs_mean',
                               'exec/q_gap_positive_fraction'), map(float, means)))
            self._window = []
        return values
