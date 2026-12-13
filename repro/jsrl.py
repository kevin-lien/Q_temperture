"""Budgeted JSRL prefix schedules shared by Fetch and ManiSkill.

Algorithm reference: steventango/jumpstart-rl @ e5f690fe0a766558be9455eff605078597285e51.
This is a local adapter, not the SB3 package. Curriculum feedback uses completed
training returns, never the held-out evaluation bank. See docs/jsrl_baseline.md.
"""
from collections import deque
import math

import numpy as np


JSRL_MODES = ('jsrl_random', 'jsrl_curriculum')
SOURCE = 'https://github.com/steventango/jumpstart-rl/tree/e5f690fe0a766558be9455eff605078597285e51'


def add_jsrl_arguments(parser):
    parser.add_argument('--jsrl-max-horizon', type=int, default=None,
                        help='maximum teacher prefix; default: task episode horizon')
    parser.add_argument('--jsrl-horizon-step', type=int, default=None,
                        help='curriculum decrement; default: ceil(max prefix / 10)')
    parser.add_argument('--jsrl-window', type=int, default=20,
                        help='minimum completed training episodes per curriculum decision')
    parser.add_argument('--jsrl-tolerance', type=float, default=0.1,
                        help='allowed return drop relative to the best window mean')


def jsrl_kwargs(args, horizon):
    return dict(horizon=horizon, max_horizon=args.jsrl_max_horizon,
                horizon_step=args.jsrl_horizon_step, window=args.jsrl_window,
                tolerance=args.jsrl_tolerance)


class PrefixSchedule:
    """One switch per episode; synchronous vector episodes share curriculum stages.

    Random prefixes are independent per lane, uniform over 0..max_horizon inclusive.
    Exactly h actions use the guide (zero-based t < h). No global RNG is consumed.
    """
    def __init__(self, mode, seed=0, num_envs=1, horizon=50, max_horizon=None,
                 horizon_step=None, window=20, tolerance=0.1):
        if mode not in JSRL_MODES:
            raise ValueError('Unknown JSRL mode')
        if type(horizon) is not int or horizon < 1 or type(num_envs) is not int or num_envs < 1:
            raise ValueError('JSRL needs positive integer horizon and num_envs')
        maximum = horizon if max_horizon is None else max_horizon
        step = max(1, int(math.ceil(maximum / 10))) if horizon_step is None else horizon_step
        if type(maximum) is not int or not 0 <= maximum <= horizon:
            raise ValueError('JSRL maximum prefix must lie in [0, episode horizon]')
        if type(step) is not int or step < 1 or type(window) is not int or window < 1:
            raise ValueError('JSRL needs positive integer horizon_step and window')
        if not np.isfinite(tolerance) or not 0 <= tolerance <= 1:
            raise ValueError('JSRL tolerance must lie in [0, 1]')
        self.mode, self.num_envs, self.horizon = mode, num_envs, horizon
        self.maximum, self.step, self.window, self.tolerance = maximum, step, window, tolerance
        self.rng = np.random.default_rng([20261213, seed, 73])
        self.stage = self.episodes = self.decisions = self.t = 0
        self.current = maximum
        self.best = self.last_mean = None
        self.returns = deque(maxlen=window)
        self._start()

    def _start(self):
        self.prefixes = (self.rng.integers(0, self.maximum + 1, size=self.num_envs)
                         if self.mode == 'jsrl_random' else np.full(self.num_envs, self.current))
        self.t = 0

    def teacher_mask(self):
        if self.t >= self.horizon:
            raise RuntimeError('JSRL episode ended: call end_episodes before acting again')
        use = self.t < self.prefixes
        self.t += 1
        return use

    def end_episodes(self, returns):
        returns = np.asarray(returns, dtype=float).reshape(-1)
        if self.t != self.horizon or returns.size != self.num_envs:
            raise ValueError('JSRL requires complete synchronous episodes of the declared horizon')
        if not np.isfinite(returns).all():
            raise FloatingPointError('Nonfinite JSRL training return')
        self.episodes += len(returns)
        if self.mode == 'jsrl_curriculum':
            # Atomic vector round: use all its episodes, rather than bias toward the last lanes.
            previous = list(self.returns)
            combined = np.concatenate((np.asarray(previous), returns))
            if len(combined) >= self.window:
                mean = float(combined.mean())
                self.last_mean = mean
                self.decisions += 1
                if self.best is None:
                    self.best = mean
                elif mean >= self.best - self.tolerance * abs(self.best):
                    if self.current > 0:
                        self.current = max(0, self.current - self.step)
                        self.stage += 1
                    self.best = max(self.best, mean)
                # Non-overlapping windows: evidence at the old prefix cannot advance the next stage.
                self.returns.clear()
            else:
                self.returns.extend(returns.tolist())
        self._start()

    def describe(self):
        return dict(mode=self.mode, source=SOURCE, adapter='shared_td3_training_return_v1',
                    episode_horizon=self.horizon, max_horizon=self.maximum,
                    horizon_step=self.step, window=self.window, tolerance=self.tolerance,
                    switching='teacher iff zero_based_episode_step < prefix',
                    random_support='inclusive integers 0..max_horizon; independent per episode/lane',
                    curriculum_feedback='undiscounted original training returns; no held-out evaluations',
                    curriculum_windows='nonoverlapping; vector round atomic; global best reference',
                    teacher_queried='only_when_executing', evaluation='learner_only_from_original_reset')

    def metrics(self):
        values = {'jsrl/prefix_mean': float(self.prefixes.mean()),
                  'jsrl/stage': self.stage, 'jsrl/completed_episodes': self.episodes,
                  'jsrl/curriculum_decisions': self.decisions}
        if self.mode == 'jsrl_curriculum':
            values['jsrl/horizon'] = self.current
        if self.best is not None:
            values['jsrl/best_return'] = self.best
            values['jsrl/last_return_mean'] = self.last_mean
        return values
