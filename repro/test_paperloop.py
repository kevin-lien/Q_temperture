"""roadmap_fix200 S2/S3 tests: paper-loop schedules, multi-round AWAC-r, recording thinning.

Runs on CPU JAX (does not touch the GPUs used by training):
    JAX_PLATFORMS=cpu python -m repro.test_paperloop
"""
import copy
import os
import unittest

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
import jax

from repro.agents import build_agent
from repro.config import ConfigError, expected_counters, load_config
from repro.normalizer import Normalizer
from repro.replay import Replay
from repro.runtime import validate_runtime
from repro.train import ready_for_update

BASE = load_config('configs/fetchpush.yaml')
PAPER = load_config('configs/fetchpush-fair.yaml')           # the fix200 paper loop, renamed fix300
SERIAL = load_config('configs/fetchpush-fair-serial.yaml')


def fixture(config, online_rows=4096, demo_rows=512, seed=71):
    rng = np.random.RandomState(seed)
    normalizer = Normalizer(config)
    replay, demos = Replay(online_rows), Replay(demo_rows)
    for buffer in (replay, demos):
        for i in range(buffer.capacity):
            state, goal = rng.normal(size=25), rng.normal(size=3)
            buffer.add(state, rng.uniform(-1, 1, 4), np.float32(-int(i % 3 != 0)),
                       state + rng.normal(scale=.1, size=25), goal, i % 19 == 0, truncated=i % 50 == 49)
            normalizer.update(state, goal)
    return replay, demos, normalizer


def max_diff(a, b):
    return max(float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
               for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


class PaperLoopSchedule(unittest.TestCase):
    def test_01_counters_match_roadmap(self):
        rlpd = expected_counters(PAPER, 'rlpd', 1000000)
        self.assertEqual((rlpd['critic_update_rounds'], rlpd['actor_updates'], rlpd['temperature_updates']),
                         (397960, 19898, 19898))
        self.assertEqual(rlpd['first_update_env_step'], 5150)
        awac = expected_counters(PAPER, 'awac_r', 1000000)
        self.assertEqual((awac['critic_update_rounds'], awac['actor_updates'], awac['target_updates']),
                         (39796, 39796, 39796))
        for method in ('sprede', 'td3', 'qfilter'):   # untouched methods
            self.assertEqual(expected_counters(PAPER, method, 1000000), expected_counters(BASE, method, 1000000))
        # Official per-step schedule still available in the base config.
        self.assertEqual(expected_counters(BASE, 'rlpd', 1000000)['critic_update_rounds'], 19900000)
        self.assertEqual(expected_counters(BASE, 'awac_r', 1000000)['critic_update_rounds'], 999001)

    def test_02_updates_only_at_episode_end_after_10240_rows(self):
        full, empty = Replay(20000), Replay(20000)
        for i in range(10241):
            full.add(np.zeros(25), np.zeros(4), -1.0, np.zeros(25), np.zeros(3), False)
        for i in range(10240):
            empty.add(np.zeros(25), np.zeros(4), -1.0, np.zeros(25), np.zeros(3), False)
        for method in ('rlpd', 'awac_r'):
            self.assertFalse(ready_for_update(PAPER, method, 6000, full, False), method)
            self.assertFalse(ready_for_update(PAPER, method, 6000, empty, True), method)
            self.assertTrue(ready_for_update(PAPER, method, 6000, full, True), method)

    def test_03_serial_config_identical_algorithm(self):
        a, b = copy.deepcopy(PAPER), copy.deepcopy(SERIAL)
        for c in (a, b):
            c['experiment'].pop('version')
            c['experiment'].pop('status')
            c['environment'].pop('num_envs')
        self.assertEqual(a, b)
        self.assertEqual(SERIAL['environment']['num_envs'], 1)

    def test_04_runtime_validation(self):
        for config in (BASE, PAPER, SERIAL):
            validate_runtime(copy.deepcopy(config))
        bad = copy.deepcopy(PAPER)
        bad['methods']['awac_r']['schedule']['actor_every_critic_rounds'] = 2
        with self.assertRaises(ConfigError):
            validate_runtime(bad)
        bad = copy.deepcopy(PAPER)
        bad['recording']['log_every_env_steps'] = 1025
        with self.assertRaises(ConfigError):
            validate_runtime(bad)
        bad = copy.deepcopy(PAPER)
        bad['methods']['rlpd']['schedule']['mode'] = 'every_tick'
        with self.assertRaises(ConfigError):
            validate_runtime(bad)
        bad = copy.deepcopy(PAPER)
        bad['recording']['log_every'] = 1000            # typo is still rejected
        with self.assertRaises(ConfigError):
            validate_runtime(bad)


class MultiRoundAWAC(unittest.TestCase):
    def test_05_two_rounds_equal_two_single_updates(self):
        np.random.seed(5)
        two = build_agent(PAPER, 'awac_r', 'cpu')
        np.random.seed(5)
        one = build_agent(BASE, 'awac_r', 'cpu')
        self.assertEqual((two.rounds, one.rounds), (2, 1))
        self.assertEqual(max_diff(two.state, one.state), 0.0)
        replay, demos, normalizer = fixture(PAPER)
        np.random.seed(9)
        packed = two.draw(replay, demos, normalizer, 2)
        key = jax.random.PRNGKey(3)
        state2, metrics2 = jax.jit(two._update_from_key)(two.state, packed, key)
        k0, k1 = jax.random.split(key, 2)
        step = jax.jit(one._update_from_key)
        state1, _ = step(one.state, packed[0:1], k0)
        state1, metrics1 = step(state1, packed[1:2], k1)
        self.assertLess(max_diff(state2, state1), 1e-5)
        self.assertAlmostEqual(float(metrics2['critic_loss']), float(metrics1['critic_loss']), places=4)
        self.assertFalse(bool(metrics2['nonfinite']))

    def test_06_counters_per_trigger(self):
        replay, demos, normalizer = fixture(PAPER)
        np.random.seed(1)
        awac = build_agent(PAPER, 'awac_r', 'cpu')
        awac.update(replay, demos, normalizer)
        self.assertEqual(awac.counters['critic_updates'], 2)
        self.assertEqual(awac.counters['actor_updates'], 2)
        self.assertEqual(awac.last_sampling['online_count'], 2 * 896)
        rlpd = build_agent(PAPER, 'rlpd', 'cpu')
        rlpd.update(replay, demos, normalizer)
        self.assertEqual((rlpd.counters['critic_updates'], rlpd.counters['actor_updates'],
                          rlpd.counters['temperature_updates']), (20, 1, 1))
        _ = rlpd.last_metrics   # raises on a nonfinite update


if __name__ == '__main__':
    unittest.main(verbosity=2)
