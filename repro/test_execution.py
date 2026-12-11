"""Experiment 2 selection tests: python -m unittest repro.test_execution"""
import json
import os
import tempfile
import unittest

import numpy as np

from repro.execution import ActionSelector, LabelBuffer, load_schedule


class FakeTeacher:
    meta, queries = {'train_env_steps': 1}, 0

    def query(self, states, goals):
        self.queries += len(states)
        return np.ones((len(states), 4))


class FakeAgent:
    """Q gap (teacher minus learner) equals the first input column."""
    def min_q(self, inputs, actions):
        return np.where(actions[:, 0] == 1, inputs[:, 0], 0.0)


def choose(selector, gaps):
    n = len(gaps)
    inputs = np.zeros((n, 28))
    inputs[:, 0] = gaps
    out = selector.choose(FakeAgent(), inputs, np.zeros((n, 25)), np.zeros((n, 3)), np.zeros((n, 4)))
    return out[:, 0] == 1


class SelectionTests(unittest.TestCase):
    def test_hard_is_strict_and_per_row(self):
        np.testing.assert_array_equal(choose(ActionSelector('hard', FakeTeacher()), [1., -1., 0., .01]),
                                      [True, False, False, True])

    def test_learner_never_queries(self):
        selector = ActionSelector('learner')
        self.assertFalse(choose(selector, [5., 5.]).any())
        self.assertEqual(selector.metrics(), {'exec/teacher_fraction_total': 0., 'exec/teacher_steps_total': 0,
                                              'exec/teacher_queries': 0})

    def test_random_ignores_q(self):
        for gap in (-9., 9.):
            self.assertAlmostEqual(choose(ActionSelector('random', FakeTeacher()), np.full(20000, gap)).mean(), .5, delta=.02)

    def test_soft_probability(self):
        for gap, expected in ((0., .5), (.2, .731), (-.2, .269), (1e9, 1.), (-1e9, 0.)):
            used = choose(ActionSelector('soft', FakeTeacher(), temperature=.2), np.full(20000, gap)).mean()
            self.assertAlmostEqual(used, expected, delta=.02)

    def test_training_rng_untouched_and_metrics(self):
        before = np.random.get_state()[1].copy()
        selector = ActionSelector('hard', FakeTeacher())
        choose(selector, [1., -3.])
        np.testing.assert_array_equal(before, np.random.get_state()[1])
        m = selector.metrics()
        self.assertEqual((m['exec/teacher_fraction'], m['exec/q_gap_mean'], m['exec/q_gap_abs_mean'],
                          m['exec/teacher_queries']), (.5, -1., 2., 2))
        self.assertNotIn('exec/teacher_fraction', selector.metrics())

    def test_labels_are_stored_and_learner_still_executes(self):
        labels = LabelBuffer(capacity=10)
        selector = ActionSelector('learner', FakeTeacher(), labels=labels)
        self.assertFalse(choose(selector, [5., 5., 5.]).any())
        self.assertEqual((labels.size, selector.metrics()['exec/teacher_queries']), (3, 3))
        np.testing.assert_array_equal(labels.sample(3)[2], np.ones((3, 4)))
        choose(ActionSelector('hard', FakeTeacher(), labels=labels), [1., -1.])
        self.assertEqual(labels.size, 5)  # Stored whether or not the teacher executes.
        with self.assertRaises(ValueError):
            labels.add(np.zeros((6, 25)), np.zeros((6, 3)), np.zeros((6, 4)))

    def test_yoked_copies_the_fraction_over_time(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'metrics.jsonl')
            with open(path, 'w') as stream:
                for step in range(1000, 1000001, 1000):
                    stream.write(json.dumps({'train_env_steps': step, 'exec/teacher_fraction': .1 if step <= 10000 else .6}) + '\n')
            schedule = load_schedule(path)
            self.assertEqual(schedule[0].shape, (100,))
            with open(path, 'w') as stream:
                stream.write(json.dumps({'train_env_steps': 1000, 'exec/teacher_fraction': .1}) + '\n')
            self.assertRaises(ValueError, load_schedule, path)
        selector = ActionSelector('yoked', FakeTeacher(), schedule=schedule)
        used = np.concatenate([choose(selector, [9.] * 50) for _ in range(400)])
        self.assertAlmostEqual(used[:10000].mean(), .1, delta=.02)
        self.assertAlmostEqual(used[10000:].mean(), .6, delta=.02)

    def test_agent_imitates_live_labels_not_demos(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed')
        from repro.agents import build_agent
        from repro.config import load_config
        from repro.normalizer import Normalizer
        from repro.replay import Replay
        config = load_config('configs/exp2/serial-imitate.yaml')
        rng, normalizer = np.random.default_rng(0), Normalizer(config)
        replay, demos, labels = Replay(2000), Replay(200), LabelBuffer(capacity=200)
        for buffer, count in ((replay, 2000), (demos, 200)):
            for _ in range(count):
                buffer.add(rng.normal(size=25), np.zeros(4), -1., rng.normal(size=25), rng.normal(size=3), False)
        labels.add(rng.normal(size=(200, 25)), rng.normal(size=(200, 3)), np.full((200, 4), .5))
        agent = build_agent(config, 'qfilter', 'cpu')
        state, action = agent.imitation_batch({'state': 'demo', 'action': 'demo'}, normalizer)
        self.assertEqual((state, action), ('demo', 'demo'))
        agent.live_labels = labels
        state, action = agent.imitation_batch(None, normalizer)
        self.assertEqual((tuple(state.shape), tuple(action.shape)), ((128, 28), (128, 4)))
        self.assertTrue(bool((action == .5).all()))
        metrics = agent.update(replay, demos, normalizer, 10000)
        self.assertTrue(np.isfinite(metrics['bc_loss']) and 0 <= metrics['accepted_demo_fraction'] <= 1)
        self.assertNotIn('live_labels', agent.checkpoint_state())

    def test_agent_min_q(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed')
        from repro.agents import build_agent
        from repro.config import load_config
        agent = build_agent(load_config('configs/exp2/parallel32.yaml'), 'qfilter', 'cpu')
        x, a = np.random.default_rng(0).normal(size=(5, 28)), np.zeros((5, 4))
        with torch.no_grad():
            q = agent.critic(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(a, dtype=torch.float32))
        self.assertEqual(q.shape, (2, 5))
        np.testing.assert_allclose(agent.min_q(x, a), q.min(0).values.numpy())

    def test_no_fixed_demos_execution_and_live_bc(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed')
        from repro.agents import build_agent
        from repro.config import load_config
        from repro.normalizer import Normalizer
        from repro.replay import Replay
        rng = np.random.default_rng(1)
        replay = Replay(2000)
        for _ in range(2000):
            replay.add(rng.normal(size=25), rng.uniform(-1, 1, 4), -1., rng.normal(size=25), rng.normal(size=3), False)

        # 1. Execution-only (lambda2=0) with demos=None: critic & actor train on online replay only.
        cfg_exec = load_config('configs/exp2/serial.yaml')
        norm_exec = Normalizer(cfg_exec)
        agent_exec = build_agent(cfg_exec, 'qfilter', 'cpu')
        m_exec = agent_exec.update(replay, None, norm_exec, 10000)
        self.assertEqual(agent_exec.last_sampling['demo_count'], 0)
        self.assertEqual(m_exec['bc_loss'], 0.0)
        self.assertEqual(m_exec['actor_bc_grad_norm'], 0.0)
        self.assertGreater(m_exec['actor_rl_grad_norm'], 0.0)
        self.assertTrue(all(np.isfinite(v) for v in m_exec.values()))

        # 2. Live Q-filter BC (lambda2>0, live_labels attached) with demos=None: online critic + live-label BC.
        cfg_bc = load_config('configs/exp2/serial-imitate.yaml')
        norm_bc = Normalizer(cfg_bc)
        agent_bc = build_agent(cfg_bc, 'qfilter', 'cpu')
        # Without live_labels and without demos, lambda2 > 0 must still fail loudly.
        with self.assertRaises(ValueError):
            agent_bc.update(replay, None, norm_bc, 10000)
        labels = LabelBuffer(capacity=200)
        labels.add(rng.normal(size=(200, 25)), rng.normal(size=(200, 3)), rng.uniform(-1, 1, (200, 4)))
        agent_bc.live_labels = labels
        m_bc = agent_bc.update(replay, None, norm_bc, 10000)
        self.assertEqual(agent_bc.last_sampling['demo_count'], 0)
        self.assertTrue(all(np.isfinite(v) for v in m_bc.values()))
        self.assertGreater(m_bc['actor_rl_grad_norm'], 0.0)



# ----- Experiment 3 -------------------------------------------------------------------------
H = 50


class FakeNormalizer:
    def transform(self, states, goals):
        return np.concatenate([np.atleast_2d(states), np.atleast_2d(goals)], axis=-1)


class ValueAgent:
    """V(x) = 0 everywhere, so a block advantage is just its discounted reward."""
    def __init__(self, critic_updates=1):
        self.counters = {'critic_updates': critic_updates}

    def value(self, inputs):
        return np.zeros(len(inputs))


def run_episode(selector, agent=None, reward_fn=None, success=False):
    """One serial episode; reward_fn(z_t) gives the reward of each step. Returns z_0..z_{H-1}."""
    used = []
    for _ in range(H):
        out = selector.choose(None, np.zeros((1, 28)), np.zeros((1, 25)), np.zeros((1, 3)), np.zeros((1, 4)))
        used.append(bool(out[0, 0] == 1))
    rewards = [reward_fn(z) if reward_fn else -1.0 for z in used]
    selector.end_episode(agent or ValueAgent(), FakeNormalizer(), np.zeros((H + 1, 25)), np.zeros(3),
                         rewards, success)
    return np.array(used)


class AdaptiveTests(unittest.TestCase):
    def test_blocks_hold_one_draw(self):
        for k in (10, 25, 50):
            selector = ActionSelector('block_random', FakeTeacher(), probability=.5, block_size=k)
            for _ in range(20):
                z = run_episode(selector).reshape(-1, k)
                self.assertTrue((z == z[:, :1]).all())
        selector = ActionSelector('block_random', FakeTeacher(), probability=.5, block_size=50)
        firsts = [run_episode(selector)[0] for _ in range(400)]
        self.assertAlmostEqual(np.mean(firsts), .5, delta=.08)

    def test_queries_equal_teacher_steps(self):
        for mode, extra in (('block_random', {'block_size': 25}), ('aeg', {'block_size': 25}),
                            ('ema', {}), ('linear', {'decay_steps': 10000}),
                            ('linear', {'decay_steps': 10000, 'block_size': 10})):
            teacher = FakeTeacher()
            teacher.queries = 0
            selector = ActionSelector(mode, teacher, probability=.6, **extra)
            for _ in range(30):
                run_episode(selector)
            m = selector.metrics()
            self.assertEqual(teacher.queries, selector.teacher_total, mode)
            self.assertEqual(m['exec/teacher_steps_total'], selector.teacher_total)
            self.assertEqual(m['exec/teacher_queries'], selector.teacher_total)

    def test_lazy_random_executes_on_the_same_steps(self):
        teacher_eager, teacher_lazy = FakeTeacher(), FakeTeacher()
        teacher_eager.queries = teacher_lazy.queries = 0
        eager = ActionSelector('random', teacher_eager, seed=3, probability=.3)
        lazy = ActionSelector('random', teacher_lazy, seed=3, probability=.3, lazy=True)
        a = np.concatenate([choose(eager, [0.]) for _ in range(5000)])
        b = np.concatenate([choose(lazy, [0.]) for _ in range(5000)])
        np.testing.assert_array_equal(a, b)
        self.assertEqual((teacher_eager.queries, teacher_lazy.queries), (5000, int(b.sum())))
        self.assertAlmostEqual(lazy.metrics()['exec/teacher_fraction'], .3, delta=.03)

    def test_block_advantage_formula(self):
        from repro.execution import block_advantages
        rewards = -np.ones(50)
        rewards[30:] = 0
        values = np.array([-5., -2., 0.])
        got = block_advantages(values, rewards, 25, .98)
        g = .98 ** np.arange(25)
        expected = [-g.sum() + .98 ** 25 * -2 + 5, (-g[:5]).sum() + 0 + 2]
        np.testing.assert_allclose(got, expected)
        self.assertRaises(ValueError, block_advantages, values, rewards[:49], 25, .98)

    def test_aeg_gradient_sign_and_price(self):
        from repro.execution import aeg_gradient
        z = np.array([1, 1, 0, 0, 1, 0] * 20, dtype=float)
        better = np.where(z == 1, 1., 0.) + np.random.default_rng(0).normal(0, .1, len(z))
        self.assertGreater(aeg_gradient(z, better, .5, 0.)[0], 0)
        self.assertLess(aeg_gradient(z, -better, .5, 0.)[0], 0)
        self.assertAlmostEqual(aeg_gradient(z, better, .5, 0.)[0] - aeg_gradient(z, better, .5, .3)[0], .3)
        self.assertIsNone(aeg_gradient(z, np.zeros(len(z)), .5, .3)[0])
        # A constant in A (a biased V) and the sampled share of teacher blocks do not move G.
        self.assertAlmostEqual(aeg_gradient(z, better - 14., .5, .3)[0], aeg_gradient(z, better, .5, .3)[0])
        self.assertAlmostEqual(aeg_gradient(z, better, .3, .3)[0], aeg_gradient(z, better, .5, .3)[0])
        self.assertIsNone(aeg_gradient(np.ones(10), np.arange(10.), .5, .3)[0])  # no learner block
        self.assertEqual(aeg_gradient(np.zeros(10), np.arange(10.), .05, .3)[0], -.3)  # no teacher block
        self.assertRaises(ValueError, aeg_gradient, z, better, 0., .3)

    def test_aeg_gradient_matches_the_20k_check(self):
        # Logged in the 20k-step check (A1, seed 0): teacher blocks -12.04, learner blocks -16.78, SD 7.58.
        from repro.execution import aeg_gradient
        rng = np.random.default_rng(0)
        z = (rng.random(100) < .47).astype(float)
        noise = rng.normal(0, 1, 100)
        noise = (noise - noise[z == 1].mean() * (z == 1) - noise[z == 0].mean() * (z == 0))
        adv = np.where(z == 1, -12.036, -16.779) + 7. * noise
        g, sigma = aeg_gradient(z, adv, .47, .3)
        self.assertAlmostEqual(g, (-12.036 + 16.779) / sigma - .3)
        self.assertGreater(g, 0)  # teacher blocks clearly better: lambda should rise

    def test_aeg_lambda_moves_with_the_teacher(self):
        # Teacher blocks earn 0 per step, learner blocks -1: lambda rises to lambda_max.
        up = ActionSelector('aeg', FakeTeacher(), seed=1, block_size=25, update_episodes=10, price=.3)
        for _ in range(400):
            run_episode(up, reward_fn=lambda z: 0. if z else -1.)
        self.assertAlmostEqual(up.lam, .7)
        # Teacher blocks worse: lambda falls to 0 and stays there; the teacher is never asked again.
        teacher = FakeTeacher()
        teacher.queries = 0
        down = ActionSelector('aeg', teacher, seed=1, block_size=25, update_episodes=10, price=.3)
        for _ in range(400):
            run_episode(down, reward_fn=lambda z: -1. if z else 0.)
        self.assertEqual(down.lam, 0.)
        before = teacher.queries
        for _ in range(20):
            self.assertFalse(run_episode(down).any())
        self.assertEqual(teacher.queries, before)
        m = down.metrics()
        self.assertEqual(m['exec/lambda'], 0.)
        self.assertGreater(m['exec/lambda_updates'], 0)

    def test_aeg_small_lambda_keeps_strict_json_metrics(self):
        # A4 seed 0 stopped at 216k: a batch without teacher blocks logged NaN, which strict JSON refuses.
        selector = ActionSelector('aeg', FakeTeacher(), seed=0, block_size=10, update_episodes=5,
                                  lambda0=.02, lambda_max=.7)
        rng = np.random.default_rng(0)
        for _ in range(300):
            run_episode(selector, reward_fn=lambda z: float(rng.normal()))
            json.dumps(selector.metrics(), allow_nan=False)
        self.assertEqual(selector.lam, 0.)  # no teacher blocks -> price only -> the teacher leaves

    def test_aeg_warmup_and_price_alone(self):
        # Before the first critic update lambda never moves, whatever the rewards.
        selector = ActionSelector('aeg', FakeTeacher(), block_size=25, update_episodes=5)
        for _ in range(100):
            run_episode(selector, ValueAgent(critic_updates=0), reward_fn=lambda z: -1. if z else 0.)
        self.assertEqual((selector.lam, selector.lambda_updates), (.5, 0))
        # Equal blocks: only the price acts, so lambda drifts down.
        selector = ActionSelector('aeg', FakeTeacher(), seed=2, block_size=25, update_episodes=10)
        rng = np.random.default_rng(0)
        for _ in range(200):
            run_episode(selector, reward_fn=lambda z: float(rng.normal()))
        self.assertLess(selector.lam, .5)

    def test_aeg_without_blocks(self):
        # A6: k = 1, a fresh draw every step; lambda still learns from per-step advantages.
        selector = ActionSelector('aeg', FakeTeacher(), seed=3, block_size=1, update_episodes=5, price=.3)
        z = run_episode(selector)
        self.assertTrue(0 < z.sum() < H)
        for _ in range(200):
            run_episode(selector, reward_fn=lambda used: 0. if used else -1.)
        self.assertAlmostEqual(selector.lam, .7)
        json.dumps(selector.metrics(), allow_nan=False)

    def test_aeg_validates(self):
        self.assertRaises(ValueError, ActionSelector, 'aeg', FakeTeacher())
        self.assertRaises(ValueError, ActionSelector, 'aeg', FakeTeacher(), block_size=25, lambda0=.8)
        self.assertRaises(ValueError, ActionSelector, 'hard', FakeTeacher(), lazy=True)

    def test_ema_probe_episodes(self):
        teacher = FakeTeacher()
        teacher.queries = 0
        selector = ActionSelector('ema', teacher, p0=.6, probe_every=5, ema_alpha=.5)
        for e in range(20):
            before = teacher.queries
            z = run_episode(selector, success=True)
            if e % 5 == 0:
                self.assertFalse(z.any())
                self.assertEqual(teacher.queries, before)
        self.assertEqual(selector.probes, 4)
        self.assertAlmostEqual(selector.success_ema, 1 - .5 ** 4)
        # Non-probe episodes never change the EMA, even when they succeed.
        selector = ActionSelector('ema', FakeTeacher(), p0=.6, probe_every=5)
        run_episode(selector, success=False)
        for _ in range(4):
            run_episode(selector, success=True)
        self.assertEqual(selector.success_ema, 0.)
        m = selector.metrics()
        self.assertEqual((m['exec/student_success_ema'], m['exec/probe_episodes']), (0., 1))

    def test_ema_forms(self):
        from repro.execution import ema_factor
        self.assertAlmostEqual(ema_factor('linear', .25), .75)
        self.assertAlmostEqual(ema_factor('square', .25), .5625)
        self.assertAlmostEqual(ema_factor('teacher', .27, .54), .5)
        self.assertEqual(ema_factor('teacher', .6, .54), 0.)
        self.assertRaises(ValueError, ActionSelector, 'ema', FakeTeacher(), ema_form='teacher')

    def test_ema_rate_follows_success(self):
        selector = ActionSelector('ema', FakeTeacher(), p0=.6, probe_every=2, ema_alpha=1.)
        run_episode(selector, success=True)   # probe, EMA -> 1
        self.assertFalse(run_episode(selector).any())  # p = 0.6 * (1 - 1) = 0
        selector = ActionSelector('ema', FakeTeacher(), seed=4, p0=.6, probe_every=1000)
        run_episode(selector)
        z = np.concatenate([run_episode(selector) for _ in range(200)])
        self.assertAlmostEqual(z.mean(), .6, delta=.03)

    def test_linear_schedule(self):
        selector = ActionSelector('linear', FakeTeacher(), seed=5, probability=.6, decay_steps=20000)
        z = np.concatenate([run_episode(selector) for _ in range(600)])  # 30k steps
        self.assertAlmostEqual(z[:2000].mean(), .57, delta=.04)
        self.assertFalse(z[20000:].any())
        self.assertRaises(ValueError, ActionSelector, 'linear', FakeTeacher())

    def test_recent_labels_window(self):
        from repro.execution import RecentLabels
        labels = RecentLabels(window=2)
        selector = ActionSelector('block_random', FakeTeacher(), probability=1., block_size=25, labels=labels)
        run_episode(selector)
        self.assertEqual(len(labels), 50)
        selector.probability = 0.
        run_episode(selector)
        self.assertEqual(len(labels), 50)
        run_episode(selector)
        self.assertEqual(len(labels), 0)  # the teacher episode left the 2-episode window
        self.assertRaises(ValueError, labels.sample, 4)
        self.assertRaises(ValueError, ActionSelector, 'aeg', FakeTeacher(), block_size=25,
                          labels=LabelBuffer(capacity=10))

    def test_agent_value_and_recent_label_bc(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch not installed')
        from repro.agents import build_agent
        from repro.config import load_config
        from repro.execution import RecentLabels
        from repro.normalizer import Normalizer
        from repro.replay import Replay
        config = load_config('configs/exp2/serial-imitate.yaml')
        agent = build_agent(config, 'qfilter', 'cpu')
        x = np.random.default_rng(0).normal(size=(5, 28))
        with torch.no_grad():
            xt = torch.as_tensor(x, dtype=torch.float32)
            expected = agent.critic(xt, agent.actor(xt)).min(0).values.numpy()
        np.testing.assert_allclose(agent.value(x), expected, rtol=1e-6)
        rng, normalizer, replay = np.random.default_rng(1), Normalizer(config), Replay(2000)
        for _ in range(2000):
            replay.add(rng.normal(size=25), rng.uniform(-1, 1, 4), -1., rng.normal(size=25), rng.normal(size=3), False)
        labels = RecentLabels(window=2)
        agent.live_labels = labels
        m = agent.update(replay, None, normalizer, 10000)  # empty window: RL term only
        self.assertEqual(m['bc_loss'], 0.0)
        labels.add(rng.normal(size=(30, 25)), rng.normal(size=(30, 3)), np.full((30, 4), .5))
        m = agent.update(replay, None, normalizer, 10000)
        self.assertGreater(m['bc_loss'], 0.0)
        self.assertEqual(m['accepted_demo_fraction'], 1.0)  # no Q-filter on recent teacher steps


if __name__ == '__main__':
    unittest.main()
