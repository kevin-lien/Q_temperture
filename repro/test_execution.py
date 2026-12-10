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
        self.assertEqual(selector.metrics(), {'exec/teacher_fraction_total': 0., 'exec/teacher_queries': 0})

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


if __name__ == '__main__':
    unittest.main()
