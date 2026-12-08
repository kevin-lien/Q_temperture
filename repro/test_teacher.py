"""Teacher snapshot tests: python -m unittest repro.test_teacher"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from repro.config import load_config
from repro.normalizer import Normalizer
from repro.teacher import QueryBudgetExceeded, Teacher, evaluate_teacher, maybe_save_snapshot

try:
    import torch
except ImportError:
    torch = None


class FakeTensor:
    def __init__(self, value): self.value = value
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config('configs/fetchpush.yaml')
        self.rng = np.random.default_rng(0)
        self.normalizer = Normalizer(self.config)
        for _ in range(50):
            self.normalizer.update(self.rng.normal(2, 3, 25), self.rng.normal(1, .2, 3))
        shapes = {'l1': (256, 28), 'l2': (256, 256), 'l3': (4, 256)}
        self.models = {}
        for name, shape in shapes.items():
            self.models['actor.' + name + '.weight'] = FakeTensor(self.rng.normal(0, .05, shape).astype(np.float32))
            self.models['actor.' + name + '.bias'] = FakeTensor(self.rng.normal(0, .05, shape[0]).astype(np.float32))
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        environment = mock.patch.dict(os.environ, {'SPRED_SNAPSHOT_EVERY': '50000'})
        environment.start()
        self.addCleanup(environment.stop)

    def save(self, step=50000, method='sprede'):
        return maybe_save_snapshot(self.temporary.name, {
            'train_env_steps': step, 'method': method, 'agent': {'models': self.models},
            'normalizer': self.normalizer.state_dict(), 'collector': {'last_eval': {'eval/success_rate': .52}}})

    def test_schedule(self):
        self.assertIsNone(self.save(40000))
        self.assertIsNone(self.save(50000, 'rlpd'))
        self.save(50000)
        self.save(100000)
        self.assertEqual(sorted(p.name for p in (Path(self.temporary.name) / 'snapshots').iterdir()),
                         ['step0050000.npz', 'step0100000.npz'])
        with mock.patch.dict(os.environ, {'SPRED_SNAPSHOT_EVERY': '0'}):
            self.assertIsNone(self.save(150000))

    def test_own_normalizer_and_rng(self):
        path = self.save()
        states, goals = self.rng.normal(2, 3, (7, 25)), self.rng.normal(1, .2, (7, 3))
        x = self.normalizer.transform(states, goals)
        before = np.random.get_state()[1].copy()
        self.normalizer.update(np.full(25, 1e3), np.full(3, 1e3))  # Later training must not affect the teacher.
        teacher = Teacher(path, self.config)
        actual = teacher.query(states, goals)
        m = {k: v.value.astype(np.float64) for k, v in self.models.items()}
        for layer in ('l1', 'l2'):
            x = np.maximum(x @ m['actor.' + layer + '.weight'].T + m['actor.' + layer + '.bias'], 0)
        np.testing.assert_allclose(actual, np.tanh(x @ m['actor.l3.weight'].T + m['actor.l3.bias']), atol=1e-5)
        np.testing.assert_array_equal(before, np.random.get_state()[1])
        self.assertEqual(teacher.meta['training_eval_success_rate'], .52)

    def test_budget(self):
        teacher = Teacher(self.save(), self.config, budget=5)
        teacher.query(np.zeros((3, 25)), np.zeros((3, 3)))
        with self.assertRaises(QueryBudgetExceeded):
            teacher.query(np.zeros((3, 25)), np.zeros((3, 3)))
        self.assertEqual((teacher.queries, teacher.remaining), (3, 2))
        teacher.query(np.zeros(25), np.zeros(3))
        self.assertEqual(teacher.remaining, 1)

    def test_evaluation_separates_solved_goals(self):
        class Env:  # Even seeds start solved; the object never moves.
            def reset(self, seed):
                self.t, self.goal = 0, np.full(3, 0. if seed % 2 == 0 else 1.)
                return self.obs(), {}
            def obs(self):
                return {'observation': np.zeros(25), 'achieved_goal': np.zeros(3), 'desired_goal': self.goal}
            def step(self, action):
                self.t += 1
                return self.obs(), 0., False, self.t == 50, {'is_success': float(self.goal[0] == 0)}
        result = evaluate_teacher(Teacher(self.save(), self.config), Env(), 10, 0, .05)
        self.assertEqual((result['success_rate'], result['success_rate_when_push_needed'],
                          result['object_moved_rate']), (.5, 0., 0.))

    @unittest.skipIf(torch is None, 'PyTorch not installed')
    def test_matches_author_actor(self):
        from repro.checkpoint import save_checkpoint
        from SPReD import Actor
        actor = Actor(28, 4, 1.0)
        state = {'train_env_steps': 50000, 'method': 'sprede', 'config_sha256': 'x', 'implementation_sha256': 'x',
                 'agent': {'models': {'actor.' + k: v for k, v in actor.state_dict().items()}},
                 'normalizer': self.normalizer.state_dict()}
        save_checkpoint(Path(self.temporary.name) / 'checkpoints', state)
        teacher = Teacher(Path(self.temporary.name) / 'snapshots/step0050000.npz', self.config)
        states, goals = self.rng.normal(2, 3, (9, 25)), self.rng.normal(1, .2, (9, 3))
        with torch.no_grad():
            expected = actor(torch.as_tensor(self.normalizer.transform(states, goals), dtype=torch.float32)).numpy()
        np.testing.assert_allclose(teacher.query(states, goals), expected, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
