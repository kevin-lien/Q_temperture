"""CPU-only semantic checks; never construct an environment or CUDA context.

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest experiments.test_jsrl -v
"""
import json
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from repro.jsrl import PrefixSchedule


class ScheduleTests(unittest.TestCase):
    def test_exact_prefix_and_endpoints(self):
        for h in (0, 1, 25, 50):
            schedule = PrefixSchedule('jsrl_curriculum', max_horizon=h)
            use = [bool(schedule.teacher_mask()[0]) for _ in range(50)]
            self.assertEqual(use, [True] * h + [False] * (50 - h))
            with self.assertRaises(RuntimeError):
                schedule.teacher_mask()
            schedule.end_episodes([-10])
            self.assertEqual(schedule.t, 0)

    def test_random_is_uniform_per_lane_and_reproducible(self):
        a = PrefixSchedule('jsrl_random', seed=3, num_envs=10000)
        b = PrefixSchedule('jsrl_random', seed=3, num_envs=10000)
        np.testing.assert_array_equal(a.prefixes, b.prefixes)
        self.assertEqual(set(a.prefixes.tolist()), set(range(51)))
        self.assertLess(abs(a.prefixes.mean() - 25), 0.5)
        prefixes = a.prefixes.copy()
        masks = np.stack([a.teacher_mask() for _ in range(50)])
        np.testing.assert_array_equal(masks.sum(axis=0), prefixes)
        self.assertFalse(np.any(np.diff(masks.astype(int), axis=0) > 0))
        a.end_episodes(np.zeros(10000))
        self.assertFalse(np.array_equal(a.prefixes, prefixes))

    def test_global_rng_is_untouched(self):
        np.random.seed(5)
        expected = np.random.random(10)
        np.random.seed(5)
        s = PrefixSchedule('jsrl_random')
        for _ in range(50):
            s.teacher_mask()
        s.end_episodes([0])
        np.testing.assert_array_equal(np.random.random(10), expected)

    def test_curriculum_signed_returns_and_fresh_windows(self):
        for baseline, worse, allowed in ((-10, -12, -11), (10, 8, 9), (0, -1, 0)):
            s = PrefixSchedule('jsrl_curriculum', horizon=5, horizon_step=2, window=2, tolerance=.1)
            def episode(ret):
                for _ in range(5):
                    s.teacher_mask()
                s.end_episodes([ret])
            for _ in range(2):
                episode(baseline)
            self.assertEqual(s.current, 5)  # first window establishes reference only
            for _ in range(2):
                episode(worse)
            self.assertEqual(s.current, 5)
            episode(allowed)
            self.assertEqual(s.current, 5)  # no stale data from the last window
            episode(allowed)
            self.assertEqual(s.current, 3)
            for _ in range(4):
                episode(baseline)
            self.assertEqual(s.current, 0)
            for _ in range(4):
                episode(baseline)
            self.assertEqual(s.current, 0)
            self.assertEqual(s.stage, 3)
            json.dumps(s.metrics(), allow_nan=False)

    def test_vector_feedback_uses_all_lanes_once_per_round(self):
        s = PrefixSchedule('jsrl_curriculum', num_envs=32, horizon=2, window=20)
        for _ in range(2):
            s.teacher_mask()
        s.end_episodes(np.arange(32))
        self.assertEqual(s.best, 15.5)
        self.assertEqual(s.decisions, 1)

    def test_invalid_settings_and_incomplete_episodes(self):
        for kwargs in (dict(max_horizon=-1), dict(max_horizon=51), dict(window=0),
                       dict(horizon_step=0), dict(tolerance=float('nan')), dict(tolerance=2)):
            with self.assertRaises(ValueError):
                PrefixSchedule('jsrl_random', **kwargs)
        s = PrefixSchedule('jsrl_random')
        with self.assertRaises(ValueError):
            s.end_episodes([0])


class FetchTests(unittest.TestCase):
    def test_queries_equal_executed_teacher_actions_and_no_q_calls(self):
        from repro.execution import ActionSelector
        class Teacher:
            meta = {}
            queries = 0
            def query(self, states, goals):
                self.queries += len(states)
                return np.ones((len(states), 2))
        for mode in ('jsrl_random', 'jsrl_curriculum'):
            teacher = Teacher()
            sel = ActionSelector(mode, teacher, jsrl=dict(horizon=5, max_horizon=3, window=1))
            expected = 0
            for _ in range(3):
                h = int(sel.jsrl.prefixes[0])
                for t in range(5):
                    # None for agent: a critic call would fail.
                    action = sel.choose(None, None, np.zeros((1, 3)), np.zeros((1, 1)), -np.ones((1, 2)))
                    np.testing.assert_array_equal(action, np.full((1, 2), 1 if t < h else -1))
                expected += h
                sel.end_episode(None, None, np.zeros((6, 3)), None, [0] * 5, False)
            self.assertEqual(teacher.queries, expected)
            m = sel.metrics()
            self.assertEqual(m['exec/teacher_steps_total'], expected)
            self.assertEqual(m['exec/teacher_queries'], expected)
            self.assertEqual(sel.total, 15)
            self.assertNotIn('exec/q_gap_mean', m)

    def test_launcher_arms_share_config_and_no_extra_bootstrap(self):
        os.environ.setdefault('SPRED_REPO_ROOT', str(Path(__file__).resolve().parents[1]))
        from experiments.exp3_adaptive import ARMS
        for code in ('JSR', 'JSC'):
            self.assertEqual(ARMS[code][2], ARMS['E1'][2])
            self.assertEqual(ARMS[code][3], [])


class ManiSkillTests(unittest.TestCase):
    def test_tensor_selector_matches_schedule_and_counts_only_actual_queries(self):
        import torch
        from experiments.maniskill_core import ActionSelector
        class Teacher:
            queries = 0
            def query(self, obs):
                self.queries += len(obs)
                return torch.ones((len(obs), 2))
        for mode in ('jsrl_random', 'jsrl_curriculum'):
            teacher = Teacher()
            state = torch.get_rng_state().clone()
            sel = ActionSelector(mode, teacher, device=torch.device('cpu'), num_envs=8,
                                 jsrl=dict(horizon=5, window=8))
            expected = 0
            for _ in range(3):
                h = sel.jsrl.prefixes.copy()
                for t in range(5):
                    out = sel.choose(None, torch.zeros((8, 3)), -torch.ones((8, 2)))
                    np.testing.assert_array_equal(out[:, 0].numpy(), np.where(t < h, 1, -1))
                expected += int(h.sum())
                sel.jsrl.end_episodes(np.zeros(8))
            m = sel.metrics()
            self.assertEqual(teacher.queries, expected)
            self.assertEqual(m['exec/teacher_queries'], expected)
            self.assertEqual(m['exec/teacher_steps_total'], expected)
            self.assertNotIn('exec/q_gap_mean', m)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))


class CampaignTests(unittest.TestCase):
    def test_dry_plans_match_budgets_and_do_not_create_runs(self):
        from experiments.jsrl_compare import main
        with tempfile.TemporaryDirectory() as tmp:
            teacher = Path(tmp) / 'teacher'
            teacher.write_bytes(b'unit-test fixture, not a checkpoint')
            for task in ('fetchpush', 'pickandplace', 'stackcube'):
                root = Path(tmp) / task
                args = ['jsrl_compare', '--task', task, '--teacher', str(teacher), '--seeds', '0,1',
                        '--run-root', str(root), '--no-demos']
                capture = io.StringIO()
                with patch.object(sys, 'argv', args), contextlib.redirect_stdout(capture):
                    main()
                plan = json.loads(capture.getvalue())
                self.assertEqual(len(plan['runs']), 10)
                self.assertTrue(plan['sequential'])
                self.assertEqual(plan['wandb_mode'], 'online')
                self.assertFalse(root.exists())
                for row in plan['runs']:
                    cmd = row['command']
                    if task == 'stackcube':
                        self.assertEqual(cmd[cmd.index('--max-steps') + 1], str(plan['steps']))
                    else:
                        self.assertIn('--no-fixed-demos', cmd)
                        self.assertEqual(cmd[cmd.index('--stop-after-env-steps') + 1], str(plan['steps']))

    def test_report_refuses_partial_campaign(self):
        from experiments.jsrl_results import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'jsrl-campaign.json').write_text(json.dumps(dict(status='running')))
            with patch.object(sys, 'argv', ['jsrl_results', '--root', tmp, '--out', str(root / 'report')]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                    main()
            self.assertEqual(ctx.exception.code, 2)
            self.assertFalse((root / 'report').exists())

    def test_matched_seed_reporting_on_synthetic_metrics(self):
        from experiments.jsrl_results import main
        from experiments.jsrl_compare import FETCH
        # Unit-test fixtures only: no training, simulator, W&B or actual experiment results.
        with tempfile.TemporaryDirectory() as tmp:
            for task in ('fetchpush', 'stackcube'):
                root = Path(tmp) / task
                root.mkdir()
                runs = []
                for arm in ('jsrl_random', 'jsrl_curriculum'):
                    for seed in (0, 1):
                        name = '{}-s{}'.format(FETCH[arm][0], seed) if task == 'fetchpush' else 's{}-{}'.format(seed, arm)
                        d = root / name
                        d.mkdir()
                        runs.append(dict(arm=arm, seed=seed, directory=str(d)))
                        grid = list(range(5000, 25001, 5000)) if task == 'fetchpush' else [50176, 100096, 150016, 200192, 250112]
                        state = dict(status='completed', train_env_steps=grid[-1], max_env_steps=250000,
                                     num_envs=256, eval_every=50000, teacher_queries_total=100)
                        (d / 'run.json').write_text(json.dumps(state))
                        rows = [dict(train_env_steps=n, **{'eval/success_rate': .2 + seed * .2,
                                                          'exec/teacher_steps_total': n / 2,
                                                          'exec/teacher_queries': n / 2,
                                                          'exec/teacher_fraction': .5}) for n in grid]
                        (d / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
                manifest = dict(status='completed', task=task, steps=25000 if task == 'fetchpush' else 250000,
                                seeds=[0, 1], arms=['jsrl_random', 'jsrl_curriculum'], runs=runs)
                (root / 'jsrl-campaign.json').write_text(json.dumps(manifest))
                out = root / 'report'
                with patch.object(sys, 'argv', ['jsrl_results', '--root', str(root), '--out', str(out)]):
                    main()
                report = (out / 'summary.md').read_text()
                self.assertIn('JSRL-Random', report)
                self.assertIn('JSRL-Curriculum (training returns)', report)
                self.assertIn('0.300 ± 0.141', report)


if __name__ == '__main__':
    unittest.main()
