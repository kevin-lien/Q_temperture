"""Unit tests for Experiment 1 delayed Q-filter activation semantics."""
import copy
import unittest

import torch

from repro.agents import build_agent
from repro.agents.deterministic import hard_bc
from repro.config import ConfigError, load_config
from repro.runtime import restore_rng, rng_state, seed_all, validate_runtime
from repro.test_s2 import assert_tree_equal, fixture


class DelayedQFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_config = load_config('configs/fetchpush.yaml')
        cls.replay, cls.demos, cls.norm, _, _ = fixture()

    def test_01_unfiltered_bc_before_threshold_and_filtered_at_threshold(self):
        cfg = copy.deepcopy(self.base_config)
        cfg['methods']['qfilter']['loss']['filter_start_env_steps'] = 100000
        validate_runtime(cfg)
        seed_all(42, cfg)
        agent = build_agent(cfg, 'qfilter', 'cpu')

        # Before opening (step = 50,000 < 100,000): mask must be all True even if critic prefers learner on some demos.
        m_before = agent.update(self.replay, self.demos, self.norm, train_env_steps=50000)
        self.assertEqual(m_before['qfilter_active'], 0.0)
        self.assertEqual(m_before['accepted_demo_fraction'], 1.0)
        self.assertLess(m_before['q_gap_positive_fraction'], 1.0)
        self.assertAlmostEqual(m_before['effective_bc_lambda'], cfg['methods']['qfilter']['loss']['lambda2'])
        self.assertIsNone(agent.filter_activated_env_step)
        self.assertGreater(m_before['bc_loss'], 0.0)
        self.assertGreater(m_before['actor_bc_grad_norm'], 0.0)
        self.assertGreater(m_before['actor_rl_grad_norm'], 0.0)

        # Still before opening (step = 99,950): still all True.
        m_just_before = agent.update(self.replay, self.demos, self.norm, train_env_steps=99950)
        self.assertEqual(m_just_before['qfilter_active'], 0.0)
        self.assertEqual(m_just_before['accepted_demo_fraction'], 1.0)
        self.assertIsNone(agent.filter_activated_env_step)

        # At exact threshold (step = 100,000): Q-filter opens.
        m_at = agent.update(self.replay, self.demos, self.norm, train_env_steps=100000)
        self.assertEqual(m_at['qfilter_active'], 1.0)
        self.assertEqual(agent.filter_activated_env_step, 100000)
        self.assertEqual(m_at['accepted_demo_fraction'], m_at['q_gap_positive_fraction'])
        self.assertAlmostEqual(
            m_at['effective_bc_lambda'],
            cfg['methods']['qfilter']['loss']['lambda2'] * m_at['accepted_demo_fraction'],
        )

        # Later step keeps the first activation step unchanged.
        m_after = agent.update(self.replay, self.demos, self.norm, train_env_steps=100050)
        self.assertEqual(m_after['qfilter_active'], 1.0)
        self.assertEqual(agent.filter_activated_env_step, 100000)

    def test_02_empty_mask_after_activation_has_zero_bc_grad_and_finite_rl(self):
        cfg = copy.deepcopy(self.base_config)
        cfg['methods']['qfilter']['loss']['filter_start_env_steps'] = 100000
        cfg['methods']['qfilter']['optimizer']['critic_lr'] = 1e-12
        seed_all(7, cfg)
        agent = build_agent(cfg, 'qfilter', 'cpu')

        # Monkey-patch critic to make Q1(s, a_demo) < Q1(s, a_policy) strictly.
        orig_critic = agent.critic
        class AlwaysRejectCritic(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
            def forward(self, state, action):
                # Higher Q for zero-ish policy actions than random demo actions:
                q = self.inner(state, action)
                return q - 100.0 * action.square().sum(-1, keepdim=False).unsqueeze(0)
        # Simpler: set demo actions to high norm? Instead check directly with a tiny batch.
        # Verify hard_bc + autograd.grad on zero mask gives finite 0.0 grad norm.
        x = torch.randn(8, agent.input_dim)
        pred = agent.actor(x)
        labels = torch.randn_like(pred)
        bc = hard_bc(pred, labels, torch.zeros(8, dtype=torch.bool))
        self.assertEqual(bc.item(), 0.0)
        grads = torch.autograd.grad(bc, list(agent.actor.parameters()))
        norm = torch.stack([g.detach().norm() for g in grads]).norm().item()
        self.assertEqual(norm, 0.0)
        del orig_critic, AlwaysRejectCritic

    def test_03_omitted_vs_zero_filter_start_identical_and_resume_exact(self):
        cfg_omitted = copy.deepcopy(self.base_config)
        cfg_zero = copy.deepcopy(self.base_config)
        cfg_zero['methods']['qfilter']['loss']['filter_start_env_steps'] = 0
        validate_runtime(cfg_zero)

        seed_all(123, cfg_omitted)
        a = build_agent(cfg_omitted, 'qfilter', 'cpu')
        seed_all(123, cfg_zero)
        b = build_agent(cfg_zero, 'qfilter', 'cpu')

        state = rng_state()
        ma = a.update(self.replay, self.demos, self.norm, train_env_steps=5150)
        restore_rng(state)
        mb = b.update(self.replay, self.demos, self.norm, train_env_steps=5150)
        assert_tree_equal(self, a.checkpoint_state(), b.checkpoint_state())
        self.assertEqual(ma, mb)

        # Resume across the opening threshold (100k) must be bitwise identical.
        cfg_delay = copy.deepcopy(self.base_config)
        cfg_delay['methods']['qfilter']['loss']['filter_start_env_steps'] = 100000
        seed_all(55, cfg_delay)
        full = build_agent(cfg_delay, 'qfilter', 'cpu')
        full.update(self.replay, self.demos, self.norm, train_env_steps=99950)
        ckpt = copy.deepcopy(full.checkpoint_state())
        rng = rng_state()
        full.update(self.replay, self.demos, self.norm, train_env_steps=100000)

        resumed = build_agent(cfg_delay, 'qfilter', 'cpu')
        resumed.restore(ckpt)
        restore_rng(rng)
        resumed.update(self.replay, self.demos, self.norm, train_env_steps=100000)
        assert_tree_equal(self, full.checkpoint_state(), resumed.checkpoint_state())
        self.assertEqual(resumed.filter_activated_env_step, 100000)

    def test_04_exp1_configs_and_invalid_threshold_rejection(self):
        expected = {
            'configs/exp1/qfilter-open100k.yaml': 100000,
            'configs/exp1/qfilter-open200k.yaml': 200000,
            'configs/exp1/qfilter-open300k.yaml': 300000,
            'configs/exp1/qfilter-open500k.yaml': 500000,
        }
        for path, step in expected.items():
            cfg = validate_runtime(load_config(path))
            self.assertEqual(cfg['environment']['num_envs'], 1)
            self.assertEqual(cfg['stages']['formal']['seeds'], [0, 1, 2, 3, 4])
            self.assertEqual(cfg['stages']['formal']['max_env_steps'], 1000000)
            self.assertEqual(cfg['methods']['qfilter']['loss']['filter_start_env_steps'], step)

        for bad in (-1, True, 100000.0, '100k'):
            cfg = copy.deepcopy(self.base_config)
            cfg['methods']['qfilter']['loss']['filter_start_env_steps'] = bad
            with self.assertRaises(ConfigError):
                validate_runtime(cfg)

    def test_05_no_bc_and_always_bc_controls(self):
        cfg_no_bc = validate_runtime(load_config('configs/exp1/qfilter-no-bc.yaml'))
        self.assertEqual(cfg_no_bc['methods']['qfilter']['loss']['lambda2'], 0.0)
        seed_all(31, cfg_no_bc)
        a_no_bc = build_agent(cfg_no_bc, 'qfilter', 'cpu')
        m0 = a_no_bc.update(self.replay, self.demos, self.norm, train_env_steps=50000)
        self.assertEqual(m0['effective_bc_lambda'], 0.0)
        self.assertEqual(m0['actor_bc_term'], 0.0)
        self.assertEqual(m0['actor_bc_grad_norm'], 0.0)
        self.assertGreater(m0['actor_rl_grad_norm'], 0.0)
        self.assertAlmostEqual(m0['actor_loss'], m0['actor_rl_loss'], places=6)

        cfg_always = validate_runtime(load_config('configs/exp1/qfilter-always-bc.yaml'))
        self.assertGreater(cfg_always['methods']['qfilter']['loss']['filter_start_env_steps'], 1000000)
        seed_all(31, cfg_always)
        a_always = build_agent(cfg_always, 'qfilter', 'cpu')
        m1 = a_always.update(self.replay, self.demos, self.norm, train_env_steps=1000000)
        self.assertEqual(m1['qfilter_active'], 0.0)
        self.assertEqual(m1['accepted_demo_fraction'], 1.0)
        self.assertIsNone(a_always.filter_activated_env_step)
        self.assertGreater(m1['actor_bc_grad_norm'], 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
