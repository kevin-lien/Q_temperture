"""Acceptance tests for the JAX RLPD / AWAC-r learners.

The PyTorch learners in agents/reference_torch are the numerical oracle: with
identical weights, identical minibatches and identical random draws, one update
must agree with the JAX update up to float32 round-off. Further tests cover the
algorithmic identity (counters, minibatch layout, target subsets, detached
AWAC weights), exact optimizer/PRNG checkpoint resume, and an end-to-end
parallel-runner pause/resume on the real FetchPush environment.

Run (GPU1, XLA settings as in scripts/train.sh):
    python -m repro.test_jax_learners [--out artifacts/jax/tests.json]
Set SPRED_SKIP_RUNNER_TESTS=1 to skip the (slower) real-environment runs.
"""
import copy
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

import jax
import jax.numpy as jnp

from repro.agents import build_agent
from repro.agents import jax_nets as nets
from repro.agents.reference_torch import build_reference
from repro.config import expected_counters, load_config
from repro.normalizer import Normalizer
from repro.replay import Replay
from repro.runtime import append_json, restore_rng, rng_state, seed_all, write_json

CONFIG = load_config('configs/fetchpush.yaml')
DETAILS = {}
DEVICE = 'cuda:0'


def fixture(online_rows=4096, demo_rows=512, seed=71):
    rng = np.random.RandomState(seed)
    normalizer = Normalizer(CONFIG)
    replay, demos = Replay(online_rows), Replay(demo_rows)
    for buffer in (replay, demos):
        for i in range(buffer.capacity):
            state, goal = rng.normal(size=25), rng.normal(size=3)
            buffer.add(state, rng.uniform(-1, 1, 4), np.float32(-int(i % 3 != 0)),
                       state + rng.normal(scale=.1, size=25), goal, i % 19 == 0, truncated=i % 50 == 49)
            normalizer.update(state, goal)
    return replay, demos, normalizer


def t(array):
    return torch.as_tensor(np.asarray(array), dtype=torch.float32, device=DEVICE)


def j(tensor):
    return jnp.asarray(tensor.detach().cpu().numpy())


# ------------------------------------------------------- weight transfer
def copy_dense(linear):
    return {'w': j(linear.weight.T), 'b': j(linear.bias)}


def rlpd_params_from_torch(reference):
    backbone = reference.actor.backbone
    actor = {'body': [copy_dense(layer) for layer in backbone.hidden] + [copy_dense(backbone.output)],
             'mean': copy_dense(reference.actor.mean), 'log_std': copy_dense(reference.actor.log_std)}

    def critic(module):
        return {'w': [j(p) for p in module.weights], 'b': [j(p) for p in module.biases],
                'scale': [j(p) for p in module.scales], 'offset': [j(p) for p in module.offsets]}
    return actor, critic(reference.critic), critic(reference.critic_target), j(reference.log_alpha)


def awac_params_from_torch(reference):
    def mlp(module):
        return [copy_dense(layer) for layer in module.hidden] + [copy_dense(module.output)]
    actor = {'net': mlp(reference.actor.net), 'std_logits': j(reference.actor.log_std_logits)}

    def twin(module):
        return jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), mlp(module.q1), mlp(module.q2))
    return actor, twin(reference.critic), twin(reference.critic_target)


def load_rlpd(agent, reference):
    actor, critic, target, log_alpha = rlpd_params_from_torch(reference)
    agent.state = {'actor': actor, 'critic': critic, 'target': target, 'log_alpha': log_alpha,
                   'opt': {'actor': agent.tx['actor'].init(actor), 'critic': agent.tx['critic'].init(critic),
                           'temperature': agent.tx['temperature'].init(log_alpha)}}


def load_awac(agent, reference):
    actor, critic, target = awac_params_from_torch(reference)
    agent.state = {'actor': actor, 'critic': critic, 'target': target,
                   'opt': {'actor': agent.tx['actor'].init(actor), 'critic': agent.tx['critic'].init(critic)}}


def torch_batch(batch):
    return {k: t(v) for k, v in batch.items()}


def max_difference(left, right):
    return max(float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
               for a, b in zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)))


def agreement(left, right, tolerance=1e-5):
    """Max |difference| and the fraction of elements differing by more than `tolerance`.

    Adam's first steps move each parameter by about lr * sign(gradient). Where a
    gradient element is at float32 round-off level (cancellation, dead ReLU plus
    L2), its sign can differ between frameworks, giving an isolated ~2*lr change.
    Gradient agreement itself is checked separately and tightly via Adam moments.
    """
    pairs = list(zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)))
    worst = max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in pairs)
    off = sum(int((np.abs(np.asarray(a) - np.asarray(b)) > tolerance).sum()) for a, b in pairs)
    total = sum(np.asarray(a).size for a, _ in pairs)
    return {'max_abs': worst, 'fraction_above_1e-5': off / total, 'elements': total}


def adam_first_moments(optimizer, parameters):
    """torch Adam exp_avg in module-parameter order (= (1-b1) * grad after step 1)."""
    return [optimizer.state[p]['exp_avg'].detach().cpu().numpy() for p in parameters]


def optax_mu(opt_state):
    for leaf in jax.tree_util.tree_leaves(opt_state, is_leaf=lambda x: hasattr(x, 'mu')):
        if hasattr(leaf, 'mu'):
            return leaf.mu
    raise AssertionError('No Adam state found')


class QueuedNoise:
    """Replays prescribed standard-normal draws inside the PyTorch reference."""

    def __init__(self, draws):
        self.draws = list(draws)

    def standard_normal(self, shape, dtype, device):
        value = self.draws.pop(0)
        assert tuple(value.shape) == tuple(shape), (value.shape, shape)
        return value.to(device=device, dtype=dtype)

    def normal(self, mean, std, *args, **kwargs):
        return mean + std * self.standard_normal(mean.shape, mean.dtype, mean.device)


class JaxLearnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.replay, cls.demos, cls.normalizer = fixture()

    # ----------------------------------------------------------- RLPD
    def rlpd_pair(self, rounds):
        config = copy.deepcopy(CONFIG)
        config['methods']['rlpd']['schedule']['critic_rounds_per_trigger'] = rounds
        config['methods']['rlpd']['schedule']['actor_every_critic_rounds'] = rounds
        seed_all(11, config)
        reference = build_reference(config, 'rlpd', DEVICE)
        agent = build_agent(config, 'rlpd', DEVICE)
        load_rlpd(agent, reference)
        return config, reference, agent

    def run_rlpd_parity(self, rounds):
        config, reference, agent = self.rlpd_pair(rounds)
        np.random.seed(5)
        packed = agent.draw(self.replay, self.demos, self.normalizer, rounds)
        batch, action_dim = agent.unpack(packed), agent.action_dim
        width = packed.shape[1]
        rng = np.random.RandomState(9)
        next_noise = rng.standard_normal((rounds, width, action_dim)).astype(np.float32)
        actor_noise = rng.standard_normal((width, action_dim)).astype(np.float32)
        subsets = np.stack([rng.permutation(10) for _ in range(rounds)])
        # Torch: same minibatches, same reparameterisation noise, same target subsets.
        minibatches = iter([({k: v[i] for k, v in torch_batch(batch).items()}, None) for i in range(rounds)])
        reference.draw = lambda *unused: next(minibatches)
        reference.mixed = lambda online, demo: online
        queue = QueuedNoise([torch.as_tensor(n) for n in next_noise] + [torch.as_tensor(actor_noise)])
        permutations = iter([torch.as_tensor(s) for s in subsets])
        with patch('torch.distributions.normal._standard_normal', queue.standard_normal), \
                patch('torch.randperm', lambda n, device=None: next(permutations).to(device)):
            torch_metrics = reference.update(self.replay, self.demos, self.normalizer)
        state, metrics = agent._update_with_noise(agent.state, jnp.asarray(packed), jnp.asarray(next_noise),
                                                  jnp.asarray(subsets[:, :2]), jnp.asarray(actor_noise))
        metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
        actor, critic, target, log_alpha = rlpd_params_from_torch(reference)
        report = {'rounds': rounds, 'lr': config['methods']['rlpd']['optimizer']['critic_lr'],
                  'actor': agreement(state['actor'], actor),
                  'critic': agreement(state['critic'], critic),
                  'target': agreement(state['target'], target),
                  'abs_log_alpha': abs(float(state['log_alpha']) - float(log_alpha)),
                  'metric_relative': {}}
        for key in ('critic_loss', 'actor_loss', 'temperature_loss', 'temperature', 'entropy', 'q_mean', 'target_q_mean'):
            denominator = max(abs(torch_metrics[key]), 1e-6)
            report['metric_relative'][key] = abs(metrics[key] - torch_metrics[key]) / denominator
        self.assertFalse(metrics['nonfinite'])
        return report, reference, state

    def assert_adam_agreement(self, report, names, fraction):
        for name in names:
            self.assertLess(report[name]['max_abs'], 2.05 * report['lr'], name)
            self.assertLess(report[name]['fraction_above_1e-5'], fraction, name)

    def test_01_rlpd_forward_parity(self):
        _, reference, agent = self.rlpd_pair(20)
        rng = np.random.RandomState(3)
        x, a = rng.normal(size=(64, 28)).astype(np.float32), rng.uniform(-1, 1, (64, 4)).astype(np.float32)
        with torch.no_grad():
            torch_q = reference.critic(t(x), t(a)).cpu().numpy()
            torch_subset = reference.critic(t(x), t(a), torch.tensor([7, 2], device=DEVICE)).cpu().numpy()
        jax_q = np.asarray(nets.ensemble_critic(agent.state['critic'], x, a, agent.epsilon))
        jax_subset = np.asarray(nets.ensemble_critic(nets.select_members(agent.state['critic'], jnp.array([7, 2])),
                                                     x, a, agent.epsilon))
        np.testing.assert_allclose(jax_q, torch_q, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(jax_subset, torch_subset, rtol=1e-5, atol=1e-5)
        noise = rng.standard_normal((64, 4)).astype(np.float32)
        queue = QueuedNoise([torch.as_tensor(noise)])
        with torch.no_grad(), patch('torch.distributions.normal._standard_normal', queue.standard_normal):
            torch_action, torch_logp = reference.actor.sample(t(x))
        mean, log_std = agent._moments(agent.state['actor'], x)
        jax_action, jax_logp = nets.tanh_gaussian_sample(mean, log_std, noise)
        np.testing.assert_allclose(np.asarray(jax_action), torch_action.cpu().numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.asarray(jax_logp), torch_logp.cpu().numpy(), rtol=1e-4, atol=1e-4)
        # Saturated inputs keep a finite density and bounded actions.
        extreme = np.full((4, 28), 1000., np.float32)
        mean, log_std = agent._moments(agent.state['actor'], extreme)
        action, logp = nets.tanh_gaussian_sample(mean, log_std, np.zeros((4, 4), np.float32))
        self.assertTrue(np.isfinite(np.asarray(logp)).all())
        self.assertTrue((np.abs(np.asarray(action)) <= 1).all())
        np.testing.assert_allclose(np.asarray(agent._mode(agent.state['actor'], x)),
                                   np.tanh(np.asarray(agent._moments(agent.state['actor'], x)[0])), rtol=1e-6)
        DETAILS['rlpd_forward'] = {'critic_ensemble_and_subset_rtol': 1e-5, 'tanh_logprob_rtol': 1e-4,
                                   'saturated_logprob_finite': True}

    def test_02_rlpd_single_round_gradient_parity(self):
        report, reference, state = self.run_rlpd_parity(1)
        # Adam step 1: exp_avg = (1 - beta1) * gradient. Compare gradients directly.
        torch_mu = adam_first_moments(reference.optimizers['critic'], reference.critic.parameters())
        mu = optax_mu(state['opt']['critic'])
        jax_mu = [np.asarray(x) for x in mu['w'] + mu['b'] + mu['scale'] + mu['offset']]
        scale = max(np.abs(m).max() for m in torch_mu)
        report['critic_grad_max_abs_over_max'] = max(float(np.abs(a - b).max()) for a, b in zip(jax_mu, torch_mu)) / scale
        torch_actor_mu = adam_first_moments(reference.optimizers['actor'], reference.actor.parameters())
        amu = optax_mu(state['opt']['actor'])
        jax_actor_mu = [np.asarray(x) for x in
                        [l for layer in amu['body'] for l in (layer['w'], layer['b'])] +
                        [amu['mean']['w'], amu['mean']['b'], amu['log_std']['w'], amu['log_std']['b']]]
        torch_actor_mu = [m.T if m.ndim == 2 else m for m in torch_actor_mu]
        scale = max(np.abs(m).max() for m in torch_actor_mu)
        report['actor_grad_max_abs_over_max'] = max(float(np.abs(a - b).max())
                                                    for a, b in zip(jax_actor_mu, torch_actor_mu)) / scale
        self.assertLess(report['critic_grad_max_abs_over_max'], 1e-4)
        self.assertLess(report['actor_grad_max_abs_over_max'], 1e-4)
        self.assert_adam_agreement(report, ('actor', 'critic', 'target'), fraction=1e-3)
        for key, value in report['metric_relative'].items():
            self.assertLess(value, 1e-4, key)
        DETAILS['rlpd_single_round'] = report

    def test_03_rlpd_full_g20_trigger_parity(self):
        report, _, _ = self.run_rlpd_parity(20)
        # Twenty sequential Adam steps (lr 3e-4) amplify round-off where gradients are
        # near zero; parameters must still agree to a small fraction of one step.
        self.assert_adam_agreement(report, ('actor', 'critic', 'target'), fraction=1e-2)
        self.assertLess(report['abs_log_alpha'], 1e-6)
        for key, value in report['metric_relative'].items():
            self.assertLess(value, 1e-3, key)
        DETAILS['rlpd_g20_trigger'] = report

    def test_04_rlpd_schedule_layout_and_subsets(self):
        seed_all(21, CONFIG)
        agent = build_agent(CONFIG, 'rlpd', DEVICE)
        np.random.seed(1)
        packed = agent.draw(self.replay, self.demos, self.normalizer, 20)
        self.assertEqual(packed.shape, (20, 256, agent.row_width))
        # Demo-first interleaving (official combine): even rows come from the demo buffer.
        np.random.seed(1)
        online = self.replay.sample(20 * 128, True)
        demo = self.demos.sample(20 * 128, True)
        expected_demo = agent.pack(demo, self.normalizer).reshape(20, 128, -1)
        expected_online = agent.pack(online, self.normalizer).reshape(20, 128, -1)
        np.testing.assert_array_equal(packed[:, 0::2], expected_demo)
        np.testing.assert_array_equal(packed[:, 1::2], expected_online)
        key = jax.random.PRNGKey(0)
        subsets = jax.vmap(lambda k: jax.random.permutation(k, 10)[:2])(jax.random.split(key, 1000))
        subsets = np.asarray(subsets)
        self.assertTrue((subsets[:, 0] != subsets[:, 1]).all())
        counts = np.bincount(subsets.ravel(), minlength=10)
        self.assertLess(counts.max() / counts.min(), 1.35)
        for _ in range(3):
            agent.update(self.replay, self.demos, self.normalizer)
        self.assertEqual(agent.counters, {'critic_updates': 60, 'target_updates': 60, 'actor_updates': 3,
                                          'temperature_updates': 3})
        metrics = agent.last_metrics
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertGreater(metrics['critic_grad_norm'], 0)
        self.assertEqual(expected_counters(CONFIG, 'rlpd', 1000000)['critic_update_rounds'], 19900000)
        DETAILS['rlpd_schedule'] = {'G': 20, 'minibatch': '128 demo + 128 online, demo-first interleave',
                                    'actor_minibatch': 'last critic minibatch',
                                    'target_subset': '2 of 10 without replacement per critic round',
                                    'counters_after_3_triggers': agent.counters}

    # ----------------------------------------------------------- AWAC-r
    def awac_pair(self):
        seed_all(13, CONFIG)
        reference = build_reference(CONFIG, 'awac_r', DEVICE)
        agent = build_agent(CONFIG, 'awac_r', DEVICE)
        load_awac(agent, reference)
        return reference, agent

    def test_05_awac_parity(self):
        reference, agent = self.awac_pair()
        np.random.seed(6)
        packed = agent.draw(self.replay, self.demos, self.normalizer, 1)
        self.assertEqual(packed.shape, (1, 1024, agent.row_width))
        batch = agent.unpack(packed)
        rng = np.random.RandomState(4)
        policy_noise = rng.standard_normal((1024, 4)).astype(np.float32)
        next_noise = rng.standard_normal((1024, 4)).astype(np.float32)
        reference.draw = lambda *unused: ({k: v[0] for k, v in torch_batch(batch).items()}, None)
        reference.mixed = lambda online, demo: online
        queue = QueuedNoise([torch.as_tensor(policy_noise), torch.as_tensor(next_noise)])
        with patch('torch.normal', queue.normal):
            torch_metrics = reference.update(self.replay, self.demos, self.normalizer)
        state, metrics = agent._update_with_noise(agent.state, jnp.asarray(packed), jnp.asarray(policy_noise),
                                                  jnp.asarray(next_noise))
        metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
        actor, critic, target = awac_params_from_torch(reference)
        report = {'lr': CONFIG['methods']['awac_r']['optimizer']['actor_lr'],
                  'actor': agreement(state['actor'], actor), 'critic': agreement(state['critic'], critic),
                  'target': agreement(state['target'], target), 'metric_relative': {}}
        for key in ('critic_loss', 'actor_loss', 'q_mean', 'target_q_mean', 'weight_mean', 'weight_max',
                    'critic_grad_norm', 'actor_grad_norm'):
            report['metric_relative'][key] = abs(metrics[key] - torch_metrics[key]) / max(abs(torch_metrics[key]), 1e-6)
        # Actor Adam moment includes the L2 term (weight decay 1e-4 added to the gradient).
        torch_mu = adam_first_moments(reference.optimizers['actor'], reference.actor.parameters())
        amu = optax_mu(state['opt']['actor'])
        jax_mu = [np.asarray(amu['std_logits'])] + [np.asarray(x) for layer in amu['net'] for x in (layer['w'].T, layer['b'])]
        torch_order = [torch_mu[0]] + torch_mu[1:]
        scale = max(np.abs(m).max() for m in torch_order)
        report['actor_grad_with_l2_max_abs_over_max'] = max(float(np.abs(a - b).max())
                                                            for a, b in zip(jax_mu, torch_order)) / scale
        self.assertFalse(metrics['nonfinite'])
        torch_critic_mu = (adam_first_moments(reference.optimizers['q1'], reference.critic.q1.parameters())
                           + adam_first_moments(reference.optimizers['q2'], reference.critic.q2.parameters()))
        cmu = optax_mu(state['opt']['critic'])
        jax_critic_mu = [np.asarray(x[i]) for i in (0, 1) for layer in cmu for x in (layer['w'].transpose(0, 2, 1), layer['b'])]
        scale = max(np.abs(m).max() for m in torch_critic_mu)
        report['critic_grad_max_abs_over_max'] = max(float(np.abs(a - b).max())
                                                     for a, b in zip(jax_critic_mu, torch_critic_mu)) / scale
        self.assert_adam_agreement(report, ('actor', 'critic', 'target'), fraction=1e-3)
        self.assertLess(report['actor_grad_with_l2_max_abs_over_max'], 1e-4)
        self.assertLess(report['critic_grad_max_abs_over_max'], 1e-4)
        for key, value in report['metric_relative'].items():
            self.assertLess(value, 1e-4, key)
        DETAILS['awac_update'] = report

    def test_06_awac_density_weights_and_layout(self):
        _, agent = self.awac_pair()
        x = np.zeros((3, 28), np.float32)
        mean, log_std = agent._moments(agent.state['actor'], x)
        np.testing.assert_allclose(np.exp(np.asarray(log_std)), np.full((3, 4), np.exp(-3.0)), rtol=1e-6)
        data = np.array([[1., -1., 0., .2]] * 3, np.float32)
        self.assertTrue(np.isfinite(np.asarray(nets.gaussian_log_prob(mean, log_std, data))).all())
        from repro.agents.awac_jax import awac_weights
        advantage = jnp.array([1e6, 0., -1e6])
        np.testing.assert_allclose(np.asarray(awac_weights(advantage, .3)), [3., 0., 0.])
        gradient = jax.grad(lambda a: awac_weights(a, .3).sum())(advantage)
        self.assertTrue((np.asarray(gradient) == 0).all())
        np.random.seed(2)
        packed = agent.draw(self.replay, self.demos, self.normalizer, 1)
        np.random.seed(2)
        online = agent.pack(self.replay.sample(896, True), self.normalizer)
        demo = agent.pack(self.demos.sample(128, True), self.normalizer)
        np.testing.assert_array_equal(packed[0], np.concatenate([online, demo]))
        for _ in range(2):
            agent.update(self.replay, self.demos, self.normalizer)
        self.assertEqual(agent.counters['critic_updates'], 2)
        self.assertEqual(agent.counters['actor_updates'], 2)
        self.assertTrue(all(np.isfinite(v) for v in agent.last_metrics.values()))
        DETAILS['awac_semantics'] = {'state_independent_std_initial': float(np.exp(-3.0)),
                                     'weights_detached': True, 'batch': '896 online + 128 demo, concatenated',
                                     'boundary_action_logprob_finite': True}

    # ------------------------------------------------- resume / failure
    def test_07_checkpoint_resume_exact(self):
        details = {}
        for method in ('rlpd', 'awac_r'):
            seed_all(31, CONFIG)
            agent = build_agent(CONFIG, method, DEVICE)
            agent.update(self.replay, self.demos, self.normalizer)
            agent.act_batch(np.zeros((32, 28)), stochastic=True)
            saved = copy.deepcopy(agent.checkpoint_state())
            state = rng_state()
            agent.update(self.replay, self.demos, self.normalizer)
            wanted_actions = agent.act_batch(np.ones((32, 28)) * .1, stochastic=True)
            wanted = agent.checkpoint_state()
            after = rng_state()
            restored = build_agent(CONFIG, method, DEVICE)
            restored.restore(saved)
            restore_rng(state)
            restored.update(self.replay, self.demos, self.normalizer)
            actions = restored.act_batch(np.ones((32, 28)) * .1, stochastic=True)
            got = restored.checkpoint_state()
            np.testing.assert_array_equal(actions, wanted_actions)
            for a, b in zip(wanted['state_leaves'], got['state_leaves']):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(wanted['key'], got['key'])
            self.assertEqual(wanted['counters'], got['counters'])
            self.assertEqual(wanted['last_metrics'], got['last_metrics'])
            self.assertEqual(json.dumps(wanted['last_sampling']), json.dumps(got['last_sampling']))
            np.testing.assert_array_equal(after['numpy'][1], rng_state()['numpy'][1])
            details[method] = {'bitwise_parameters_optimizer_prng_after_resume': True,
                               'state_leaves': len(got['state_leaves'])}
        DETAILS['learner_resume'] = details

    def test_08_nonfinite_update_stops_the_run(self):
        seed_all(41, CONFIG)
        agent = build_agent(CONFIG, 'rlpd', DEVICE)
        agent.state['critic']['w'][0] = agent.state['critic']['w'][0].at[0, 0, 0].set(jnp.nan)
        agent.update(self.replay, self.demos, self.normalizer)
        with self.assertRaises(FloatingPointError):
            agent.last_metrics
        with self.assertRaises(FloatingPointError):
            agent.checkpoint_state()
        DETAILS['nonfinite_policy'] = 'raises at the next metrics read / checkpoint (<= one logging window)'

    def test_09_no_torch_cuda_context(self):
        # Run in a fresh interpreter: a JAX worker must never initialise torch CUDA.
        import subprocess
        import sys
        code = ('import torch\nfrom repro.config import load_config\nfrom repro.runtime import seed_all\n'
                'from repro.agents import build_agent\nfrom repro.test_jax_learners import fixture\n'
                'c=load_config("configs/fetchpush.yaml");seed_all(1,c)\nr,d,n=fixture(2048,256)\n'
                'for m in ("rlpd","awac_r"):\n a=build_agent(c,m,"cuda:0");a.update(r,d,n);a.last_metrics\n'
                'print("TORCH_CUDA_INITIALIZED", torch.cuda.is_initialized())')
        output = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout
        self.assertIn('TORCH_CUDA_INITIALIZED False', output)
        DETAILS['jax_worker_torch_cuda_initialized'] = False


@unittest.skipIf(os.environ.get('SPRED_SKIP_RUNNER_TESTS') == '1', 'real-environment runner tests skipped')
class JaxRunnerResumeTests(unittest.TestCase):
    """Real FetchPush, real 32-lane collector, GPU learner; tracking replaced by a local journal."""

    def run_split(self, method, budget, pause):
        from repro.checkpoint import load_checkpoint
        from repro.parallel_train import run as parallel_run

        class LocalLogger:
            def __init__(self, directory, config, method, stage, seed, metadata, resume_id=None, event=0):
                self.directory = Path(directory)
                self.event = event
                self.run = self
                self.id = self.url = 'local-test'

            def log(self, values):
                append_json(self.directory / 'metrics.jsonl', {'event': self.event, **values})
                self.event += 1

            def publish(self, *unused):
                pass

            def finish(self, *unused, **kwargs):
                pass
        with tempfile.TemporaryDirectory(prefix='jax-runner-') as temporary:
            root = Path(temporary)
            config = copy.deepcopy(CONFIG)
            config['stages']['interface']['max_env_steps'] = budget
            config_path = root / 'config.yaml'
            config_path.write_text(yaml.safe_dump(config))
            hardware = {'physical_gpu_uuid': os.environ.get('SPRED_GPU_UUID'), 'test': 'jax-runner'}
            started = time.monotonic()
            with patch('repro.parallel_train.gpu_manifest', return_value=hardware), \
                    patch('repro.parallel_train.RunLogger', LocalLogger):
                parallel_run(config, config_path, method, 'interface', 1000, root / 'full')
                full_seconds = time.monotonic() - started
                parallel_run(config, config_path, method, 'interface', 1000, root / 'split', stop_after=pause)
                parallel_run(config, config_path, method, 'interface', 1000, root / 'split',
                             resume=root / 'split/checkpoints/latest.pt')
            a = load_checkpoint(root / 'full/checkpoints/final.pt')
            b = load_checkpoint(root / 'split/checkpoints/final.pt')
            for key in ('normalizer', 'replay', 'rng', 'environments', 'evaluation_environment', 'collector'):
                self.assertTrue(self._same(a[key], b[key]), key)
            for x, y in zip(a['agent']['state_leaves'], b['agent']['state_leaves']):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(a['agent']['key'], b['agent']['key'])
            self.assertEqual(a['agent']['counters'], b['agent']['counters'])
            result = json.loads((root / 'split/run.json').read_text())
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['physical_training_interactions'], budget)
            self.assertEqual(result['counters']['critic_updates'],
                             expected_counters(config, method, budget)['critic_update_rounds'])
            evaluations = [json.loads(line) for line in (root / 'full/evaluation.jsonl').read_text().splitlines()]
            self.assertEqual(len(evaluations) % 25, 0)
            return {'budget': budget, 'pause': pause, 'continuous_seconds': full_seconds,
                    'counters': result['counters'], 'bitwise_equal_after_resume': True}

    def _same(self, left, right):
        try:
            from repro.test_s2 import assert_tree_equal
            assert_tree_equal(self, left, right)
            return True
        except AssertionError:
            return False

    # The pause must be a collector-batch boundary that the continuous run also has
    # (a SIGINT pause always is). A controlled stop inside a 32-lane batch changes the
    # lane partition and therefore which policy version acts for some lanes.
    # AWAC-r: batches restart at the first update (1000); 1000 + 32*25 = 1800.
    # RLPD: no 50-step-aligned batch end after 5001 before the 10k checkpoint boundary.
    def test_10_rlpd_runner_pause_resume(self):
        DETAILS['runner_rlpd'] = self.run_split('rlpd', 10500, 10000)

    def test_11_awac_runner_pause_resume(self):
        DETAILS['runner_awac_r'] = self.run_split('awac_r', 2500, 1800)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out')
    args = parser.parse_args()
    suite = unittest.TestSuite()
    for case in (JaxLearnerTests, JaxRunnerResumeTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {'status': 'PASS' if result.wasSuccessful() else 'FAIL', 'tests': result.testsRun,
              'failures': len(result.failures), 'errors': len(result.errors), 'skipped': len(result.skipped),
              'elapsed_seconds': time.monotonic() - started, 'jax': jax.__version__,
              'device': str(jax.devices()[0]), 'details': DETAILS}
    print(json.dumps(DETAILS, indent=1, default=str))
    if args.out:
        write_json(args.out, json.loads(json.dumps(report, default=str)))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
