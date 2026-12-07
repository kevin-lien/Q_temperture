"""RLPD in JAX, following the pinned official learner (ikostrikov/rlpd c90fd4b).

One jitted call per update trigger performs, in the official order:
  G x [sample a' ~ pi(s'), pick a random 2-of-10 target subset (no replacement),
       min over the subset, TD target without entropy backup, ensemble MSE,
       Adam step, Polyak target update]
  -> actor step on the LAST critic minibatch (alpha * log pi - mean_ensemble Q)
  -> temperature step (log alpha, target entropy).
Hyper-parameters come from configs/fetchpush.yaml (methods.rlpd); nothing is
hard-coded here. Network layout and stable tanh log-density match the
PyTorch reference in agents/reference_torch/rlpd.py, which the parity tests use.
"""
import math
from functools import partial

import jax
import jax.numpy as jnp
import optax

from . import jax_nets as nets
from .jax_base import JaxAgent


def adam(c, role):
    return optax.adam(c[role + '_lr'], b1=c['adam_betas'][0], b2=c['adam_betas'][1], eps=c['adam_epsilon'])


class RLPDJaxAgent(JaxAgent):
    def __init__(self, config, method, device):
        super().__init__(config, method, device)
        n, o = self.p['network'], self.p['optimizer']
        if o['actor_weight_decay'] or o['critic_weight_decay']:
            raise ValueError('RLPD candidate uses plain Adam (no weight decay)')
        self.rounds = self.p['schedule']['critic_rounds_per_trigger']
        self.members, self.subset = n['num_critics'], self.p['target']['subset_size']
        self.epsilon = n['layer_norm_epsilon']
        self.log_std_range = (n['log_std_min'], n['log_std_max'])
        self.tx = {'actor': adam(o, 'actor'), 'critic': adam(o, 'critic'),
                   'temperature': adam(o, 'temperature')}
        self.key, k_actor, k_critic = jax.random.split(self.key, 3)
        actor = nets.init_tanh_gaussian(k_actor, self.input_dim, n['actor_hidden_dims'], self.action_dim)
        critic = nets.init_ensemble_critic(k_critic, self.members, self.input_dim + self.action_dim,
                                           n['critic_hidden_dims'], n['layer_norm_initial_scale'],
                                           n['layer_norm_initial_bias'])
        log_alpha = jnp.asarray(math.log(self.p['loss']['initial_entropy_temperature']), jnp.float32)
        self.state = {'actor': actor, 'critic': critic,
                      'target': jax.tree_util.tree_map(jnp.array, critic), 'log_alpha': log_alpha,
                      'opt': {'actor': self.tx['actor'].init(actor), 'critic': self.tx['critic'].init(critic),
                              'temperature': self.tx['temperature'].init(log_alpha)}}
        self._update = jax.jit(self._update_from_key, donate_argnums=0)
        self._update_with_noise = jax.jit(self.update_with_noise)
        self._policy_mode = jax.jit(self._mode)
        self._policy_sample = jax.jit(self._sample)

    # ---------------------------------------------------------------- policy
    def _moments(self, actor, x):
        return nets.tanh_gaussian_moments(actor, x, *self.log_std_range)

    def _mode(self, actor, x):
        mean, _ = self._moments(actor, x)
        return jnp.tanh(mean)

    def _sample(self, actor, x, key):
        mean, log_std = self._moments(actor, x)
        return nets.tanh_gaussian_sample(mean, log_std, jax.random.normal(key, mean.shape))[0]

    # ---------------------------------------------------------------- update
    def _critic_round(self, state, batch, next_noise, subset):
        p = self.p['target']
        mean, log_std = self._moments(state['actor'], batch['next_state'])
        next_action, _ = nets.tanh_gaussian_sample(mean, log_std, next_noise)
        target_params = nets.select_members(state['target'], subset)
        next_q = nets.ensemble_critic(target_params, batch['next_state'], next_action, self.epsilon).min(0)
        if p['entropy_backup']:
            raise ValueError('Entropy backup is not part of the selected RLPD candidate')
        target = p['reward_scale'] * batch['reward'] + p['gamma'] * batch['mask'] * next_q
        target = jax.lax.stop_gradient(target)

        def loss_fn(critic):
            current = nets.ensemble_critic(critic, batch['state'], batch['action'], self.epsilon)
            return jnp.square(current - target[None]).mean(), current
        (loss, current), grads = jax.value_and_grad(loss_fn, has_aux=True)(state['critic'])
        updates, opt = self.tx['critic'].update(grads, state['opt']['critic'], state['critic'])
        critic = optax.apply_updates(state['critic'], updates)
        state = {**state, 'critic': critic, 'target': nets.polyak(critic, state['target'], p['tau']),
                 'opt': {**state['opt'], 'critic': opt}}
        norm = nets.global_norm(grads)
        info = {'critic_loss': loss, 'critic_grad_norm': norm,
                **nets.q_statistics('q', current), **nets.q_statistics('target_q', target),
                'nonfinite': ~(jnp.isfinite(loss) & jnp.isfinite(norm))}
        return state, info

    def update_with_noise(self, state, packed, next_noise, subsets, actor_noise):
        """Deterministic core: packed (G,B,W); next_noise (G,B,A); subsets (G,k); actor_noise (B,A)."""
        batches = self.unpack(packed)

        def body(carry, xs):
            batch, noise, subset = xs
            carry, info = self._critic_round(carry, batch, noise, subset)
            return carry, info
        state, infos = jax.lax.scan(body, state, (batches, next_noise, subsets))
        last = jax.tree_util.tree_map(lambda leaf: leaf[-1], batches)
        alpha = jnp.exp(state['log_alpha'])

        def actor_loss_fn(actor):
            mean, log_std = self._moments(actor, last['state'])
            action, log_prob = nets.tanh_gaussian_sample(mean, log_std, actor_noise)
            q = nets.ensemble_critic(state['critic'], last['state'], action, self.epsilon).mean(0)
            return (alpha * log_prob - q).mean(), log_prob
        (actor_loss, log_prob), grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(state['actor'])
        updates, actor_opt = self.tx['actor'].update(grads, state['opt']['actor'], state['actor'])
        actor = optax.apply_updates(state['actor'], updates)
        actor_norm = nets.global_norm(grads)
        entropy = -log_prob.mean()

        target_entropy = self.p['loss']['target_entropy']

        def temperature_loss_fn(log_alpha):
            return jnp.exp(log_alpha) * (entropy - target_entropy)
        temperature_loss, t_grad = jax.value_and_grad(temperature_loss_fn)(state['log_alpha'])
        t_updates, t_opt = self.tx['temperature'].update(t_grad, state['opt']['temperature'], state['log_alpha'])
        log_alpha = optax.apply_updates(state['log_alpha'], t_updates)
        state = {**state, 'actor': actor, 'log_alpha': log_alpha,
                 'opt': {**state['opt'], 'actor': actor_opt, 'temperature': t_opt}}
        metrics = {k: v[-1] for k, v in infos.items() if k != 'nonfinite'}
        metrics.update(actor_loss=actor_loss, temperature_loss=temperature_loss,
                       temperature=jnp.exp(log_alpha), entropy=entropy, actor_grad_norm=actor_norm,
                       temperature_grad_norm=jnp.abs(t_grad))
        metrics['nonfinite'] = (infos['nonfinite'].any() | ~jnp.isfinite(actor_loss) | ~jnp.isfinite(actor_norm)
                                | ~jnp.isfinite(temperature_loss) | ~jnp.isfinite(t_grad))
        return state, metrics

    def _update_from_key(self, state, packed, key):
        rounds, batch = packed.shape[0], packed.shape[1]
        k_next, k_subset, k_actor = jax.random.split(key, 3)
        next_noise = jax.random.normal(k_next, (rounds, batch, self.action_dim))
        subsets = jax.vmap(lambda k: jax.random.permutation(k, self.members)[:self.subset])(
            jax.random.split(k_subset, rounds))
        actor_noise = jax.random.normal(k_actor, (batch, self.action_dim))
        return self.update_with_noise(state, packed, next_noise, subsets, actor_noise)

    def update(self, replay, demos, normalizer, train_env_steps=0):
        packed = self.draw(replay, demos, normalizer, self.rounds)
        self.key, key = jax.random.split(self.key)
        self.state, metrics = self._update(self.state, packed, key)
        self._record(metrics)
        self.counters['critic_updates'] += self.rounds
        self.counters['target_updates'] += self.rounds
        self.counters['actor_updates'] += 1
        self.counters['temperature_updates'] += 1
        return None
