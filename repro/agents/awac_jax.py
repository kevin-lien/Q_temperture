"""AWAC-r in JAX: the RLKit AWAC update (rail-berkeley/rlkit ac45a9d) with the
S1 protocol of zero pretraining and persistent demo resampling.

One jitted call per environment step computes, from the PRE-update parameters:
  critic: sum over the twin Qs of the batch-mean TD error, target from
          min twin target Q at a' ~ pi(s') (no entropy term);
  actor:  -mean(w * log pi(a_data|s)), w = softmax(A/beta) * N (stop-gradient),
          A = min_i Q_i(s, a_data) - min_i Q_i(s, a~pi(s));
then applies the critic and actor Adam steps and the Polyak target update.

torch.optim.Adam(weight_decay=wd) adds wd*param to the gradient before the
moment estimates (L2, not AdamW); optax.add_decayed_weights before optax.adam
is the identical transformation.
"""
import jax
import jax.numpy as jnp
import optax

from . import jax_nets as nets
from .jax_base import JaxAgent


def adam_l2(c, role):
    chain = [optax.adam(c[role + '_lr'], b1=c['adam_betas'][0], b2=c['adam_betas'][1], eps=c['adam_epsilon'])]
    decay = c[role + '_weight_decay']
    if decay:
        chain.insert(0, optax.add_decayed_weights(decay))
    return optax.chain(*chain)


def awac_weights(advantage, beta):
    return jax.lax.stop_gradient(jax.nn.softmax(advantage / beta) * advantage.size)


class AWACJaxAgent(JaxAgent):
    def __init__(self, config, method, device):
        super().__init__(config, method, device)
        n, o, s = self.p['network'], self.p['optimizer'], self.p['schedule']
        if s['actor_every_critic_rounds'] != 1 or s['target_every'] != 'critic_update':
            raise ValueError('AWAC-r updates critic, actor and target together in every round')
        # k rounds per trigger: 1 per env step (fetchpush.yaml) or 2 per episode (paper loop).
        self.rounds = s['critic_rounds_per_trigger']
        self.log_std_range = (n['log_std_min'], n['log_std_max'])
        self.tx = {'actor': adam_l2(o, 'actor'), 'critic': adam_l2(o, 'critic')}
        self.key, k_actor, k_critic = jax.random.split(self.key, 3)
        actor = nets.init_awac_policy(k_actor, self.input_dim, n['actor_hidden_dims'], self.action_dim,
                                      n['actor_output_weight_uniform_half_width'], n['std_logits_initial_value'])
        critic = nets.init_twin_rlkit_critic(k_critic, self.input_dim + self.action_dim, n['critic_hidden_dims'],
                                             n['critic_output_weight_uniform_half_width'])
        self.state = {'actor': actor, 'critic': critic, 'target': jax.tree_util.tree_map(jnp.array, critic),
                      'opt': {'actor': self.tx['actor'].init(actor), 'critic': self.tx['critic'].init(critic)}}
        self._update = jax.jit(self._update_from_key, donate_argnums=0)
        self._update_with_noise = jax.jit(self.update_with_noise)
        self._policy_mode = jax.jit(self._mode)
        self._policy_sample = jax.jit(self._sample)

    def _moments(self, actor, x):
        return nets.awac_policy_moments(actor, x, *self.log_std_range)

    def _mode(self, actor, x):
        return self._moments(actor, x)[0]

    def _sample(self, actor, x, key):
        mean, log_std = self._moments(actor, x)
        return mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)

    def update_with_noise(self, state, packed, policy_noise, next_noise):
        """Deterministic core: packed (1,B,W); noises (B,A) for a~pi(s) and a'~pi(s')."""
        return self._round(state, packed[0], policy_noise, next_noise)

    def _round(self, state, row, policy_noise, next_noise):
        """One full AWAC update (critic, actor, target) on one packed minibatch (B,W)."""
        batch = self.unpack(row)
        p, loss = self.p['target'], self.p['loss']
        mean, log_std = self._moments(state['actor'], batch['state'])
        sampled = mean + jnp.exp(log_std) * policy_noise
        next_mean, next_log_std = self._moments(state['actor'], batch['next_state'])
        next_action = next_mean + jnp.exp(next_log_std) * next_noise
        target_q = nets.twin_critic(state['target'], batch['next_state'], next_action).min(0)
        target = jax.lax.stop_gradient(p['reward_scale'] * batch['reward'] + p['gamma'] * batch['mask'] * target_q)

        def critic_loss_fn(critic):
            current = nets.twin_critic(critic, batch['state'], batch['action'])
            return jnp.square(current - target[None]).mean(1).sum(), current
        (critic_loss, current), c_grads = jax.value_and_grad(critic_loss_fn, has_aux=True)(state['critic'])
        policy_q = nets.twin_critic(state['critic'], batch['state'], sampled).min(0)
        advantage = jax.lax.stop_gradient(current.min(0) - policy_q)
        weights = awac_weights(advantage, loss['beta'])

        def actor_loss_fn(actor):
            m, ls = self._moments(actor, batch['state'])
            return -(weights * nets.gaussian_log_prob(m, ls, batch['action'])).mean() * loss['awr_weight']
        actor_loss, a_grads = jax.value_and_grad(actor_loss_fn)(state['actor'])
        c_updates, c_opt = self.tx['critic'].update(c_grads, state['opt']['critic'], state['critic'])
        critic = optax.apply_updates(state['critic'], c_updates)
        a_updates, a_opt = self.tx['actor'].update(a_grads, state['opt']['actor'], state['actor'])
        actor = optax.apply_updates(state['actor'], a_updates)
        state = {'actor': actor, 'critic': critic, 'target': nets.polyak(critic, state['target'], p['tau']),
                 'opt': {'actor': a_opt, 'critic': c_opt}}
        c_norm, a_norm = nets.global_norm(c_grads), nets.global_norm(a_grads)
        metrics = {'critic_loss': critic_loss, 'actor_loss': actor_loss, 'critic_grad_norm': c_norm,
                   'actor_grad_norm': a_norm, **nets.q_statistics('q', current),
                   **nets.q_statistics('target_q', target), 'weight_mean': weights.mean(),
                   'weight_max': weights.max(),
                   'nonfinite': ~(jnp.isfinite(critic_loss) & jnp.isfinite(actor_loss)
                                  & jnp.isfinite(c_norm) & jnp.isfinite(a_norm))}
        return state, metrics

    def _noise(self, key, rows):
        k_policy, k_next = jax.random.split(key)
        shape = (rows, self.action_dim)
        return jax.random.normal(k_policy, shape), jax.random.normal(k_next, shape)

    def _update_from_key(self, state, packed, key):
        """packed (k,B,W): k sequential full updates. k=1 is bit-identical to the
        one-update-per-trigger version (same key use)."""
        rounds, rows = packed.shape[0], packed.shape[1]
        if rounds == 1:
            return self.update_with_noise(state, packed, *self._noise(key, rows))

        def body(carry, xs):
            row, round_key = xs
            carry, info = self._round(carry, row, *self._noise(round_key, rows))
            return carry, info
        state, infos = jax.lax.scan(body, state, (packed, jax.random.split(key, rounds)))
        metrics = {k: v[-1] for k, v in infos.items() if k != 'nonfinite'}
        metrics['nonfinite'] = infos['nonfinite'].any()
        return state, metrics

    def update(self, replay, demos, normalizer, train_env_steps=0):
        packed = self.draw(replay, demos, normalizer, self.rounds)
        self.key, key = jax.random.split(self.key)
        self.state, metrics = self._update(self.state, packed, key)
        self._record(metrics)
        for name in ('critic_updates', 'actor_updates', 'target_updates'):
            self.counters[name] += self.rounds
        return None
