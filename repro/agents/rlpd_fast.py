"""Faster RLPD update with the same algorithm as rlpd.RLPDAgent.

Enabled only when SPRED_RLPD_FAST=1 (see agents/__init__.py). The default path is unchanged.

What changes (speed only):
  1. All G minibatches are drawn up front, in the original alternating online/demo NumPy order,
     then normalised and copied to the GPU once.
  2. No host/device synchronisation inside the G loop: finite checks are accumulated on the GPU
     and read once per update() call; torch.distributions argument validation (one sync per
     check) is switched off inside update(); diagnostics stay on the GPU until last_metrics is read.
  3. Polyak averaging uses torch._foreach ops with the same float32 operations, so target
     networks stay bitwise identical.
  4. Optional, NOT bitwise identical: SPRED_RLPD_FUSED_ADAM=1 builds Adam with fused=True.

What does not change: G, batch sizes, 50:50 mixing, critic count, target subset, losses,
learning rates, temperature update, the NumPy and torch RNG consumption order.

Behavioural difference on failure only: the original raises before the optimizer step that
would apply a non-finite gradient; this version raises at the end of the same update() call.
Either way training aborts and no checkpoint is written (parallel_train failure path).
"""
import numpy as np
import torch

from .common import tensor_batch
from .fast_common import LazyMetrics, fuse_adam, no_distribution_validation, polyak, q_tensors, step, trace
from .rlpd import RLPDAgent


MIX_KEYS = ('state', 'action', 'reward', 'next_state', 'goal', 'terminated')


class FastRLPDAgent(LazyMetrics, RLPDAgent):
    def __init__(self, config, method, device):
        super().__init__(config, method, device)
        self.fused_adam = fuse_adam(self, 'SPRED_RLPD_FUSED_ADAM')
        print('RLPD fast path enabled (fused_adam={})'.format(self.fused_adam), flush=True)

    def _prepare_batches(self, replay, demos, normalizer):
        c = self.p['sampling']
        if demos is None:
            raise ValueError('Demo method requires the fixed buffer')
        if c['online'] != c['demo']:
            raise ValueError('Fast RLPD path assumes symmetric 50:50 batches')
        mixed, traces = [], []
        for _ in range(self.p['schedule']['critic_rounds_per_trigger']):
            # Same call order as the original draw(): online then demo, once per round.
            online = replay.sample(c['online'], c['replacement'])
            demo = demos.sample(c['demo'], c['replacement'])
            traces.append(trace(online, demo))
            # Same interleaving as Agent.mixed(): demo row, online row, demo row, ...
            mixed.append({k: np.stack([demo[k], online[k]], axis=1).reshape((-1,) + online[k].shape[1:])
                          for k in MIX_KEYS})
        joined = {k: np.concatenate([m[k] for m in mixed], axis=0) for k in MIX_KEYS}
        tensors = tensor_batch(joined, normalizer, self.device)  # row-wise, so identical values
        width = c['online'] + c['demo']
        return [({k: v[i * width:(i + 1) * width] for k, v in tensors.items()}, t)
                for i, t in enumerate(traces)]

    def update(self, replay, demos, normalizer):
        with no_distribution_validation():
            return self._update(replay, demos, normalizer)

    def _update(self, replay, demos, normalizer):
        p = self.p
        batches = self._prepare_batches(replay, demos, normalizer)
        critic_params = list(self.critic.parameters())
        target_params = list(self.critic_target.parameters())
        tau = p['target']['tau']
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        for batch, t in batches:
            self.last_sampling = t
            with torch.no_grad():
                action, log_prob = self.actor.sample(batch['next_state'])
                indices = torch.randperm(p['network']['num_critics'], device=self.device)[:p['target']['subset_size']]
                next_q = self.critic_target(batch['next_state'], action, indices).min(0).values
                if p['target']['entropy_backup']:
                    next_q -= self.log_alpha.exp() * log_prob
                target = p['target']['reward_scale'] * batch['reward'] + p['target']['gamma'] * batch['mask'] * next_q
            current = self.critic(batch['state'], batch['action'])
            critic_loss = (current - target.unsqueeze(0)).square().mean()
            critic_norm = step(critic_loss, [self.optimizers['critic']], critic_params)
            finite &= torch.isfinite(critic_loss) & torch.isfinite(critic_norm)
            polyak(critic_params, target_params, tau)
            self.counters['critic_updates'] += 1
            self.counters['target_updates'] += 1
        for prm in critic_params:
            prm.requires_grad_(False)
        try:
            action, log_prob = self.actor.sample(batch['state'])
            q = self.critic(batch['state'], action).mean(0)
            actor_loss = (self.log_alpha.exp().detach() * log_prob - q).mean()
            entropy = -log_prob.detach().mean()
            actor_norm = step(actor_loss, [self.optimizers['actor']], list(self.actor.parameters()))
            finite &= torch.isfinite(actor_loss) & torch.isfinite(actor_norm)
        finally:
            for prm in critic_params:
                prm.requires_grad_(True)
        temperature_loss = self.log_alpha.exp() * (entropy - p['loss']['target_entropy'])
        temperature_norm = step(temperature_loss, [self.optimizers['temperature']], [self.log_alpha])
        finite &= torch.isfinite(temperature_loss) & torch.isfinite(temperature_norm)
        self.counters['actor_updates'] += 1
        self.counters['temperature_updates'] += 1
        q_names, q_values = q_tensors(current, target)
        self._set_pending(
            ['critic_loss', 'actor_loss', 'temperature_loss', 'temperature', 'entropy',
             'critic_grad_norm', 'actor_grad_norm', 'temperature_grad_norm'] + q_names,
            [critic_loss, actor_loss, temperature_loss, self.log_alpha.exp(), entropy,
             critic_norm, actor_norm, temperature_norm] + q_values)
        # The single host synchronisation of this update() call.
        if not bool(finite.item()):
            raise FloatingPointError('Nonfinite loss or gradient in RLPD update')
        return None
