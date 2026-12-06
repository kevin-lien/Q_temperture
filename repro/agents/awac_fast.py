"""Faster AWAC-r update with the same algorithm as awac.AWACAgent.

Enabled only when SPRED_AWAC_FAST=1 (see agents/__init__.py). The default path is unchanged.

Speed-only changes: online and demo rows are normalised and copied to the GPU in one go;
torch.distributions validation (a GPU sync per check) is off inside update(); finite checks
and diagnostics stay on the GPU (one host read per update); Polyak uses foreach ops with the
same float32 operations. Optional, NOT bitwise identical: SPRED_AWAC_FUSED_ADAM=1.

Sampling order, batch sizes, losses, weights, optimizer order and RNG use are unchanged.
On a non-finite loss the error is raised at the end of update() instead of before the step.
"""
import numpy as np
import torch

from .awac import AWACAgent, awac_weights
from .common import tensor_batch
from .fast_common import LazyMetrics, fuse_adam, no_distribution_validation, polyak, q_tensors, step, trace


MIX_KEYS = ('state', 'action', 'reward', 'next_state', 'goal', 'terminated')


class FastAWACAgent(LazyMetrics, AWACAgent):
    def __init__(self, config, method, device):
        super().__init__(config, method, device)
        self.fused_adam = fuse_adam(self, 'SPRED_AWAC_FUSED_ADAM')
        print('AWAC-r fast path enabled (fused_adam={})'.format(self.fused_adam), flush=True)

    def _batch(self, replay, demos, normalizer):
        c = self.p['sampling']
        if demos is None or not c['demo']:
            raise ValueError('AWAC-r fast path expects persistent demo resampling')
        online = replay.sample(c['online'], c['replacement'])
        demo = demos.sample(c['demo'], c['replacement'])
        self.last_sampling = trace(online, demo)
        if c['online'] == c['demo']:
            joined = {k: np.stack([demo[k], online[k]], axis=1).reshape((-1,) + online[k].shape[1:])
                      for k in MIX_KEYS}
        else:  # Agent.mixed(): online rows first, then demo rows
            joined = {k: np.concatenate([online[k], demo[k]], axis=0) for k in MIX_KEYS}
        return tensor_batch(joined, normalizer, self.device)

    def update(self, replay, demos, normalizer):
        with no_distribution_validation():
            return self._update(replay, demos, normalizer)

    def _update(self, replay, demos, normalizer):
        batch = self._batch(replay, demos, normalizer)
        dist = self.actor(batch['state'])
        with torch.no_grad():
            sampled = dist.sample()
            next_action = self.actor(batch['next_state']).sample()
            target_q = self.critic_target(batch['next_state'], next_action).min(0).values
            target = self.p['target']['reward_scale'] * batch['reward'] + self.p['target']['gamma'] * batch['mask'] * target_q
        current = self.critic(batch['state'], batch['action'])
        critic_loss = (current - target.unsqueeze(0)).square().mean(1).sum()
        with torch.no_grad():
            advantage = current.detach().min(0).values - self.critic(batch['state'], sampled).min(0).values
            weights = awac_weights(advantage, self.p['loss']['beta'])
        actor_loss = -(weights * dist.log_prob(batch['action'])).mean() * self.p['loss']['awr_weight']
        critic_norm = step(critic_loss, [self.optimizers['q1'], self.optimizers['q2']], list(self.critic.parameters()))
        actor_norm = step(actor_loss, [self.optimizers['actor']], list(self.actor.parameters()))
        polyak(list(self.critic.parameters()), list(self.critic_target.parameters()), self.p['target']['tau'])
        for k in ('critic_updates', 'actor_updates', 'target_updates'):
            self.counters[k] += 1
        finite = (torch.isfinite(critic_loss) & torch.isfinite(critic_norm)
                  & torch.isfinite(actor_loss) & torch.isfinite(actor_norm))
        q_names, q_values = q_tensors(current, target)
        self._set_pending(['critic_loss', 'actor_loss', 'critic_grad_norm', 'actor_grad_norm']
                          + q_names + ['weight_mean', 'weight_max'],
                          [critic_loss, actor_loss, critic_norm, actor_norm]
                          + q_values + [weights.mean(), weights.max()])
        if not bool(finite.item()):
            raise FloatingPointError('Nonfinite loss or gradient in AWAC-r update')
        return None
