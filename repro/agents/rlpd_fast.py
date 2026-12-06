"""Faster RLPD update with the same algorithm as rlpd.RLPDAgent.

Enabled only when SPRED_RLPD_FAST=1 (see agents/__init__.py). The default path is unchanged.

What changes (speed only):
  1. All G minibatches are drawn up front, in the original alternating online/demo NumPy order,
     then normalised and copied to the GPU once.
  2. No host/device synchronisation inside the G loop. Finite checks are accumulated on the GPU
     and read once per update() call. Diagnostics stay on the GPU until someone reads
     last_metrics (the progress reporter does this at most once per collector tick).
  3. Polyak averaging uses torch._foreach ops in the same order of float32 operations
     (scale source, scale target, add), so target networks stay bitwise identical.
  4. Optional, NOT bitwise identical: SPRED_RLPD_FUSED_ADAM=1 builds Adam with fused=True.

What does not change: G, batch sizes, 50:50 mixing, critic count, target subset, losses,
learning rates, temperature update, the NumPy and torch RNG consumption order.

Behavioural difference on failure only: the original raises before the optimizer step that
would apply a non-finite gradient; this version raises at the end of the same update() call.
Either way training aborts and no checkpoint is written (parallel_train failure path).
"""
import hashlib
import os

import numpy as np
import torch

from .common import tensor_batch
from .rlpd import RLPDAgent


MIX_KEYS = ('state', 'action', 'reward', 'next_state', 'goal', 'terminated')


def _trace(online, demo):
    return {'online_count': len(online['row_id']),
            'online_row_ids_sha256': hashlib.sha256(online['row_id'].tobytes()).hexdigest(),
            'demo_count': len(demo['row_id']),
            'demo_row_ids_sha256': hashlib.sha256(demo['row_id'].tobytes()).hexdigest()}


class FastRLPDAgent(RLPDAgent):
    def __init__(self, config, method, device):
        super().__init__(config, method, device)
        self.fused_adam = os.environ.get('SPRED_RLPD_FUSED_ADAM') == '1' and self.device.type == 'cuda'
        if self.fused_adam:
            c = self.p['optimizer']
            for role, module in (('actor', self.actor), ('critic', self.critic)):
                self.optimizers[role] = torch.optim.Adam(
                    module.parameters(), lr=c[role + '_lr'], betas=tuple(c['adam_betas']),
                    eps=c['adam_epsilon'], fused=True)
        print('RLPD fast path enabled (fused_adam={})'.format(self.fused_adam), flush=True)

    # ---- lazy diagnostics: same keys and float values as the original, read on demand ----
    @property
    def last_metrics(self):
        pending = self.__dict__.get('_pending_metrics')
        if pending is not None:
            names, values, extra = pending
            self.__dict__['_metrics_cache'] = {**dict(zip(names, values.cpu().tolist())), **extra}
            self.__dict__['_pending_metrics'] = None
        return self.__dict__.get('_metrics_cache', {})

    @last_metrics.setter
    def last_metrics(self, value):
        self.__dict__['_metrics_cache'] = value
        self.__dict__['_pending_metrics'] = None

    # ---- helpers ----
    def _prepare_batches(self, replay, demos, normalizer):
        c = self.p['sampling']
        if demos is None:
            raise ValueError('Demo method requires the fixed buffer')
        if c['online'] != c['demo']:
            raise ValueError('Fast RLPD path assumes symmetric 50:50 batches')
        rounds = self.p['schedule']['critic_rounds_per_trigger']
        mixed, traces = [], []
        for _ in range(rounds):
            # Same call order as the original draw(): online then demo, once per round.
            online = replay.sample(c['online'], c['replacement'])
            demo = demos.sample(c['demo'], c['replacement'])
            traces.append(_trace(online, demo))
            # Same interleaving as Agent.mixed(): demo row, online row, demo row, ...
            mixed.append({k: np.stack([demo[k], online[k]], axis=1).reshape((-1,) + online[k].shape[1:])
                          for k in MIX_KEYS})
        joined = {k: np.concatenate([m[k] for m in mixed], axis=0) for k in MIX_KEYS}
        tensors = tensor_batch(joined, normalizer, self.device)  # row-wise, so identical values
        width = c['online'] + c['demo']
        return [({k: v[i * width:(i + 1) * width] for k, v in tensors.items()}, trace)
                for i, trace in enumerate(traces)]

    @staticmethod
    def _step(loss, optimizer, parameters):
        optimizer.zero_grad()
        loss.backward()
        grads = [p.grad for p in parameters if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))) if grads else loss.detach() * 0
        optimizer.step()
        return norm.detach()

    @staticmethod
    @torch.no_grad()
    def _polyak(sources, targets, tau):
        scaled = torch._foreach_mul(sources, tau)
        torch._foreach_mul_(targets, 1 - tau)
        torch._foreach_add_(targets, scaled)

    # ---- the update ----
    def update(self, replay, demos, normalizer):
        p = self.p
        batches = self._prepare_batches(replay, demos, normalizer)
        critic_params = list(self.critic.parameters())
        target_params = list(self.critic_target.parameters())
        tau = p['target']['tau']
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        for batch, trace in batches:
            self.last_sampling = trace
            with torch.no_grad():
                action, log_prob = self.actor.sample(batch['next_state'])
                indices = torch.randperm(p['network']['num_critics'], device=self.device)[:p['target']['subset_size']]
                next_q = self.critic_target(batch['next_state'], action, indices).min(0).values
                if p['target']['entropy_backup']:
                    next_q -= self.log_alpha.exp() * log_prob
                target = p['target']['reward_scale'] * batch['reward'] + p['target']['gamma'] * batch['mask'] * next_q
            current = self.critic(batch['state'], batch['action'])
            critic_loss = (current - target.unsqueeze(0)).square().mean()
            finite &= torch.isfinite(critic_loss)
            critic_norm = self._step(critic_loss, self.optimizers['critic'], critic_params)
            finite &= torch.isfinite(critic_norm)
            self._polyak(critic_params, target_params, tau)
            self.counters['critic_updates'] += 1
            self.counters['target_updates'] += 1
        for prm in critic_params:
            prm.requires_grad_(False)
        try:
            action, log_prob = self.actor.sample(batch['state'])
            q = self.critic(batch['state'], action).mean(0)
            actor_loss = (self.log_alpha.exp().detach() * log_prob - q).mean()
            entropy = -log_prob.detach().mean()
            finite &= torch.isfinite(actor_loss)
            actor_norm = self._step(actor_loss, self.optimizers['actor'], list(self.actor.parameters()))
            finite &= torch.isfinite(actor_norm)
        finally:
            for prm in critic_params:
                prm.requires_grad_(True)
        temperature_loss = self.log_alpha.exp() * (entropy - p['loss']['target_entropy'])
        finite &= torch.isfinite(temperature_loss)
        temperature_norm = self._step(temperature_loss, self.optimizers['temperature'], [self.log_alpha])
        finite &= torch.isfinite(temperature_norm)
        self.counters['actor_updates'] += 1
        self.counters['temperature_updates'] += 1

        cur, tgt = current.detach(), target.detach()
        names = ['critic_loss', 'actor_loss', 'temperature_loss', 'temperature', 'entropy',
                 'critic_grad_norm', 'actor_grad_norm', 'temperature_grad_norm',
                 'q_mean', 'q_std', 'q_min', 'q_max',
                 'target_q_mean', 'target_q_std', 'target_q_min', 'target_q_max']
        values = torch.stack([critic_loss.detach(), actor_loss.detach(), temperature_loss.detach().reshape(()),
                              self.log_alpha.exp().detach(), entropy, critic_norm, actor_norm, temperature_norm,
                              cur.mean(), cur.std(unbiased=False), cur.min(), cur.max(),
                              tgt.mean(), tgt.std(unbiased=False), tgt.min(), tgt.max()])
        # The single host synchronisation of this update() call.
        if not bool(finite.item()):
            raise FloatingPointError('Nonfinite loss or gradient in RLPD update')
        self.__dict__['_pending_metrics'] = (names, values, {})
        return None
