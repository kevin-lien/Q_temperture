"""Shared helpers for the optional fast update paths (rlpd_fast.py, awac_fast.py).

None of these change values: they only remove host/device synchronisation points.
"""
import contextlib
import hashlib
import os

import torch
from torch.distributions import Distribution


@contextlib.contextmanager
def no_distribution_validation():
    """torch.distributions validates parameters with `if not valid.all()`, one GPU sync each.
    Validation never changes a value or consumes RNG; non-finite values are still caught by the
    finite flag of the fast update."""
    previous = Distribution._validate_args
    Distribution.set_default_validate_args(False)
    try:
        yield
    finally:
        Distribution.set_default_validate_args(previous)


def step(loss, optimizers, parameters):
    """Same as common.gradient_step without host reads: returns the norm as a GPU tensor."""
    for opt in optimizers:
        opt.zero_grad()
    loss.backward()
    grads = [p.grad for p in parameters if p.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))) if grads else loss.detach() * 0
    for opt in optimizers:
        opt.step()
    return norm.detach()


@torch.no_grad()
def polyak(sources, targets, tau):
    """Same float32 operations as common.polyak (tau*p + (1-tau)*t), so bitwise identical."""
    scaled = torch._foreach_mul(sources, tau)
    torch._foreach_mul_(targets, 1 - tau)
    torch._foreach_add_(targets, scaled)


def trace(online, demo):
    return {'online_count': len(online['row_id']),
            'online_row_ids_sha256': hashlib.sha256(online['row_id'].tobytes()).hexdigest(),
            'demo_count': len(demo['row_id']),
            'demo_row_ids_sha256': hashlib.sha256(demo['row_id'].tobytes()).hexdigest()}


def fuse_adam(agent, env_var):
    """Optional, NOT bitwise identical: rebuild every Adam (except the scalar temperature) as fused."""
    if os.environ.get(env_var) != '1' or agent.device.type != 'cuda':
        return False
    for role, opt in list(agent.optimizers.items()):
        if role == 'temperature':
            continue
        g = opt.param_groups[0]
        agent.optimizers[role] = torch.optim.Adam(
            g['params'], lr=g['lr'], betas=g['betas'], eps=g['eps'],
            weight_decay=g['weight_decay'], fused=True)
    return True


class LazyMetrics:
    """last_metrics with the original keys and float values, converted from one stacked GPU
    tensor only when somebody reads it (progress reporter / logger / checkpoint)."""

    @property
    def last_metrics(self):
        pending = self.__dict__.get('_pending_metrics')
        if pending is not None:
            names, values = pending
            self.__dict__['_metrics_cache'] = dict(zip(names, values.cpu().tolist()))
            self.__dict__['_pending_metrics'] = None
        return self.__dict__.get('_metrics_cache', {})

    @last_metrics.setter
    def last_metrics(self, value):
        self.__dict__['_metrics_cache'] = value
        self.__dict__['_pending_metrics'] = None

    def _set_pending(self, names, tensors):
        self.__dict__['_pending_metrics'] = (names, torch.stack([t.detach().reshape(()) for t in tensors]))


def q_tensors(current, target):
    names, values = [], []
    for name, t in (('q', current.detach()), ('target_q', target.detach())):
        names += [name + '_mean', name + '_std', name + '_min', name + '_max']
        values += [t.mean(), t.std(unbiased=False), t.min(), t.max()]
    return names, values
