"""Compare the original and fast update paths on synthetic data. No environment, no W&B.

Usage (from the repo root):
  .envs/spred-fetchpush/bin/python -m repro.bench_rlpd --device cpu  --triggers 2            # parity, both methods
  .envs/spred-fetchpush/bin/python -m repro.bench_rlpd --device cuda:0                       # parity + speed
  .envs/spred-fetchpush/bin/python -m repro.bench_rlpd --device cuda:0 --method awac_r
  SPRED_RLPD_FUSED_ADAM=1 SPRED_AWAC_FUSED_ADAM=1 ... same command                          # fused Adam variant

One "trigger" = one agent.update() call. RLPD runs one trigger (G critic rounds + actor +
temperature) per environment step; AWAC-r runs one critic+actor update per environment step.
So 1 / seconds_per_trigger is the update-only ceiling on SPS (environment, evaluation and
logging come on top).
"""
import argparse
import copy
import time

import numpy as np
import torch

from repro.agents.awac import AWACAgent
from repro.agents.awac_fast import FastAWACAgent
from repro.agents.rlpd import RLPDAgent
from repro.agents.rlpd_fast import FastRLPDAgent
from repro.config import load_config
from repro.normalizer import Normalizer
from repro.replay import Replay
from repro.runtime import restore_rng, rng_state, seed_all

AGENTS = {'rlpd': (RLPDAgent, FastRLPDAgent), 'awac_r': (AWACAgent, FastAWACAgent)}


def synthetic_buffers(config, online_rows, demo_rows):
    rng = np.random.RandomState(71)
    normalizer = Normalizer(config)
    replay, demos = Replay(online_rows), Replay(demo_rows)
    for buffer in (replay, demos):
        for i in range(buffer.capacity):
            state, goal = rng.normal(size=25), rng.normal(size=3)
            buffer.add(state, rng.uniform(-1, 1, 4), np.float32(-int(i % 3 != 0)),
                       state + rng.normal(scale=.1, size=25), goal, i % 19 == 0, truncated=i % 50 == 49)
            if i < 5000:
                normalizer.update(state, goal)
    return replay, demos, normalizer


def sync(device):
    if device.startswith('cuda'):
        torch.cuda.synchronize()


def timed(agent, triggers, buffers, device):
    sync(device)
    start = time.perf_counter()
    for _ in range(triggers):
        agent.update(*buffers)
    sync(device)
    return (time.perf_counter() - start) / triggers


def max_difference(left, right):
    worst = 0.0
    for key in left:
        a, b = left[key], right[key]
        if isinstance(a, torch.Tensor) and a.numel():
            worst = max(worst, (a.float() - b.float()).abs().max().item())
    return worst


def rng_equal(a, b):
    return (np.array_equal(a['numpy'][1], b['numpy'][1]) and torch.equal(a['torch'], b['torch'])
            and len(a['cuda']) == len(b['cuda']) and all(torch.equal(x, y) for x, y in zip(a['cuda'], b['cuda'])))


def bench(method, config, buffers, device, triggers):
    original_cls, fast_cls = AGENTS[method]
    original = original_cls(config, method, device)
    fast = fast_cls(config, method, device)
    initial = copy.deepcopy(original.checkpoint_state())
    fast.load_state_dict(initial['models'])
    if not fast.fused_adam:
        for key, opt in fast.optimizers.items():
            opt.load_state_dict(initial['optimizers'][key])
    start_rng = rng_state()

    parity_triggers = 2
    for _ in range(parity_triggers):
        original.update(*buffers)
    want_models, want_metrics = copy.deepcopy(original.state_dict()), dict(original.last_metrics)
    want_sampling, want_rng = dict(original.last_sampling), rng_state()
    restore_rng(start_rng)
    for _ in range(parity_triggers):
        fast.update(*buffers)
    got_metrics = fast.last_metrics
    diff = max_difference(want_models, fast.state_dict())
    gap = max(abs(want_metrics[k] - got_metrics[k]) / max(1.0, abs(want_metrics[k])) for k in want_metrics)
    print('\n=== {}: parity after {} triggers ==='.format(method, parity_triggers))
    print('max |parameter difference| : {:.3e}  ({})'.format(
        diff, 'bitwise identical' if diff == 0 else ('expected: fused Adam' if fast.fused_adam else 'NOT identical')))
    print('RNG streams identical      : {}'.format(rng_equal(want_rng, rng_state())))
    print('sampled rows identical     : {}'.format(want_sampling == fast.last_sampling))
    print('metric keys identical      : {}'.format(list(want_metrics) == list(got_metrics)))
    print('max relative metric gap    : {:.3e}  (grad norms may differ in the last bits)'.format(gap))

    for agent in (original, fast):
        agent.update(*buffers)  # warm-up
    t_old = timed(original, triggers, buffers, device)
    t_new = timed(fast, triggers, buffers, device)
    print('=== {}: speed on {} ({} triggers each) ==='.format(method, device, triggers))
    print('original : {:8.2f} ms/trigger  -> update-only ceiling {:7.1f} SPS'.format(1e3 * t_old, 1 / t_old))
    print('fast     : {:8.2f} ms/trigger  -> update-only ceiling {:7.1f} SPS'.format(1e3 * t_new, 1 / t_new))
    print('speed-up : {:.2f}x   (fused_adam={})'.format(t_old / t_new, fast.fused_adam))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--method', choices=['rlpd', 'awac_r', 'all'], default='all')
    parser.add_argument('--triggers', type=int, default=20, help='update() calls per speed measurement')
    parser.add_argument('--online-rows', type=int, default=20000)
    parser.add_argument('--config', default='configs/fetchpush.yaml')
    args = parser.parse_args()

    config = load_config(args.config)
    seed_all(402, config)
    print('building synthetic replay ...', flush=True)
    replay, demos, normalizer = synthetic_buffers(config, args.online_rows, 5000)
    for method in (['rlpd', 'awac_r'] if args.method == 'all' else [args.method]):
        bench(method, config, (replay, demos, normalizer), args.device, args.triggers)


if __name__ == '__main__':
    main()
