"""Compare original RLPD update with the fast path on synthetic data. No environment, no W&B.

Usage (from the repo root):
  .envs/spred-fetchpush/bin/python -m repro.bench_rlpd --device cpu  --triggers 2     # parity only
  .envs/spred-fetchpush/bin/python -m repro.bench_rlpd --device cuda --triggers 20    # parity + speed
  SPRED_RLPD_FUSED_ADAM=1 ... same command                                           # fused Adam variant

One "trigger" = one agent.update() call = G critic rounds + 1 actor + 1 temperature step,
which RLPD performs once per environment step. So 1 / seconds_per_trigger is the
update-only ceiling on SPS (environment, evaluation and logging come on top).
"""
import argparse
import copy
import os
import time

import numpy as np
import torch

from repro.agents.rlpd import RLPDAgent
from repro.agents.rlpd_fast import FastRLPDAgent
from repro.config import load_config
from repro.normalizer import Normalizer
from repro.replay import Replay
from repro.runtime import restore_rng, rng_state, seed_all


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


def run(agent, triggers, replay, demos, normalizer, device):
    sync(device)
    start = time.perf_counter()
    for _ in range(triggers):
        agent.update(replay, demos, normalizer)
    sync(device)
    return (time.perf_counter() - start) / triggers


def max_difference(left, right):
    worst = 0.0
    for key in left:
        a, b = left[key], right[key]
        if isinstance(a, torch.Tensor):
            worst = max(worst, (a.float() - b.float()).abs().max().item() if a.numel() else 0.0)
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--triggers', type=int, default=20, help='update() calls per measurement')
    parser.add_argument('--online-rows', type=int, default=20000)
    parser.add_argument('--config', default='configs/fetchpush.yaml')
    args = parser.parse_args()

    config = load_config(args.config)
    seed_all(402, config)
    print('building synthetic replay ...', flush=True)
    replay, demos, normalizer = synthetic_buffers(config, args.online_rows, 5000)

    original = RLPDAgent(config, 'rlpd', args.device)
    fast = FastRLPDAgent(config, 'rlpd', args.device)
    initial = copy.deepcopy(original.checkpoint_state())
    fast.load_state_dict(initial['models'])
    if not fast.fused_adam:
        for key, opt in fast.optimizers.items():
            opt.load_state_dict(initial['optimizers'][key])
    rng = rng_state()

    # ---- parity: same start, same RNG, same number of triggers ----
    parity_triggers = 2
    for _ in range(parity_triggers):
        original.update(replay, demos, normalizer)
    want_models, want_metrics, want_rng = copy.deepcopy(original.state_dict()), dict(original.last_metrics), rng_state()
    want_sampling = dict(original.last_sampling)
    restore_rng(rng)
    for _ in range(parity_triggers):
        fast.update(replay, demos, normalizer)
    got_models, got_metrics = fast.state_dict(), fast.last_metrics
    diff = max_difference(want_models, got_models)
    now = rng_state()
    rng_same = (np.array_equal(want_rng['numpy'][1], now['numpy'][1])
                and torch.equal(want_rng['torch'], now['torch'])
                and all(torch.equal(a, b) for a, b in zip(want_rng['cuda'], now['cuda'])))
    metric_gap = max(abs(want_metrics[k] - got_metrics[k]) / max(1.0, abs(want_metrics[k])) for k in want_metrics)
    print('\n=== parity after {} triggers ==='.format(parity_triggers))
    print('max |parameter difference| : {:.3e}  ({})'.format(
        diff, 'bitwise identical' if diff == 0 else ('expected: fused Adam' if fast.fused_adam else 'NOT identical')))
    print('RNG streams identical      : {}'.format(rng_same))
    print('sampled rows identical     : {}'.format(want_sampling == fast.last_sampling))
    print('metric keys identical      : {}'.format(list(want_metrics) == list(got_metrics)))
    print('max relative metric gap    : {:.3e}  (grad norms may differ in the last bits)'.format(metric_gap))

    # ---- speed ----
    for agent in (original, fast):
        agent.update(replay, demos, normalizer)  # warm-up (kernels, allocator)
    t_old = run(original, args.triggers, replay, demos, normalizer, args.device)
    t_new = run(fast, args.triggers, replay, demos, normalizer, args.device)
    print('\n=== speed on {} ({} triggers each, G={}) ==='.format(
        args.device, args.triggers, config['methods']['rlpd']['schedule']['critic_rounds_per_trigger']))
    print('original : {:7.2f} ms/trigger  -> update-only ceiling {:6.1f} SPS'.format(1e3 * t_old, 1 / t_old))
    print('fast     : {:7.2f} ms/trigger  -> update-only ceiling {:6.1f} SPS'.format(1e3 * t_new, 1 / t_new))
    print('speed-up : {:.2f}x   (fused_adam={})'.format(t_old / t_new, fast.fused_adam))


if __name__ == '__main__':
    main()
