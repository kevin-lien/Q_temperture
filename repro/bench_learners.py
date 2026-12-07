"""Learner throughput benchmark on synthetic replay (no environment, no training run).

Times one update trigger per real environment interaction, including the
host-side minibatch draw, normalisation and transfer, for the JAX learners and,
optionally, the PyTorch reference learners. Writes a JSON report.

    python -m repro.bench_learners --methods rlpd,awac_r --torch-reference --out bench.json
"""
import argparse
import json
import time

import numpy as np

from repro.config import load_config
from repro.normalizer import Normalizer
from repro.replay import Replay


def synthetic_buffers(config, online_rows, demo_rows, seed=0):
    rng = np.random.RandomState(seed)
    normalizer = Normalizer(config)
    buffers = []
    for rows in (online_rows, demo_rows):
        buffer = Replay(max(rows, 1024))
        states = rng.normal(size=(rows, 25))
        goals = rng.normal(size=(rows, 3))
        for i in range(rows):
            buffer.add(states[i], rng.uniform(-1, 1, 4), np.float32(-(i % 3 != 0)),
                       states[i] + rng.normal(scale=.1, size=25), goals[i], i % 97 == 0)
        for i in range(min(rows, 5000)):
            normalizer.update(states[i], goals[i])
        buffers.append(buffer)
    return buffers[0], buffers[1], normalizer


def time_agent(agent, replay, demos, normalizer, triggers, sync):
    for _ in range(3):  # compile / warm up
        agent.update(replay, demos, normalizer)
    sync(agent)
    start = time.perf_counter()
    for _ in range(triggers):
        agent.update(replay, demos, normalizer)
    sync(agent)
    return (time.perf_counter() - start) / triggers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/fetchpush.yaml')
    parser.add_argument('--methods', default='rlpd,awac_r')
    parser.add_argument('--online-rows', type=int, default=100000)
    parser.add_argument('--triggers', type=int, default=200)
    parser.add_argument('--torch-reference', action='store_true')
    parser.add_argument('--out')
    args = parser.parse_args()
    config = load_config(args.config)
    replay, demos, normalizer = synthetic_buffers(config, args.online_rows, 5000)
    report = {'online_rows': args.online_rows, 'triggers': args.triggers, 'results': {}}
    np.random.seed(0)
    for method in args.methods.split(','):
        from repro.agents import build_agent
        result = {}
        agent = build_agent(config, method, 'cuda:0')
        seconds = time_agent(agent, replay, demos, normalizer, args.triggers,
                             lambda a: a.last_metrics)
        result['jax_seconds_per_trigger'] = seconds
        result['jax_max_learner_sps'] = 1.0 / seconds
        if args.torch_reference:
            import torch
            from repro.agents.reference_torch import build_reference
            reference = build_reference(config, method, 'cuda:0')
            seconds = time_agent(reference, replay, demos, normalizer, max(10, args.triggers // 10),
                                 lambda a: torch.cuda.synchronize())
            result['torch_seconds_per_trigger'] = seconds
            result['speedup'] = seconds / result['jax_seconds_per_trigger']
        report['results'][method] = result
        print(method, json.dumps(result), flush=True)
    if args.out:
        with open(args.out, 'w') as stream:
            json.dump(report, stream, indent=2)


if __name__ == '__main__':
    main()
