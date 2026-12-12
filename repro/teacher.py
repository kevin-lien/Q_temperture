"""Online-queryable teacher built from small policy snapshots of a training run.

A snapshot (.npz, a few hundred KB) holds the deterministic actor AND the
observation normaliser the actor was trained with. The teacher therefore takes
RAW observations/goals; never feed it inputs normalised by the student.
Everything here is NumPy on the CPU: no CUDA context, no RNG use, so querying a
teacher cannot disturb a student's training randomness.

Use inside a learner:
    teacher = Teacher(path, config, budget=10000)
    actions = teacher.query(raw_states, goals)   # (N, obs), (N, goal) -> (N, act)
    teacher.queries, teacher.remaining

Measure snapshots (no GPU, no training):
    bash scripts/eval_teachers.sh --config configs/fetchpush.yaml RUN/snapshots/*.npz
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from repro.config import load_config
from repro.normalizer import Normalizer

LAYERS = ('l1', 'l2', 'l3')
SNAPSHOT_METHODS = ('sprede', 'td3', 'qfilter')  # Same author-style deterministic actor.


class QueryBudgetExceeded(RuntimeError):
    pass


def snapshot_interval():
    value = int(os.environ.get('SPRED_SNAPSHOT_EVERY', '50000'))
    if value < 0:
        raise ValueError('SPRED_SNAPSHOT_EVERY must be 0 (off) or a positive step count')
    return value


def maybe_save_snapshot(run_directory, state):
    """Called with every full checkpoint; keeps one small file per interval."""
    every, step = snapshot_interval(), state['train_env_steps']
    if not every or step <= 0 or step % every or state.get('method') not in SNAPSHOT_METHODS:
        return None
    models, normalizer = state['agent']['models'], state['normalizer']
    arrays = {}
    for layer in LAYERS:
        for part in ('weight', 'bias'):
            arrays[layer + '_' + part] = np.asarray(models['actor.{}.{}'.format(layer, part)].detach().cpu().numpy())
    for group in ('obs', 'goal'):
        for key in ('count', 'mean', 'M2'):
            arrays['{}_{}'.format(group, key)] = np.asarray(normalizer[group][key])
    meta = {'method': state['method'], 'training_seed': state.get('training_seed'), 'train_env_steps': step,
            'training_eval_success_rate': state.get('collector', {}).get('last_eval', {}).get('eval/success_rate'),
            'config_sha256': state.get('config_sha256')}
    target = Path(run_directory) / 'snapshots' / 'step{:07d}.npz'.format(step)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, meta=np.asarray(json.dumps(meta)), **arrays)
    temporary.replace(target)
    return target


class Teacher:
    def __init__(self, path, config, budget=None):
        with np.load(str(path), allow_pickle=False) as data:
            self.meta = json.loads(str(data['meta']))
            self.layers = [(data[n + '_weight'].copy(), data[n + '_bias'].copy()) for n in LAYERS]
            self.normalizer = Normalizer(config)
            self.normalizer.load_state_dict({g: {'count': int(data[g + '_count']), 'mean': data[g + '_mean'],
                                                 'M2': data[g + '_M2']} for g in ('obs', 'goal')})
        env = config['environment']
        self.obs_dim, self.goal_dim = env['observation_dim'], env['desired_goal_dim']
        if (self.layers[0][0].shape[1] != self.obs_dim + self.goal_dim
                or self.layers[-1][0].shape[0] != env['action_dim']):
            raise ValueError('Teacher snapshot does not fit this task')
        self.high = env['action_high']
        if budget is not None and budget < 0:
            raise ValueError('Query budget must be nonnegative')
        self.budget, self.queries = budget, 0

    @property
    def remaining(self):
        return None if self.budget is None else self.budget - self.queries

    def query(self, states, goals):
        """Teacher actions for raw states/goals. One row = one query."""
        states, goals = np.atleast_2d(states), np.atleast_2d(goals)
        if self.budget is not None and self.queries + len(states) > self.budget:
            raise QueryBudgetExceeded('{} queries requested, {} left'.format(len(states), self.remaining))
        actions = self.actions(states, goals)
        self.queries += len(states)
        return actions

    def actions(self, states, goals):
        """Same forward pass as query, without counting or budget (IBRL bootstrap counts its own)."""
        states, goals = np.atleast_2d(states), np.atleast_2d(goals)
        if states.shape[1:] != (self.obs_dim,) or goals.shape != (len(states), self.goal_dim):
            raise ValueError('Expected matching batches of raw observations and goals')
        x = self.normalizer.transform(states, goals).astype(np.float32)
        for weight, bias in self.layers[:-1]:
            x = np.maximum(x @ weight.T + bias, 0)
        weight, bias = self.layers[-1]
        actions = self.high * np.tanh(x @ weight.T + bias)
        if not np.isfinite(actions).all():
            raise FloatingPointError('Nonfinite teacher action')
        return actions


def evaluate_teacher(teacher, env, episodes, seed, threshold):
    """Same resets for every teacher. Separates real pushes from already-solved goals."""
    success, solved_at_reset, moved = [], [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        start = obs['achieved_goal'].copy()
        solved_at_reset.append(np.linalg.norm(start - obs['desired_goal']) < threshold)
        done = False
        while not done:
            action = teacher.query(obs['observation'], obs['desired_goal'])[0]
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        success.append(bool(info['is_success']))
        moved.append(np.linalg.norm(obs['achieved_goal'] - start) > 0.01)
    success, hard = np.asarray(success), ~np.asarray(solved_at_reset)
    return {'episodes': episodes, 'success_rate': float(success.mean()),
            'success_rate_when_push_needed': float(success[hard].mean()) if hard.any() else None,
            'solved_at_reset_rate': float(1 - hard.mean()), 'object_moved_rate': float(np.mean(moved))}


def main():
    parser = argparse.ArgumentParser(description='Measure teacher snapshots')
    parser.add_argument('--config', required=True)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=900000, help='First reset seed; disjoint from training seeds')
    parser.add_argument('--out', default='teacher-eval.json')
    parser.add_argument('snapshots', nargs='+')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    from repro.env import make_env
    config = load_config(args.config)
    env = make_env(config)
    rows = []
    print('{:>9} {:>8} {:>12} {:>8}  snapshot'.format('step', 'success', 'push needed', 'moved'))
    try:
        for path in sorted(args.snapshots):
            teacher = Teacher(path, config)
            row = {'snapshot': str(Path(path).resolve()), **teacher.meta,
                   **evaluate_teacher(teacher, env, args.episodes, args.seed, config['environment']['distance_threshold'])}
            rows.append(row)
            pushed = row['success_rate_when_push_needed']
            print('{:>9,} {:>8.2f} {:>12} {:>8.2f}  {}'.format(row['train_env_steps'], row['success_rate'],
                  '-' if pushed is None else '{:.2f}'.format(pushed), row['object_moved_rate'], path), flush=True)
    finally:
        env.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2) + '\n')
    for target in (0.2, 0.5, 0.8):
        best = min(rows, key=lambda r: abs(r['success_rate'] - target))
        print('closest to {:.0%}: {} ({:.0%})'.format(target, best['snapshot'], best['success_rate']))
    print('saved ' + args.out)


if __name__ == '__main__':
    main()
