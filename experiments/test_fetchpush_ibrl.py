"""CPU tests for the FetchPush IBRL comparison (roadmap/roadmap_ibrl_compare.md Part B).

Run through the wrapper (GPU hidden): scripts/run_fetchpush_ibrl_compare.sh test
Plain asserts, so it runs without pytest (the spred-fetchpush env has none); pytest also collects it.
"""
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('SPRED_REPO_ROOT', str(ROOT))

from repro.config import load_config  # noqa: E402
from repro.runtime import validate_runtime  # noqa: E402
from repro.teacher import Teacher  # noqa: E402

CONFIG_PATH = ROOT / 'configs/exp2/serial.yaml'
TEACHER_PATH = ROOT / 'teachers/medium.npz'


def _config():
    return validate_runtime(load_config(CONFIG_PATH))


def _agent(config):
    from repro.agents.deterministic import DeterministicAgent
    torch.manual_seed(0)
    return DeterministicAgent(config, 'qfilter', 'cpu')


def _batch(config, n=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    env = config['environment']
    dim = env['observation_dim'] + env['desired_goal_dim']
    return {'state': torch.randn(n, dim, generator=g), 'next_state': torch.randn(n, dim, generator=g),
            'action': torch.rand(n, env['action_dim'], generator=g) * 2 - 1,
            'reward': -torch.randint(0, 2, (n,), generator=g).float(),
            'mask': torch.ones(n),
            'teacher_next_action': torch.rand(n, env['action_dim'], generator=g) * 2 - 1}


def _reference_parts(agent, batch, seed):
    """Original TD3 target pieces with the same noise draw: (q_rl, q_teacher)."""
    c = agent.p['target']
    torch.manual_seed(seed)
    with torch.no_grad():
        noise = (torch.randn_like(batch['action']) * c['noise_std']).clamp(-c['noise_clip'], c['noise_clip'])
        next_action = (agent.actor_target(batch['next_state']) + noise).clamp(agent.low, agent.high)
        q_rl = agent.critic_target(batch['next_state'], next_action).min(0).values
        q_t = agent.critic_target(batch['next_state'], batch['teacher_next_action']).min(0).values
    return q_rl, q_t, c['gamma']


def test_teacher_actions_match_query_and_do_not_count():
    config = _config()
    teacher = Teacher(TEACHER_PATH, config)
    rng = np.random.default_rng(0)
    states = rng.normal(size=(7, config['environment']['observation_dim']))
    goals = rng.normal(size=(7, config['environment']['desired_goal_dim']))
    a = teacher.actions(states, goals)
    assert teacher.queries == 0
    b = teacher.query(states, goals)
    assert teacher.queries == 7
    assert np.array_equal(a, b)


def test_target_unchanged_without_bootstrap():
    config = _config()
    agent = _agent(config)
    batch = _batch(config)
    q_rl, _, gamma = _reference_parts(agent, batch, seed=3)
    torch.manual_seed(3)
    target = agent.target_values(batch)
    assert torch.equal(target, batch['reward'] + batch['mask'] * gamma * q_rl)
    assert agent.boot_rows == 0


def test_bootstrap_hard_takes_the_larger_min_twin_q():
    config = _config()
    agent = _agent(config)
    agent.set_bootstrap('hard', Teacher(TEACHER_PATH, config), 0.2, seed=0)
    batch = _batch(config)
    q_rl, q_t, gamma = _reference_parts(agent, batch, seed=5)
    torch.manual_seed(5)
    target = agent.target_values(batch)
    assert torch.allclose(target, batch['reward'] + batch['mask'] * gamma * torch.maximum(q_rl, q_t))
    use = (q_t > q_rl)
    assert agent.boot_rows == len(use) and agent.boot_teacher_rows == int(use.sum())
    m = agent.boot_metrics()
    assert abs(m['exec/boot_teacher_fraction_total'] - use.float().mean().item()) < 1e-9
    assert m['exec/teacher_boot_queries'] == len(use)


def test_bootstrap_soft_limits():
    config = _config()
    teacher = Teacher(TEACHER_PATH, config)
    batch = _batch(config, n=4096)
    # Tiny temperature: same as hard.
    agent = _agent(config)
    agent.set_bootstrap('soft', teacher, 1e-9, seed=0)
    q_rl, q_t, gamma = _reference_parts(agent, batch, seed=7)
    torch.manual_seed(7)
    target = agent.target_values(batch)
    assert torch.allclose(target, batch['reward'] + batch['mask'] * gamma * torch.maximum(q_rl, q_t))
    # Huge temperature: a fair coin, and each row is one of the two candidates.
    agent = _agent(config)
    agent.set_bootstrap('soft', teacher, 1e9, seed=0)
    torch.manual_seed(7)
    target = agent.target_values(batch)
    frac = agent.boot_teacher_rows / agent.boot_rows
    assert 0.45 < frac < 0.55, frac
    cand_rl = batch['reward'] + gamma * q_rl
    cand_t = batch['reward'] + gamma * q_t
    assert torch.all(torch.isclose(target, cand_rl) | torch.isclose(target, cand_t))


def test_bootstrap_rejects_bad_arguments():
    config = _config()
    agent = _agent(config)
    teacher = Teacher(TEACHER_PATH, config)
    for rule, temperature in (('bad', 0.2), ('soft', 0.0)):
        try:
            agent.set_bootstrap(rule, teacher, temperature)
        except ValueError:
            continue
        raise AssertionError('accepted {} T={}'.format(rule, temperature))
    agent.set_bootstrap('none', teacher)
    assert agent.bootstrap is None


def test_draw_adds_teacher_action_at_raw_next_state_and_goal():
    from repro.normalizer import Normalizer
    from repro.replay import Replay
    config = _config()
    env = config['environment']
    agent = _agent(config)
    teacher = Teacher(TEACHER_PATH, config)
    agent.set_bootstrap('hard', teacher, 0.2)
    rng = np.random.default_rng(1)
    n = config['methods']['qfilter']['sampling']['online'] + 50
    replay = Replay(2 * n, env['observation_dim'], env['action_dim'], env['desired_goal_dim'])
    normalizer = Normalizer(config)
    for i in range(n):
        s, s2 = rng.normal(size=env['observation_dim']), rng.normal(size=env['observation_dim'])
        g = rng.normal(size=env['desired_goal_dim'])
        replay.add(s, rng.uniform(-1, 1, env['action_dim']), -1.0, s2, g, False, her=bool(i % 2), episode=i // 50)
        normalizer.update(s2, g)
    random.seed(11)
    online, demo = agent.draw(replay, None, normalizer)
    random.seed(11)
    raw = replay.sample(config['methods']['qfilter']['sampling']['online'], False)
    expected = teacher.actions(raw['next_state'], raw['goal'])
    assert demo is None
    assert np.allclose(online['teacher_next_action'].numpy(), expected, atol=1e-6)
    assert teacher.queries == 0  # bootstrap answers are counted by the agent, not as executed-step queries


def test_launcher_arms():
    env = dict(os.environ, SPRED_REPO_ROOT=str(ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run([sys.executable, str(ROOT / 'experiments/exp3_adaptive.py'), '--teacher',
                              'teachers/medium.npz', '--batch', '5', '--seeds', '0', '--run-root', tmp,
                              '--validate-only'], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    assert info['arms'] == ['E1', 'IH', 'IS'] and info['use_fixed_demos'] is False
    assert info['total_train_env_steps'] == 3 * 500000
    cmd = info['commands']
    assert cmd['E1'] == ['--ema-form', 'linear', '--p0', '0.6', '--probe-every', '5', '--ema-alpha', '0.02']
    assert cmd['IH'] == ['--bootstrap', 'hard']
    assert cmd['IS'] == ['--temperature', '0.2', '--bootstrap', 'soft']


def test_wrapper_refuses_gpu0():
    env = dict(os.environ, LAB_GPU_INDEX='0')
    out = subprocess.run(['bash', str(ROOT / 'scripts/run_fetchpush_ibrl_compare.sh'), '--validate-only'],
                         cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 2 and 'only GPU 1' in out.stderr, out.stderr


def test_run_exp2_bootstrap_needs_teacher():
    env = dict(os.environ, SPRED_REPO_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES='')
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run([sys.executable, '-m', 'repro.run_exp2', '--config', str(CONFIG_PATH), '--mode', 'learner',
                              '--seed', '0', '--share-gpu', '--no-fixed-demos', '--bootstrap', 'hard',
                              '--directory', tmp], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 2 and '--bootstrap needs a teacher' in out.stderr, out.stderr[-500:]


if __name__ == '__main__':
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print('PASS', name)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print('FAIL', name, repr(exc))
    print('{} passed, {} failed'.format(len(tests) - failed, failed))
    sys.exit(1 if failed else 0)
