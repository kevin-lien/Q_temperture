"""CPU tests for the FetchPush IBRL comparison (roadmap/roadmap_ibrl_compare.md Part B, and
roadmap/roadmap_ibrl_compare_harder.md C1-C3).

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
                              'teachers/medium.npz', '--batch', '6', '--seeds', '0', '--run-root', tmp,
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


# ----- roadmap_ibrl_compare_harder.md C3: IBRL with a teacher-query budget -------------------------

class _FakeAgent:
    """min_q stand-in for the selector (a fixed linear score; no networks)."""
    def min_q(self, inputs, actions):
        return np.asarray(actions).sum(axis=1)


def _states(config, n, seed):
    rng = np.random.default_rng(seed)
    env = config['environment']
    return rng.normal(size=(n, env['observation_dim'])), rng.normal(size=(n, env['desired_goal_dim']))


def test_budgeted_teacher_caches_and_stops_at_the_budget():
    from repro.teacher import BudgetedTeacher, QueryBudgetExceeded
    config = _config()
    base = Teacher(TEACHER_PATH, config)
    teacher = BudgetedTeacher(base, 5)
    states, goals = _states(config, 7, seed=2)
    a, ok = teacher.answer(states[:3], goals[:3])
    assert ok.all() and teacher.queries == 3 and np.allclose(a, base.actions(states[:3], goals[:3]))
    a2, ok = teacher.answer(states[:3], goals[:3])          # cached: free
    assert ok.all() and teacher.queries == 3 and np.array_equal(a, a2)
    assert teacher.can_answer(states[3:5], goals[3:5]) and not teacher.can_answer(states[3:6], goals[3:6])
    a3, ok = teacher.answer(states[3:7], goals[3:7])        # only 2 affordable
    assert ok.tolist() == [True, True, False, False] and teacher.queries == 5 and teacher.remaining == 0
    assert teacher.exhausted_at_query == 5 and np.all(a3[2:] == 0)
    assert teacher.can_answer(states[:1], goals[:1]) and not teacher.can_answer(states[6:], goals[6:])
    for call in (lambda: teacher.query(states[6:], goals[6:]), lambda: teacher.actions(states[:1], goals[:1])):
        try:
            call()
        except (QueryBudgetExceeded, RuntimeError):
            continue
        raise AssertionError('budget not enforced')
    assert base.queries == 0  # every paid answer goes through the wrapper's own count


def test_replay_recent_indices_and_boot_cache_columns():
    from repro.replay import Replay
    config = _config()
    env = config['environment']
    replay = Replay(5, env['observation_dim'], env['action_dim'], env['desired_goal_dim'])
    replay.enable_boot_cache(env['action_dim'])
    states, goals = _states(config, 8, seed=3)
    for i in range(7):  # wraps the ring
        replay.add(states[i], np.zeros(env['action_dim']), -1.0, states[i + 1], goals[i], False, episode=0)
    assert replay.arrays['row_id'][replay.recent_indices(3)].tolist() == [4, 5, 6]
    assert not replay.arrays['boot_valid'].any()
    try:
        replay.enable_boot_cache(env['action_dim'])
    except ValueError:
        pass
    else:
        raise AssertionError('enable_boot_cache accepted a non-empty replay')
    copy = Replay(5, env['observation_dim'], env['action_dim'], env['desired_goal_dim'])
    copy.enable_boot_cache(env['action_dim'])
    copy.load_state_dict(replay.state_dict())
    assert copy.last_index == replay.last_index
    plain = Replay(5, env['observation_dim'], env['action_dim'], env['desired_goal_dim'])
    assert 'boot_action' not in plain.arrays  # without a budget the replay is unchanged


def _budget_episode(config, budget, horizon=50):
    """One serial episode as repro/train.py runs it: act, add the row, fill; then HER rows, fill."""
    from repro.execution import ActionSelector
    from repro.replay import Replay
    from repro.teacher import BootCache, BudgetedTeacher
    env = config['environment']
    base = Teacher(TEACHER_PATH, config)
    teacher = BudgetedTeacher(base, budget)
    selector = ActionSelector('hard', teacher, seed=0)
    replay = Replay(1000, env['observation_dim'], env['action_dim'], env['desired_goal_dim'])
    replay.enable_boot_cache(env['action_dim'])
    cache = BootCache(teacher)
    states, goals = _states(config, horizon + 1, seed=4)
    goal, her_goal = goals[0], goals[1]
    learner = np.zeros((1, env['action_dim']))
    for t in range(horizon):
        action = selector.choose(_FakeAgent(), None, states[t][None], goal[None], learner)[0]
        replay.add(states[t], action, -1.0, states[t + 1], goal, False, truncated=t == horizon - 1, episode=0)
        cache.fill(replay)
    for t in range(horizon):
        replay.add(states[t], np.zeros(env['action_dim']), -1.0, states[t + 1], her_goal, False, her=True, episode=0)
    cache.fill(replay)
    return base, teacher, selector, replay, cache


def test_boot_cache_pays_each_answer_once():
    config = _config()
    base, teacher, selector, replay, cache = _budget_episode(config, budget=10 ** 6)
    # 1 acting answer at s_0 + 50 bootstrap answers (real rows) + 50 (HER rows); acting at s_1..s_49 reuses
    # the bootstrap answer cached for the previous row.
    assert teacher.queries == 101 and cache.queries_paid == 100 and selector.budget_skipped == 0
    assert replay.arrays['boot_valid'][:100].all() and cache.rows_answered == 100
    expected = base.actions(replay.arrays['next_state'][:100], replay.arrays['goal'][:100])
    assert np.allclose(replay.arrays['boot_action'][:100], expected, atol=1e-5)  # float32, other batch sizes
    m = selector.metrics()
    assert m['exec/teacher_queries'] == 101 and m['exec/teacher_budget_skipped_steps'] == 0
    assert np.isfinite(m['exec/q_gap_mean'])


def test_boot_cache_spent_budget_leaves_the_learner_alone():
    config = _config()
    _, teacher, selector, replay, cache = _budget_episode(config, budget=40)
    # s_0 (1) + rows 0..38 (39) = 40; acting at s_39 is the cached answer of row 38; s_40..s_49 are skipped.
    assert teacher.queries == 40 and teacher.remaining == 0
    assert selector.budget_skipped == 10 and selector.total == 50
    valid = replay.arrays['boot_valid'][:100]
    assert valid[:39].all() and not valid[39:].any()
    assert cache.rows_answered == 39 and cache.rows_unanswered == 61
    m = selector.metrics()
    assert m['exec/teacher_budget_remaining'] == 0 and m['exec/teacher_budget_skipped_steps'] == 10
    assert 0 <= m['exec/teacher_fraction'] <= 1 and np.isfinite(m['exec/q_gap_mean'])


def test_cached_target_masks_unanswered_rows():
    config = _config()
    agent = _agent(config)
    agent.set_bootstrap('hard', Teacher(TEACHER_PATH, config), 0.2, seed=0, cache=True)
    batch = _batch(config)
    valid = torch.arange(len(batch['reward'])) % 3 != 0
    batch['teacher_valid'] = valid
    q_rl, q_t, gamma = _reference_parts(agent, batch, seed=9)
    torch.manual_seed(9)
    target = agent.target_values(batch)
    best = torch.where(valid, torch.maximum(q_rl, q_t), q_rl)
    assert torch.allclose(target, batch['reward'] + batch['mask'] * gamma * best)
    assert agent.boot_teacher_rows == int((valid & (q_t > q_rl)).sum())


def test_draw_cache_mode_reads_stored_answers_only():
    from repro.normalizer import Normalizer
    from repro.replay import Replay
    from repro.teacher import BudgetedTeacher
    config = _config()
    env = config['environment']
    agent = _agent(config)
    teacher = BudgetedTeacher(Teacher(TEACHER_PATH, config), 0)  # actions() raises: no unpaid answers
    agent.set_bootstrap('hard', teacher, 0.2, cache=True)
    rng = np.random.default_rng(5)
    n = config['methods']['qfilter']['sampling']['online'] + 50
    replay = Replay(2 * n, env['observation_dim'], env['action_dim'], env['desired_goal_dim'])
    replay.enable_boot_cache(env['action_dim'])
    normalizer = Normalizer(config)
    for i in range(n):
        s, s2 = rng.normal(size=env['observation_dim']), rng.normal(size=env['observation_dim'])
        g = rng.normal(size=env['desired_goal_dim'])
        replay.add(s, rng.uniform(-1, 1, env['action_dim']), -1.0, s2, g, False, episode=i // 50)
        normalizer.update(s2, g)
    replay.arrays['boot_action'][:n] = rng.uniform(-1, 1, (n, env['action_dim']))
    replay.arrays['boot_valid'][:n] = rng.random(n) < 0.5
    random.seed(13)
    online, _ = agent.draw(replay, None, normalizer)
    random.seed(13)
    raw = replay.sample(config['methods']['qfilter']['sampling']['online'], False)
    assert np.allclose(online['teacher_next_action'].numpy(), raw['boot_action'], atol=1e-6)
    assert np.array_equal(online['teacher_valid'].numpy(), raw['boot_valid'])


def _run_exp2(*extra):
    env = dict(os.environ, SPRED_REPO_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES='')
    with tempfile.TemporaryDirectory() as tmp:
        return subprocess.run([sys.executable, '-m', 'repro.run_exp2', '--config', str(CONFIG_PATH), '--seed', '0',
                               '--share-gpu', '--teacher', str(TEACHER_PATH), '--directory', tmp + '/run', *extra],
                              cwd=ROOT, env=env, capture_output=True, text=True)


def test_run_exp2_query_budget_arguments():
    cases = [(['--mode', 'hard', '--no-fixed-demos', '--teacher-query-budget', '100'], 'belongs to the IBRL arms'),
             (['--mode', 'random', '--no-fixed-demos', '--bootstrap', 'hard', '--teacher-query-budget', '100'],
              'belongs to the IBRL arms'),
             (['--mode', 'hard', '--bootstrap', 'hard', '--teacher-query-budget', '100'], '--no-fixed-demos'),
             (['--mode', 'hard', '--no-fixed-demos', '--bootstrap', 'hard', '--teacher-query-budget', '-1'],
              'nonnegative')]
    for extra, message in cases:
        out = _run_exp2(*extra)
        assert out.returncode == 2 and message in out.stderr, (extra, out.stderr[-500:])


def _launcher(*extra):
    env = dict(os.environ, SPRED_REPO_ROOT=str(ROOT))
    return subprocess.run([sys.executable, str(ROOT / 'experiments/exp3_adaptive.py'), *extra, '--validate-only'],
                          cwd=ROOT, env=env, capture_output=True, text=True)


def test_launcher_query_budget_from_e1():
    with tempfile.TemporaryDirectory() as tmp:
        out = _launcher('--teacher', 'teachers/medium.npz', '--batch', '7', '--seeds', '0,1', '--run-root', tmp)
        assert out.returncode != 0 and 'needs the finished E1 run' in out.stderr, out.stderr[-500:]
        for seed, queries in ((0, 70000), (1, 80001)):
            run = Path(tmp) / 'E1-s{}'.format(seed)
            run.mkdir()
            rows = [{'train_env_steps': 495000, 'exec/teacher_queries': 1.0},
                    {'train_env_steps': 500000, 'exec/teacher_queries': float(queries)}]
            (run / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        out = _launcher('--teacher', 'teachers/medium.npz', '--batch', '7', '--seeds', '0,1', '--run-root', tmp)
    assert out.returncode == 0, out.stderr[-500:]
    info = json.loads(out.stdout)
    assert info['arms'] == ['IHB', 'ISB']
    assert info['matched_schedules']['IHB']['teacher_query_budget'] == 75000  # round(mean(70000, 80001))
    assert info['commands']['IHB'] == ['--bootstrap', 'hard', '--teacher-query-budget', '75000']
    assert info['commands']['ISB'] == ['--temperature', '0.2', '--bootstrap', 'soft', '--teacher-query-budget', '75000']


def test_launcher_weak_teacher_batch():
    with tempfile.TemporaryDirectory() as tmp:
        out = _launcher('--teacher', 'teachers/weak.npz', '--batch', '4', '--seeds', '0', '--run-root', tmp)
    assert out.returncode == 0, out.stderr[-500:]
    info = json.loads(out.stdout)
    assert info['arms'] == ['E1', 'IH', 'IS'] and info['phase'] == 'weak'
    assert info['total_train_env_steps'] == 3 * 500000



# ----- roadmap_ibrl_compare_harder.md C1: FetchPickAndPlace ------------------------------------------

PNP_CONFIGS = (ROOT / 'configs/fetchpickandplace.yaml', ROOT / 'configs/exp2/serial-pickandplace.yaml')


def test_pickandplace_configs_validate_and_match_the_demo_file():
    import hashlib
    from repro.config import TASK_DEMOS
    data_root = Path(os.environ.get('SPRED_DATA_ROOT', ROOT / 'Demonstrations'))
    for path in PNP_CONFIGS:
        config = validate_runtime(load_config(path))
        env, demos = config['environment'], config['demonstrations']
        assert env['id'] == 'FetchPickAndPlace-v2' and config['experiment']['task'] == 'FetchPickAndPlace-v2'
        assert (env['observation_dim'], env['desired_goal_dim'], env['action_dim'], env['horizon']) == (25, 3, 4, 50)
        assert (demos['relative_to_data_root'], demos['sha256']) == TASK_DEMOS['FetchPickAndPlace-v2']
        assert hashlib.sha256((data_root / demos['relative_to_data_root']).read_bytes()).hexdigest() == demos['sha256']
    # Every learner setting of the student config equals the FetchPush one (only task fields differ).
    push, pnp = load_config(CONFIG_PATH), load_config(PNP_CONFIGS[1])
    for key in ('methods', 'shared', 'stages', 'execution', 'recording', 'statistics'):
        assert push[key] == pnp[key], key
    # Evaluation: identical except the reset bank, which must be generated for PickAndPlace.
    ev_push, ev_pnp = dict(push['evaluation']), dict(pnp['evaluation'])
    assert ev_pnp.pop('formal_bank_record') == 'repro/eval-bank-pickandplace.json'
    ev_push.pop('formal_bank_record')
    assert ev_push == ev_pnp
    bank = json.loads((ROOT / 'repro/eval-bank-pickandplace.json').read_text())
    assert bank['status'] == 'PASS' and bank['environment'] == 'FetchPickAndPlace-v2'
    assert [b['training_seed'] for b in bank['banks']] == pnp['stages']['formal']['seeds']
    assert all(len(b['episodes']) == pnp['evaluation']['episodes'] for b in bank['banks'])
    assert push['methods']['qfilter']['target']['gamma'] == 0.98


def test_task_and_demo_file_must_match():
    from repro.config import ConfigError, load_yaml, validate_config
    config = load_yaml(PNP_CONFIGS[1])
    config['environment']['id'] = 'FetchPush-v2'  # PickAndPlace demos with the FetchPush task
    try:
        validate_config(config)
    except ConfigError:
        pass
    else:
        raise AssertionError('accepted another task\'s demonstrations')
    config['environment']['id'] = 'FetchSlide-v2'
    try:
        validate_config(config)
    except ConfigError:
        pass
    else:
        raise AssertionError('accepted an unlisted task')


def test_pickandplace_demos_load_with_the_safe_unpickler():
    from repro.data import load_demos
    from repro.normalizer import Normalizer
    config = validate_runtime(load_config(PNP_CONFIGS[0]))
    data_root = os.environ.get('SPRED_DATA_ROOT', str(ROOT / 'Demonstrations'))
    buffer = load_demos(config, 'sprede', data_root, Normalizer(config))
    assert len(buffer) == config['demonstrations']['transitions'] == 5000
    goals = buffer.arrays['goal'][:len(buffer)]
    assert 0.3 < (goals[:, 2] > 0.45).mean() < 0.7  # about half the PickAndPlace goals are in the air


def test_launcher_pickandplace_phase():
    with tempfile.TemporaryDirectory() as tmp:
        teacher = Path(tmp) / 'pickandplace_medium.npz'
        teacher.write_bytes(TEACHER_PATH.read_bytes())  # same 25/3/4 shapes; only the launcher reads it here
        out = _launcher('--teacher', str(teacher), '--batch', '1', '--seeds', '0', '--run-root', tmp + '/runs')
        assert out.returncode == 0, out.stderr[-500:]
        info = json.loads(out.stdout)
        assert info['phase'] == 'pickandplace_medium' and info['arms'] == ['E1', 'IH', 'IS']
        assert set(info['configs'].values()) == {'configs/exp2/serial-pickandplace.yaml'}
        assert set(info['lengths'].values()) == {1000000}
        out = _launcher('--teacher', str(teacher), '--batch', '2', '--seeds', '0', '--run-root', tmp + '/runs')
        info = json.loads(out.stdout)
        assert info['arms'] == ['A0'] and info['lengths'] == {'A0': 1000000}
    out = _launcher('--teacher', 'teachers/medium.npz', '--batch', '6', '--seeds', '0', '--run-root', '/nonexistent')
    assert set(json.loads(out.stdout)['configs'].values()) == {'configs/exp2/serial.yaml'}  # FetchPush unchanged


def test_pick_teacher_closest_snapshots():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows = []
        for step, rate in ((50000, 0.05), (100000, 0.18), (150000, 0.47), (200000, 0.55), (250000, 0.83)):
            snap = tmp / 'step{:07d}.npz'.format(step)
            snap.write_bytes(str(step).encode())
            rows.append({'snapshot': str(snap), 'train_env_steps': step, 'episodes': 100, 'success_rate': rate,
                         'success_rate_when_push_needed': rate})
        (tmp / 'eval.json').write_text(json.dumps(rows))
        cmd = [sys.executable, str(ROOT / 'experiments/pick_teacher.py'), '--eval', str(tmp / 'eval.json'),
               '--teachers-dir', str(tmp / 'teachers'), '--record', str(tmp / 'pick.json')]
        out = subprocess.run(cmd, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-500:]
        assert (tmp / 'teachers/pickandplace_medium.npz').read_bytes() == b'150000'
        assert (tmp / 'teachers/pickandplace_weak.npz').read_bytes() == b'100000'
        picks = json.loads((tmp / 'pick.json').read_text())['picks']
        assert [p['train_env_steps'] for p in picks] == [150000, 100000]
        (tmp / 'teachers/pickandplace_weak.npz').write_bytes(b'other')
        out = subprocess.run(cmd, capture_output=True, text=True)
        assert out.returncode == 2 and '--force' in out.stderr
        rows[0]['episodes'] = 10
        (tmp / 'eval.json').write_text(json.dumps(rows))
        out = subprocess.run(cmd + ['--force'], capture_output=True, text=True)
        assert out.returncode == 2 and 'fewer than 100' in out.stderr


def test_wrappers_refuse_gpu0_and_unknown_teachers():
    env = dict(os.environ, LAB_GPU_INDEX='0')
    out = subprocess.run(['bash', str(ROOT / 'scripts/train_pickandplace_teacher.sh'), 'smoke'],
                         cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 2 and 'only GPU 1' in out.stderr, out.stderr
    out = subprocess.run(['bash', str(ROOT / 'scripts/run_fetchpush_ibrl_compare.sh'), '--teacher',
                          'teachers/strong.npz', '--validate-only'], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 2 and 'Unknown teacher' in out.stderr, out.stderr



# ----- Fairness check D1: student + teacher evaluation for every arm --------------------------------

class _LineEnv:
    """1-D stand-in for a goal env: success if the position reaches the goal within 50 steps."""
    def __init__(self, dims):
        self.obs_dim, self.goal_dim = dims
        self.rng = np.random.default_rng(0)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t, self.pos = 0, 0.0
        self.goal = self.rng.uniform(1, 2)
        return self._obs(), {}

    def _obs(self):
        o = np.zeros(self.obs_dim)
        o[0] = self.pos
        g = np.zeros(self.goal_dim)
        g[0] = self.goal
        return {'observation': o, 'desired_goal': g, 'achieved_goal': o[:self.goal_dim]}

    def step(self, action):
        self.pos = min(self.pos + 0.1 * float(action[0]), self.goal)  # stops at the goal
        self.t += 1
        ok = abs(self.pos - self.goal) < 0.1
        return self._obs(), 0.0, False, self.t >= 50, {'is_success': float(ok)}


class _ScoreAgent:
    """Student always outputs -1; the critic scores an action by its first component."""
    def act(self, x):
        return -np.ones(4)

    def min_q(self, x, actions):
        return np.asarray(actions)[:, 0].astype(float)


class _ForwardTeacher:
    def __init__(self):
        self.calls = 0

    def actions(self, states, goals):
        self.calls += 1
        return np.ones((len(states), 4))


def test_assisted_evaluation_picks_the_larger_q_and_leaves_training_alone():
    from repro.evaluate import evaluate_assisted
    from repro.normalizer import Normalizer
    config = _config()
    env = config['environment']
    normalizer = Normalizer(config)
    teacher = _ForwardTeacher()
    np.random.seed(123)
    torch.manual_seed(123)
    random.seed(123)
    expect = (np.random.random(), torch.rand(1).item(), random.random())
    np.random.seed(123)
    torch.manual_seed(123)
    random.seed(123)
    before = normalizer.state_dict()
    metrics, records = evaluate_assisted(_ScoreAgent(), normalizer, _LineEnv((env['observation_dim'], env['desired_goal_dim'])),
                                         config, 0, 5000, teacher)
    assert (np.random.random(), torch.rand(1).item(), random.random()) == expect  # training RNG untouched
    assert normalizer.state_dict()['obs']['count'] == before['obs']['count']
    # Teacher action (+1) has the larger Q at every step, so every episode is teacher-driven and succeeds.
    assert metrics['eval/assisted_teacher_fraction'] == 1.0 and metrics['eval/assisted_success_rate'] == 1.0
    assert len(records) == config['evaluation']['episodes'] and teacher.calls == metrics['eval/assisted_steps_this_evaluation']

    class _StudentFirst(_ScoreAgent):
        def min_q(self, x, actions):
            return -np.asarray(actions)[:, 0].astype(float)
    metrics, _ = evaluate_assisted(_StudentFirst(), normalizer, _LineEnv((env['observation_dim'], env['desired_goal_dim'])),
                                   config, 0, 5000, teacher)
    assert metrics['eval/assisted_teacher_fraction'] == 0.0 and metrics['eval/assisted_success_rate'] == 0.0


def test_eval_assisted_flag_in_launcher_and_run_exp2():
    out = _launcher('--teacher', 'teachers/medium.npz', '--arms', 'E1,IH,IS', '--seeds', '0', '--run-root',
                    '/nonexistent', '--eval-assisted')
    assert out.returncode == 0, out.stderr[-500:]
    info = json.loads(out.stdout)
    assert info['eval_assisted'] is True
    assert all(cmd[-1] == '--eval-assisted' for cmd in info['commands'].values())
    assert info['commands']['E1'][:-1] == ['--ema-form', 'linear', '--p0', '0.6', '--probe-every', '5', '--ema-alpha', '0.02']
    out = _launcher('--teacher', 'teachers/medium.npz', '--arms', 'A0', '--seeds', '0', '--run-root', '/nonexistent',
                    '--eval-assisted')
    assert out.returncode == 2 and 'needs a teacher arm' in out.stderr
    env = dict(os.environ, SPRED_REPO_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES='')
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run([sys.executable, '-m', 'repro.run_exp2', '--config', str(CONFIG_PATH), '--mode', 'learner',
                              '--seed', '0', '--share-gpu', '--no-fixed-demos', '--eval-assisted', '--directory', tmp + '/r'],
                             cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 2 and '--eval-assisted needs a teacher' in out.stderr, out.stderr[-500:]



# ----- C4: segments (who executes is decided once per segment) -------------------------------------

class _CountTeacher:
    meta = {}

    def __init__(self):
        self.queries = 0

    def query(self, states, goals):
        self.queries += len(states)
        return np.ones((len(states), 4))


class _GapAgent:
    """min_q with a pseudo-random sign per call, so hard/soft decisions vary."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def min_q(self, inputs, actions):
        return self.rng.normal(size=len(actions)) if np.asarray(actions).max() > 0 else np.zeros(len(actions))


def _run_selector(mode, segment, episodes=40, horizon=50, seed=3, **kw):
    from repro.execution import ActionSelector
    teacher = _CountTeacher()
    selector = ActionSelector(mode, teacher, seed=seed, segment=segment, **kw)
    agent = _GapAgent(seed)
    uses = []
    for e in range(episodes):
        row = []
        for t in range(horizon):
            a = selector.choose(agent, np.zeros((1, 28)), np.zeros((1, 25)), np.zeros((1, 3)), -np.ones((1, 4)))
            row.append(bool(a[0, 0] > 0))
        selector.end_episode(None, None, np.zeros((horizon + 1, 25)), np.zeros(3), np.zeros(horizon), success=e % 3 == 0)
        uses.append(row)
    return np.array(uses), selector, teacher


def test_segment_one_makes_the_same_draws_as_per_step():
    ema = dict(probe_every=5, ema_alpha=0.02, p0=0.6, ema_form='linear')
    a, sa, _ = _run_selector('ema', None, **ema)
    b, sb, _ = _run_selector('ema', 1, **ema)
    assert np.array_equal(a, b) and sa.teacher_total == sb.teacher_total
    assert abs(sa.success_ema - sb.success_ema) == 0
    for mode in ('hard', 'soft'):
        a, sa, ta = _run_selector(mode, None, temperature=0.2)
        b, sb, tb = _run_selector(mode, 1, temperature=0.2)
        assert np.array_equal(a, b) and ta.queries == tb.queries, mode


def test_segment_ten_holds_the_decision_and_cuts_at_the_episode_end():
    ema = dict(probe_every=5, ema_alpha=0.02, p0=0.6, ema_form='linear')
    uses, sel, teacher = _run_selector('ema', 10, horizon=25, **ema)
    for row in uses:
        for start in (0, 10, 20):  # segments 10, 10, 5; a new one at every episode start
            block = row[start:start + 10]
            assert block.all() or not block.any()
    assert not uses[::5].any()  # probe episodes: learner only
    assert sel.seg_count == 40 * 3 and teacher.queries == sel.teacher_total  # lazy: queries = teacher steps
    m = sel.metrics()
    assert abs(m['exec/segment_mean_length'] - 25 / 3) < 1e-9


def test_segment_mix_lengths_and_teacher_share():
    ema = dict(probe_every=5, ema_alpha=0.02, p0=0.6, ema_form='linear')
    uses, sel, _ = _run_selector('ema', 'mix', episodes=400, **ema)
    hist = sel.seg_hist[1:]
    assert hist.sum() == sel.seg_count and sel.seg_hist[0] == 0 and (hist > 0).all()
    assert hist.min() > 0.7 * hist.mean() and hist.max() < 1.3 * hist.mean()  # about uniform on 1..10
    # Truncation at the episode end shortens some segments, so the mean is a bit below 5.5.
    assert 4.5 < sel.metrics()['exec/segment_mean_length'] < 5.6
    # Teacher share of non-probe steps stays p (0.6 here; the probe EMA stays near 0 early on).
    k1, _, _ = _run_selector('ema', 1, episodes=400, **ema)
    nonprobe = np.arange(400) % 5 != 0
    share_mix, share_k1 = uses[nonprobe].mean(), k1[nonprobe].mean()
    assert abs(share_mix - share_k1) < 0.06, (share_mix, share_k1)


def test_segment_q_rule_asks_the_teacher_only_when_needed():
    uses, sel, teacher = _run_selector('hard', 10, temperature=0.2)
    for row in uses:
        for start in range(0, 50, 10):
            block = row[start:start + 10]
            assert block.all() or not block.any()
    # One query per segment start, plus the other 9 steps of each teacher segment.
    assert teacher.queries == sel.seg_count + 9 * sel.seg_teacher
    m = sel.metrics()
    assert np.isfinite(m['exec/q_gap_mean']) and 0 <= m['exec/segment_teacher_fraction'] <= 1


def test_segment_arguments_and_launcher_arms():
    from repro.execution import ActionSelector
    for kw in (dict(mode='random', segment=10), dict(mode='hard', segment=0), dict(mode='aeg', segment='mix')):
        try:
            ActionSelector(kw['mode'], _CountTeacher(), segment=kw['segment'], block_size=25)
        except ValueError:
            continue
        raise AssertionError('accepted {}'.format(kw))
    out = _run_exp2('--mode', 'random', '--no-fixed-demos', '--segment', '10')
    assert out.returncode == 2 and '--segment belongs to' in out.stderr, out.stderr[-400:]
    out = _run_exp2('--mode', 'hard', '--no-fixed-demos', '--segment', 'x')
    assert out.returncode == 2 and 'positive integer or mix' in out.stderr, out.stderr[-400:]
    out = _launcher('--teacher', 'teachers/medium.npz', '--batch', '8', '--seeds', '0', '--run-root', '/nonexistent')
    info = json.loads(out.stdout)
    assert info['arms'] == ['E1K10', 'E1MX', 'ISK10', 'ISMX']
    assert info['commands']['E1MX'][-2:] == ['--segment', 'mix'] and info['commands']['ISK10'][-2:] == ['--segment', '10']
    out = _launcher('--teacher', 'teachers/medium.npz', '--arms', 'E1K1,ISK1', '--seeds', '0', '--run-root', '/nonexistent')
    cmd = json.loads(out.stdout)['commands']
    assert cmd['E1K1'][:-2] == ['--ema-form', 'linear', '--p0', '0.6', '--probe-every', '5', '--ema-alpha', '0.02']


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
