"""CPU tests for exp5 FetchPush: demo preload (repro/data.py, repro/train.py, repro/run_exp2.py) and the
launcher experiments/exp5_fetch.py.

  CUDA_VISIBLE_DEVICES="" python experiments/test_exp5_fetch.py      (no pytest needed)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

from repro.config import load_config  # noqa: E402
from repro.data import load_preload_demos, preload_replay  # noqa: E402
from repro.normalizer import Normalizer  # noqa: E402
from repro.replay import Replay  # noqa: E402

EXPERT = ROOT / 'Demonstrations/DemoQuality/FetchPush-v2_expert.pkl'
SLIDE = ROOT / 'Demonstrations/Main/FetchSlide-v2.pkl'
CONFIG = ROOT / 'configs/exp2/serial.yaml'


def test_preload_keeps_successful_episodes_only():
    rows, info = load_preload_demos(EXPERT, 50)
    assert info['episodes_in_file'] == 100 and info['episodes'] == 100 and info['rows'] == len(rows) == 5000
    assert len(info['sha256']) == 64 and info['success_only'] and not info['her']
    rows, info = load_preload_demos(SLIDE, 50)
    assert info['episodes_in_file'] == 100 and info['episodes'] == 53 and len(rows) == 53 * 50
    assert all(float(rows[i + 49][2]) == 0.0 for i in range(0, len(rows), 50))  # each kept episode ends in success


def test_preload_fills_replay_and_normaliser():
    config = load_config(CONFIG)
    rows, _ = load_preload_demos(EXPERT, 50)
    replay, norm = Replay(config['shared']['replay']['capacity_rows']), Normalizer(config)
    preload_replay(replay, norm, rows, 50)
    assert len(replay) == 5000 and norm.obs.count == 5000 and norm.goal.count == 5000
    eps = replay.arrays['episode'][:5000]
    assert eps[0] == -1 and eps[49] == -1 and eps[50] == -2 and eps[-1] == -100
    assert not replay.arrays['her'][:5000].any()
    np.testing.assert_allclose(replay.arrays['state'][0], rows[0][0])
    np.testing.assert_allclose(replay.arrays['action'][4999], rows[4999][1])
    batch = replay.sample(256, True)  # demo rows are ordinary online rows for every arm
    assert batch['state'].shape == (256, 25)
    try:
        preload_replay(replay, norm, rows, 50)
    except ValueError as exc:
        assert 'empty replay' in str(exc)
    else:
        raise AssertionError('preload into a filled replay must fail')


def test_preloaded_rows_do_not_count_toward_warmup():
    """Warmup (10240 replay rows incl. HER, 'gt') counts online rows only, as ManiSkill's --learning-starts."""
    from repro.train import ready_for_update
    config = load_config(CONFIG)
    rows, _ = load_preload_demos(EXPERT, 50)
    replay, norm = Replay(config['shared']['replay']['capacity_rows']), Normalizer(config)
    preload_replay(replay, norm, rows, 50)
    pre = len(replay)
    row = rows[0]
    for _ in range(10240):
        replay.add(*row)
    assert ready_for_update(config, 'qfilter', 5120, replay, True) is True      # old count: 15240 rows
    assert ready_for_update(config, 'qfilter', 5120, replay, True, pre) is False  # online rows: 10240, not > 10240
    replay.add(*row)
    assert ready_for_update(config, 'qfilter', 5121, replay, True, pre) is True
    assert ready_for_update(config, 'qfilter', 5121, replay, False, pre) is False  # episode_end schedule


def test_train_run_rejects_bad_preload_combinations():
    from repro.train import run
    for kwargs, msg in [({'use_fixed_demos': True}, 'replace the fixed demo buffer'),
                        ({'use_fixed_demos': False, 'resume': 'x'}, 'new serial runs only')]:
        try:
            run({'environment': {'num_envs': 1}}, None, 'qfilter', 'pilot', 0, '/nonexistent', preload=str(EXPERT),
                **kwargs)
        except ValueError as exc:
            assert msg in str(exc), exc
        else:
            raise AssertionError('expected ValueError: ' + msg)
    try:
        run({'environment': {'num_envs': 32}}, None, 'qfilter', 'pilot', 0, '/nonexistent', preload=str(EXPERT),
            use_fixed_demos=False)
    except ValueError as exc:
        assert 'serial runs only' in str(exc)
    else:
        raise AssertionError('parallel preload must fail')


def _run_exp2(*extra):
    env = dict(os.environ, SPRED_REPO_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES='')
    with tempfile.TemporaryDirectory() as tmp:
        return subprocess.run([sys.executable, '-m', 'repro.run_exp2', '--config', str(CONFIG), '--seed', '0',
                               '--share-gpu', '--teacher', str(ROOT / 'teachers/fetchpush_bc50.npz'),
                               '--directory', tmp + '/run', *extra],
                              cwd=ROOT, env=env, capture_output=True, text=True)


def test_run_exp2_preload_arguments():
    out = _run_exp2('--mode', 'ema', '--preload-demos', str(EXPERT))
    assert out.returncode == 2 and 'add --no-fixed-demos' in out.stderr, out.stderr[-400:]
    out = _run_exp2('--mode', 'ema', '--no-fixed-demos', '--preload-demos', '/nonexistent.pkl')
    assert out.returncode == 2 and 'does not exist' in out.stderr, out.stderr[-400:]
    out = _run_exp2('--mode', 'soft', '--bootstrap', 'soft', '--no-fixed-demos', '--teacher-query-budget', '10',
                    '--preload-demos', str(EXPERT))
    assert out.returncode == 2 and 'not combined' in out.stderr, out.stderr[-400:]


def test_bc_teacher_loads_in_fetch_runtime():
    from repro.teacher import Teacher
    t = Teacher(ROOT / 'teachers/fetchpush_bc50.npz', load_config(CONFIG))
    assert len(t.layers) == 4 and t.actions(np.zeros((3, 25)), np.zeros((3, 3))).shape == (3, 4)
    rec = json.loads((ROOT / 'teachers/fetchpush_bc50.json').read_text())
    assert rec['kind'] == 'bc_ibrl' and abs(rec['success_at_end'] - 0.508) < 0.01


def test_launcher_plan():
    from experiments import exp5_fetch as L
    with tempfile.TemporaryDirectory() as tmp:
        plan = L.build_plan('bc50', list(L.DEFAULT_ARMS), [0, 1, 2, 3], 1_000_000, tmp, 'PY', str(ROOT / 'Demonstrations'))
        runs = plan['runs']
        assert len(runs) == 16 and [r['arm'] for r in runs[:4]] == list(L.DEFAULT_ARMS)  # seed-major
        assert {r['seed'] for r in runs} == {0, 1, 2, 3}
        for r in runs:
            c = r['command']
            assert c[:3] == ['PY', '-m', 'repro.run_exp2']
            assert '--no-fixed-demos' in c and c[c.index('--preload-demos') + 1].endswith(L.DEMOS)
            assert c[c.index('--stop-after-env-steps') + 1] == '1000000'
            assert c[c.index('--teacher') + 1].endswith('teachers/fetchpush_bc50.npz')
        lq = next(r['command'] for r in runs if r['arm'] == 'lqbc')
        assert '--imitate' in lq and lq[lq.index('--config') + 1] == 'configs/exp2/serial-imitate-eq.yaml'
        assert lq[lq.index('--mode') + 1] == 'learner'
        ib = next(r['command'] for r in runs if r['arm'] == 'ibrl_soft')
        assert ib[ib.index('--bootstrap') + 1] == 'soft' and ib[ib.index('--temperature') + 1] == '0.2'
        e1 = next(r['command'] for r in runs if r['arm'] == 'e1')
        assert e1[e1.index('--mode') + 1] == 'ema' and e1[e1.index('--p0') + 1] == '0.6'
        js = next(r['command'] for r in runs if r['arm'] == 'jsrl_curriculum')
        assert js[js.index('--mode') + 1] == 'jsrl_curriculum' and '--imitate' not in js and '--bootstrap' not in js
        a0 = L.build_plan('bc25', ['a0'], [0], 20000, tmp, 'PY', str(ROOT / 'Demonstrations'))['runs'][0]['command']
        assert '--teacher' not in a0 and a0[a0.index('--mode') + 1] == 'learner'
        assert plan['teacher_record']['bc_step'] == 110000 and len(plan['preload_demos_sha256']) == 64
    for bad in (['--teacher', 'bc50', '--arms', 'e1,zzz'], ['--teacher', 'bc50', '--steps', '12345'],
                ['--teacher', 'bc50', '--steps', '2000000'], ['--teacher', 'bc50', '--seeds', '0,0']):
        try:
            L.parse_args(bad)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(bad)


def test_arms_pass_every_run_exp2_check():
    """Each arm's full command goes through every check of repro.run_exp2 (config contract, lambda2 vs --imitate,
    JSRL restrictions, teacher load, preload) and reaches repro.train.run, which is replaced by a stub here."""
    from experiments import exp5_fetch as L
    stub = ("import sys, json, repro.train as t\n"
            "t.run = lambda config, path, method, stage, seed, d, **k: print('REACHED', json.dumps("
            "{'method': method, 'stage': stage, 'seed': seed, 'fixed': k['use_fixed_demos'], 'preload': k['preload'], "
            "'stop': k['stop_after'], 'mode': k['selector'].describe().get('mode') if k['selector'] else None, "
            "'lambda2': config['methods']['qfilter']['loss']['lambda2']}))\n"
            "sys.argv = ['run_exp2'] + sys.argv[1:]\n"
            "from repro.run_exp2 import main; main()\n")
    with tempfile.TemporaryDirectory() as tmp:
        plan = L.build_plan('bc50', list(L.ARMS), [0], 20000, tmp, sys.executable, str(ROOT / 'Demonstrations'))
        for r in plan['runs']:
            c = r['command']
            assert c[1:3] == ['-m', 'repro.run_exp2']
            out = subprocess.run([sys.executable, '-c', stub] + c[3:], cwd=ROOT, capture_output=True, text=True,
                                 env=dict(os.environ, SPRED_REPO_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES=''))
            line = [x for x in out.stdout.splitlines() if x.startswith('REACHED')]
            assert out.returncode == 0 and line, (r['arm'], out.stderr[-500:])
            got = json.loads(line[0][len('REACHED '):])
            assert got['method'] == 'qfilter' and got['stage'] == 'pilot' and got['stop'] == 20000
            assert got['fixed'] is False and got['preload'].endswith(L.DEMOS)
            assert (got['lambda2'] > 0) == (r['arm'] == 'lqbc'), (r['arm'], got)


def _fake_batch(root, done_steps):
    """plan.json + metrics.jsonl like a real batch: arm e1 (teacher share 0.5) and lqbc (no teacher), seeds 0-1."""
    rec = json.loads((ROOT / 'teachers/fetchpush_bc50.json').read_text())
    (root / 'plan.json').write_text(json.dumps({'steps': 20000, 'seeds': [0, 1], 'arms': ['e1', 'lqbc'],
                                                'teacher': 'teachers/fetchpush_bc50.npz', 'teacher_record': rec}))
    for arm, share in (('e1', 0.5), ('lqbc', 0.0)):
        for seed in (0, 1):
            d = root / '{}-s{}'.format(arm, seed)
            d.mkdir()
            rows = []
            for step in range(1000, done_steps[(arm, seed)] + 1, 1000):
                row = {'train_env_steps': step, 'exec/teacher_steps_total': share * step,
                       'exec/teacher_queries': step if arm == 'lqbc' else share * step}
                if step % 5000 == 0:
                    row['eval/success_rate'] = min(1.0, step / 10000) * (0.9 if seed else 1.0)
                rows.append(row)
            (d / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')


def test_results_figure_and_table():
    from experiments import exp5_fetch_results as R
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / 'bc50'
        root.mkdir()
        _fake_batch(root, {('e1', 0): 20000, ('e1', 1): 20000, ('lqbc', 0): 20000, ('lqbc', 1): 10000})
        try:
            R.main(['--teacher', 'bc50', '--run-root', str(root), '--final'])
        except SystemExit as exc:
            assert 'lqbc-s1' in str(exc)
        else:
            raise AssertionError('--final must refuse a partial batch')
        R.main(['--teacher', 'bc50', '--run-root', str(root)])  # progress figure while running
        out = root / 'progress'
        assert (out / 'fig_compare.png').stat().st_size > 10000
        s = json.loads((out / 'summary.json').read_text())
        assert s['state'].startswith('IN PROGRESS') and abs(s['teacher_success'] - 0.508) < 0.01
        # lqbc-s1 is at 10k (half of the furthest, 20k): kept, so every run is cut at 10k (evals 0.5, 1.0)
        assert 'common step 10,000' in s['state'] and 'none' in s['state']
        e1 = s['arms']['e1']['per_seed']['0']
        assert e1['last_step'] == 10000 and abs(e1['average'] - 0.75) < 1e-9 and e1['teacher_total'] == 5000
        assert not e1['reached_0.8'] and e1['steps_0.8'] == 10000  # unreached: censored at the cut
        assert s['arms']['lqbc']['per_seed']['0']['teacher_total'] == 0
        # a late run (5k < half of 20k) is left out instead of cutting everything to 5k
        late = Path(tmp) / 'late'
        late.mkdir()
        _fake_batch(late, {('e1', 0): 20000, ('e1', 1): 5000, ('lqbc', 0): 20000, ('lqbc', 1): 20000})
        R.main(['--teacher', 'bc50', '--run-root', str(late)])
        ls = json.loads((late / 'progress' / 'summary.json').read_text())
        assert 'common step 20,000' in ls['state'] and 'e1-s1' in ls['state']
        assert set(ls['arms']['e1']['per_seed']) == {'0'} and set(ls['arms']['lqbc']['per_seed']) == {'0', '1'}
        # complete batch: no cut; evals 0.5,1,1,1 -> average 0.875, trailing-5 = 0.5, 0.75, 0.833, 0.875
        _fake_batch(Path(tmp) / 'done', {(a, sd): 20000 for a in ('e1', 'lqbc') for sd in (0, 1)}) \
            if (Path(tmp) / 'done').mkdir() is None else None
        R.main(['--teacher', 'bc50', '--run-root', str(Path(tmp) / 'done'), '--final', '--out', str(Path(tmp) / 'fin')])
        f = json.loads((Path(tmp) / 'fin' / 'summary.json').read_text())
        e1 = f['arms']['e1']['per_seed']['0']
        assert f['state'] == 'complete' and abs(e1['average'] - 0.875) < 1e-9 and e1['steps_0.8'] == 15000
        assert not e1['reached_0.9'] and e1['steps_0.9'] == 20000 and e1['teacher_0.8'] == 7500
        assert '| EMA linear (ours) − Live Q-filter BC | 2 |' in (out / 'summary.md').read_text()
        run = R.load_run(root / 'e1-s0', 20000)
        np.testing.assert_allclose(run['frac'], 0.5)  # per-interval teacher share from the running total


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
