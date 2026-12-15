"""exp5 FetchPush: BC teacher (25% / 50%) + expert demos preloaded into the student's replay
(roadmap/exp5_bc_teacher_qfilter.md). Same four arms as the StackCube BC-50 run:

  e1               E1, EMA linear p0 0.6, probe every 5th episode, alpha 0.02      configs/exp2/serial.yaml
  lqbc             Live Q-filter BC: student acts, Q-filtered BC on live teacher labels (lambda1 = lambda2 = 1)
                                                                                     configs/exp2/serial-imitate-eq.yaml
  ibrl_soft        IBRL soft: execution + TD-target bootstrap, T = 0.2              configs/exp2/serial.yaml
  jsrl_curriculum  JSRL, curriculum on training returns (repro/jsrl.py defaults)    configs/exp2/serial.yaml
  a0               optional: student only, demos preloaded, no teacher              configs/exp2/serial.yaml

Every arm: serial collector, --no-fixed-demos --preload-demos <expert pkl> (the demos the BC teacher was trained
on, successful episodes only), same TD3 learner and exploration (Gaussian sigma 0.1), seeds 0-3.

Dry run by default (prints the plan as JSON); --run starts the workers, at most --max-concurrent at a time.
Start it through scripts/exp5_fetch.sh (GPU 1 only, CPU cores 0-9, detached).
Output: runs/exp5-fetchpush/<teacher tag>/<arm>-s<seed>/ (+ console.log), plan.json and status.jsonl in the root.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEMOS = 'DemoQuality/FetchPush-v2_expert.pkl'
TEACHERS = {'bc50': 'teachers/fetchpush_bc50.npz', 'bc25': 'teachers/fetchpush_bc25.npz'}
E1 = ['--ema-form', 'linear', '--p0', '0.6', '--probe-every', '5', '--ema-alpha', '0.02']
# arm: (W&B label, --mode, config, extra args, needs teacher)
ARMS = {
    'e1': ('E1 linear', 'ema', 'configs/exp2/serial.yaml', E1, True),
    'lqbc': ('Live Q-filter BC', 'learner', 'configs/exp2/serial-imitate-eq.yaml', ['--imitate'], True),
    'ibrl_soft': ('IBRL soft T=0.2', 'soft', 'configs/exp2/serial.yaml',
                  ['--temperature', '0.2', '--bootstrap', 'soft'], True),
    'jsrl_curriculum': ('JSRL curriculum', 'jsrl_curriculum', 'configs/exp2/serial.yaml', [], True),
    'a0': ('A0 student only', 'learner', 'configs/exp2/serial.yaml', [], False),
}
DEFAULT_ARMS = ('e1', 'lqbc', 'ibrl_soft', 'jsrl_curriculum')
EVAL_EVERY = 5000


def taipei_now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_plan(teacher_tag, arms, seeds, steps, run_root, python, data_root):
    teacher = ROOT / TEACHERS[teacher_tag]
    demos = Path(data_root) / DEMOS
    runs = []
    for seed in seeds:  # seed-major: an interrupted batch still has every arm for the first seeds
        for arm in arms:
            label, mode, config, extra, needs_teacher = ARMS[arm]
            directory = Path(run_root) / '{}-s{}'.format(arm, seed)
            cmd = [python, '-m', 'repro.run_exp2', '--config', config, '--mode', mode, '--seed', str(seed),
                   '--stage', 'pilot', '--label', 'exp5 {} {}'.format(teacher_tag, label),
                   '--directory', str(directory), '--share-gpu', '--no-fixed-demos',
                   '--preload-demos', str(demos), '--stop-after-env-steps', str(steps)] + list(extra)
            if needs_teacher:
                cmd += ['--teacher', str(teacher)]
            runs.append({'arm': arm, 'seed': seed, 'directory': str(directory), 'command': cmd})
    return {'experiment': 'exp5', 'task': 'fetchpush', 'teacher_tag': teacher_tag, 'teacher': str(teacher),
            'teacher_sha256': sha256(teacher), 'teacher_record': json.loads(teacher.with_suffix('.json').read_text()),
            'preload_demos': str(demos), 'preload_demos_sha256': sha256(demos), 'steps': steps,
            'eval_every_env_steps': EVAL_EVERY, 'arms': list(arms), 'seeds': list(seeds), 'runs': runs,
            'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
                                         capture_output=True).stdout.strip() or None,
            'host': os.uname().nodename, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'planned_at_taipei': taipei_now()}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--teacher', choices=sorted(TEACHERS), required=True, help='bc50 or bc25')
    p.add_argument('--arms', default=','.join(DEFAULT_ARMS), help='comma list of ' + ', '.join(ARMS))
    p.add_argument('--seeds', default='0,1,2,3')
    p.add_argument('--steps', type=int, default=1_000_000, help='per run; 20000 for a smoke run')
    p.add_argument('--run-root', default=None, help='default runs/exp5-fetchpush/<teacher>')
    p.add_argument('--max-concurrent', type=int, default=10, help='serial workers at once (<= 16)')
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--data-root', default=os.environ.get('SPRED_DATA_ROOT', str(ROOT / 'Demonstrations')))
    p.add_argument('--run', action='store_true', help='start the workers (default: print the plan only)')
    a = p.parse_args(argv)
    a.arms = [x for x in a.arms.split(',') if x]
    a.seeds = [int(x) for x in a.seeds.split(',') if x]
    if not a.arms or len(set(a.arms)) != len(a.arms) or not set(a.arms) <= set(ARMS):
        p.error('--arms must be distinct names from: ' + ', '.join(ARMS))
    if not a.seeds or len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0:
        p.error('--seeds must be distinct nonnegative integers')
    if a.steps < EVAL_EVERY or a.steps % EVAL_EVERY or a.steps > 1_000_000:
        p.error('--steps must be a multiple of {} and at most 1,000,000 (YAML budget)'.format(EVAL_EVERY))
    if not 1 <= a.max_concurrent <= 16:
        p.error('--max-concurrent must be 1-16')
    a.run_root = Path(a.run_root or ROOT / 'runs' / 'exp5-fetchpush' / a.teacher).resolve()
    return a


def main(argv=None):
    a = parse_args(argv)
    plan = build_plan(a.teacher, a.arms, a.seeds, a.steps, a.run_root, a.python, a.data_root)
    print(json.dumps({k: v for k, v in plan.items() if k != 'runs'}, indent=2))
    for r in plan['runs']:
        print(' '.join(r['command']))
    if not a.run:
        print('\nDry run: add --run to start {} runs.'.format(len(plan['runs'])))
        return
    if any(Path(r['directory']).exists() for r in plan['runs']):
        raise SystemExit('A run directory already exists under {}: use a fresh --run-root'.format(a.run_root))
    a.run_root.mkdir(parents=True, exist_ok=True)
    (a.run_root / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    status = (a.run_root / 'status.jsonl').open('a')

    def note(**row):
        row['time_taipei'] = taipei_now()
        status.write(json.dumps(row) + '\n')
        status.flush()
        print(json.dumps(row), flush=True)

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    pending, children, failed = list(plan['runs']), {}, []
    note(event='batch_start', runs=len(pending), max_concurrent=a.max_concurrent)
    while pending or children:
        for key, (proc, row, log) in list(children.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del children[key]
            note(event='done', arm=row['arm'], seed=row['seed'], exit=code, directory=row['directory'])
            if code != 0:
                failed.append(key)
        if stop or failed:
            pending.clear()  # finish what runs, start nothing new
        while pending and len(children) < a.max_concurrent:
            row = pending.pop(0)
            Path(row['directory']).mkdir(parents=True)
            log = open(Path(row['directory']) / 'console.log', 'ab')
            proc = subprocess.Popen(row['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            children[(row['arm'], row['seed'])] = (proc, row, log)
            note(event='start', arm=row['arm'], seed=row['seed'], pid=proc.pid, directory=row['directory'])
        if stop:
            for proc, _, _ in children.values():
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)  # workers finish the episode and save state
        time.sleep(5)
    note(event='batch_end', failed=[list(k) for k in failed], stopped=bool(stop))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
