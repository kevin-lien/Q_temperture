"""Unified K=8 launcher for FetchPush Live Q-filter BC (lambda1=lambda2=1.0, no fixed demos):
  - 5 seeds (0..4) with teachers/medium.npz (54% teacher) to 500,000 steps
  - 5 seeds (0..4) with teachers/weak.npz   (18% teacher) to 1,000,000 steps

Runs up to --max-concurrent (default 8) serial workers on one selected GPU so both
teacher levels overlap cleanly and finish in ~1.6-1.7h.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(os.environ['SPRED_REPO_ROOT'])
sys.path.insert(0, str(ROOT))

from experiments.exp2_nodemo import (
    gpu_compute_processes,
    gpu_telemetry,
    last_json_line,
    taipei_now,
    write_summary,
)
from repro.config import file_hash, load_config
from repro.runtime import implementation_manifest, validate_runtime, write_json

CONFIG_REL = 'configs/exp2/serial-imitate-eq.yaml'
SEEDS = (0, 1, 2, 3, 4)


def status_block(schedule, children, done_status, uuid):
    running = sum(c.poll() is None for c in children.values())
    finished = len(done_status)
    lines = ['[{}] Exp2-BC-Eq-K8 on {} ({} running, {}/{} finished | GPU: {})'.format(
        taipei_now(), uuid, running, finished, len(schedule), gpu_telemetry(uuid))]
    for row in schedule:
        key = row['key']
        tag = '{:<6} s{}'.format(row['teacher_name'], row['training_seed'])
        if key in done_status:
            lines.append('  {}  {}'.format(tag, done_status[key]))
            continue
        if key not in children:
            lines.append('  {}  queued'.format(tag))
            continue
        progress = last_json_line(Path(row['directory']) / 'terminal-progress.jsonl')
        if progress is None:
            lines.append('  {}  starting'.format(tag))
            continue
        score = progress.get('eval_success_rate')
        lines.append('  {}  step={:>9,}/{:<9,} SPS={:>6.1f} avg_SPS={:>6.1f} eval={} phase={}'.format(
            tag, progress['train_env_steps'], row['max_env_steps'],
            progress.get('sps', 0.0), progress.get('average_sps', 0.0),
            'pending' if score is None else '{:.3f}'.format(score), progress.get('phase')))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-concurrent', type=int, default=8)
    parser.add_argument('--status-interval', type=float, default=30.0)
    parser.add_argument('--medium-root', default=str(Path(os.environ['SPRED_OUTPUT_ROOT']) / 'exp2-nodemo-bc-eq-medium'))
    parser.add_argument('--weak-root', default=str(Path(os.environ['SPRED_OUTPUT_ROOT']) / 'exp2-nodemo-bc-eq-weak'))
    args = parser.parse_args()

    if not 1 <= args.max_concurrent <= 8:
        parser.error('--max-concurrent must be between 1 and 8')

    cfg_path = (ROOT / CONFIG_REL).resolve()
    cfg = validate_runtime(load_config(cfg_path))
    assert cfg['environment']['num_envs'] == 1
    cfg_sha = file_hash(cfg_path)

    med_root = Path(args.medium_root).resolve()
    weak_root = Path(args.weak_root).resolve()
    med_root.mkdir(parents=True, exist_ok=True)
    weak_root.mkdir(parents=True, exist_ok=True)

    # Order: 5 medium@500k first, then 5 weak@1M -> at K=8, 5 medium + 3 weak start immediately,
    # and the last 2 weak start as soon as medium finishes (~45-50 min).
    schedule = []
    for seed in SEEDS:
        schedule.append({
            'key': ('medium', seed),
            'teacher_name': 'medium',
            'teacher_path': str((ROOT / 'teachers/medium.npz').resolve()),
            'label': 'Live Q-filter BC [1:1] (no demo)',
            'training_seed': seed,
            'max_env_steps': 500000,
            'stop_after': 500000,
            'config_path': str(cfg_path),
            'config_sha256': cfg_sha,
            'directory': str(med_root / f's1-bc_eq-{seed}'),
        })
    for seed in SEEDS:
        schedule.append({
            'key': ('weak', seed),
            'teacher_name': 'weak',
            'teacher_path': str((ROOT / 'teachers/weak.npz').resolve()),
            'label': 'Live Q-filter BC [1:1] (no demo, weak)',
            'training_seed': seed,
            'max_env_steps': 1000000,
            'stop_after': None,
            'config_path': str(cfg_path),
            'config_sha256': cfg_sha,
            'directory': str(weak_root / f's1-bc_eq-{seed}'),
        })

    uuid = os.environ['SPRED_GPU_UUID']
    busy = gpu_compute_processes(uuid)
    if busy:
        parser.error('Selected GPU already runs compute processes: ' + '; '.join(busy))

    implementation = implementation_manifest(ROOT)
    lock_path = Path(os.environ['SPRED_OUTPUT_ROOT']) / 'selected-gpu.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another launcher already holds ' + str(lock_path))

        pending = list(schedule)
        done_status, children, logs, stop, failed = {}, {}, {}, [], []

        def forward_stop(signum, frame):
            if not stop:
                stop.append(signum)
                print('Stop requested; waiting for active workers to finish current episode.', flush=True)
            for child in children.values():
                if child.poll() is None:
                    child.send_signal(signum)

        handlers = {s: signal.signal(s, forward_stop) for s in (signal.SIGINT, signal.SIGTERM)}
        next_status = 0.0
        med_summarized = False
        try:
            while pending or any(c.poll() is None for c in children.values()):
                for key, child in list(children.items()):
                    if key not in done_status and child.poll() is not None:
                        code = child.returncode
                        row = next(r for r in schedule if r['key'] == key)
                        rj = Path(row['directory']) / 'run.json'
                        st = json.loads(rj.read_text()).get('status') if rj.exists() else 'unknown'
                        done_status[key] = '{} (exit={})'.format(st, code)
                        print('[{}] DONE teacher={} seed={} status={} exit={}'.format(
                            taipei_now(), key[0], key[1], st, code), flush=True)
                        if code != 0:
                            failed.append((key, code, row['directory']))
                            pending.clear()
                if not med_summarized and all(('medium', s) in done_status for s in SEEDS):
                    write_summary(med_root, ['bc_eq'], list(SEEDS), target_steps=500000)
                    med_summarized = True
                    print('[{}] MEDIUM (54% teacher, 500k) 5/5 COMPLETED & SUMMARIZED.'.format(taipei_now()), flush=True)

                running = sum(c.poll() is None for c in children.values())
                while pending and running < args.max_concurrent and not stop and not failed:
                    row = pending.pop(0)
                    key = row['key']
                    directory = Path(row['directory'])
                    directory.mkdir(parents=True, exist_ok=True)
                    command = [
                        sys.executable, '-m', 'repro.run_exp2',
                        '--config', row['config_path'],
                        '--mode', 'learner',
                        '--teacher', row['teacher_path'],
                        '--seed', str(row['training_seed']),
                        '--stage', 'pilot',
                        '--label', row['label'],
                        '--share-gpu',
                        '--no-fixed-demos',
                        '--imitate',
                        '--directory', str(directory),
                    ] + (['--stop-after-env-steps', str(row['stop_after'])] if row['stop_after'] else [])
                    logs[key] = open(directory / 'console.log', 'ab')
                    children[key] = subprocess.Popen(
                        command, stdout=logs[key], stderr=subprocess.STDOUT, start_new_session=True,
                    )
                    print('[{}] START teacher={} seed={} target={:,} -> {}/console.log'.format(
                        taipei_now(), key[0], key[1], row['max_env_steps'], directory), flush=True)
                    running += 1

                if stop:
                    pending.clear()
                if time.monotonic() >= next_status:
                    print(status_block(schedule, children, done_status, uuid), flush=True)
                    next_status = time.monotonic() + args.status_interval
                time.sleep(1.0)
        finally:
            for s, h in handlers.items():
                signal.signal(s, h)
            for handle in logs.values():
                handle.close()

        print(status_block(schedule, children, done_status, uuid), flush=True)
        if not med_summarized:
            write_summary(med_root, ['bc_eq'], list(SEEDS), target_steps=500000)
        write_summary(weak_root, ['bc_eq'], list(SEEDS), target_steps=1000000)
        if failed:
            raise SystemExit('At least one worker failed: ' + str(failed))
        print('[{}] ALL 10 EXP2-BC-EQ RUNS COMPLETED (medium@500k + weak@1M).'.format(taipei_now()), flush=True)


if __name__ == '__main__':
    main()
