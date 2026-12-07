"""Run several method/seed runs AT THE SAME TIME on one selected GPU (non-formal).

Each run is an independent worker process with its own learner, replay, environments,
checkpoints and W&B run -- exactly the same training code as the serial launcher
(repro.train.run). Only the scheduling differs: runs overlap in time and share the
GPU and the CPU, so per-run SPS is lower while total wall-clock time is shorter.

Use scripts/train_concurrent.sh (selects the GPU, loads .env, sets XLA variables).
Formal runs stay on the gated serial launcher (scripts/train.sh).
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

from repro.config import METHODS, file_hash, load_config
from repro.launch import ALL_METHODS_EXECUTION_ORDER
from repro.runtime import implementation_manifest, validate_runtime, write_json


def last_json_line(path):
    """Last line of a growing JSONL file without reading the whole file."""
    try:
        with open(path, 'rb') as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - 4096))
            lines = stream.read().splitlines()
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError, IndexError):
        return None


def compute_processes(uuid):
    output = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
                             '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in output.splitlines() if line.strip().startswith(uuid)]


def status_block(rows, children):
    stamp = time.strftime('%H:%M:%S')
    lines = ['[{}] concurrent runs on physical GPU {} ({} running)'.format(
        stamp, os.environ['SPRED_GPU_UUID'], sum(c.poll() is None for c in children.values()))]
    for row in rows:
        key = (row['method'], row['training_seed'])
        progress = last_json_line(Path(row['directory']) / 'terminal-progress.jsonl')
        if key not in children:
            lines.append('  {:<8} seed={:<5} queued'.format(*key))
            continue
        if progress is None:
            lines.append('  {:<8} seed={:<5} starting'.format(*key))
            continue
        score = progress.get('eval_success_rate')
        lines.append('  {:<8} seed={:<5} step={:>9,}/{:<9,} SPS={:>7.1f} avg_SPS={:>7.1f} eval={} phase={}'.format(
            key[0], key[1], progress['train_env_steps'], row['max_env_steps'], progress.get('sps', 0.0),
            progress.get('average_sps', 0.0), 'pending' if score is None else '{:.3f}'.format(score),
            progress.get('phase')))
    return '\n'.join(lines)


def worker(args):
    from repro.train import run
    config = validate_runtime(load_config(args.config))
    run(config, args.config, args.method, args.stage, args.seed[0], args.directory,
        resume=args.resume, video=args.video)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=['interface', 'short', 'pilot', 'formal'], required=True,
                        help='formal only for a frozen serial (num_envs 1) config with a matching PASS '
                             'acceptance (same gate as scripts/train.sh)')
    parser.add_argument('--method', default='all', help='all or comma-separated: ' + ','.join(METHODS))
    parser.add_argument('--seed', type=int, action='append', help='Subset of the declared stage seeds; repeatable')
    parser.add_argument('--run-root', required=True, help='Fresh output directory for this concurrent batch')
    parser.add_argument('--max-concurrent', type=int, help='Runs at once (default: all selected runs)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume every run in --run-root that was paused cleanly (Ctrl+C)')
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--status-interval', type=float, default=30.0, help='Seconds between status tables')
    parser.add_argument('--allow-busy-gpu', action='store_true',
                        help='Start even if other compute processes already use the selected GPU')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--directory', help=argparse.SUPPRESS)
    parser.add_argument('--resume-checkpoint', dest='resume', help=argparse.SUPPRESS)
    args, _ = parser.parse_known_args()
    if args._worker:
        worker(parser.parse_args())
        return
    args = parser.parse_args()

    config = validate_runtime(load_config(args.config))
    methods = list(ALL_METHODS_EXECUTION_ORDER) if args.method == 'all' else args.method.split(',')
    if len(set(methods)) != len(methods) or not set(methods) <= set(METHODS):
        parser.error('Unknown or duplicated method')
    seeds = args.seed or config['stages'][args.stage]['seeds']
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(config['stages'][args.stage]['seeds']):
        parser.error('Seed must be a subset of the predeclared stage seeds')
    base = Path(args.run_root).resolve()
    rows = [{'method': m, 'training_seed': s, 'max_env_steps': config['stages'][args.stage]['max_env_steps'],
             'directory': str(base / '{}-seed{}'.format(m, s))} for m in methods for s in seeds]
    concurrency = args.max_concurrent or len(rows)
    if concurrency < 1:
        parser.error('--max-concurrent must be positive')
    uuid = os.environ['SPRED_GPU_UUID']
    config_sha = file_hash(args.config)
    plan = {'schema_version': 1, 'execution': 'concurrent_single_gpu', 'physical_gpu_uuid': uuid,
            'egl_device_id': os.environ.get('MUJOCO_EGL_DEVICE_ID'), 'config': str(Path(args.config).resolve()),
            'config_sha256': config_sha, 'experiment_version': config['experiment']['version'],
            'stage': args.stage, 'max_concurrent': concurrency, 'runs': rows,
            'num_training_envs_per_run': config['environment'].get('num_envs', 1),
            'note': 'Runs share one GPU and the CPU; per-run SPS is not comparable with serial runs.'}
    base.mkdir(parents=True, exist_ok=True)
    write_json(base / 'concurrent-manifest.json', plan)
    if args.validate_only:
        print(json.dumps({'status': 'VALIDATED_NO_TRAINING', 'manifest': str(base / 'concurrent-manifest.json'),
                          'runs': len(rows), 'max_concurrent': concurrency, 'gpu': uuid}))
        return
    s2 = Path(os.environ['SPRED_OUTPUT_ROOT']) / 's2/acceptance.json'
    if args.stage in ('short', 'pilot', 'formal') and (
            not s2.exists() or json.loads(s2.read_text()).get('status') != 'PASS'):
        parser.error('S2 acceptance must pass before S3 execution')
    if args.stage == 'formal':
        from repro.launch import formal_gate
        problem = formal_gate(config, config_sha)
        if problem:
            parser.error(problem)
    busy = compute_processes(uuid)
    if busy and not args.allow_busy_gpu:
        parser.error('Selected GPU already runs compute processes ({}); pick another GPU or pass '
                     '--allow-busy-gpu'.format('; '.join(busy)))

    implementation_sha = implementation_manifest(os.environ['SPRED_REPO_ROOT'])['sha256']
    pending = []
    for row in rows:
        result = Path(row['directory']) / 'run.json'
        resume = None
        if result.exists():
            previous = json.loads(result.read_text())
            if (previous.get('status') == 'completed' and previous.get('config_sha256') == config_sha
                    and previous.get('implementation_sha256') == implementation_sha):
                print('SKIP already completed: ' + str(result), flush=True)
                continue
            if args.resume and previous.get('status') in ('paused_at_collector_boundary', 'paused_at_episode_boundary'):
                resume = str(Path(row['directory']) / 'checkpoints/latest.pt')
            else:
                parser.error('{} exists with status {}; use a fresh --run-root or --resume'.format(
                    row['directory'], previous.get('status')))
        pending.append((row, resume))
    # Longest-processing-time first: when not everything fits at once, start the slow methods early.
    pending.sort(key=lambda item: -ALL_METHODS_EXECUTION_ORDER.index(item[0]['method']))

    lock_path = Path(os.environ['SPRED_OUTPUT_ROOT']) / 'gpu-{}.concurrent.lock'.format(uuid)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another concurrent launcher already uses this GPU')
        children, logs, stop = {}, {}, []

        def forward(signum, frame):
            if not stop:
                stop.append(signum)
                print('Stop requested; every run finishes its current collector batch and saves a checkpoint. '
                      'Continue later with the same command plus --resume.', flush=True)
            for child in children.values():
                if child.poll() is None:
                    child.send_signal(signum)
        handlers = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)}
        started = time.monotonic()
        next_status = 0.0
        try:
            while pending or any(c.poll() is None for c in children.values()):
                running = sum(c.poll() is None for c in children.values())
                while pending and running < concurrency and not stop:
                    row, resume = pending.pop(0)
                    key = (row['method'], row['training_seed'])
                    Path(row['directory']).mkdir(parents=True, exist_ok=True)
                    command = [sys.executable, '-m', 'repro.launch_concurrent', '--_worker', '--config', args.config,
                               '--stage', args.stage, '--method', row['method'], '--seed', str(row['training_seed']),
                               '--run-root', str(base), '--directory', row['directory']]
                    if resume:
                        command += ['--resume-checkpoint', resume]
                    if args.video:
                        command += ['--video']
                    logs[key] = open(Path(row['directory']) / 'worker.log', 'ab')
                    # New session: a terminal Ctrl+C reaches only the launcher, which forwards it once.
                    children[key] = subprocess.Popen(command, stdout=logs[key], stderr=subprocess.STDOUT,
                                                     start_new_session=True)
                    print('START {} seed={} -> {}/worker.log'.format(key[0], key[1], row['directory']), flush=True)
                    running += 1
                if stop:
                    pending.clear()
                if time.monotonic() >= next_status:
                    print(status_block(rows, children), flush=True)
                    next_status = time.monotonic() + args.status_interval
                time.sleep(1.0)
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
            for handle in logs.values():
                handle.close()
        print(status_block(rows, children), flush=True)
        summary = []
        for row in rows:
            key = (row['method'], row['training_seed'])
            path = Path(row['directory']) / 'run.json'
            status = json.loads(path.read_text()).get('status') if path.exists() else 'not_started'
            code = children[key].returncode if key in children else None
            summary.append({'method': key[0], 'training_seed': key[1], 'status': status, 'exit_code': code})
            print('  {:<8} seed={:<5} status={} exit={}'.format(key[0], key[1], status, code), flush=True)
        plan.update(finished_wall_seconds=time.monotonic() - started, results=summary)
        write_json(base / 'concurrent-manifest.json', plan)
        if any(item['exit_code'] not in (0, None) for item in summary):
            raise SystemExit('At least one run failed; see its worker.log and events.jsonl')


if __name__ == '__main__':
    main()
