"""Experiment 1: Delayed Q-filter activation on FetchPush-v2 (4 arms x 5 seeds).

Arms: open Q-filter at 100k, 200k, 300k, and 500k training environment steps.
Before opening, the BC mask is identically True (unfiltered BC).
Runs up to --max-concurrent independent serial (num_envs=1) workers at once on
one explicitly selected GPU, leaving >=50% of server CPU/RAM/GPU resources free.
"""
import argparse
from datetime import datetime, timezone, timedelta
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

ARMS = (
    ('100k', ROOT / 'configs/exp1/qfilter-open100k.yaml', 100000, 0.0078125, 'qfilter-open100k'),
    ('200k', ROOT / 'configs/exp1/qfilter-open200k.yaml', 200000, 0.0078125, 'qfilter-open200k'),
    ('300k', ROOT / 'configs/exp1/qfilter-open300k.yaml', 300000, 0.0078125, 'qfilter-open300k'),
    ('500k', ROOT / 'configs/exp1/qfilter-open500k.yaml', 500000, 0.0078125, 'qfilter-open500k'),
    ('no_bc', ROOT / 'configs/exp1/qfilter-no-bc.yaml', 0, 0.0, 'qfilter-no_bc'),
    ('always_bc', ROOT / 'configs/exp1/qfilter-always-bc.yaml', 2000000, 0.0078125, 'qfilter-always_bc'),
)
ARM_MAP = {name: (path, step, lam2, prefix) for name, path, step, lam2, prefix in ARMS}
DEFAULT_ARMS = ('100k', '200k', '300k', '500k')
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
MAX_ALLOWED_CONCURRENT = 8  # Cap <= 8 serial workers so >=50% of 20-CPU server stays free.
TAIPEI_TZ = timezone(timedelta(hours=8))


def taipei_now():
    return datetime.now(TAIPEI_TZ).isoformat(timespec='seconds')


def last_json_line(path):
    try:
        with open(path, 'rb') as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - 4096))
            lines = stream.read().splitlines()
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError, IndexError):
        return None


def gpu_compute_processes(uuid):
    output = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader'],
        capture_output=True, text=True, check=True,
    ).stdout
    return [line.strip() for line in output.splitlines() if line.strip().startswith(uuid)]


def gpu_telemetry(uuid):
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '-i', uuid, '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader'], text=True, timeout=5,
        ).strip()
        return out
    except Exception:
        return 'unavailable'


def status_block(schedule, children, done_status, uuid):
    running = sum(c.poll() is None for c in children.values())
    finished = len(done_status)
    lines = ['[{}] Exp1 on {} ({} running, {}/{} finished | GPU: {})'.format(
        taipei_now(), uuid, running, finished, len(schedule), gpu_telemetry(uuid))]
    for row in schedule:
        key = (row['arm'], row['training_seed'])
        if key in done_status:
            lines.append('  arm={:<9} seed={}  {}'.format(key[0], key[1], done_status[key]))
            continue
        if key not in children:
            lines.append('  arm={:<9} seed={}  queued'.format(*key))
            continue
        progress = last_json_line(Path(row['directory']) / 'terminal-progress.jsonl')
        if progress is None:
            lines.append('  arm={:<9} seed={}  starting'.format(*key))
            continue
        score = progress.get('eval_success_rate')
        lines.append('  arm={:<9} seed={}  step={:>9,}/{:<9,} SPS={:>6.1f} avg_SPS={:>6.1f} eval={} phase={}'.format(
            key[0], key[1], progress['train_env_steps'], row['max_env_steps'],
            progress.get('sps', 0.0), progress.get('average_sps', 0.0),
            'pending' if score is None else '{:.3f}'.format(score), progress.get('phase')))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', default=','.join(DEFAULT_ARMS),
                        help='Comma-separated subset of: ' + ','.join(a[0] for a in ARMS))
    parser.add_argument('--seeds', default=','.join(str(s) for s in DEFAULT_SEEDS),
                        help='Comma-separated subset of stage seeds (default: 0,1,2,3,4)')
    parser.add_argument('--stage', choices=('interface', 'short', 'pilot', 'formal'), default='formal',
                        help='Config stage to run (default: formal = 1M steps)')
    parser.add_argument('--max-concurrent', type=int, default=4,
                        help='Concurrent serial workers on the selected GPU (1..8, default: 4)')
    parser.add_argument('--status-interval', type=float, default=30.0,
                        help='Seconds between live status table updates (default: 30)')
    parser.add_argument('--allow-busy-gpu', action='store_true',
                        help='Start even if another compute process already uses the selected GPU')
    parser.add_argument('--run-root', default=str(Path(os.environ['SPRED_OUTPUT_ROOT']) / 'exp1-delayed-qfilter'),
                        help='Output directory for checkpoints, logs, and results (kept outside Git)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume any run that paused cleanly at an episode boundary')
    parser.add_argument('--validate-only', action='store_true',
                        help='Validate all configs and print the run schedule without training or W&B')
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--_arm', help=argparse.SUPPRESS)
    parser.add_argument('--_seed', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--_resume-checkpoint', help=argparse.SUPPRESS)
    args = parser.parse_args()

    from repro.config import file_hash, load_config
    from repro.runtime import gpu_manifest, implementation_manifest, validate_runtime, write_json

    out_root = Path(args.run_root).resolve()

    if args._worker:
        config_path, expected_start, expected_lam2, dir_prefix = ARM_MAP[args._arm]
        config = validate_runtime(load_config(config_path))
        assert config['environment']['num_envs'] == 1
        assert config['methods']['qfilter']['loss']['filter_start_env_steps'] == expected_start
        assert config['methods']['qfilter']['loss']['lambda2'] == expected_lam2
        from repro.train import run
        run(config, config_path, 'qfilter', args.stage, args._seed,
            out_root / ('{}-seed{}'.format(dir_prefix, args._seed)),
            resume=args._resume_checkpoint)
        return

    if not 1 <= args.max_concurrent <= MAX_ALLOWED_CONCURRENT:
        parser.error('--max-concurrent must be between 1 and {} (to keep >=50% server headroom)'.format(
            MAX_ALLOWED_CONCURRENT))

    selected_arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    if not selected_arms or len(set(selected_arms)) != len(selected_arms) or not set(selected_arms) <= set(ARM_MAP):
        parser.error('Invalid --arms: ' + args.arms)
    selected_seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    if not selected_seeds or len(set(selected_seeds)) != len(selected_seeds):
        parser.error('Invalid --seeds: ' + args.seeds)

    validated = {}
    for arm in selected_arms:
        config_path, expected_start, expected_lam2, dir_prefix = ARM_MAP[arm]
        cfg = validate_runtime(load_config(config_path))
        assert cfg['environment']['num_envs'] == 1, 'Expected serial num_envs=1 for Experiment 1'
        assert cfg['methods']['qfilter']['loss']['filter_start_env_steps'] == expected_start
        assert cfg['methods']['qfilter']['loss']['lambda2'] == expected_lam2
        stage_seeds = cfg['stages'][args.stage]['seeds']
        if not set(selected_seeds) <= set(stage_seeds):
            parser.error('Seeds {} must be a subset of stage {} seeds {}'.format(
                selected_seeds, args.stage, stage_seeds))
        validated[arm] = {
            'config_path': str(config_path),
            'config_sha256': file_hash(config_path),
            'filter_start_env_steps': expected_start,
            'lambda2': expected_lam2,
            'dir_prefix': dir_prefix,
            'max_env_steps': cfg['stages'][args.stage]['max_env_steps'],
            'experiment_version': cfg['experiment']['version'],
        }

    # Seed-major order: with --max-concurrent 4, all 4 arms of seed 0 run together first, then seed 1, etc.
    schedule = []
    for seed in selected_seeds:
        for arm in selected_arms:
            info = validated[arm]
            schedule.append({
                'arm': arm,
                'method': 'qfilter',
                'filter_start_env_steps': info['filter_start_env_steps'],
                'lambda2': info['lambda2'],
                'training_seed': seed,
                'max_env_steps': info['max_env_steps'],
                'config_path': info['config_path'],
                'config_sha256': info['config_sha256'],
                'directory': str(out_root / ('{}-seed{}'.format(info['dir_prefix'], seed))),
            })

    if args.validate_only:
        print(json.dumps({
            'status': 'VALIDATED_NO_TRAINING',
            'stage': args.stage,
            'arms': selected_arms,
            'seeds': selected_seeds,
            'max_concurrent': args.max_concurrent,
            'total_runs': len(schedule),
            'total_train_env_steps': sum(r['max_env_steps'] for r in schedule),
            'run_root': str(out_root),
            'schedule': schedule,
        }, indent=2))
        return

    hardware = gpu_manifest('torch')
    uuid = hardware['physical_gpu_uuid']
    busy = gpu_compute_processes(uuid)
    if busy and not args.allow_busy_gpu:
        parser.error('Selected GPU already runs compute processes ({}); pick another GPU or pass '
                     '--allow-busy-gpu'.format('; '.join(busy)))

    implementation = implementation_manifest(ROOT)
    out_root.mkdir(parents=True, exist_ok=True)
    lock_path = Path(os.environ['SPRED_OUTPUT_ROOT']) / 'selected-gpu.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another launcher already holds ' + str(lock_path))

        pending = []
        done_status = {}
        for row in schedule:
            key = (row['arm'], row['training_seed'])
            directory = Path(row['directory'])
            run_json = directory / 'run.json'
            resume_ckpt = None
            if run_json.exists():
                previous = json.loads(run_json.read_text())
                if (previous.get('status') == 'completed'
                        and previous.get('config_sha256') == row['config_sha256']
                        and previous.get('implementation_sha256') == implementation['sha256']):
                    print('SKIP already completed: {}'.format(directory), flush=True)
                    done_status[key] = 'completed (skipped)'
                    continue
                if args.resume and previous.get('status') == 'paused_at_episode_boundary':
                    resume_ckpt = str(directory / 'checkpoints/latest.pt')
                else:
                    raise RuntimeError('Existing incomplete/mismatched run requires --resume or a fresh --run-root: '
                                       + str(directory))
            pending.append((row, resume_ckpt))

        campaign = {
            'status': 'running',
            'experiment': 'exp1_delayed_qfilter',
            'stage': args.stage,
            'arms': selected_arms,
            'seeds': selected_seeds,
            'max_concurrent': args.max_concurrent,
            'execution': 'concurrent_single_gpu_serial_envs' if args.max_concurrent > 1 else 'serial',
            'command': [sys.executable] + sys.argv,
            'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
            'gpu': hardware,
            'implementation': implementation,
            'driver_sha256': file_hash(__file__),
            'arm_configs': validated,
            'total_runs': len(schedule),
            'total_train_env_steps': sum(r['max_env_steps'] for r in schedule),
            'started_taipei': taipei_now(),
            'started_unix': time.time(),
        }
        campaign_file = (
            out_root / 'campaign.json'
            if tuple(selected_arms) == DEFAULT_ARMS
            else out_root / ('campaign-' + '-'.join(selected_arms) + '.json')
        )
        write_json(campaign_file, campaign)

        children, logs, stop, failed = {}, {}, [], []

        def forward_stop(signum, frame):
            if not stop:
                stop.append(signum)
                print('Stop requested; waiting for active workers to finish their current episode and checkpoint. '
                      'Resume later with --resume.', flush=True)
            for child in children.values():
                if child.poll() is None:
                    child.send_signal(signum)

        handlers = {s: signal.signal(s, forward_stop) for s in (signal.SIGINT, signal.SIGTERM)}
        next_status = 0.0
        try:
            while pending or any(c.poll() is None for c in children.values()):
                for key, child in list(children.items()):
                    if key not in done_status and child.poll() is not None:
                        code = child.returncode
                        row = next(r for r in schedule if (r['arm'], r['training_seed']) == key)
                        run_json = Path(row['directory']) / 'run.json'
                        st = json.loads(run_json.read_text()).get('status') if run_json.exists() else 'unknown'
                        done_status[key] = '{} (exit={})'.format(st, code)
                        print('[{}] DONE open={} seed={} status={} exit={}'.format(
                            taipei_now(), key[0], key[1], st, code), flush=True)
                        if code != 0:
                            failed.append((key, code, row['directory']))
                            pending.clear()
                running = sum(c.poll() is None for c in children.values())
                while pending and running < args.max_concurrent and not stop and not failed:
                    row, resume_ckpt = pending.pop(0)
                    key = (row['arm'], row['training_seed'])
                    directory = Path(row['directory'])
                    directory.mkdir(parents=True, exist_ok=True)
                    command = [sys.executable, str(Path(__file__).resolve()),
                               '--_worker', '--_arm', row['arm'], '--_seed', str(row['training_seed']),
                               '--stage', args.stage, '--run-root', str(out_root)]
                    if resume_ckpt:
                        command += ['--_resume-checkpoint', resume_ckpt]
                    logs[key] = open(directory / 'console.log', 'ab')
                    # start_new_session so terminal Ctrl+C reaches only this launcher, which forwards once.
                    children[key] = subprocess.Popen(
                        command, stdout=logs[key], stderr=subprocess.STDOUT, start_new_session=True,
                    )
                    print('[{}] START open={} seed={} -> {}/console.log'.format(
                        taipei_now(), key[0], key[1], directory), flush=True)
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
        summary = []
        for row in schedule:
            key = (row['arm'], row['training_seed'])
            run_json = Path(row['directory']) / 'run.json'
            st = json.loads(run_json.read_text()).get('status') if run_json.exists() else 'not_started'
            code = children[key].returncode if key in children else None
            summary.append({'arm': key[0], 'training_seed': key[1], 'status': st, 'exit_code': code})

        if failed:
            campaign.update(status='failed', failed_taipei=taipei_now(), results=summary)
            write_json(campaign_file, campaign)
            raise SystemExit('At least one worker failed: ' + str(failed))

        if stop or any(item['status'] != 'completed' for item in summary):
            campaign.update(status='paused', paused_taipei=taipei_now(), results=summary)
            write_json(campaign_file, campaign)
            print('Campaign paused cleanly. Continue with the same command plus --resume.', flush=True)
            return

        if args.stage == 'formal':
            subprocess.run([sys.executable, str(ROOT / 'experiments/exp1_delayed_qfilter_results.py'),
                            '--run-root', str(out_root)], check=True)
        campaign.update(status='completed', finished_taipei=taipei_now(),
                        finished_unix=time.time(), results=summary)
        write_json(campaign_file, campaign)


if __name__ == '__main__':
    main()
