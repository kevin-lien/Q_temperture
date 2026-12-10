"""Serial RLPD (num_envs=1, per_env_step, G=20 / UTD=20) on FetchPush-v2 for 3 seeds (0, 1, 2).

Supports running up to --max-concurrent independent serial workers on one selected GPU.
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

DEFAULT_CONFIG = ROOT / 'configs/rlpd-serial-utd20-tf32.yaml'
DEFAULT_SEEDS = (0, 1, 2)
MAX_ALLOWED_CONCURRENT = 4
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
        return subprocess.check_output(
            ['nvidia-smi', '-i', uuid, '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader'], text=True, timeout=5,
        ).strip()
    except Exception:
        return 'unavailable'


def status_block(schedule, children, done_status, uuid):
    running = sum(c.poll() is None for c in children.values())
    finished = len(done_status)
    lines = ['[{}] RLPD UTD=20 on {} ({} running, {}/{} finished | GPU: {})'.format(
        taipei_now(), uuid, running, finished, len(schedule), gpu_telemetry(uuid))]
    for row in schedule:
        seed = row['training_seed']
        if seed in done_status:
            lines.append('  rlpd seed={}  {}'.format(seed, done_status[seed]))
            continue
        if seed not in children:
            lines.append('  rlpd seed={}  queued'.format(seed))
            continue
        progress = last_json_line(Path(row['directory']) / 'terminal-progress.jsonl')
        if progress is None:
            lines.append('  rlpd seed={}  starting'.format(seed))
            continue
        score = progress.get('eval_success_rate')
        lines.append('  rlpd seed={}  step={:>9,}/{:<9,} SPS={:>6.1f} avg_SPS={:>6.1f} eval={} phase={}'.format(
            seed, progress['train_env_steps'], row['max_env_steps'],
            progress.get('sps', 0.0), progress.get('average_sps', 0.0),
            'pending' if score is None else '{:.3f}'.format(score), progress.get('phase')))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--seeds', default=','.join(str(s) for s in DEFAULT_SEEDS),
                        help='Comma-separated subset of formal seeds (default: 0,1,2)')
    parser.add_argument('--stage', choices=('interface', 'short', 'pilot', 'formal'), default='formal')
    parser.add_argument('--max-concurrent', type=int, default=3,
                        help='Concurrent serial RLPD workers on the selected GPU (1..4, default: 3)')
    parser.add_argument('--status-interval', type=float, default=30.0)
    parser.add_argument('--allow-busy-gpu', action='store_true')
    parser.add_argument('--run-root', help='Output directory (default: $SPRED_OUTPUT_ROOT/<experiment.version>)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume any run that paused cleanly at an episode boundary')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--_seed', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--_resume-checkpoint', help=argparse.SUPPRESS)
    args = parser.parse_args()

    from repro.config import expected_counters, file_hash, load_config
    from repro.runtime import gpu_manifest, implementation_manifest, validate_runtime, write_json

    config_path = Path(args.config).resolve()
    config = validate_runtime(load_config(config_path))
    assert config['environment']['num_envs'] == 1, 'Expected serial num_envs=1'
    sched = config['methods']['rlpd']['schedule']
    assert sched['mode'] == 'per_env_step' and sched['critic_rounds_per_trigger'] == 20

    out_root = Path(args.run_root or (Path(os.environ['SPRED_OUTPUT_ROOT']) / config['experiment']['version'])).resolve()

    if args._worker:
        from repro.train import run
        run(config, config_path, 'rlpd', args.stage, args._seed,
            out_root / ('rlpd-seed{}'.format(args._seed)),
            resume=args._resume_checkpoint)
        return

    if not 1 <= args.max_concurrent <= MAX_ALLOWED_CONCURRENT:
        parser.error('--max-concurrent must be between 1 and {}'.format(MAX_ALLOWED_CONCURRENT))

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    stage_seeds = config['stages'][args.stage]['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(stage_seeds):
        parser.error('Seeds {} must be a subset of stage {} seeds {}'.format(seeds, args.stage, stage_seeds))

    budget = config['stages'][args.stage]['max_env_steps']
    config_sha = file_hash(config_path)
    schedule = [{
        'method': 'rlpd',
        'training_seed': s,
        'max_env_steps': budget,
        'config_path': str(config_path),
        'config_sha256': config_sha,
        'directory': str(out_root / ('rlpd-seed{}'.format(s))),
    } for s in seeds]

    if args.validate_only:
        print(json.dumps({
            'status': 'VALIDATED_NO_TRAINING',
            'method': 'rlpd',
            'stage': args.stage,
            'seeds': seeds,
            'max_concurrent': args.max_concurrent,
            'num_envs': config['environment']['num_envs'],
            'jax_matmul_precision': config['execution'].get('jax_matmul_precision', 'highest'),
            'rlpd_schedule': sched,
            'expected_counters': expected_counters(config, 'rlpd', budget),
            'total_runs': len(schedule),
            'run_root': str(out_root),
            'schedule': schedule,
        }, indent=2))
        return

    uuid = os.environ['SPRED_GPU_UUID']
    busy = gpu_compute_processes(uuid)
    if busy and not args.allow_busy_gpu:
        parser.error('Selected GPU already runs compute processes ({}); pass --allow-busy-gpu to override'.format(
            '; '.join(busy)))
    hardware = gpu_manifest('jax')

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
            seed = row['training_seed']
            directory = Path(row['directory'])
            run_json = directory / 'run.json'
            resume_ckpt = None
            if run_json.exists():
                previous = json.loads(run_json.read_text())
                if (previous.get('status') == 'completed'
                        and previous.get('config_sha256') == config_sha
                        and previous.get('implementation_sha256') == implementation['sha256']):
                    print('SKIP already completed: {}'.format(directory), flush=True)
                    done_status[seed] = 'completed (skipped)'
                    continue
                if args.resume and previous.get('status') == 'paused_at_episode_boundary':
                    resume_ckpt = str(directory / 'checkpoints/latest.pt')
                else:
                    raise RuntimeError('Existing incomplete/mismatched run requires --resume or fresh --run-root: '
                                       + str(directory))
            pending.append((row, resume_ckpt))

        campaign = {
            'status': 'running',
            'experiment': config['experiment']['version'],
            'method': 'rlpd',
            'stage': args.stage,
            'seeds': seeds,
            'max_concurrent': args.max_concurrent,
            'jax_matmul_precision': config['execution'].get('jax_matmul_precision', 'highest'),
            'command': [sys.executable] + sys.argv,
            'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
            'gpu': hardware,
            'implementation': implementation,
            'config_path': str(config_path),
            'config_sha256': config_sha,
            'expected_counters': expected_counters(config, 'rlpd', budget),
            'started_taipei': taipei_now(),
            'started_unix': time.time(),
        }
        write_json(out_root / 'campaign.json', campaign)

        children, logs, stop, failed = {}, {}, [], []

        def forward_stop(signum, frame):
            if not stop:
                stop.append(signum)
                print('Stop requested; waiting for active workers to finish their current episode and checkpoint.',
                      flush=True)
            for child in children.values():
                if child.poll() is None:
                    child.send_signal(signum)

        handlers = {s: signal.signal(s, forward_stop) for s in (signal.SIGINT, signal.SIGTERM)}
        next_status = 0.0
        try:
            while pending or any(c.poll() is None for c in children.values()):
                for seed, child in list(children.items()):
                    if seed not in done_status and child.poll() is not None:
                        code = child.returncode
                        row = next(r for r in schedule if r['training_seed'] == seed)
                        run_json = Path(row['directory']) / 'run.json'
                        st = json.loads(run_json.read_text()).get('status') if run_json.exists() else 'unknown'
                        done_status[seed] = '{} (exit={})'.format(st, code)
                        print('[{}] DONE rlpd seed={} status={} exit={}'.format(
                            taipei_now(), seed, st, code), flush=True)
                        if code != 0:
                            failed.append((seed, code, row['directory']))
                            pending.clear()
                running = sum(c.poll() is None for c in children.values())
                while pending and running < args.max_concurrent and not stop and not failed:
                    row, resume_ckpt = pending.pop(0)
                    seed = row['training_seed']
                    directory = Path(row['directory'])
                    directory.mkdir(parents=True, exist_ok=True)
                    command = [sys.executable, str(Path(__file__).resolve()),
                               '--_worker', '--config', str(config_path),
                               '--_seed', str(seed), '--stage', args.stage,
                               '--run-root', str(out_root)]
                    if resume_ckpt:
                        command += ['--_resume-checkpoint', resume_ckpt]
                    logs[seed] = open(directory / 'console.log', 'ab')
                    children[seed] = subprocess.Popen(
                        command, stdout=logs[seed], stderr=subprocess.STDOUT, start_new_session=True,
                    )
                    print('[{}] START rlpd seed={} -> {}/console.log'.format(
                        taipei_now(), seed, directory), flush=True)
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
            seed = row['training_seed']
            run_json = Path(row['directory']) / 'run.json'
            data = json.loads(run_json.read_text()) if run_json.exists() else {}
            summary.append({
                'seed': seed,
                'status': data.get('status', 'not_started'),
                'train_env_steps': data.get('train_env_steps'),
                'final_eval': data.get('eval/success_rate'),
                'elapsed_seconds': data.get('elapsed_seconds'),
                'wandb_url': data.get('wandb_url'),
                'exit_code': children[seed].returncode if seed in children else None,
            })

        if failed:
            campaign.update(status='failed', failed_taipei=taipei_now(), results=summary)
            write_json(out_root / 'campaign.json', campaign)
            raise SystemExit('At least one RLPD worker failed: ' + str(failed))

        if stop or any(item['status'] != 'completed' for item in summary):
            campaign.update(status='paused', paused_taipei=taipei_now(), results=summary)
            write_json(out_root / 'campaign.json', campaign)
            print('Campaign paused cleanly. Resume with --resume.', flush=True)
            return

        import numpy as np
        endpoints = [r['final_eval'] for r in summary if r.get('final_eval') is not None]
        if endpoints:
            arr = np.asarray(endpoints, dtype=np.float64)
            campaign['endpoint_summary'] = {
                'n_seeds': len(endpoints),
                'per_seed': endpoints,
                'mean': float(arr.mean()),
                'sample_sd': float(arr.std(ddof=1)) if len(endpoints) > 1 else 0.0,
            }
        campaign.update(status='completed', finished_taipei=taipei_now(),
                        finished_unix=time.time(), results=summary)
        write_json(out_root / 'campaign.json', campaign)
        print('[{}] ALL {} RLPD RUNS COMPLETED.'.format(taipei_now(), len(summary)), flush=True)


if __name__ == '__main__':
    main()
