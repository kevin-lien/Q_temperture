"""Experiment 2 without the 20% fixed demo dataset: 8 arms x 5 seeds (0..4) x 1M steps.

Arms:
  rand30, rand40, rand50, rand60, rand70  (random teacher execution, lambda2=0)
  soft                                    (Q-filter soft T=0.2 execution, lambda2=0)
  hard                                    (Q-filter hard execution, lambda2=0)
  bc                                      (Live Q-filter BC on LabelBuffer, lambda2=1/128)

Runs up to --max-concurrent independent serial (num_envs=1) workers on one selected GPU.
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
    ('rand30', 'Random 30% (no demo)', 'random', 'configs/exp2/serial.yaml', ['--probability', '0.3']),
    ('rand40', 'Random 40% (no demo)', 'random', 'configs/exp2/serial.yaml', ['--probability', '0.4']),
    ('rand50', 'Random 50% (no demo)', 'random', 'configs/exp2/serial.yaml', ['--probability', '0.5']),
    ('rand60', 'Random 60% (no demo)', 'random', 'configs/exp2/serial.yaml', ['--probability', '0.6']),
    ('rand70', 'Random 70% (no demo)', 'random', 'configs/exp2/serial.yaml', ['--probability', '0.7']),
    ('soft', 'Q-filter (soft, T=0.2) (no demo)', 'soft', 'configs/exp2/serial.yaml', ['--temperature', '0.2']),
    ('hard', 'Q-filter (hard) (no demo)', 'hard', 'configs/exp2/serial.yaml', []),
    ('bc', 'Live Q-filter BC (no demo)', 'learner', 'configs/exp2/serial-imitate.yaml', ['--imitate']),
    ('bc_eq', 'Live Q-filter BC [1:1] (no demo)', 'learner', 'configs/exp2/serial-imitate-eq.yaml', ['--imitate']),
)
ARM_MAP = {a[0]: a for a in ARMS}
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
MAX_ALLOWED_CONCURRENT = 8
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
    lines = ['[{}] Exp2-NoDemo on {} ({} running, {}/{} finished | GPU: {})'.format(
        taipei_now(), uuid, running, finished, len(schedule), gpu_telemetry(uuid))]
    for row in schedule:
        key = (row['arm'], row['training_seed'])
        if key in done_status:
            lines.append('  arm={:<6} seed={}  {}'.format(key[0], key[1], done_status[key]))
            continue
        if key not in children:
            lines.append('  arm={:<6} seed={}  queued'.format(*key))
            continue
        progress = last_json_line(Path(row['directory']) / 'terminal-progress.jsonl')
        if progress is None:
            lines.append('  arm={:<6} seed={}  starting'.format(*key))
            continue
        score = progress.get('eval_success_rate')
        lines.append('  arm={:<6} seed={}  step={:>9,}/{:<9,} SPS={:>6.1f} avg_SPS={:>6.1f} eval={} phase={}'.format(
            key[0], key[1], progress['train_env_steps'], row['max_env_steps'],
            progress.get('sps', 0.0), progress.get('average_sps', 0.0),
            'pending' if score is None else '{:.3f}'.format(score), progress.get('phase')))
    return '\n'.join(lines)


def write_summary(out_root, selected_arms, selected_seeds, target_steps=1000000):
    import numpy as np
    steps = np.arange(5000, target_steps + 1, 5000)
    results = {}
    for arm in selected_arms:
        curves, finals, last5s, t100, tall, completed_seeds = [], [], [], [], [], []
        for seed in selected_seeds:
            d = out_root / ('s1-{}-{}'.format(arm, seed))
            rj = d / 'run.json'
            mj = d / 'metrics.jsonl'
            if not (rj.exists() and mj.exists()):
                continue
            st = json.loads(rj.read_text())
            if st.get('status') not in ('completed', 'paused_at_episode_boundary') or st.get('train_env_steps', 0) < target_steps:
                continue
            success, teacher = {}, {}
            for line in mj.read_text().splitlines():
                row = json.loads(line)
                step = int(row['train_env_steps'])
                if step > target_steps:
                    continue
                if row.get('eval/success_rate') is not None:
                    success[step] = float(row['eval/success_rate'])
                if row.get('exec/teacher_fraction') is not None:
                    teacher[step] = float(row['exec/teacher_fraction'])
            if any(int(s) not in success for s in steps):
                continue
            c = np.asarray([success[int(s)] for s in steps], dtype=np.float64)
            curves.append(c)
            finals.append(float(c[-1]))
            last5s.append(float(c[-5:].mean()))
            t100.append(float(np.mean([v for s, v in teacher.items() if s <= 100000])) if teacher else 0.0)
            tall.append(float(np.mean(list(teacher.values()))) if teacher else 0.0)
            completed_seeds.append(seed)
        if curves:
            arr = np.asarray(curves)
            avgs = arr.mean(axis=1)
            n = len(completed_seeds)
            sd = lambda v: float(np.std(v, ddof=1)) if n > 1 else 0.0
            results[arm] = {
                'label': ARM_MAP[arm][1],
                'target_env_steps': target_steps,
                'completed_seeds': completed_seeds,
                'n_seeds': n,
                'average_mean': float(avgs.mean()),
                'average_sd': sd(avgs),
                'final_mean': float(np.mean(finals)),
                'final_sd': sd(finals),
                'final_per_seed': finals,
                'last5_mean': float(np.mean(last5s)),
                'last5_sd': sd(last5s),
                'teacher_first_100k_mean': float(np.mean(t100)),
                'teacher_all_mean': float(np.mean(tall)),
            }
    (out_root / 'results.json').write_text(json.dumps(results, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', default=','.join(a[0] for a in ARMS))
    parser.add_argument('--seeds', default=','.join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument('--stage', choices=('short', 'pilot'), default='pilot')
    parser.add_argument('--teacher', default='teachers/medium.npz')
    parser.add_argument('--stop-after-env-steps', type=int,
                        help='Optional episode-aligned stop budget per run (e.g. 500000)')
    parser.add_argument('--max-concurrent', type=int, default=8)
    parser.add_argument('--status-interval', type=float, default=30.0)
    parser.add_argument('--allow-busy-gpu', action='store_true')
    parser.add_argument('--run-root', default=str(Path(os.environ['SPRED_OUTPUT_ROOT']) / 'exp2-nodemo'))
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()

    from repro.config import file_hash, load_config
    from repro.runtime import implementation_manifest, validate_runtime, write_json

    if not 1 <= args.max_concurrent <= MAX_ALLOWED_CONCURRENT:
        parser.error('--max-concurrent must be between 1 and {}'.format(MAX_ALLOWED_CONCURRENT))

    selected_arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    if not selected_arms or len(set(selected_arms)) != len(selected_arms) or not set(selected_arms) <= set(ARM_MAP):
        parser.error('Invalid --arms: ' + args.arms)
    selected_seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    if not selected_seeds or len(set(selected_seeds)) != len(selected_seeds):
        parser.error('Invalid --seeds: ' + args.seeds)

    teacher_path = (ROOT / args.teacher).resolve()
    if not teacher_path.exists():
        parser.error('Teacher file not found: ' + str(teacher_path))

    cfg_cache = {}
    for arm in selected_arms:
        _, _, _, cfg_rel, _ = ARM_MAP[arm]
        if cfg_rel not in cfg_cache:
            p = ROOT / cfg_rel
            cfg = validate_runtime(load_config(p))
            assert cfg['environment']['num_envs'] == 1
            cfg_cache[cfg_rel] = (p, file_hash(p), cfg['stages'][args.stage]['max_env_steps'])

    out_root = Path(args.run_root).resolve()
    teacher_tag = '' if teacher_path.stem == 'medium' else ', ' + teacher_path.stem
    # Seed-major order: with K=8, all 8 arms for seed 0 run together first, then seed 1, ..., seed 4.
    schedule = []
    for seed in selected_seeds:
        for arm in selected_arms:
            _, base_label, mode, cfg_rel, extra = ARM_MAP[arm]
            label = base_label.replace('(no demo)', '(no demo{})'.format(teacher_tag)) if teacher_tag else base_label
            cfg_path, cfg_sha, max_steps = cfg_cache[cfg_rel]
            target_steps = args.stop_after_env_steps or max_steps
            if not 0 < target_steps <= max_steps or target_steps % 50:
                parser.error('Invalid --stop-after-env-steps: {}'.format(args.stop_after_env_steps))
            schedule.append({
                'arm': arm,
                'label': label,
                'mode': mode,
                'training_seed': seed,
                'max_env_steps': target_steps,
                'config_path': str(cfg_path),
                'config_sha256': cfg_sha,
                'extra_args': extra,
                'directory': str(out_root / ('s1-{}-{}'.format(arm, seed))),
            })

    if args.validate_only:
        print(json.dumps({
            'status': 'VALIDATED_NO_TRAINING',
            'experiment': 'exp2_nodemo',
            'use_fixed_demos': False,
            'teacher': str(teacher_path),
            'stage': args.stage,
            'arms': selected_arms,
            'seeds': selected_seeds,
            'max_concurrent': args.max_concurrent,
            'total_runs': len(schedule),
            'total_train_env_steps': sum(r['max_env_steps'] for r in schedule),
            'run_root': str(out_root),
        }, indent=2))
        return

    uuid = os.environ['SPRED_GPU_UUID']
    busy = gpu_compute_processes(uuid)
    if busy and not args.allow_busy_gpu:
        parser.error('Selected GPU already runs compute processes ({}); pass --allow-busy-gpu'.format('; '.join(busy)))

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
            if run_json.exists():
                previous = json.loads(run_json.read_text())
                reached = (previous.get('train_env_steps', 0) >= row['max_env_steps']
                           and previous.get('status') in ('completed', 'paused_at_episode_boundary'))
                if (reached
                        and previous.get('use_fixed_demos') is False
                        and previous.get('config_sha256') == row['config_sha256']
                        and previous.get('implementation_sha256') == implementation['sha256']):
                    print('SKIP already reached {:,}: {}'.format(row['max_env_steps'], directory), flush=True)
                    done_status[key] = 'completed ({:,}, skipped)'.format(previous.get('train_env_steps', 0))
                    continue
                raise RuntimeError('Existing incomplete/mismatched run: ' + str(directory))
            pending.append(row)

        campaign = {
            'status': 'running',
            'experiment': 'exp2_nodemo',
            'use_fixed_demos': False,
            'teacher': str(teacher_path),
            'stage': args.stage,
            'arms': selected_arms,
            'seeds': selected_seeds,
            'max_concurrent': args.max_concurrent,
            'physical_gpu_uuid': uuid,
            'command': [sys.executable] + sys.argv,
            'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
            'implementation': implementation,
            'total_runs': len(schedule),
            'total_train_env_steps': sum(r['max_env_steps'] for r in schedule),
            'started_taipei': taipei_now(),
            'started_unix': time.time(),
        }
        write_json(out_root / 'campaign.json', campaign)

        children, logs, stop, failed = {}, {}, [], []

        def forward_stop(signum, frame):
            if not stop:
                stop.append(signum)
                print('Stop requested; waiting for active workers to finish their current episode.', flush=True)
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
                        print('[{}] DONE arm={} seed={} status={} exit={}'.format(
                            taipei_now(), key[0], key[1], st, code), flush=True)
                        if code != 0:
                            failed.append((key, code, row['directory']))
                            pending.clear()
                running = sum(c.poll() is None for c in children.values())
                while pending and running < args.max_concurrent and not stop and not failed:
                    row = pending.pop(0)
                    key = (row['arm'], row['training_seed'])
                    directory = Path(row['directory'])
                    directory.mkdir(parents=True, exist_ok=True)
                    command = [
                        sys.executable, '-m', 'repro.run_exp2',
                        '--config', row['config_path'],
                        '--mode', row['mode'],
                        '--teacher', str(teacher_path),
                        '--seed', str(row['training_seed']),
                        '--stage', args.stage,
                        '--label', row['label'],
                        '--share-gpu',
                        '--no-fixed-demos',
                        '--directory', str(directory),
                    ] + (['--stop-after-env-steps', str(args.stop_after_env_steps)] if args.stop_after_env_steps else []) + list(row['extra_args'])
                    logs[key] = open(directory / 'console.log', 'ab')
                    children[key] = subprocess.Popen(
                        command, stdout=logs[key], stderr=subprocess.STDOUT, start_new_session=True,
                    )
                    print('[{}] START arm={} seed={} -> {}/console.log'.format(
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
            data = json.loads(run_json.read_text()) if run_json.exists() else {}
            summary.append({
                'arm': key[0], 'training_seed': key[1],
                'status': data.get('status', 'not_started'),
                'train_env_steps': data.get('train_env_steps'),
                'demo_rows': data.get('demo_rows'),
                'demo_initial_normalizer_count': data.get('demo_initial_normalizer_count'),
                'final_eval': data.get('eval/success_rate'),
                'wandb_url': data.get('wandb_url'),
                'exit_code': children[key].returncode if key in children else None,
            })

        target_steps = schedule[0]['max_env_steps']
        if args.stage == 'pilot':
            write_summary(out_root, selected_arms, selected_seeds, target_steps=target_steps)

        if failed:
            campaign.update(status='failed', failed_taipei=taipei_now(), results=summary)
            write_json(out_root / 'campaign.json', campaign)
            raise SystemExit('At least one worker failed: ' + str(failed))

        all_reached = all(
            (item['train_env_steps'] or 0) >= target_steps
            and item['status'] in ('completed', 'paused_at_episode_boundary')
            for item in summary
        )
        if stop or not all_reached:
            campaign.update(status='paused', paused_taipei=taipei_now(), results=summary)
            write_json(out_root / 'campaign.json', campaign)
            return

        campaign.update(status='completed', finished_taipei=taipei_now(),
                        finished_unix=time.time(), results=summary)
        write_json(out_root / 'campaign.json', campaign)
        print('[{}] ALL {} EXP2-NODEMO RUNS COMPLETED.'.format(taipei_now(), len(summary)), flush=True)


if __name__ == '__main__':
    main()
