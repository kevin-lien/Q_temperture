"""Sequential JSRL comparison on the selected lab GPU; dry run unless --run is given.

Reuses the existing workers. No simulator/torch import in this launcher.
"""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('e1', 'ibrl_hard', 'ibrl_soft', 'jsrl_random', 'jsrl_curriculum')
FETCH = {'e1': ('E1', 'ema', ['--ema-form', 'linear', '--p0', '0.6', '--probe-every', '5', '--ema-alpha', '0.02']),
         'ibrl_hard': ('IH', 'hard', ['--bootstrap', 'hard']),
         'ibrl_soft': ('IS', 'soft', ['--temperature', '0.2', '--bootstrap', 'soft']),
         'jsrl_random': ('JSR', 'jsrl_random', []),
         'jsrl_curriculum': ('JSC', 'jsrl_curriculum', [])}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def memory_headroom():
    mem = {r.split(':')[0]: int(r.split()[1]) for r in Path('/proc/meminfo').read_text().splitlines()}
    return mem['MemAvailable'] >= mem['MemTotal'] / 2


def cpu_sample():
    ticks = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(ticks), ticks[3] + ticks[4]


def gpu_rows():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu',
                                      '--format=csv,noheader,nounits'], text=True)
    return [r.split(', ') for r in output.strip().splitlines()]


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=('fetchpush', 'pickandplace', 'stackcube'), required=True)
    p.add_argument('--python', default=sys.executable, help='existing task virtualenv Python')
    p.add_argument('--teacher', required=True)
    p.add_argument('--arms', default=','.join(ARMS))
    p.add_argument('--seeds', default='0,1,2,3,4')
    p.add_argument('--steps', type=int, help='same budget for every arm; use 20000 for Fetch smoke')
    p.add_argument('--run-root', required=True, help='fresh output directory, preferably under /tmp2/ronaldou')
    data = p.add_mutually_exclusive_group()
    data.add_argument('--demos', help='StackCube replay preload shared by every arm')
    data.add_argument('--no-demos', action='store_true', help='StackCube without replay preload (Fetch always has no demos)')
    p.add_argument('--wandb-mode', choices=('online', 'offline'), default='online')
    p.add_argument('--run', action='store_true', help='launch jobs; default only prints commands')
    a = p.parse_args()
    arms = a.arms.split(',')
    seeds = [int(s) for s in a.seeds.split(',')]
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        p.error('Invalid arms')
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        p.error('Need distinct nonnegative seeds')
    if a.task == 'stackcube' and not (a.demos or a.no_demos):
        p.error('Choose --demos FILE or --no-demos explicitly for StackCube')
    if a.task != 'stackcube' and a.demos:
        p.error('Fetch comparisons use --no-fixed-demos in every arm')
    steps = (a.steps if a.steps is not None else
             {'fetchpush': 500000, 'pickandplace': 1000000, 'stackcube': 5000000}[a.task])
    if steps < 1 or (a.task != 'stackcube' and (steps > 1000000 or steps % 5000)):
        p.error('Fetch comparison steps must be a positive multiple of its 5000-step evaluation interval, at most 1M')
    out = Path(a.run_root).resolve()
    teacher = Path(a.teacher).resolve()
    if not teacher.is_file() or (a.demos and not Path(a.demos).is_file()):
        p.error('Teacher/demos file does not exist')
    schedule = []
    for seed in seeds:
        for arm in arms:
            if a.task == 'stackcube':
                from experiments.maniskill_compare import ARMS as mani_arms
                label, mode, extra = mani_arms[arm]
                directory = out / ('s{}-{}'.format(seed, arm))
                cmd = [a.python, str(ROOT / 'experiments/maniskill_exp2_run.py'),
                       '--arm', arm, '--label', label, '--mode', mode, '--teacher', str(teacher),
                       '--seed', str(seed), '--out-dir', str(directory), '--max-steps', str(steps),
                       '--reward-mode', 'sparse', '--wandb-group', 'jsrl-comparison-v1'] + extra
                if a.demos:
                    cmd += ['--demo-data', str(Path(a.demos).resolve())]
            else:
                code, mode, extra = FETCH[arm]
                directory = out / ('{}-s{}'.format(code, seed))
                config = 'serial-pickandplace.yaml' if a.task == 'pickandplace' else 'serial.yaml'
                cmd = [a.python, '-m', 'repro.run_exp2', '--config', 'configs/exp2/' + config,
                       '--mode', mode, '--teacher', str(teacher), '--seed', str(seed), '--stage', 'pilot',
                       '--label', code + ' ' + arm, '--directory', str(directory), '--share-gpu',
                       '--no-fixed-demos', '--stop-after-env-steps', str(steps)] + extra
            schedule.append(dict(arm=arm, seed=seed, directory=str(directory), command=cmd))
    manifest = dict(status='planned', host=subprocess.check_output(['hostname'], text=True).strip(),
                    time_taipei=now(), task=a.task, steps=steps, seeds=seeds, arms=arms,
                    gpu_index=os.environ.get('LAB_GPU_INDEX', '1'), sequential=True,
                    wandb_mode=a.wandb_mode, teacher=str(teacher),
                    teacher_sha256=hashlib.sha256(teacher.read_bytes()).hexdigest(),
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    runs=schedule)
    print(json.dumps(manifest, indent=2), flush=True)
    if not a.run:
        return
    if not Path(a.python).is_file():
        p.error('--python must name an existing task virtualenv interpreter')
    if any(Path(r['directory']).exists() for r in schedule):
        p.error('Run directories already exist; use a fresh root. These comparison workers do not support exact resume.')
    for cmd in (['nvidia-smi'], ['df', '-h', '/home', '/tmp2'],
                ['du', '-sh', '/home/ronaldou', '/tmp2/ronaldou']):
        subprocess.run(cmd, check=True)
    gpus = gpu_rows()
    if len(gpus) < 2:
        p.error('Single-GPU host: ask the user before GPU work')
    selected = next((g for g in gpus if g[0] == manifest['gpu_index']), None)
    if selected is None:
        p.error('LAB_GPU_INDEX does not identify a GPU')
    uuid = selected[1]
    busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
    if uuid in busy or int(selected[3]) > int(selected[2]) / 2 or int(selected[4]) > 50:
        p.error('Selected GPU is busy; wait for headroom')
    before = cpu_sample()
    time.sleep(1)
    after = cpu_sample()
    if not memory_headroom() or (after[1] - before[1]) < (after[0] - before[0]) / 2:
        p.error('Less than half the CPU/RAM is available; wait')
    # Conservative per-run allowance includes large Fetch replay checkpoints.
    parent = out
    while not parent.exists():
        parent = parent.parent
    disk = os.statvfs(parent)
    projected = len(schedule) * (1 if a.task == 'stackcube' else 4) * 1024**3
    if disk.f_bavail * disk.f_frsize < projected + 10 * 1024**3:
        p.error('Insufficient projected output space (allowance {} GiB plus 10 GiB reserve)'.format(projected // 1024**3))
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=uuid, SPRED_GPU_UUID=uuid, SPRED_DEVICE='cuda:0',
               SPRED_REPO_ROOT=str(ROOT), SPRED_DATA_ROOT=str(ROOT / 'Demonstrations'), SPRED_OUTPUT_ROOT=str(out),
               MUJOCO_EGL_DEVICE_ID=selected[0], MUJOCO_GL='egl',
               VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/lvp_icd.json', MANISKILL_RENDER_BACKEND='cpu',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', SPRED_TORCH_THREADS='1',
               WANDB_MODE=a.wandb_mode, SPRED_WANDB_OFFLINE='1' if a.wandb_mode == 'offline' else '0',
               WANDB_PROJECT=env.get('WANDB_PROJECT', 'jsrl-' + a.task), WANDB_DIR=str(out / 'wandb'))
    Path(env['WANDB_DIR']).mkdir(exist_ok=True)
    manifest.update(gpu_uuid=uuid, status='running', projected_output_gib=projected // 1024**3)
    # Include dirty working-tree source, not just HEAD (never archive data/credentials).
    source_paths = list((ROOT / 'repro').rglob('*.py')) + list((ROOT / 'experiments').glob('*.py'))
    manifest['source_sha256'] = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in source_paths}
    write_json(out / 'jsrl-campaign.json', manifest)
    with (out / 'jsrl-launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for row in schedule:
            directory = Path(row['directory'])
            directory.mkdir()
            print('[{}] TRAIN {} seed={}; waiting jobs={}'.format(now(), row['arm'], row['seed'], len(schedule) - schedule.index(row) - 1), flush=True)
            with (directory / 'worker.log').open('w') as log:
                child = subprocess.Popen(row['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                first = True
                previous_cpu = cpu_sample()
                try:
                    while child.poll() is None:
                        try:
                            child.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            pass
                        metrics = directory / 'metrics.jsonl'
                        if metrics.exists() and metrics.stat().st_size:
                            record = json.loads(metrics.read_text().splitlines()[-1])
                            if 'eval/success_rate' in record:
                                print('[{}] {}evaluation {} seed={} step={} held-out success={}'.format(
                                    now(), 'first ' if first else '', row['arm'], row['seed'],
                                    record.get('train_env_steps'), record['eval/success_rate']), flush=True)
                                first = False
                        current_cpu = cpu_sample()
                        cpu_ok = current_cpu[1] - previous_cpu[1] >= (current_cpu[0] - previous_cpu[0]) / 2
                        previous_cpu = current_cpu
                        print('[{}] GPU status: {}'.format(now(), gpu_rows()), flush=True)
                        if child.poll() is None and (not memory_headroom() or not cpu_ok):
                            print('Headroom disappeared: yielding our worker only; results are partial.', flush=True)
                            child.send_signal(signal.SIGTERM)
                            child.wait()
                            raise RuntimeError('Yielded for shared-server headroom')
                except BaseException:
                    manifest.update(status='interrupted_or_partial', interrupted_run=row, time_taipei=now())
                    write_json(out / 'jsrl-campaign.json', manifest)
                    raise
                finally:
                    if child.poll() is None:
                        child.send_signal(signal.SIGTERM)
                        child.wait()
                if child.returncode:
                    manifest.update(status='failed_or_partial', failed_run=row, time_taipei=now())
                    write_json(out / 'jsrl-campaign.json', manifest)
                    raise SystemExit('Worker failed; see ' + str(directory / 'worker.log'))
                state = json.loads((directory / 'run.json').read_text())
                row.update(status=state['status'], train_env_steps=state.get('train_env_steps'),
                           wandb_url=state.get('wandb_url'), wandb_run_dir=state.get('wandb_run_dir'),
                           wandb_sync_pending=state.get('wandb_sync_pending'))
                write_json(out / 'jsrl-campaign.json', manifest)
        manifest.update(status='completed', time_taipei=now())
        write_json(out / 'jsrl-campaign.json', manifest)
    if a.wandb_mode == 'offline':
        print('W&B sync pending: ' + env['WANDB_DIR'], flush=True)


if __name__ == '__main__':
    main()
