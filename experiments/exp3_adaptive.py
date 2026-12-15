"""Experiment 3 launcher: adaptive teacher share, no fixed demos (roadmap/exp3_adaptive.md).

One arm = one row of the design (R10..R70, A0..A5, C1..C3, E1..E4) x seeds. Runs up to
--max-concurrent serial (num_envs=1) workers on one GPU, seed-major order. Each GPU has its
own lock, so two launchers (one per GPU) can run different batches at the same time.

  LAB_GPU_INDEX=0 scripts/run_exp3.sh --teacher teachers/medium.npz --batch 1   # R10-R70, A1, E1
  LAB_GPU_INDEX=1 scripts/run_exp3.sh --teacher teachers/medium.npz --batch 2   # A0, A2-A4, C1, E2-E4 (same time)
  scripts/run_exp3.sh --teacher teachers/medium.npz --batch 3      # A5, C2, C3 (needs batch 1)
  scripts/run_exp3.sh --teacher teachers/medium.npz --batch 4      # A6 (AEG k=1), added after phase 1
  LAB_GPU_INDEX=0 scripts/run_exp3.sh --teacher teachers/weak.npz --batch 1   # phase 2: R10-R70, E1, E2
  LAB_GPU_INDEX=1 scripts/run_exp3.sh --teacher teachers/weak.npz --batch 2   # phase 2: E3, A4, A6, C1, C4
  scripts/run_exp3.sh --teacher teachers/medium.npz --batch 5 && \
      scripts/run_exp3.sh --teacher teachers/weak.npz --batch 3                # E5, E6 (p0 0.7, 0.75), both teachers
  scripts/run_exp3.sh --teacher teachers/medium.npz --arms R60 --seeds 0 --stage short --validate-only

C2 and C3 get T_d from the finished E1 and A1 runs of the same run root:
T_d = 2 * mean(N^T) / p_start; if that exceeds the run length, p_start = 2 * mean(N^T) / length.
IHB and ISB (roadmap_ibrl_compare_harder.md C3) get --teacher-query-budget = mean exec/teacher_queries
of the finished E1 runs of the same run root at the run length.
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

EXEC_CFG = 'configs/exp2/serial.yaml'            # lambda2 = 0
IMITATE_CFG = 'configs/exp2/serial-imitate.yaml'  # lambda2 = 1/128 (A5 only)
AEG = ['--lambda0', '0.5', '--lambda-max', '0.7', '--lambda-lr', '0.03', '--update-episodes', '50']
EMA = ['--probe-every', '5', '--ema-alpha', '0.02']
# Teacher success over 100 episodes (Exp 2); the snapshot metadata holds only its training eval.
TEACHER_SUCCESS = {'medium': 0.54, 'weak': 0.18, 'slide_medium': 0.32}


def random_arm(p):
    return ('Random {}%'.format(int(round(p * 100))), 'random', EXEC_CFG,
            ['--lazy-teacher', '--probability', str(p)])


# code: (label, mode, config, extra arguments); E2 adds --teacher-success, C2/C3 add the decay.
ARMS = {
    'R10': random_arm(.1), 'R20': random_arm(.2), 'R30': random_arm(.3),
    'R50': random_arm(.5), 'R60': random_arm(.6), 'R70': random_arm(.7),
    'A0': ('Learner only', 'learner', EXEC_CFG, []),
    'JSR': ('JSRL-Random', 'jsrl_random', EXEC_CFG, []),
    'JSC': ('JSRL-Curriculum (training returns)', 'jsrl_curriculum', EXEC_CFG, []),
    'A1': ('AEG k=25', 'aeg', EXEC_CFG, ['--block-size', '25', '--price', '0.3'] + AEG),
    'A2': ('AEG k=50', 'aeg', EXEC_CFG, ['--block-size', '50', '--price', '0.3'] + AEG),
    'A3': ('AEG k=25, no price', 'aeg', EXEC_CFG, ['--block-size', '25', '--price', '0'] + AEG),
    'A4': ('AEG k=10', 'aeg', EXEC_CFG, ['--block-size', '10', '--price', '0.3'] + AEG),
    'A5': ('AEG k=25 + imitation', 'aeg', IMITATE_CFG,
           ['--block-size', '25', '--price', '0.3', '--imitate', '--imitation-window', '50'] + AEG),
    # Added after phase 1: AEG without blocks, to separate the lambda rule from block execution.
    'A6': ('AEG k=1', 'aeg', EXEC_CFG, ['--block-size', '1', '--price', '0.3'] + AEG),
    'C1': ('Block random 60% k=25', 'block_random', EXEC_CFG, ['--block-size', '25', '--probability', '0.6']),
    'C2': ('Linear decay (per step), E1 budget', 'linear', EXEC_CFG, []),
    'C3': ('Linear decay (k=25), A1 budget', 'linear', EXEC_CFG, ['--block-size', '25']),
    # Added after phase 1: C2's schedule from the medium teacher, reused unchanged (does a tuned
    # fixed schedule transfer to another teacher?). T_d = 239,467 from the medium E1 budget.
    'C4': ('Linear decay, medium-teacher T_d (transfer)', 'linear', EXEC_CFG,
           ['--probability', '0.6', '--decay-steps', '239467']),
    # IBRL comparison (roadmap/roadmap_ibrl_compare.md Part B): Q-filter execution (online critic,
    # min-twin) plus the IBRL bootstrap proposal in the TD target (target critic, min-twin).
    'IH': ('IBRL hard', 'hard', EXEC_CFG, ['--bootstrap', 'hard']),
    'IS': ('IBRL soft T=0.2', 'soft', EXEC_CFG, ['--temperature', '0.2', '--bootstrap', 'soft']),
    # roadmap_ibrl_compare_harder.md C3: IBRL with E1's teacher-query budget (added by QUERY_MATCHED).
    'IHB': ('IBRL hard, E1 query budget', 'hard', EXEC_CFG, ['--bootstrap', 'hard']),
    'ISB': ('IBRL soft T=0.2, E1 query budget', 'soft', EXEC_CFG, ['--temperature', '0.2', '--bootstrap', 'soft']),
    'E1': ('EMA linear p0=0.6', 'ema', EXEC_CFG, ['--ema-form', 'linear', '--p0', '0.6'] + EMA),
    'BC': ('Live Q-filter BC [1:1]', 'learner', IMITATE_CFG, ['--imitate']),
    # roadmap_ibrl_compare_harder.md C4: who executes is decided once per segment (1, 10, mix 1-10).
    # K1 arms take the new code path with segment 1 (must equal E1 / IS exactly; smoke check only).
    'E1K1': ('E1, segment 1 (code check)', 'ema', EXEC_CFG,
             ['--ema-form', 'linear', '--p0', '0.6'] + EMA + ['--segment', '1']),
    'E1K10': ('E1, segment 10', 'ema', EXEC_CFG, ['--ema-form', 'linear', '--p0', '0.6'] + EMA + ['--segment', '10']),
    'E1MX': ('E1, segment mix 1-10', 'ema', EXEC_CFG,
             ['--ema-form', 'linear', '--p0', '0.6'] + EMA + ['--segment', 'mix']),
    'ISK1': ('IBRL soft, segment 1 (code check)', 'soft', EXEC_CFG,
             ['--temperature', '0.2', '--bootstrap', 'soft', '--segment', '1']),
    'ISK10': ('IBRL soft, segment 10', 'soft', EXEC_CFG,
              ['--temperature', '0.2', '--bootstrap', 'soft', '--segment', '10']),
    'ISMX': ('IBRL soft, segment mix 1-10', 'soft', EXEC_CFG,
             ['--temperature', '0.2', '--bootstrap', 'soft', '--segment', 'mix']),
    'E2': ('EMA teacher-relative p0=0.6', 'ema', EXEC_CFG, ['--ema-form', 'teacher', '--p0', '0.6'] + EMA),
    'E3': ('EMA square p0=0.6', 'ema', EXEC_CFG, ['--ema-form', 'square', '--p0', '0.6'] + EMA),
    'E4': ('EMA linear p0=0.8', 'ema', EXEC_CFG, ['--ema-form', 'linear', '--p0', '0.8'] + EMA),
    # Added after phase 2: is p0 = 0.6 too low? 0.75 * 4/5 = 0.6 = Random 60% at the start.
    'E5': ('EMA linear p0=0.7', 'ema', EXEC_CFG, ['--ema-form', 'linear', '--p0', '0.7'] + EMA),
    'E6': ('EMA linear p0=0.75', 'ema', EXEC_CFG, ['--ema-form', 'linear', '--p0', '0.75'] + EMA),
}
# Budget-matched fixed schedules: code -> (reference arm, p_start)
MATCHED = {'C2': ('E1', 0.6), 'C3': ('A1', 0.5)}
# Teacher-query budget = mean exec/teacher_queries of the finished reference arm at the run length.
QUERY_MATCHED = {'IHB': 'E1', 'ISB': 'E1'}
FULL_BUDGET = {'A0'}  # Learner only runs the whole stage budget (1M) and serves both phases.
BATCHES = {
    'medium': {1: ['R10', 'R20', 'R30', 'R50', 'R60', 'R70', 'A1', 'E1'],
               2: ['A0', 'A2', 'A3', 'A4', 'C1', 'E2', 'E3', 'E4'],
               3: ['A5', 'C2', 'C3'],
               4: ['A6'],                       # added after phase 1
               5: ['E5', 'E6'],                 # added after phase 2 (p0 sensitivity)
               6: ['E1', 'IH', 'IS'],           # IBRL comparison (roadmap_ibrl_compare.md Part B)
               7: ['IHB', 'ISB'],               # IBRL with E1's query budget (roadmap_ibrl_compare_harder.md C3)
               8: ['E1K10', 'E1MX', 'ISK10', 'ISMX']},  # C4 segments (controls: E1, IS of the same root)
    # Phase 2 (decided after phase 1): 500k steps like phase 1; A1 dropped, A4 (best AEG),
    # A6 (AEG k=1) and C4 (medium schedule reused) added. A0 comes from the medium run root.
    'weak': {1: ['R10', 'R20', 'R30', 'R50', 'R60', 'R70', 'E1', 'E2'],
             2: ['E3', 'A4', 'A6', 'C1', 'C4'],
             3: ['E5', 'E6'],                   # added after phase 2 (p0 sensitivity)
             4: ['E1', 'IH', 'IS']},           # roadmap_ibrl_compare_harder.md C2 (weak teacher)
    # roadmap_ibrl_compare_harder.md C1: FetchPickAndPlace, SPReD-E teacher snapshot near 50% (A0: one seed).
    'pickandplace_medium': {1: ['E1', 'IH', 'IS'],
                            2: ['A0']},          # learner only, one seed (--seeds 0), the full 1M
    'slide_medium': {1: ['E1', 'BC', 'R50', 'JSC', 'IS']},
}
STEPS = {'medium': 500000, 'weak': 500000, 'pickandplace_medium': 1000000, 'slide_medium': 1000000}
# Phases on another task: their configs replace EXEC_CFG / IMITATE_CFG.
PHASE_CONFIG = {
    'pickandplace_medium': {EXEC_CFG: 'configs/exp2/serial-pickandplace.yaml'},
    'slide_medium': {
        EXEC_CFG: 'configs/exp2/serial-slide.yaml',
        IMITATE_CFG: 'configs/exp2/serial-slide-imitate-eq.yaml',
    },
}
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
MAX_ALLOWED_CONCURRENT = 8
TAIPEI_TZ = timezone(timedelta(hours=8))


def taipei_now():
    return datetime.now(TAIPEI_TZ).isoformat(timespec='seconds')


def run_dir(out_root, arm, seed):
    return out_root / '{}-s{}'.format(arm, seed)


def last_json_line(path):
    try:
        with open(path, 'rb') as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 4096))
            lines = stream.read().splitlines()
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError, IndexError):
        return None


def teacher_steps_at(metrics_path, step):
    """N^T logged at exactly `step` (an evaluation/log row)."""
    for line in Path(metrics_path).read_text().splitlines():
        row = json.loads(line)
        if int(row['train_env_steps']) == step and row.get('exec/teacher_steps_total') is not None:
            return float(row['exec/teacher_steps_total'])
    raise ValueError('No exec/teacher_steps_total at step {} in {}'.format(step, metrics_path))


def teacher_queries_at(metrics_path, step):
    """exec/teacher_queries logged at exactly `step`."""
    for line in Path(metrics_path).read_text().splitlines():
        row = json.loads(line)
        if int(row['train_env_steps']) == step and row.get('exec/teacher_queries') is not None:
            return float(row['exec/teacher_queries'])
    raise ValueError('No exec/teacher_queries at step {} in {}'.format(step, metrics_path))


def matched_query_budget(out_root, arm, seeds, length):
    """(budget, per-seed queries) for IHB/ISB from the finished reference arm (mean over seeds)."""
    reference = QUERY_MATCHED[arm]
    used = []
    for seed in seeds:
        path = run_dir(out_root, reference, seed) / 'metrics.jsonl'
        if not path.exists():
            raise SystemExit('{} needs the finished {} run for seed {}: {}'.format(arm, reference, seed, path))
        used.append(teacher_queries_at(path, length))
    return int(round(sum(used) / len(used))), used


def matched_decay(out_root, arm, seeds, length):
    """(p_start, T_d, mean N^T, per-seed N^T) for C2/C3 from the finished reference arm."""
    reference, p_start = MATCHED[arm]
    budgets = []
    for seed in seeds:
        path = run_dir(out_root, reference, seed) / 'metrics.jsonl'
        if not path.exists():
            raise SystemExit('{} needs the finished {} run for seed {}: {}'.format(arm, reference, seed, path))
        budgets.append(teacher_steps_at(path, length))
    mean = sum(budgets) / len(budgets)
    if mean <= 0:
        raise SystemExit('{} used no teacher steps; {} cannot be matched'.format(reference, arm))
    decay = 2 * mean / p_start
    if decay > length:
        p_start, decay = 2 * mean / length, length
    return p_start, int(round(decay)), mean, budgets


def gpu_compute_processes(uuid):
    output = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader'],
                            capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in output.splitlines() if line.strip().startswith(uuid)]


def status_block(schedule, children, done_status):
    lines = ['[{}] Exp3 ({} running, {}/{} finished)'.format(
        taipei_now(), sum(c.poll() is None for c in children.values()), len(done_status), len(schedule))]
    for row in schedule:
        key = (row['arm'], row['training_seed'])
        if key in done_status:
            lines.append('  {:<4} seed={}  {}'.format(key[0], key[1], done_status[key]))
        elif key not in children:
            lines.append('  {:<4} seed={}  queued'.format(*key))
        else:
            progress = last_json_line(Path(row['directory']) / 'terminal-progress.jsonl')
            if progress is None:
                lines.append('  {:<4} seed={}  starting'.format(*key))
                continue
            score = progress.get('eval_success_rate')
            lines.append('  {:<4} seed={}  step={:>9,}/{:<9,} SPS={:>6.1f} eval={}'.format(
                key[0], key[1], progress['train_env_steps'], row['max_env_steps'], progress.get('average_sps', 0.0),
                'pending' if score is None else '{:.3f}'.format(score)))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--teacher', default='teachers/medium.npz')
    parser.add_argument('--batch', type=int, help='Batch of the design for this teacher')
    parser.add_argument('--arms', help='Comma-separated arm codes (instead of --batch)')
    parser.add_argument('--seeds', default=','.join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument('--stage', choices=('short', 'pilot'), default='pilot')
    parser.add_argument('--teacher-success', type=float, help='s_T for E2 (default: medium 0.54, weak 0.18)')
    parser.add_argument('--max-concurrent', type=int, default=8)
    parser.add_argument('--status-interval', type=float, default=30.0)
    parser.add_argument('--allow-busy-gpu', action='store_true')
    parser.add_argument('--run-root', help='Default: $SPRED_OUTPUT_ROOT/exp3-<teacher name>')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--eval-assisted', action='store_true',
                        help='Every arm also evaluates student + teacher (own critic picks the larger-Q action; '
                             'fairness check D1). Training is unchanged.')
    args = parser.parse_args()

    from repro.config import file_hash, load_config
    from repro.runtime import implementation_manifest, validate_runtime, write_json

    teacher_path = (ROOT / args.teacher).resolve()
    if not teacher_path.exists():
        parser.error('Teacher file not found: ' + str(teacher_path))
    phase = teacher_path.stem
    if phase not in STEPS:
        parser.error('Teacher file stem must be one of {}'.format(sorted(STEPS)))
    if (args.batch is None) == (args.arms is None):
        parser.error('Give exactly one of --batch and --arms')
    if args.arms:
        arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    else:
        if args.batch not in BATCHES[phase]:
            parser.error('No batch {} for the {} teacher'.format(args.batch, phase))
        arms = BATCHES[phase][args.batch]
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        parser.error('Invalid arms: {}'.format(arms))
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error('Invalid --seeds')
    if not 1 <= args.max_concurrent <= MAX_ALLOWED_CONCURRENT:
        parser.error('--max-concurrent must be between 1 and {}'.format(MAX_ALLOWED_CONCURRENT))
    teacher_success = args.teacher_success or TEACHER_SUCCESS.get(phase)

    out_root = Path(args.run_root or Path(os.environ['SPRED_OUTPUT_ROOT']) / ('exp3-' + phase)).resolve()
    configs = {}
    phase_config = PHASE_CONFIG.get(phase, {})
    for rel in {ARMS[a][2] for a in arms}:
        path = ROOT / phase_config.get(rel, rel)
        config = validate_runtime(load_config(path))
        assert config['environment']['num_envs'] == 1
        configs[rel] = (path, file_hash(path), config['stages'][args.stage]['max_env_steps'])

    derived = {}
    schedule = []
    for seed in seeds:
        for arm in arms:
            label, mode, rel, extra = ARMS[arm]
            path, sha, budget = configs[rel]
            length = budget if (arm in FULL_BUDGET or args.stage == 'short') else min(STEPS[phase], budget)
            extra = list(extra)
            if args.eval_assisted:
                if mode == 'learner':
                    parser.error('--eval-assisted needs a teacher arm (not {})'.format(arm))
                extra.append('--eval-assisted')
            if arm == 'E2':
                if teacher_success is None:
                    parser.error('E2 needs --teacher-success for the {} teacher'.format(phase))
                extra += ['--teacher-success', str(teacher_success)]
            if arm in QUERY_MATCHED:
                if arm not in derived:
                    query_budget, used = matched_query_budget(out_root, arm, seeds, length)
                    derived[arm] = {'reference': QUERY_MATCHED[arm], 'teacher_query_budget': query_budget,
                                    'reference_teacher_queries': used}
                extra += ['--teacher-query-budget', str(derived[arm]['teacher_query_budget'])]
            if arm in MATCHED:
                if arm not in derived:
                    p_start, decay, mean, budgets = matched_decay(out_root, arm, seeds, length)
                    derived[arm] = {'reference': MATCHED[arm][0], 'p_start': p_start, 'decay_steps': decay,
                                    'reference_mean_teacher_steps': mean, 'reference_teacher_steps': budgets}
                extra += ['--probability', repr(derived[arm]['p_start']),
                          '--decay-steps', str(derived[arm]['decay_steps'])]
            schedule.append({
                'arm': arm, 'label': '{} {}'.format(arm, label), 'mode': mode, 'training_seed': seed,
                'max_env_steps': length, 'stop_after': None if length == budget else length,
                'config_path': str(path), 'config_sha256': sha, 'extra_args': extra,
                'directory': str(run_dir(out_root, arm, seed)),
            })

    summary_head = {'experiment': 'exp3_adaptive', 'use_fixed_demos': False, 'teacher': str(teacher_path),
                    'eval_assisted': args.eval_assisted,
                    'phase': phase, 'stage': args.stage, 'arms': arms, 'seeds': seeds,
                    'teacher_success_for_E2': teacher_success, 'matched_schedules': derived,
                    'total_runs': len(schedule), 'total_train_env_steps': sum(r['max_env_steps'] for r in schedule),
                    'run_root': str(out_root)}
    if args.validate_only:
        print(json.dumps({'status': 'VALIDATED_NO_TRAINING', **summary_head,
                          'commands': {r['arm']: r['extra_args'] for r in schedule},
                          'configs': {r['arm']: str(Path(r['config_path']).relative_to(ROOT)) for r in schedule},
                          'lengths': {r['arm']: r['max_env_steps'] for r in schedule}}, indent=2))
        return

    uuid = os.environ['SPRED_GPU_UUID']
    busy = gpu_compute_processes(uuid)
    if busy and not args.allow_busy_gpu:
        parser.error('Selected GPU already runs compute processes ({}); pass --allow-busy-gpu'.format('; '.join(busy)))
    implementation = implementation_manifest(ROOT)
    out_root.mkdir(parents=True, exist_ok=True)
    # One launcher per GPU: GPU 0 and GPU 1 can each run a batch (8 + 8 workers, the CPU limit of 16).
    lock_path = Path(os.environ['SPRED_OUTPUT_ROOT']) / 'selected-gpu-{}.lock'.format(uuid)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another launcher already holds ' + str(lock_path))

        pending, done_status = [], {}
        for row in schedule:
            key = (row['arm'], row['training_seed'])
            run_json = Path(row['directory']) / 'run.json'
            if run_json.exists():
                previous = json.loads(run_json.read_text())
                if (previous.get('train_env_steps', 0) >= row['max_env_steps']
                        and previous.get('status') in ('completed', 'paused_at_episode_boundary')
                        and previous.get('use_fixed_demos') is False
                        and previous.get('config_sha256') == row['config_sha256']
                        and previous.get('implementation_sha256') == implementation['sha256']):
                    done_status[key] = 'completed ({:,}, skipped)'.format(previous['train_env_steps'])
                    continue
                raise RuntimeError('Existing incomplete/mismatched run: ' + row['directory'])
            pending.append(row)

        campaign = {'status': 'running', **summary_head, 'physical_gpu_uuid': uuid,
                    'command': [sys.executable] + sys.argv,
                    'git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                    'implementation': implementation, 'started_taipei': taipei_now()}
        campaign_path = out_root / 'campaign-{}.json'.format(datetime.now(TAIPEI_TZ).strftime('%Y%m%d-%H%M%S'))
        write_json(campaign_path, campaign)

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
                        row = next(r for r in schedule if (r['arm'], r['training_seed']) == key)
                        run_json = Path(row['directory']) / 'run.json'
                        status = json.loads(run_json.read_text()).get('status') if run_json.exists() else 'unknown'
                        done_status[key] = '{} (exit={})'.format(status, child.returncode)
                        print('[{}] DONE {} seed={} status={} exit={}'.format(
                            taipei_now(), key[0], key[1], status, child.returncode), flush=True)
                        if child.returncode != 0:
                            failed.append((key, child.returncode, row['directory']))
                            pending.clear()
                running = sum(c.poll() is None for c in children.values())
                while pending and running < args.max_concurrent and not stop and not failed:
                    row = pending.pop(0)
                    key = (row['arm'], row['training_seed'])
                    directory = Path(row['directory'])
                    directory.mkdir(parents=True, exist_ok=True)
                    command = [sys.executable, '-m', 'repro.run_exp2', '--config', row['config_path'],
                               '--mode', row['mode'], '--teacher', str(teacher_path),
                               '--seed', str(row['training_seed']), '--stage', args.stage,
                               '--label', row['label'], '--share-gpu', '--no-fixed-demos',
                               '--directory', str(directory)]
                    if row['stop_after']:
                        command += ['--stop-after-env-steps', str(row['stop_after'])]
                    command += row['extra_args']
                    logs[key] = open(directory / 'console.log', 'ab')
                    children[key] = subprocess.Popen(command, stdout=logs[key], stderr=subprocess.STDOUT,
                                                     start_new_session=True)
                    print('[{}] START {} seed={} -> {}/console.log'.format(taipei_now(), key[0], key[1], directory),
                          flush=True)
                    running += 1
                if stop:
                    pending.clear()
                if time.monotonic() >= next_status:
                    print(status_block(schedule, children, done_status), flush=True)
                    next_status = time.monotonic() + args.status_interval
                time.sleep(1.0)
        finally:
            for s, h in handlers.items():
                signal.signal(s, h)
            for handle in logs.values():
                handle.close()

        print(status_block(schedule, children, done_status), flush=True)
        results = []
        for row in schedule:
            run_json = Path(row['directory']) / 'run.json'
            data = json.loads(run_json.read_text()) if run_json.exists() else {}
            results.append({'arm': row['arm'], 'training_seed': row['training_seed'],
                            'status': data.get('status', 'not_started'),
                            'train_env_steps': data.get('train_env_steps'),
                            'final_eval': data.get('eval/success_rate'), 'wandb_url': data.get('wandb_url')})
        reached = all((r['train_env_steps'] or 0) >= row['max_env_steps']
                      and r['status'] in ('completed', 'paused_at_episode_boundary')
                      for r, row in zip(results, schedule))
        status = 'failed' if failed else ('completed' if reached and not stop else 'paused')
        campaign.update(status=status, finished_taipei=taipei_now(), results=results)
        write_json(campaign_path, campaign)
        if failed:
            raise SystemExit('At least one worker failed: ' + str(failed))
        print('[{}] Exp3 campaign {}.'.format(taipei_now(), status), flush=True)


if __name__ == '__main__':
    main()
