"""Generate a serial run manifest and launch each selected method/seed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from repro.config import METHODS, file_hash, load_config, resolve_method
from repro.runtime import validate_runtime, write_json

# Execution order for `--method all`: fastest first, so results arrive as early as
# possible. Measured late-run SPS (FetchPush, 32 envs, GPU1, 20k short, 2026-12-07):
# TD3 601, SPReD-E 550, Q-filter 546, AWAC-r 246, RLPD 81.
# An explicit list (e.g. --method rlpd,td3) always runs in the order given.
ALL_METHODS_EXECUTION_ORDER = ('td3', 'sprede', 'qfilter', 'awac_r', 'rlpd')
assert sorted(ALL_METHODS_EXECUTION_ORDER) == sorted(METHODS)


def formal_gate(config, config_sha):
    """Return None if formal runs may start, else the reason they may not.

    Formal needs: the serial collector, experiment.status frozen_for_formal, and a PASS
    acceptance whose config_sha256 matches this exact file. Accepted records: the
    historical S3 gate (s3/acceptance.json) or a fix200 S6 gate written by
    repro.accept_fix200 (fix200/acceptance-<experiment version>.json).
    """
    if config['environment'].get('num_envs', 1) > 1:
        return 'Parallel collector is a non-formal throughput candidate; it needs separate acceptance before formal use'
    if config['experiment']['status'] != 'frozen_for_formal':
        return 'Formal execution requires a frozen protocol (experiment.status frozen_for_formal)'
    output = Path(os.environ['SPRED_OUTPUT_ROOT'])
    for gate in (output/'s3/acceptance.json',
                 output/'fix200'/('acceptance-' + config['experiment']['version'] + '.json')):
        if gate.exists():
            approval = json.loads(gate.read_text())
            if approval.get('status') == 'PASS' and approval.get('config_sha256') == config_sha:
                return None
    return 'No PASS acceptance matches this frozen configuration (run python -m repro.accept_fix200)'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=['interface', 'short', 'pilot', 'formal'], required=True)
    parser.add_argument('--method', default='all', help='all or comma-separated: '+','.join(METHODS))
    parser.add_argument('--seed', type=int, action='append', help='Subset of the declared stage seeds; repeatable')
    parser.add_argument('--run-root', help='Output parent, useful for separate interface acceptance attempts')
    parser.add_argument('--manifest', help='Use a previously generated, hash-matched launch manifest')
    parser.add_argument('--validate-only', action='store_true', help='Write plan without W&B, environments or training')
    parser.add_argument('--resume', help='Full checkpoint; requires one method and one seed')
    parser.add_argument('--stop-after-env-steps', type=int, help='Non-formal controlled episode-boundary pause for resume checks')
    parser.add_argument('--video', action='store_true', help='Render scheduled diagnostic/final evaluation episodes and upload to W&B')
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = validate_runtime(load_config(args.config))
    methods = list(ALL_METHODS_EXECUTION_ORDER) if args.method == 'all' else args.method.split(',')
    if len(set(methods)) != len(methods) or not set(methods) <= set(METHODS):
        parser.error('Unknown or duplicated method')
    seeds = args.seed or config['stages'][args.stage]['seeds']
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(config['stages'][args.stage]['seeds']):
        parser.error('Seed must be a subset of the predeclared stage seeds')
    if args.resume and (len(methods) != 1 or len(seeds) != 1):
        parser.error('Resume requires exactly one method and seed')
    if os.environ.get('SPRED_MAX_CONCURRENT_RUNS') != '1':
        parser.error('This laboratory setup requires one serial run on the selected GPU')
    config_sha = file_hash(args.config)
    base = Path(args.run_root or (Path(os.environ['SPRED_OUTPUT_ROOT'])/
        {'interface':'s2/interface', 'short':'s3/short', 'pilot':'s3/pilot', 'formal':'s4/formal'}[args.stage]/
        config['experiment']['version'])).resolve()
    rows = [{'method': m, 'training_seed': s, 'max_env_steps': config['stages'][args.stage]['max_env_steps'],
             'directory': str(base/('{}-seed{}'.format(m, s)))} for m in methods for s in seeds]
    manifest = {'schema_version':1, 'config_sha256':config_sha, 'config':str(Path(args.config).resolve()),
                'experiment_version':config['experiment']['version'], 'stage':args.stage,
                'execution':'serial', 'runs':rows}
    if args.manifest:
        supplied = json.loads(Path(args.manifest).read_text())
        if supplied != manifest:
            parser.error('Manifest differs from the requested config, stage, methods, seeds or output paths')
    if not args._worker:
        base.mkdir(parents=True, exist_ok=True)
        write_json(base/'launch-manifest.json', manifest)
    if args.validate_only:
        for row in rows:
            write_json(base/('resolved-{}-seed{}.json'.format(row['method'], row['training_seed'])),
                       resolve_method(config, row['method'], args.stage))
        print(json.dumps({'status':'VALIDATED_NO_TRAINING', 'manifest':str(base/'launch-manifest.json'),
                          'runs':len(rows), 'config_sha256':config_sha}))
        return
    if args.stage in ('short','pilot','formal'):
        s2 = Path(os.environ['SPRED_OUTPUT_ROOT'])/'s2/acceptance.json'
        if not s2.exists() or json.loads(s2.read_text()).get('status') != 'PASS':
            parser.error('S2 acceptance must pass before S3/S4 execution')
    if args.stage == 'formal':
        problem = formal_gate(config, config_sha)
        if problem:
            parser.error(problem)
    if args._worker:
        from repro.train import run
        run(config, args.config, methods[0], args.stage, seeds[0], rows[0]['directory'],
            resume=args.resume, stop_after=args.stop_after_env_steps, video=args.video)
        return
    # File lock prevents two launchers from using the laboratory GPU concurrently.
    import fcntl
    import signal
    from repro.runtime import implementation_manifest
    implementation_sha = implementation_manifest(os.environ['SPRED_REPO_ROOT'])['sha256']
    lock_path = Path(os.environ['SPRED_OUTPUT_ROOT'])/'selected-gpu.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another project launcher already holds the selected GPU lock')
        for row in rows:
            result = Path(row['directory'])/'run.json'
            if result.exists() and not args.resume:
                previous = json.loads(result.read_text())
                if (previous.get('status') == 'completed' and previous.get('config_sha256') == config_sha
                        and previous.get('implementation_sha256') == implementation_sha):
                    print('SKIP already completed: '+str(result), flush=True)
                    continue
            command = [sys.executable, '-m', 'repro.launch', '--_worker', '--config', args.config,
                       '--stage', args.stage, '--method', row['method'], '--seed', str(row['training_seed']),
                       '--run-root', str(base)]
            if args.resume: command += ['--resume', args.resume]
            if args.stop_after_env_steps: command += ['--stop-after-env-steps', str(args.stop_after_env_steps)]
            if args.video: command += ['--video']
            print('RUN {} seed={} budget={}'.format(row['method'], row['training_seed'], row['max_env_steps']), flush=True)
            child = subprocess.Popen(command)
            def forward_stop(signum, frame):
                if child.poll() is None: child.send_signal(signum)
            handlers = {signum:signal.signal(signum, forward_stop) for signum in (signal.SIGINT,signal.SIGTERM)}
            try:
                code = child.wait()
            finally:
                for signum,handler in handlers.items():signal.signal(signum,handler)
            if code:
                raise subprocess.CalledProcessError(code, command)
            completed = json.loads((Path(row['directory'])/'run.json').read_text())
            if completed['status'] != 'completed':
                print('Manifest launch paused at a saved {} boundary.'.format(
                    'collector' if config['environment'].get('num_envs',1)>1 else 'episode'),flush=True)
                break


if __name__ == '__main__':
    main()
