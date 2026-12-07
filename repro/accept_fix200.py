"""roadmap_fix200 S6: engineering acceptance for the frozen serial paper-loop config.

    python -m repro.make_fix200_configs --freeze-serial          # 1. freeze (changes the file hash)
    python -m repro.accept_fix200 --gpu 1                         # 2. run + audit (~30-60 min)
    python -m repro.accept_fix200 --audit-only                    #    re-audit existing runs

What it does (all on the given physical GPU, serial collector, short stage = 20k steps, seed 1000):
  a. five short runs at once through scripts/train_concurrent.sh (same worker code as formal);
  b. pause/resume check for the two methods whose schedule changed (RLPD, AWAC-r):
     scripts/train.sh --stop-after-env-steps 10000, then --resume to 20000; the final
     checkpoint must equal the uninterrupted run (agent state, optimizer, replay, normalizer);
  c. audit: completed status, counters == expected_counters, one config/implementation hash,
     no incidents.
Writes $SPRED_OUTPUT_ROOT/fix200/acceptance-<experiment version>.json, which the formal gate
(repro.launch.formal_gate) accepts. It is an engineering gate, not a performance claim.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

import numpy as np
import torch

from repro.checkpoint import load_checkpoint
from repro.config import METHODS, expected_counters, file_hash, load_config
from repro.runtime import implementation_manifest, write_json

CHANGED = ('rlpd', 'awac_r')
COMPARE = ('agent', 'replay', 'normalizer', 'train_env_steps', 'episodes')


def equal(a, b, path='root'):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for key in a:
            if key in ('last_metrics', 'elapsed_seconds', 'timings'):   # wall-clock / diagnostics only
                continue
            equal(a[key], b[key], path + '.' + str(key))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, '{}[{}]'.format(path, i))
    elif torch.is_tensor(a):
        assert torch.equal(a.cpu(), b.cpu()), path
    elif isinstance(a, np.ndarray):
        assert a.shape == b.shape and np.array_equal(a, b), path
    else:
        assert a == b, (path, a, b)


def final_checkpoint(directory):
    return load_checkpoint(Path(directory) / 'checkpoints' / 'final.pt')


def run(command, log):
    print('RUN', ' '.join(command), flush=True)
    with open(log, 'a') as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def audit(config, config_path, root):
    sha, implementation = file_hash(config_path), implementation_manifest(os.environ['SPRED_REPO_ROOT'])['sha256']
    budget = config['stages']['short']['max_env_steps']
    rows = []
    for method in METHODS:
        directory = root / 'short' / '{}-seed1000'.format(method)
        result = json.loads((directory / 'run.json').read_text())
        expected = expected_counters(config, method, budget)
        checks = {
            'completed': result['status'] == 'completed' and result['train_env_steps'] == budget,
            'config_sha256': result['config_sha256'] == sha,
            'implementation_sha256': result['implementation_sha256'] == implementation,
            'serial_collector': config['environment']['num_envs'] == 1,
            'counters': all(result['counters'][k] == expected[r] for k, r in [
                ('critic_updates', 'critic_update_rounds'), ('actor_updates', 'actor_updates'),
                ('target_updates', 'target_updates'), ('temperature_updates', 'temperature_updates')]),
            'no_incident': 'incident' not in result,
        }
        rows.append({'method': method, 'directory': str(directory), 'checks': checks,
                     'counters': result['counters'], 'wandb_url': result.get('wandb_url'),
                     'final_success_rate': result.get('eval/success_rate'), 'status': 'PASS' if all(
                         checks.values()) else 'FAIL'})
    resume = []
    for method in CHANGED:
        try:
            equal({k: final_checkpoint(root / 'short' / '{}-seed1000'.format(method))[k] for k in COMPARE},
                  {k: final_checkpoint(root / 'resume' / '{}-seed1000'.format(method))[k] for k in COMPARE})
            resume.append({'method': method, 'status': 'PASS', 'compared': list(COMPARE)})
        except (AssertionError, FileNotFoundError) as error:
            resume.append({'method': method, 'status': 'FAIL', 'detail': repr(error)[:500]})
    status = 'PASS' if all(r['status'] == 'PASS' for r in rows + resume) else 'FAIL'
    return {'status': status, 'stage': 'fix200_s6', 'config': str(config_path), 'config_sha256': sha,
            'experiment_version': config['experiment']['version'], 'implementation_sha256': implementation,
            'completed_at': datetime.now(timezone.utc).isoformat(), 'short_runs': rows, 'resume_checks': resume,
            'note': 'Engineering acceptance (counters, provenance, exact resume). Not a performance result.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='configs/fetchpush-paperloop-serial.yaml')
    parser.add_argument('--gpu', type=int, default=1, help='physical GPU index for the short runs')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    if config['experiment']['status'] != 'frozen_for_formal':
        parser.error('Freeze first: python -m repro.make_fix200_configs --freeze-serial')
    if config['environment']['num_envs'] != 1:
        parser.error('S6 acceptance is for the serial collector config')
    output = Path(os.environ['SPRED_OUTPUT_ROOT']) / 'fix200'
    root = output / ('s6-' + config['experiment']['version'])
    log = output / ('s6-' + config['experiment']['version'] + '.log')
    if not args.audit_only:
        if root.exists():
            parser.error('{} exists; use --audit-only or remove it deliberately'.format(root))
        root.mkdir(parents=True)
        run(['bash', 'scripts/train_concurrent.sh', '--gpu', str(args.gpu), '--config', args.config,
             '--stage', 'short', '--method', 'all', '--run-root', str(root / 'short'), '--allow-busy-gpu'], log)
        for method in CHANGED:
            base = ['bash', 'scripts/train.sh', '--config', args.config, '--stage', 'short', '--method', method,
                    '--run-root', str(root / 'resume')]
            run(base + ['--stop-after-env-steps', '10000'], log)
            run(base + ['--resume', str(root / 'resume' / '{}-seed1000'.format(method) / 'checkpoints/latest.pt')],
                log)
    report = audit(config, args.config, root)
    target = output / ('acceptance-' + config['experiment']['version'] + '.json')
    write_json(target, report)
    print(json.dumps({'status': report['status'], 'report': str(target)}))
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
