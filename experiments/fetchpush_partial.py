"""User-authorized partial reproduction, three methods and four paired seeds.

Uses the existing validated serial runner directly. Historical S2/S3 acceptance
artifacts belong to another machine. This campaign records its own tests and
does not claim full acceptance or exact paper-baseline fidelity.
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
OUT = Path(os.environ['SPRED_OUTPUT_ROOT']) / 'fetchpush-partial-20261207'
CONFIG = ROOT / 'configs/fetchpush-partial.yaml'
METHODS = ('sprede', 'qfilter', 'td3')
SEEDS = (0, 1, 2, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    from repro.config import load_config, file_hash
    from repro.runtime import validate_runtime, implementation_manifest, write_json
    config = validate_runtime(load_config(CONFIG))
    assert config['environment']['num_envs'] == 1
    assert config['stages']['formal']['max_env_steps'] == 1000000
    if args.method:
        from repro.train import run
        run(config, CONFIG, args.method, 'formal', args.seed,
            OUT / (args.method + '-seed' + str(args.seed)))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (Path(os.environ['SPRED_OUTPUT_ROOT'])/'selected-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(OUT/'campaign.json', {
            'status': 'running', 'methods': METHODS, 'seeds': SEEDS,
            'steps_per_run': 1000000, 'total_training_steps': 12000000,
            'config_sha256': file_hash(CONFIG),
            'implementation': implementation_manifest(ROOT),
            'driver_sha256': file_hash(__file__),
            'base_commit': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'started_unix': time.time(),
            'scope': 'Partial reproduction. Four seeds, three methods, serial collection.',
            'limitations': [
                'Q-filter is reconstructed from its source method, not released SPReD baseline code.',
                'Released main versus supplementary SPReD configuration is unresolved.',
                'Legacy current-observation HER reward follows released code.',
                'Sample SD is used across four seeds. Authors seed list and SD convention are unknown.',
                'Historical acceptance artifacts are not reused as local certification.'
            ]})
        for seed in SEEDS:
            for method in METHODS:
                directory = OUT/(method+'-seed'+str(seed))
                if (directory/'run.json').exists():
                    previous=json.loads((directory/'run.json').read_text())
                    if previous.get('status')=='completed':
                        continue
                    raise RuntimeError('Existing incomplete attempt needs recorded recovery: '+str(directory))
                directory.mkdir(exist_ok=True)
                command=[sys.executable,str(Path(__file__).resolve()),'--method',method,'--seed',str(seed)]
                print(time.strftime('%Y-%m-%d %H:%M:%S'),command,flush=True)
                with (directory/'console.log').open('a') as log:
                    child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                    def stop(signum, frame):
                        child.send_signal(signum)
                    for signum in (signal.SIGINT,signal.SIGTERM):
                        signal.signal(signum,stop)
                    code=child.wait()
                if code:
                    raise RuntimeError('Worker exited with code '+str(code)+': '+str(directory))
                result=json.loads((directory/'run.json').read_text())
                if result.get('status')!='completed':
                    print('Campaign paused at a saved boundary',flush=True)
                    return
        subprocess.run([sys.executable,str(ROOT/'experiments/fetchpush_partial_results.py')],check=True)
        manifest=json.loads((OUT/'campaign.json').read_text())
        manifest.update(status='completed',finished_unix=time.time())
        write_json(OUT/'campaign.json',manifest)


if __name__ == '__main__':
    main()
