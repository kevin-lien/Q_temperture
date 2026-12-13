"""Report a completed matched-seed JSRL campaign using the existing task metrics."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from experiments.jsrl_compare import FETCH, ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    root = Path(a.root).resolve()
    manifest = json.loads((root / 'jsrl-campaign.json').read_text())
    if manifest['status'] != 'completed':
        p.error('Campaign is partial; report progress separately, not a completed comparison')
    expected = {(arm, seed) for arm in manifest['arms'] for seed in manifest['seeds']}
    actual = {(r['arm'], r['seed']) for r in manifest['runs']}
    if actual != expected or len(actual) != len(manifest['runs']):
        p.error('Campaign does not contain exactly the requested matched seeds')
    for row in manifest['runs']:
        directory = Path(row['directory'])
        state = json.loads((directory / 'run.json').read_text())
        # Fetch deliberately stops at the comparison budget (500k) within a 1M pilot config.
        if (state['status'] not in ('completed', 'paused_at_episode_boundary')
                or state.get('train_env_steps', 0) < manifest['steps']):
            p.error('Incomplete run: ' + row['directory'])
        metrics = directory / 'metrics.jsonl'
        if not metrics.exists():
            p.error('Missing metrics: ' + row['directory'])
        records = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        evaluated = [r for r in records if r.get('eval/success_rate') is not None]
        if not evaluated or evaluated[-1]['train_env_steps'] != state['train_env_steps']:
            p.error('Missing final evaluation: ' + row['directory'])
        if manifest['task'] != 'stackcube':
            expected_grid = set(range(5000, manifest['steps'] + 1, 5000))
            actual_grid = {r['train_env_steps'] for r in evaluated}
            if not expected_grid <= actual_grid:
                p.error('Incomplete evaluation grid: ' + row['directory'])
        else:
            width, interval = state['num_envs'], state['eval_every']
            final = ((manifest['steps'] + width - 1) // width) * width
            expected_grid = {((step + width - 1) // width) * width
                             for step in range(interval, final + 1, interval)} | {final}
            actual_grid = {r['train_env_steps'] for r in evaluated}
            if actual_grid != expected_grid:
                p.error('Incomplete or mismatched evaluation grid: ' + row['directory'])
    seeds = ','.join(map(str, manifest['seeds']))
    if manifest['task'] == 'stackcube':
        cmd = [sys.executable, str(ROOT / 'experiments/maniskill_compare_results.py'),
               '--root', str(root), '--out', a.out, '--seeds', seeds]
    else:
        codes = ','.join(FETCH[arm][0] for arm in manifest['arms'])
        cmd = [sys.executable, str(ROOT / 'experiments/fetchpush_ibrl_compare_results.py'),
               '--root', str(root), '--out', a.out, '--seeds', seeds, '--arms', codes,
               '--steps', str(manifest['steps']), '--reference', 'none',
               '--title', manifest['task'] + ': matched-seed JSRL comparison']
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
