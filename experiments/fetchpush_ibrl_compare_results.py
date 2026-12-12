"""FetchPush: E1 reproduction check and E1 vs IBRL (roadmap/roadmap_ibrl_compare.md Part B §B5). Reads only.

  scripts/run_fetchpush_ibrl_compare.sh results [--root <run root>] [--out <dir>] [--steps 500000]

Writes summary.md, summary.json and fig_compare.png. Metrics are the Exp 3 ones
(experiments/exp3_results.py: trailing-5 thresholds, censored at the run length / N^T_end).
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
from exp3_results import EVAL_EVERY, load_run, plt, run_metrics, trailing5  # noqa: E402

ARMS = [('E1', 'E1 EMA linear p0=0.6 (ours)', '#2ca02c'),
        ('IH', 'IBRL hard', '#d62728'),
        ('IS', 'IBRL soft (T=0.2)', '#ff7f0e')]
EXP3_PER_SEED = ROOT / 'assets/exp3/medium/per_seed.csv'
CHECK_KEYS = [('average', 'Average success', 1), ('steps50', 'Steps to 50% (k)', 1e3),
              ('steps90', 'Steps to 90% (k)', 1e3), ('nt90', 'N^T to 90% (k)', 1e3), ('nt_end', 'N^T total (k)', 1e3)]


def smooth(y):
    """trailing5 for plots; runs with fewer than 5 evaluations (smoke tests) have no trailing mean."""
    return trailing5(y) if len(y) >= 5 else np.full(len(y), np.nan)


def extras(folder, steps):
    """Per-eval-row extras: teacher fraction, TD-target teacher fraction, query counters."""
    rows = {}
    for line in (folder / 'metrics.jsonl').read_text().splitlines():
        r = json.loads(line)
        n = int(r['train_env_steps'])
        if n <= steps and n % EVAL_EVERY == 0:
            rows[n] = r
    grid = sorted(rows)
    get = lambda key: np.array([float(rows[n].get(key, np.nan)) for n in grid])
    return {'grid': np.array(grid), 'teacher_fraction': get('exec/teacher_fraction'), 'p': get('exec/p'),
            'boot_window': get('train/boot_teacher_fraction'),
            'boot_total': get('exec/boot_teacher_fraction_total'),
            'queries': get('exec/teacher_queries'), 'boot_queries': get('exec/teacher_boot_queries')}


def exp3_reference():
    rows = [r for r in csv.DictReader(EXP3_PER_SEED.open()) if r['arm'] == 'E1']
    out = {}
    for key, *_ in CHECK_KEYS:
        values = [float(r[key]) for r in rows]
        seed0 = next(float(r[key]) for r in rows if r['seed'] == '0')
        out[key] = {'seed0': seed0, 'mean': statistics.mean(values), 'sd': statistics.stdev(values)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', default=str(ROOT / 'assets/ibrl_compare/fetchpush'))
    parser.add_argument('--steps', type=int, default=500000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = {}
    for arm, label, color in ARMS:
        folder = root / '{}-s{}'.format(arm, args.seed)
        run = load_run(folder, args.steps) if folder.exists() else None
        if run is None:
            print('skip {} (missing or incomplete up to {} steps)'.format(arm, args.steps))
            continue
        runs[arm] = {'run': run, 'metrics': run_metrics(run, args.steps), 'extra': extras(folder, args.steps)}

    md = ['# FetchPush: E1 reproduction and E1 vs IBRL (seed {})'.format(args.seed), '',
          'Run root: `{}`. Length: {:,} steps. Metrics as in Exp 3 (trailing-5 thresholds; unreached = censored '
          'at the run length / N^T_end). N^T = steps the teacher executed.'.format(root, args.steps), '']
    summary = {'root': str(root), 'steps': args.steps, 'seed': args.seed, 'arms': {}}

    if 'E1' in runs and args.steps == 500000:
        ref = exp3_reference()
        md += ['## Reproduction check: E1 here vs Exp 3 E1 (medium teacher, 5 seeds)', '',
               '| Metric | Here (seed {}) | Exp 3 seed 0 | Exp 3 mean ± SD | Within mean ± 2 SD |'.format(args.seed),
               '|---|---|---|---|---|']
        passed = []
        for key, name, scale in CHECK_KEYS:
            v, r = runs['E1']['metrics'][key], ref[key]
            ok = abs(v - r['mean']) <= 2 * r['sd']
            passed.append(ok)
            fmt = (lambda x: '{:.3f}'.format(x)) if scale == 1 else (lambda x: '{:.1f}'.format(x / scale))
            md.append('| {} | {} | {} | {} ± {} | {} |'.format(name, fmt(v), fmt(r['seed0']), fmt(r['mean']),
                                                                fmt(r['sd']), 'yes' if ok else '**no**'))
        md += ['', 'Reproduced: **{}** ({}/{} metrics within mean ± 2 SD).'.format(
            'yes' if all(passed) else 'no', sum(passed), len(passed)), '']
        summary['reproduction'] = {'passed': all(passed), 'reference': ref}

    md += ['## E1 vs IBRL', '',
           '| Arm | Average | Last 5 | Steps to 50% (k) | Steps to 90% (k) | Reached 90% | N^T to 90% (k) | '
           'N^T total (k) | Teacher share | Teacher queries, acting (k) | Teacher queries, TD target (k) | '
           'TD target picks teacher |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for arm, label, color in ARMS:
        if arm not in runs:
            continue
        m, e = runs[arm]['metrics'], runs[arm]['extra']
        q = e['queries'][-1] if len(e['queries']) else np.nan
        bq = e['boot_queries'][-1] if np.isfinite(e['boot_queries']).any() else 0.0
        bf = e['boot_total'][-1] if np.isfinite(e['boot_total']).any() else np.nan
        md.append('| {} | {:.3f} | {:.3f} | {:.0f} | {:.0f} | {} | {:.1f} | {:.1f} | {:.1%} | {:.1f} | {:.1f} | {} |'.format(
            label, m['average'], m['last5'], m['steps50'] / 1e3, m['steps90'] / 1e3, 'yes' if m['reached90'] else 'no',
            m['nt90'] / 1e3, m['nt_end'] / 1e3, m['teacher_fraction'], q / 1e3, bq / 1e3,
            '-' if not np.isfinite(bf) else '{:.1%}'.format(bf)))
        summary['arms'][arm] = {**m, 'teacher_queries_acting': float(q), 'teacher_queries_td_target': float(bq),
                                'td_target_teacher_fraction': None if not np.isfinite(bf) else float(bf)}
    md += ['', 'One seed only: read as a trend. Exp 3 seed SD of steps to 90% is about 8k.', '',
           '![curves](fig_compare.png)', '']
    (out / 'summary.md').write_text('\n'.join(md))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
    for arm, label, color in ARMS:
        if arm not in runs:
            continue
        run, e = runs[arm]['run'], runs[arm]['extra']
        x = run['grid'] / 1e3
        ax[0].plot(x, run['y'], color=color, alpha=0.25, lw=0.8)
        ax[0].plot(x, smooth(run['y']), color=color, lw=2, label=label)
        ax[1].plot(run['nt'] / 1e3, smooth(run['y']), color=color, lw=2, label=label)
        ax[2].plot(e['grid'] / 1e3, e['teacher_fraction'], color=color, lw=1.6, label=label)
        if np.isfinite(e['boot_window']).any():
            ax[3].plot(e['grid'] / 1e3, e['boot_window'], color=color, lw=1.6, label=label)
    if args.steps == 500000:
        ref = exp3_reference()
        for key, y in (('steps50', 0.5), ('steps90', 0.9)):
            ax[0].errorbar(ref[key]['mean'] / 1e3, y, xerr=2 * ref[key]['sd'] / 1e3, fmt='kD', ms=5, capsize=4,
                           label='Exp 3 E1 (5 seeds): steps to 50% / 90%, mean ± 2 SD' if y == 0.5 else None)
        ax[1].errorbar(ref['nt90']['mean'] / 1e3, 0.9, xerr=2 * ref['nt90']['sd'] / 1e3, fmt='kD', ms=5, capsize=4,
                       label='Exp 3 E1: N^T to 90%, mean ± 2 SD')
    ax[0].set(xlabel='Training steps (k)', ylabel='Learner-only success (bold = trailing-5)', ylim=(-0.02, 1.02),
              title='Success vs training steps (seed {})'.format(args.seed))
    ax[1].set(xlabel='Teacher-executed steps N^T (k)', ylabel='Success (trailing-5)', ylim=(-0.02, 1.02),
              title='Success vs teacher budget')
    ax[2].set(xlabel='Training steps (k)', ylabel='Fraction of steps the teacher executed', ylim=(-0.02, 1.02),
              title='Teacher execution fraction')
    ax[3].set(xlabel='Training steps (k)', ylabel='Fraction of TD targets using the teacher action',
              ylim=(-0.02, 1.02), title='IBRL bootstrap: TD target picks teacher')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'fig_compare.png', dpi=130)
    print('\n'.join(md))
    print('wrote', out / 'summary.md', out / 'summary.json', out / 'fig_compare.png')


if __name__ == '__main__':
    main()
