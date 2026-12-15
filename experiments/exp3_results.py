"""Experiment 3 tables and figures from finished runs (roadmap/exp3_adaptive.md §6). Reads only.

  python experiments/exp3_results.py --root $SPRED_OUTPUT_ROOT/exp3-medium --out results/exp3/medium
  python experiments/exp3_results.py --root $SPRED_OUTPUT_ROOT/exp3-weak --out results/exp3/weak \
      --learner-root $SPRED_OUTPUT_ROOT/exp3-medium

Writes summary.md, per_seed.csv, fig_frontier.png, fig_curves.png (success vs training steps
and vs teacher steps N^T) and fig_share.png (lambda / p / teacher fraction over training).
Only runs with every evaluation up to --steps count. Unreached thresholds are censored at the
run length (steps) and at N^T_end (teacher steps), and the number of seeds that reached is shown.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EVAL_EVERY = 5000
RANDOM = ['R10', 'R20', 'R30', 'R50', 'R60', 'R70']
ORDER = ['A0'] + RANDOM + ['C1', 'C2', 'C3', 'C4', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6']
LABELS = {
    'A0': 'Learner only', 'R10': 'Random 10%', 'R20': 'Random 20%', 'R30': 'Random 30%', 'R50': 'Random 50%',
    'R60': 'Random 60%', 'R70': 'Random 70%', 'C1': 'Block random 60% (k=25)',
    'C2': 'Linear decay, E1 budget', 'C3': 'Linear decay (k=25), A1 budget',
    'C4': 'Linear decay, medium T_d (transfer)', 'A6': 'AEG k=1',
    'E5': 'EMA linear p0=0.7', 'E6': 'EMA linear p0=0.75',
    'A1': 'AEG k=25', 'A2': 'AEG k=50', 'A3': 'AEG k=25, no price', 'A4': 'AEG k=10', 'A5': 'AEG k=25 + imitation',
    'E1': 'EMA linear p0=0.6', 'E2': 'EMA teacher-relative', 'E3': 'EMA square', 'E4': 'EMA linear p0=0.8',
}
BLUES = ['#c6dbef', '#9ecae1', '#6baed6', '#3182bd', '#08519c', '#08306b']
COLOURS = {'A0': '#898781', **dict(zip(RANDOM, BLUES)), 'C1': '#2a78d6', 'C2': '#b0b0b0', 'C3': '#707070', 'C4': '#3c3c3c', 'A6': '#7a1f0e', 'E5': '#99d8c9', 'E6': '#006d2c',
           'A1': '#eb6834', 'A2': '#f4a261', 'A3': '#c0392b', 'A4': '#e9c46a', 'A5': '#8e44ad',
           'E1': '#1baf7a', 'E2': '#2a9d8f', 'E3': '#57cc99', 'E4': '#0b6e4f'}
# (question, a, b): paired difference a - b on the same seed
PAIRS = [
    ('Q2 adaptive vs fixed schedule (AEG)', 'A1', 'C3'),
    ('Q2 adaptive vs fixed schedule (EMA)', 'E1', 'C2'),
    ('Q3 blocks vs per-step random', 'C1', 'R60'),
    ('Q4 price', 'A1', 'A3'),
    ('Q5 block length 50 vs 25', 'A2', 'A1'),
    ('Q5 block length 10 vs 25', 'A4', 'A1'),
    ('Q6 AEG vs EMA', 'A1', 'E1'),
    ('Q7 imitation on teacher blocks', 'A5', 'A1'),
    ('Q9 AEG without blocks vs EMA', 'A6', 'E1'),
    ('Q9 AEG k=1 vs k=10', 'A6', 'A4'),
    ('Q10 adaptive vs transferred fixed schedule', 'E1', 'C4'),
    ('Q11 p0 0.7 vs 0.6', 'E5', 'E1'),
    ('Q11 p0 0.75 vs 0.6', 'E6', 'E1'),
    ('Q11 p0 0.75 vs Random 60%', 'E6', 'R60'),
    ('Teacher execution vs none', 'R60', 'A0'),
]
# Two-sided 95% t quantiles by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})


def trailing5(y):
    return np.concatenate([np.full(4, np.nan), np.convolve(y, np.ones(5) / 5, 'valid')])


def load_run(folder, steps):
    """Per-run arrays at the evaluation steps, or None if the run is incomplete."""
    path = folder / 'metrics.jsonl'
    if not path.exists():
        return None
    grid = np.arange(EVAL_EVERY, steps + 1, EVAL_EVERY)
    success, teacher, share = {}, {}, {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        n = int(row['train_env_steps'])
        if n > steps:
            continue
        if row.get('eval/success_rate') is not None:
            success[n] = float(row['eval/success_rate'])
        if row.get('exec/teacher_steps_total') is not None:
            teacher[n] = float(row['exec/teacher_steps_total'])
        for key in ('exec/lambda', 'exec/p', 'exec/teacher_fraction'):
            if row.get(key) is not None and np.isfinite(row[key]):
                share.setdefault(key, {})[n] = float(row[key])
    if any(int(n) not in success for n in grid):
        return None
    y = np.array([success[int(n)] for n in grid])
    nt = np.array([teacher.get(int(n), 0.0) for n in grid])  # Learner only logs 0 (or nothing)
    return {'grid': grid, 'y': y, 'nt': nt, 'share': share}


def run_metrics(run, steps):
    y, nt, grid = run['y'], run['nt'], run['grid']
    smooth = trailing5(y) if len(y) >= 5 else np.full(len(y), np.nan)
    out = {'average': float(y.mean()), 'last5': float(y[-5:].mean()), 'nt_end': float(nt[-1]),
           'teacher_fraction': float(nt[-1] / steps)}
    for x in (.5, .9):
        hit = np.nonzero(smooth >= x)[0]
        key = int(x * 100)
        out['reached{}'.format(key)] = bool(len(hit))
        out['steps{}'.format(key)] = float(grid[hit[0]]) if len(hit) else float(steps)
        out['nt{}'.format(key)] = float(nt[hit[0]]) if len(hit) else float(nt[-1])
    return out


def mean_ci(values):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float('nan'), float('nan')
    return float(v.mean()), T95.get(len(v) - 1, 1.96) * float(v.std(ddof=1)) / math.sqrt(len(v))


def fmt(m, h, scale=1.0, digits=3):
    if not np.isfinite(m):
        return '–'
    if not np.isfinite(h):
        return '{:.{d}f}'.format(m / scale, d=digits)
    return '{:.{d}f} ± {:.{d}f}'.format(m / scale, h / scale, d=digits)


def frontier(points):
    """Pareto envelope of the random arms: (x = N^T to 90%, y = steps to 90%, arm), sorted by x.

    Only arms whose every seed reached 90% are given here: a censored arm (e.g. R10) has no real
    steps to 90%, and its stand-in value (the run length) must not shape the frontier.
    """
    hull, best = [], float('inf')
    for x, y, arm in sorted(points):
        if y < best:
            hull.append((x, y, arm))
            best = y
    return hull


def frontier_value(hull, x):
    """Steps to 90% of the frontier at x teacher steps, by linear interpolation between its points.

    None below the leftmost point (no random rate that reached 90% used that little teacher);
    beyond the rightmost point the frontier stays at its best value.
    """
    if not hull or x < hull[0][0]:
        return None
    for (x0, y0, _), (x1, y1, _) in zip(hull, hull[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else min(y0, y1)
    return hull[-1][1]


def arm_point(metrics, arm):
    ms = list(metrics[arm].values())
    return (float(np.mean([m['nt90'] for m in ms])), float(np.mean([m['steps90'] for m in ms])),
            sum(m['reached90'] for m in ms), len(ms))


def random_frontier(metrics):
    points = [(x, y, a) for a in RANDOM if a in metrics for x, y, r, n in [arm_point(metrics, a)] if r == n]
    return frontier(points)


def q1_section(metrics):
    """Markdown lines of the Q1 table."""
    hull = random_frontier(metrics)
    censored = [a for a in RANDOM if a in metrics and arm_point(metrics, a)[2] < arm_point(metrics, a)[3]]
    lines = ['## Q1: position relative to the random frontier', '',
             'Frontier = Pareto envelope of the Random arms whose every seed reached 90%, in (N^T to 90%, '
             'steps to 90%), joined by straight lines: {}. Random arms left out because not every seed '
             'reached 90%: {}.'.format(' → '.join('{} ({:.0f}k, {:.0f}k)'.format(a, x / 1000, y / 1000)
                                                   for x, y, a in hull) or 'none',
                                        ', '.join(censored) or 'none'),
             '"Gain" = frontier steps to 90% at the arm\'s own N^T to 90% minus the arm\'s steps to 90% '
             '(positive = faster than random at the same teacher use). An arm that used less teacher than '
             'the leftmost frontier point is compared with that point directly.', '',
             '| Arm | Reached 90% | N^T to 90% (k) | Steps to 90% (k) | Frontier at that N^T (k) | Gain (k) |',
             '| --- | --- | --- | --- | --- | --- |']
    for arm in ORDER:
        if arm not in metrics or arm in RANDOM or arm == 'A0':
            continue
        x, y, reached, n = arm_point(metrics, arm)
        f = frontier_value(hull, x)
        if f is None and hull:
            hx, hy, ha = hull[0]
            frontier_text = 'below range'
            gain_text = 'vs {}: steps {:+.0f}k, teacher {:+.0f}k'.format(ha, (y - hy) / 1000, (x - hx) / 1000)
        elif f is None:
            frontier_text, gain_text = '–', '–'
        else:
            frontier_text, gain_text = '{:.0f}'.format(f / 1000), '{:+.0f}'.format((f - y) / 1000)
        lines.append('| {} {} | {}/{} | {:.0f} | {:.0f} | {} | {} |'.format(
            arm, LABELS[arm], reached, n, x / 1000, y / 1000, frontier_text, gain_text))
    sds = [np.std([m['steps90'] for m in metrics[a].values()], ddof=1) for a in RANDOM
           if a in metrics and len(metrics[a]) > 1 and a not in censored]
    if sds:
        lines += ['', 'Seed SD of steps to 90% over the Random arms on the frontier list: {:.0f}k '
                  '(mean of the arm SDs).'.format(np.mean(sds) / 1000)]
    return lines + ['']


def plot_frontier(metrics, path, steps):
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    hull = random_frontier(metrics)
    for arm in ORDER:
        if arm not in metrics or arm == 'A0':
            continue
        xs = [m['nt90'] / 1000 for m in metrics[arm].values()]
        ys = [m['steps90'] / 1000 for m in metrics[arm].values()]
        reached, n = arm_point(metrics, arm)[2:]
        marker = 'o' if arm in RANDOM else ('s' if arm.startswith('C') else ('^' if arm.startswith('A') else 'D'))
        label = '{} {}'.format(arm, LABELS[arm])
        if reached < n:
            label += ' ({}/{} reached 90%)'.format(reached, n)
        if arm in RANDOM and reached == 0:
            # Nothing measured: show where it sits on the teacher axis, at the top edge, hollow.
            ax.plot(np.mean(xs), steps / 1000, marker, mfc='none', color=COLOURS[arm], ms=8, mew=1.5, label=label)
            ax.annotate('{} never\nreached 90%'.format(arm), (np.mean(xs), steps / 1000), fontsize=7,
                        xytext=(6, -16), textcoords='offset points', color='#555555')
            continue
        ax.errorbar(np.mean(xs), np.mean(ys), xerr=np.std(xs, ddof=1) if len(xs) > 1 else None,
                    yerr=np.std(ys, ddof=1) if len(ys) > 1 else None, fmt=marker, color=COLOURS[arm],
                    mfc=COLOURS[arm] if reached == n else 'none', ms=8, capsize=3, label=label)
    if hull:
        ax.plot([h[0] / 1000 for h in hull], [h[1] / 1000 for h in hull], color='#08519c', lw=1.2, ls='--',
                label='Random frontier ({})'.format('–'.join(h[2] for h in hull)), zorder=1)
    ax.set_xlabel('Teacher steps used until 90% success (k)')
    ax.set_ylabel('Training steps to 90% success (k)')
    ax.set_title('Q1: budget vs speed (lower-left is better)')
    ax.grid(alpha=.3)
    ax.legend(fontsize=6.5, loc='upper right', ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', required=True, help='Run root of one teacher (exp3-medium or exp3-weak)')
    parser.add_argument('--learner-root', help='Where A0 lives if not under --root (phase 2 reuses phase 1)')
    parser.add_argument('--steps', type=int, default=500000, help='Comparison length (500000 or 1000000)')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = {}
    for arm in ORDER:
        base = Path(args.learner_root) if (arm == 'A0' and args.learner_root) else root
        for folder in sorted(base.glob('{}-s*'.format(arm))):
            run = load_run(folder, args.steps)
            if run is not None:
                runs.setdefault(arm, {})[int(folder.name.split('-s')[-1])] = run
    if not runs:
        raise SystemExit('No complete runs under ' + str(root))
    metrics = {arm: {seed: run_metrics(r, args.steps) for seed, r in seeds.items()} for arm, seeds in runs.items()}

    # ----- per-seed CSV
    with (out / 'per_seed.csv').open('w', newline='') as stream:
        fields = ['arm', 'seed', 'average', 'last5', 'steps50', 'reached50', 'steps90', 'reached90',
                  'nt50', 'nt90', 'nt_end', 'teacher_fraction']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for arm in ORDER:
            for seed, m in sorted(metrics.get(arm, {}).items()):
                writer.writerow({'arm': arm, 'seed': seed, **{k: m[k] for k in fields[2:]}})

    # ----- summary table
    lines = ['# Experiment 3 results ({})'.format(root.name), '',
             'Generated by experiments/exp3_results.py. Comparison length: {:,} steps. Mean ± 95% CI '
             '(t, over seeds). Unreached thresholds are censored at the run length / N^T_end; '
             '"reached" counts the seeds that got there.'.format(args.steps), '',
             '| Arm | Seeds | Average success | Last 5 evals | Steps to 50% (k) | Steps to 90% (k) | reached 90% '
             '| N^T to 90% (k) | N^T total (k) | Teacher share |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for arm in ORDER:
        if arm not in metrics:
            continue
        ms = list(metrics[arm].values())
        col = lambda k: mean_ci([m[k] for m in ms])
        lines.append('| {} {} | {} | {} | {} | {} | {} | {}/{} | {} | {} | {:.1%} |'.format(
            arm, LABELS[arm], len(ms), fmt(*col('average')), fmt(*col('last5')),
            fmt(*col('steps50'), 1000, 0), fmt(*col('steps90'), 1000, 0),
            sum(m['reached90'] for m in ms), len(ms), fmt(*col('nt90'), 1000, 0), fmt(*col('nt_end'), 1000, 0),
            np.mean([m['teacher_fraction'] for m in ms])))
    missing = [a for a in ORDER if a not in metrics]
    lines += ['', 'Arms without complete runs: {}'.format(', '.join(missing) or 'none'), '']

    # ----- Q1: random frontier
    lines += q1_section(metrics)

    # ----- paired comparisons
    lines += ['## Paired comparisons (same seed)', '',
              '| Question | Difference | Seeds | Average success | Seeds better | Steps to 90% (k) | N^T total (k) |',
              '| --- | --- | --- | --- | --- | --- | --- |']
    for question, a, b in PAIRS:
        if a not in metrics or b not in metrics:
            continue
        seeds = sorted(set(metrics[a]) & set(metrics[b]))
        if not seeds:
            continue
        d = lambda k: [metrics[a][s][k] - metrics[b][s][k] for s in seeds]
        lines.append('| {} | {} − {} | {} | {} | {} of {} | {} | {} |'.format(
            question, a, b, len(seeds), fmt(*mean_ci(d('average'))), sum(v > 0 for v in d('average')), len(seeds),
            fmt(*mean_ci(d('steps90')), 1000, 0), fmt(*mean_ci(d('nt_end')), 1000, 0)))
    lines += ['', 'Sign test with 5 seeds: 5 of 5 better gives one-sided p ≈ 0.031; 4 of 5 gives p ≈ 0.19.', '',
              '![frontier](fig_frontier.png)', '', '![curves](fig_curves.png)', '', '![share](fig_share.png)', '']
    (out / 'summary.md').write_text('\n'.join(lines))

    # ----- frontier figure
    plot_frontier(metrics, out / 'fig_frontier.png', args.steps)

    # ----- curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for arm in ORDER:
        if arm not in runs:
            continue
        rs = list(runs[arm].values())
        grid = rs[0]['grid'] / 1000
        y = np.mean([trailing5(r['y']) for r in rs], axis=0)
        nt = np.mean([r['nt'] for r in rs], axis=0) / 1000
        style = dict(color=COLOURS[arm], lw=1.6 if arm[0] in 'AE' else 1.1,
                     ls='-' if arm[0] != 'C' else '--', label='{} {}'.format(arm, LABELS[arm]))
        axes[0].plot(grid, y, **style)
        if arm != 'A0':
            axes[1].plot(nt, y, **style)
    axes[0].set_xlabel('Training steps (k)')
    axes[1].set_xlabel('Teacher steps N^T (k)')
    axes[0].set_ylabel('Learner-only success (trailing-5, mean over seeds)')
    for ax in axes:
        ax.grid(alpha=.3)
    axes[1].legend(fontsize=7, loc='lower right', ncol=2)
    fig.tight_layout()
    fig.savefig(out / 'fig_curves.png', dpi=160)
    plt.close(fig)

    # ----- teacher share over training
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm in ORDER:
        if arm not in runs or arm in RANDOM or arm == 'A0':
            continue
        key = 'exec/lambda' if arm.startswith('A') else ('exec/p' if arm[0] in 'E' or arm in ('C2', 'C4') else 'exec/lambda')
        series = [r['share'].get(key, {}) for r in runs[arm].values()]
        common = sorted(set.intersection(*[set(s) for s in series])) if all(series) else []
        if not common:
            continue
        ax.plot(np.array(common) / 1000, np.mean([[s[n] for n in common] for s in series], axis=0),
                color=COLOURS[arm], label='{} {} ({})'.format(arm, LABELS[arm], key.split('/')[-1]))
    ax.set_xlabel('Training steps (k)')
    ax.set_ylabel('Teacher probability (mean over seeds)')
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'fig_share.png', dpi=160)
    plt.close(fig)
    print('Wrote', out / 'summary.md')


if __name__ == '__main__':
    main()
