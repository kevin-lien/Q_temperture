"""roadmap_fix300 S3/S8: local figures and Table-1 style report from metrics.jsonl (source of truth).

    # S6 (seed 0 only)
    python -m repro.report_fix300 --run-root artifacts/fix300/formal-seed0-gpu1 --label seed0
    # S7 (all five seeds, several roots / GPUs)
    python -m repro.report_fix300 --run-root artifacts/fix300/formal-seed0-gpu1 \
        --run-root artifacts/fix300/formal-seeds12-gpu0 --run-root artifacts/fix300/formal-seeds34-gpu1 --label final
    # while runs are still going (no completeness check; marked PROGRESS)
    python -m repro.report_fix300 --run-root ... --label progress --allow-incomplete
    # also upload figures + table to W&B as one job_type=analysis run
    python -m repro.report_fix300 ... --label final --wandb

Statistics follow the config `statistics` block: per seed a trailing 5-point moving average
(min_periods 5), then mean and SD across seeds (ddof 1; ddof 0 also reported). The table's 1M value
is the UNSMOOTHED final evaluation (smooth_endpoint_table: false) with a seed-level t 95% CI.
Completeness: every method/seed must be completed, share one config sha256 and have every
evaluation point (5k ... 1M); otherwise stop (missing_seeds_or_points: fail_completeness_do_not_impute).
The comparison with the paper (A1-A3 of docs/fix200_acceptance.md) is REPORTED, never used to tune.
Outputs go to <out>/report-<label>/.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

LABELS = {'sprede': 'SPReD-E', 'rlpd': 'RLPD', 'qfilter': 'Q-filter', 'td3': 'TD3', 'awac_r': 'AWAC-r'}
ORDER = ('sprede', 'rlpd', 'qfilter', 'td3', 'awac_r')
# Paper Fig. 1 colours (so the figures compare directly), plus line style as secondary encoding.
COLOURS = {'sprede': '#8C564B', 'rlpd': '#2CA02C', 'qfilter': '#1F77B4', 'td3': '#222222', 'awac_r': '#E377C2'}
STYLES = {'sprede': '-', 'rlpd': '--', 'qfilter': '-.', 'td3': ':', 'awac_r': (0, (5, 1, 1, 1, 1, 1))}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def load_runs(roots, allow_incomplete):
    """{method: {seed: {'curve': {step: success}, 'run': run.json or {}, 'dir': str}}} plus problems."""
    runs, problems = defaultdict(dict), []
    for root in roots:
        found = sorted(Path(root).glob('*-seed*/metrics.jsonl'))
        if not found:
            problems.append('no <method>-seed<seed>/metrics.jsonl under ' + root)
        for metrics in found:
            method, seed = metrics.parent.name.rsplit('-seed', 1)
            if method not in LABELS:
                continue
            curve = {}
            for line in metrics.read_text().splitlines():
                row = json.loads(line)
                if 'eval/success_rate' in row:
                    curve[int(row['train_env_steps'])] = float(row['eval/success_rate'])
            run_file = metrics.parent / 'run.json'
            run = json.loads(run_file.read_text()) if run_file.exists() else {}
            if int(seed) in runs[method]:
                problems.append('duplicate {} seed {} ({} and {})'.format(method, seed, runs[method][int(seed)]['dir'],
                                                                         metrics.parent))
            runs[method][int(seed)] = {'curve': curve, 'run': run, 'dir': str(metrics.parent)}
    return runs, problems


def completeness(runs, endpoint, every, need_seeds):
    problems, shas, versions = [], set(), set()
    expected = list(range(every, endpoint + 1, every))
    for method in ORDER:
        seeds = runs.get(method, {})
        if need_seeds and sorted(seeds) != sorted(need_seeds):
            problems.append('{}: seeds {} != expected {}'.format(method, sorted(seeds), sorted(need_seeds)))
        for seed, r in seeds.items():
            if r['run'].get('status') != 'completed':
                problems.append('{} seed {}: status {}'.format(method, seed, r['run'].get('status')))
            missing = [s for s in expected if s not in r['curve']]
            if missing:
                problems.append('{} seed {}: {} eval points missing (first {})'.format(method, seed, len(missing),
                                                                                       missing[0]))
            shas.add(r['run'].get('config_sha256'))
            versions.add(r['run'].get('experiment_version') or r['run'].get('version'))
    if len(shas) > 1:
        problems.append('more than one config_sha256: {}'.format(sorted(map(str, shas))))
    return problems, sorted(map(str, shas))


def trailing(values, points=5):
    out = np.full(len(values), np.nan)
    for i in range(points - 1, len(values)):
        out[i] = np.mean(values[i - points + 1:i + 1])
    return out


def aggregate(seed_runs):
    curves = [r['curve'] for r in seed_runs.values()]
    steps = np.array(sorted(set.intersection(*[set(c) for c in curves])))
    raw = np.array([[c[s] for s in steps] for c in curves])
    smooth = np.array([trailing(row) for row in raw])
    n = len(curves)
    mean = smooth.mean(0)
    sd = smooth.std(0, ddof=1) if n > 1 else np.zeros_like(mean)
    return steps, raw, smooth, mean, sd


def first_reach(steps, values, level):
    hit = np.where(values >= level)[0]
    return int(steps[hit[0]]) if len(hit) else None


def paper_curves(path):
    curves = defaultdict(list)
    with open(path) as stream:
        for row in csv.DictReader(stream):
            curves[row['method']].append((int(row['env_steps']), float(row['mean_success'])))
    return {m: (np.array([s for s, _ in v]), np.array([y for _, y in v])) for m, v in curves.items()}


def endpoint_stats(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    sd1 = float(values.std(ddof=1)) if n > 1 else 0.0
    half = T975.get(n - 1, 1.96) * sd1 / math.sqrt(n) if n > 1 else None
    return {'n': n, 'mean': mean, 'sd_ddof1': sd1, 'sd_ddof0': float(values.std(ddof=0)),
            'ci95': [mean - half, mean + half] if half is not None else None, 'values': values.tolist()}


def plot(aggregated, runs, paper, endpoint, path_stem, with_paper, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ends = []
    for method, (steps, _, _, mean, sd) in aggregated.items():
        n = len(runs[method])
        x = steps / 1e6
        ax.plot(x, mean, color=COLOURS[method], ls=STYLES[method], lw=2.0,
                label='{} (n={})'.format(LABELS[method], n))
        if n > 1:
            ax.fill_between(x, mean - sd, mean + sd, color=COLOURS[method], alpha=0.15, lw=0)
        valid = ~np.isnan(mean)
        if valid.any():
            ends.append([float(mean[valid][-1]), float(x[valid][-1]), LABELS[method]])
    ends.sort()
    for i in range(1, len(ends)):                      # keep end labels at least 0.045 apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
    for y, x_end, text in ends:
        ax.annotate(text, (x_end, y), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8,
                    color='#333333', annotation_clip=False)
    for method in aggregated:
        if with_paper and method in paper:
            ps, pm = paper[method]
            ax.plot(ps / 1e6, pm, color=COLOURS[method], lw=1.0, ls=(0, (2, 2)), alpha=0.7)
    if with_paper:
        ax.plot([], [], color='#777777', lw=1.0, ls=(0, (2, 2)), label='paper Fig. 1 (digitised mean)')
    ax.axhline(0.20, color='#999999', ls=':', lw=0.8)
    ax.text(0.01, 0.215, 'demo success 0.20', fontsize=7, color='#666666', transform=ax.get_yaxis_transform())
    ax.set(xlim=(0, endpoint / 1e6 * 1.09), ylim=(-0.02, 1.02), xlabel='Environment steps (×1e6)',
           ylabel='Success rate', title=title)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, loc='upper left', frameon=False)
    fig.tight_layout()
    written = []
    for ext in ('png', 'pdf', 'svg') if not with_paper else ('png', 'pdf'):
        target = Path('{}.{}'.format(path_stem, ext))
        fig.savefig(target, dpi=200)
        written.append(str(target))
    plt.close(fig)
    return written


STYLED_COLOURS = {'sprede': '#A3242B', 'rlpd': '#2E8B3A', 'qfilter': '#2E4FC8', 'td3': '#1A1A1A',
                  'awac_r': '#C2448F'}


def plot_styled(aggregated, runs, endpoint, path_stem):
    """Group-meeting style: mean ± sample SD bands, solid lines, demo line, two-line title."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    total = sum(len(v) for v in runs.values())
    done = sum(r['run'].get('status') == 'completed' for v in runs.values() for r in v.values())
    fig, ax = plt.subplots(figsize=(9.0, 5.3))
    for method in ORDER:
        if method not in aggregated:
            continue
        steps, _, _, mean, sd = aggregated[method]
        x, colour = steps / 1e6, STYLED_COLOURS[method]
        if len(runs[method]) > 1:
            ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.18, lw=0)
        ax.plot(x, mean, color=colour, lw=2.2, label='{} (n={})'.format(LABELS[method], len(runs[method])))
    ax.axhline(0.20, color='#555555', ls=':', lw=1.3, label='Demonstrations (20%)')
    ax.set_title('FetchPush | Mean ± sample SD | {} of {} runs complete\nTrailing 5 evaluations per seed'
                 .format(done, total), fontsize=13)
    ax.set(xlim=(0, endpoint / 1e6), ylim=(-0.03, 1.05))
    ax.set_xlabel('Environment training interactions (millions)', fontsize=11)
    ax.set_ylabel('Success rate', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    fig.tight_layout()
    written = []
    for ext in ('png', 'pdf', 'svg'):
        target = Path('{}.{}'.format(path_stem, ext))
        fig.savefig(target, dpi=200)
        written.append(str(target))
    plt.close(fig)
    return written


def plot_per_seed(runs, endpoint, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = [m for m in ORDER if m in runs]
    fig, axes = plt.subplots(1, len(methods), figsize=(3.0 * len(methods), 3.0), sharey=True, squeeze=False)
    for ax, method in zip(axes[0], methods):
        for seed, r in sorted(runs[method].items()):
            steps = np.array(sorted(r['curve']))
            ax.plot(steps / 1e6, [r['curve'][s] for s in steps], lw=0.9, alpha=0.8, label='seed {}'.format(seed))
        ax.set(title=LABELS[method], xlim=(0, endpoint / 1e6), ylim=(-0.02, 1.02), xlabel='Env steps (×1e6)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=0.25, lw=0.6)
    axes[0][0].set_ylabel('Success rate (raw, per seed)')
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return str(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-root', action='append', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--out', default='artifacts/fix300')
    parser.add_argument('--endpoint', type=int, default=1000000)
    parser.add_argument('--eval-every', type=int, default=5000)
    parser.add_argument('--seeds', default='auto',
                        help='comma list every method must have; auto = 0-4 if any method has >1 seed, else none')
    parser.add_argument('--allow-incomplete', action='store_true', help='progress view; no completeness check')
    parser.add_argument('--wandb', action='store_true', help='upload figures/table as one job_type=analysis run')
    args = parser.parse_args()

    table = json.loads(Path('docs/paper_table1_fetchpush.json').read_text())['methods']
    paper = paper_curves('docs/paper_fig1_fetchpush.csv')
    runs, problems = load_runs(args.run_root, args.allow_incomplete)
    if not runs:
        raise SystemExit('No runs found: ' + '; '.join(problems))
    if args.seeds == 'auto':
        need = [0, 1, 2, 3, 4] if max(len(v) for v in runs.values()) > 1 else []
    else:
        need = [int(s) for s in args.seeds.split(',') if s]
    more, shas = completeness(runs, args.endpoint, args.eval_every, need)
    problems += more
    if problems and not args.allow_incomplete:
        raise SystemExit('Completeness FAIL (use --allow-incomplete for a progress view):\n  ' + '\n  '.join(problems))

    out = Path(args.out) / ('report-' + args.label)
    out.mkdir(parents=True, exist_ok=True)
    summary = {'label': args.label, 'run_roots': args.run_root, 'config_sha256': shas,
               'complete': not problems, 'problems': problems, 'methods': {},
               'statistics': 'per-seed trailing 5-point MA (min_periods 5) -> mean/SD across seeds (ddof 1); '
                             'table endpoint unsmoothed with t 95% CI'}
    aggregated = {}
    with open(out / 'curves_raw.csv', 'w', newline='') as raw_csv, \
            open(out / 'curves_mean_sd.csv', 'w', newline='') as agg_csv:
        raw_w, agg_w = csv.writer(raw_csv), csv.writer(agg_csv)
        raw_w.writerow(['method', 'seed', 'env_steps', 'success_rate'])
        agg_w.writerow(['method', 'env_steps', 'n_seeds', 'smoothed_mean', 'smoothed_sd_ddof1'])
        for method in ORDER:
            if method not in runs:
                continue
            steps, raw, smooth, mean, sd = aggregate(runs[method])
            aggregated[method] = (steps, raw, smooth, mean, sd)
            for seed, r in sorted(runs[method].items()):
                for s in sorted(r['curve']):
                    raw_w.writerow([method, seed, s, r['curve'][s]])
            for i, s in enumerate(steps):
                agg_w.writerow([method, int(s), len(runs[method]),
                                '' if np.isnan(mean[i]) else round(float(mean[i]), 6),
                                '' if np.isnan(sd[i]) else round(float(sd[i]), 6)])
            final = [r['curve'][args.endpoint] for r in runs[method].values() if args.endpoint in r['curve']]
            at = np.where(steps == args.endpoint)[0]
            paper_steps, paper_mean = paper[method]
            summary['methods'][method] = {
                'seeds': sorted(runs[method]), 'last_step': int(steps[-1]) if len(steps) else 0,
                'endpoint_raw': endpoint_stats(final) if len(final) == len(runs[method]) else None,
                'endpoint_smoothed_mean': float(mean[at[0]]) if len(at) else None,
                'first_reach_0.5': first_reach(steps, mean, 0.5), 'first_reach_0.9': first_reach(steps, mean, 0.9),
                'paper_table1': table[method], 'paper_first_reach_0.5': first_reach(paper_steps, paper_mean, 0.5),
                'wandb_urls': [r['run'].get('wandb_url') for _, r in sorted(runs[method].items())]}

    m = summary['methods']
    comparison = {}
    if set(ORDER) <= set(m) and all(m[k]['endpoint_raw'] for k in ORDER):
        e = {k: m[k]['endpoint_raw']['mean'] for k in ORDER}
        for k in ORDER:
            comparison['A1 {} within max(2·paper SD, 0.10) of paper'.format(LABELS[k])] = \
                abs(e[k] - table[k]['mean']) <= max(2 * table[k]['sd'], 0.10)
        comparison['A2 SPReD-E >= RLPD - 0.05'] = e['sprede'] >= e['rlpd'] - 0.05
        comparison['A2 RLPD > Q-filter'] = e['rlpd'] > e['qfilter']
        comparison['A2 Q-filter > TD3'] = e['qfilter'] > e['td3']
        comparison['A2 Q-filter > AWAC-r'] = e['qfilter'] > e['awac_r']
    s5, r5 = m.get('sprede', {}).get('first_reach_0.5'), m.get('rlpd', {}).get('first_reach_0.5')
    if 'sprede' in m:
        comparison['A3 SPReD-E reaches 0.5 in 0.30-0.55M'] = s5 is not None and 300000 <= s5 <= 550000
    if 'rlpd' in m:
        comparison['A3 RLPD reaches 0.5 in 0.45-0.85M'] = r5 is not None and 450000 <= r5 <= 850000
        comparison['A3 RLPD reaches 0.5 after SPReD-E'] = s5 is not None and r5 is not None and r5 > s5
    n_seeds = min(len(v['seeds']) for v in m.values())
    summary['paper_comparison'] = {
        'note': ('Reported only; not a gate and not used to tune (roadmap_fix300 rule F6). '
                 + ('1 seed: indicative only, the paper uses 5.' if n_seeds < 2 else '')),
        'checks': comparison}

    figures = []
    status = 'PROGRESS (incomplete)' if problems else 'complete'
    title = 'FetchPush: {} seed{}, {}'.format(n_seeds, '' if n_seeds == 1 else 's', status)
    figures += plot(aggregated, runs, paper, args.endpoint, out / 'fig1_fetchpush', False, title)
    figures += plot(aggregated, runs, paper, args.endpoint, out / 'fig1_vs_paper', True, title + ' vs paper')
    figures.append(plot_per_seed(runs, args.endpoint, out / 'per_seed.png'))
    figures += plot_styled(aggregated, runs, args.endpoint, out / 'fig_fetchpush_styled')
    summary['figures'] = figures

    fmt_m = lambda v: '—' if v is None else '{:.2f}M'.format(v / 1e6)
    rows = []
    for k in ORDER:
        if k not in m:
            continue
        ep = m[k]['endpoint_raw']
        ours = '—' if not ep else ('{:.3f} ± {:.3f}'.format(ep['mean'], ep['sd_ddof1']) if ep['n'] > 1
                                   else '{:.3f}'.format(ep['mean']))
        ci = '—' if not ep or not ep['ci95'] else '[{:.3f}, {:.3f}]'.format(*ep['ci95'])
        rows.append([LABELS[k], len(m[k]['seeds']), ours, ci,
                     '{:.3f} ± {:.3f}'.format(table[k]['mean'], table[k]['sd']),
                     fmt_m(m[k]['first_reach_0.5']), fmt_m(m[k]['paper_first_reach_0.5'])])
    header = ['Method', 'Seeds', 'Ours @1M (raw, mean ± SD)', 'Ours 95% CI', 'Paper Table 1',
              'Ours: first ≥0.5 (smoothed)', 'Paper: first ≥0.5']
    with open(out / 'table1.csv', 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    tex = ['\\begin{tabular}{lccc}', '\\toprule', 'Method & Seeds & Ours (1M) & Paper (1M) \\\\', '\\midrule']
    tex += ['{} & {} & {} & {} \\\\'.format(r[0], r[1], r[2].replace('±', '$\\pm$'), r[4].replace('±', '$\\pm$'))
            for r in rows]
    tex += ['\\bottomrule', '\\end{tabular}']
    (out / 'table1.tex').write_text('\n'.join(tex) + '\n')
    lines = ['# FetchPush report: {} ({})'.format(args.label, status), '',
             'Runs: ' + ', '.join('`{}`'.format(r) for r in args.run_root), '',
             '| ' + ' | '.join(header) + ' |', '|' + ' --- |' * len(header)]
    lines += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    lines += ['', '**Comparison with the paper** (reported only, not a gate; rule F6):']
    lines += ['- {} {}'.format('PASS' if ok else 'DIFF', name) for name, ok in comparison.items()]
    if problems:
        lines += ['', '**Incomplete:**'] + ['- ' + p for p in problems]
    lines += ['', '![fig1](fig1_fetchpush.png)', '', '![vs paper](fig1_vs_paper.png)', '', '![per seed](per_seed.png)']
    (out / 'table1.md').write_text('\n'.join(lines) + '\n')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    if args.wandb:
        import wandb
        project = os.environ.get('WANDB_PROJECT')
        if not project:
            raise SystemExit('Set WANDB_PROJECT (same project as the training runs) for --wandb')
        run = wandb.init(project=project, entity=os.environ.get('WANDB_ENTITY') or None, job_type='analysis',
                         name='report-' + args.label, config={'run_roots': args.run_root, 'config_sha256': shas})
        run.log({'fig1': wandb.Image(str(out / 'fig1_fetchpush.png')),
                 'fig1_vs_paper': wandb.Image(str(out / 'fig1_vs_paper.png')),
                 'per_seed': wandb.Image(str(out / 'per_seed.png')),
                 'table1': wandb.Table(columns=header, data=[[str(c) for c in r] for r in rows])})
        summary['wandb_url'] = run.url
        run.finish()
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\n'.join(lines[:len(rows) + 8 + len(comparison)]))
    print('\nwrote', out)


if __name__ == '__main__':
    main()
