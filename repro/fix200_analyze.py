"""roadmap_fix200 S7: compare our FetchPush curves with the SPReD paper (Fig. 1 / Table 1).

    python -m repro.fix200_analyze --run-root artifacts/fix200/pilot-paperloop-gpu0-01 --label pilot
    python -m repro.fix200_analyze --run-root artifacts/s4/formal/fix200-serial-paperloop-v1 --label formal

Reads every <method>-seed<seed>/metrics.jsonl under the run roots (several roots allowed,
e.g. formal runs split over two GPUs). Per seed: trailing 5-point moving average with
min_periods 5 (configs statistics block); across seeds: mean and SD (ddof 1; 0 for one
seed). Writes <out>/<label>-fetchpush-vs-paper.png, <label>-summary.json and
<label>-summary.md, and evaluates:
  * formal (>=2 seeds per method): acceptance A1-A3 of docs/fix200_acceptance.md;
  * pilot (1 seed): the S4 diagnostic rule (RLPD first reaches 0.9 no earlier than 0.3M).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LABELS = {'sprede': 'SPReD-E', 'rlpd': 'RLPD', 'qfilter': 'Q-filter', 'td3': 'TD3', 'awac_r': 'AWAC-r'}
COLOURS = {'sprede': 'brown', 'rlpd': 'green', 'qfilter': 'blue', 'td3': 'black', 'awac_r': 'pink'}
ORDER = ('sprede', 'rlpd', 'qfilter', 'td3', 'awac_r')


def load_runs(roots):
    runs = defaultdict(dict)
    for root in roots:
        for metrics in sorted(Path(root).glob('*-seed*/metrics.jsonl')):
            method, seed = metrics.parent.name.rsplit('-seed', 1)
            curve = {}
            for line in metrics.read_text().splitlines():
                row = json.loads(line)
                if 'eval/success_rate' in row:
                    curve[int(row['train_env_steps'])] = float(row['eval/success_rate'])
            if curve:
                runs[method][int(seed)] = curve
    return runs


def trailing(values, points=5):
    out = np.full(len(values), np.nan)
    for i in range(points - 1, len(values)):
        out[i] = np.mean(values[i - points + 1:i + 1])
    return out


def aggregate(curves):
    steps = sorted(set.intersection(*[set(c) for c in curves.values()]))
    smooth = np.array([trailing(np.array([c[s] for s in steps])) for c in curves.values()])
    mean = smooth.mean(0)
    sd = smooth.std(0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
    return np.array(steps), mean, sd


def first_reach(steps, values, level):
    hit = np.where(values >= level)[0]
    return int(steps[hit[0]]) if len(hit) else None


def paper_curves(path):
    curves = defaultdict(list)
    with open(path) as stream:
        for row in csv.DictReader(stream):
            curves[row['method']].append((int(row['env_steps']), float(row['mean_success'])))
    return {m: (np.array([s for s, _ in v]), np.array([y for _, y in v])) for m, v in curves.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-root', action='append', required=True)
    parser.add_argument('--label', default='pilot')
    parser.add_argument('--out', default='artifacts/fix200')
    parser.add_argument('--endpoint', type=int, default=1000000)
    args = parser.parse_args()
    table = json.loads(Path('docs/paper_table1_fetchpush.json').read_text())['methods']
    paper = paper_curves('docs/paper_fig1_fetchpush.csv')
    runs = load_runs(args.run_root)
    if not runs:
        raise SystemExit('No metrics.jsonl with eval/success_rate under ' + ', '.join(args.run_root))
    summary = {'run_roots': args.run_root, 'label': args.label, 'methods': {}}
    aggregated = {}
    for method in ORDER:
        if method not in runs:
            continue
        steps, mean, sd = aggregate(runs[method])
        aggregated[method] = (steps, mean, sd)
        at_end = np.where(steps == args.endpoint)[0]
        paper_steps, paper_mean = paper[method]
        summary['methods'][method] = {
            'seeds': sorted(runs[method]), 'last_step': int(steps[-1]),
            'endpoint_mean': float(mean[at_end[0]]) if len(at_end) else None,
            'endpoint_sd': float(sd[at_end[0]]) if len(at_end) else None,
            'endpoint_raw_mean': float(np.mean([c[args.endpoint] for c in runs[method].values()
                                                if args.endpoint in c])) if len(at_end) else None,
            'first_reach_0.5': first_reach(steps, mean, 0.5), 'first_reach_0.9': first_reach(steps, mean, 0.9),
            'paper_table1': table[method], 'paper_first_reach_0.5': first_reach(paper_steps, paper_mean, 0.5)}

    seeds = min(len(v['seeds']) for v in summary['methods'].values())
    m = summary['methods']
    checks = {}
    if seeds >= 2 and set(ORDER) <= set(m) and all(m[k]['endpoint_mean'] is not None for k in ORDER):
        e = {k: m[k]['endpoint_mean'] for k in ORDER}
        for k in ORDER:
            tolerance = max(2 * table[k]['sd'], 0.10)
            checks['A1_' + k] = abs(e[k] - table[k]['mean']) <= tolerance
        checks['A2_sprede_ge_rlpd_minus_0.05'] = e['sprede'] >= e['rlpd'] - 0.05
        checks['A2_rlpd_gt_qfilter'] = e['rlpd'] > e['qfilter']
        checks['A2_qfilter_gt_td3'] = e['qfilter'] > e['td3']
        checks['A2_qfilter_gt_awac_r'] = e['qfilter'] > e['awac_r']
        s, r = m['sprede']['first_reach_0.5'], m['rlpd']['first_reach_0.5']
        checks['A3_sprede_0.5_in_0.30M_0.55M'] = s is not None and 300000 <= s <= 550000
        checks['A3_rlpd_0.5_in_0.45M_0.85M'] = r is not None and 450000 <= r <= 850000
        checks['A3_rlpd_after_sprede'] = s is not None and r is not None and r > s
        summary['acceptance'] = {'kind': 'formal A1-A3 (docs/fix200_acceptance.md)', 'checks': checks,
                                 'status': 'PASS' if all(checks.values()) else 'FAIL'}
    elif 'rlpd' in m:
        reach = m['rlpd']['first_reach_0.9']
        complete = m['rlpd']['last_step'] >= args.endpoint
        ok = (reach is None or reach >= 300000)
        summary['acceptance'] = {
            'kind': 'S4 pilot diagnostic: RLPD first reaches 0.9 (smoothed) no earlier than 0.3M',
            'rlpd_first_reach_0.9': reach, 'rlpd_last_step': m['rlpd']['last_step'],
            'status': ('PASS' if ok else 'FAIL') if complete or not ok else 'PENDING (RLPD not finished)',
            'next': 'S6 if PASS; S5 branch A if RLPD too early; S5 branch B if RLPD never learns by 1M'}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for method, (steps, mean, sd) in aggregated.items():
        n = len(runs[method])
        ax.plot(steps / 1e6, mean, color=COLOURS[method], lw=1.8, label='{} (ours, n={})'.format(LABELS[method], n))
        if n > 1:
            ax.fill_between(steps / 1e6, mean - sd, mean + sd, color=COLOURS[method], alpha=0.15, lw=0)
        ps, pm = paper[method]
        ax.plot(ps / 1e6, pm, color=COLOURS[method], lw=1.2, ls='--', alpha=0.9)
    ax.axhline(0.20, color='grey', ls=':', lw=1)
    ax.plot([], [], color='grey', ls='--', label='paper Fig. 1 (digitised mean)')
    ax.plot([], [], color='grey', ls=':', label='demo success 0.20')
    ax.set(xlim=(0, args.endpoint / 1e6), ylim=(-0.02, 1.02), xlabel='Env steps (1e6)', ylabel='Success rate',
           title='FetchPush: ours ({}) vs SPReD paper'.format(args.label))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='upper left', ncol=2)
    fig.tight_layout()
    png = out / '{}-fetchpush-vs-paper.png'.format(args.label)
    fig.savefig(png, dpi=150)
    summary['figure'] = str(png)
    (out / '{}-summary.json'.format(args.label)).write_text(json.dumps(summary, indent=2) + '\n')

    lines = ['# FetchPush vs SPReD paper: {}'.format(args.label), '',
             'Runs: ' + ', '.join('`{}`'.format(r) for r in args.run_root), '',
             '| Method | Seeds | Ours @1M (smoothed mean ± SD) | Paper Table 1 | Ours: first ≥0.5 | Paper: first ≥0.5 |',
             '| --- | --- | --- | --- | --- | --- |']
    fmt = lambda v: '—' if v is None else '{:.2f}M'.format(v / 1e6)
    for k, v in m.items():
        ours = '—' if v['endpoint_mean'] is None else '{:.3f} ± {:.3f}'.format(v['endpoint_mean'], v['endpoint_sd'])
        lines.append('| {} | {} | {} | {:.3f} ± {:.3f} | {} | {} |'.format(
            LABELS[k], len(v['seeds']), ours, v['paper_table1']['mean'], v['paper_table1']['sd'],
            fmt(v['first_reach_0.5']), fmt(v['paper_first_reach_0.5'])))
    if 'acceptance' in summary:
        a = summary['acceptance']
        lines += ['', '**{}: {}**'.format(a['kind'], a['status'])]
        for name, ok in a.get('checks', {}).items():
            lines.append('- {} {}'.format('PASS' if ok else 'FAIL', name))
        if 'next' in a:
            lines.append('- next: ' + a['next'])
    lines += ['', '![curves]({})'.format(png.name)]
    (out / '{}-summary.md'.format(args.label)).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
