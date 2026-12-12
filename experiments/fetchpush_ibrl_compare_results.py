"""E1 vs IBRL on Fetch tasks (roadmap/roadmap_ibrl_compare.md Part B §B5, roadmap_ibrl_compare_harder.md). Reads only.

  scripts/run_fetchpush_ibrl_compare.sh results [--teacher teachers/<name>.npz] [--seeds 0,1,2]
  (the wrapper fills --root, --out, --steps, --reference and --title from the teacher)

--reference exp3-medium adds the E1 reproduction check against Exp 3 (FetchPush, medium teacher, 500k);
other tasks/teachers use --reference none.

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
        ('IS', 'IBRL soft (T=0.2)', '#ff7f0e'),
        ('IHB', 'IBRL hard, E1 query budget', '#9467bd'),
        ('ISB', 'IBRL soft, E1 query budget', '#8c564b'),
        ('A0', 'Learner only (no teacher)', '#7f7f7f'),
        ('E1K10', 'E1, segment 10', '#17becf'),
        ('E1MX', 'E1, segment mix 1-10', '#1f77b4'),
        ('ISK10', 'IBRL soft, segment 10', '#bcbd22'),
        ('ISMX', 'IBRL soft, segment mix 1-10', '#e377c2')]
EXP3_PER_SEED = ROOT / 'assets/exp3/medium/per_seed.csv'
CHECK_KEYS = [('average', 'Average success', 1), ('steps50', 'Steps to 50% (k)', 1e3),
              ('steps90', 'Steps to 90% (k)', 1e3), ('nt90', 'N^T to 90% (k)', 1e3), ('nt_end', 'N^T total (k)', 1e3)]


def smooth(y):
    """trailing5 for plots; runs with fewer than 5 evaluations (smoke tests) have no trailing mean."""
    return trailing5(y) if len(y) >= 5 else np.full(len(y), np.nan)


def band(ax, x, ys, color, label):
    """Mean over seeds (rows) as a line, ± sample SD as a band (one seed: line only)."""
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mean = np.nanmean(ys, axis=0)
            ax.plot(x, mean, color=color, lw=2, label='{} (n={})'.format(label, len(ys)))
            if len(ys) > 1:
                sd = np.nanstd(ys, axis=0, ddof=1)
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15)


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
            'queries': get('exec/teacher_queries'), 'boot_queries': get('exec/teacher_boot_queries'),
            'budget_remaining': get('exec/teacher_budget_remaining'),
            'assisted': get('eval/assisted_success_rate'), 'assisted_teacher': get('eval/assisted_teacher_fraction')}


def budget_spent_at(extra):
    """First evaluation step with no teacher-query budget left (None: unbudgeted or never spent)."""
    spent = np.flatnonzero(extra['budget_remaining'] <= 0)
    return float(extra['grid'][spent[0]]) if len(spent) else None


def exp3_reference():
    rows = [r for r in csv.DictReader(EXP3_PER_SEED.open()) if r['arm'] == 'E1']
    out = {}
    for key, *_ in CHECK_KEYS:
        values = [float(r[key]) for r in rows]
        seed0 = next(float(r[key]) for r in rows if r['seed'] == '0')
        out[key] = {'seed0': seed0, 'mean': statistics.mean(values), 'sd': statistics.stdev(values)}
    return out


def fmt_ms(values, scale=1.0, digits=1):
    v = np.asarray(values, dtype=float) / scale
    if len(v) == 1:
        return '{:.{d}f}'.format(v[0], d=digits)
    return '{:.{d}f} ± {:.{d}f}'.format(v.mean(), v.std(ddof=1), d=digits)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', default=str(ROOT / 'assets/ibrl_compare/fetchpush'))
    parser.add_argument('--steps', type=int, default=500000)
    parser.add_argument('--seeds', default='0,1,2', help='Comma-separated; seeds with a missing/incomplete run are skipped')
    parser.add_argument('--reference', choices=('exp3-medium', 'none'), default='exp3-medium',
                        help='exp3-medium: E1 reproduction check against Exp 3 (FetchPush, medium teacher, 500k)')
    parser.add_argument('--title', default='FetchPush, medium teacher (54%)')
    parser.add_argument('--arms', help='Comma-separated arm codes to include (default: all found)')
    args = parser.parse_args()
    if args.arms:
        keep = [a.strip() for a in args.arms.split(',') if a.strip()]
        unknown = set(keep) - {a for a, *_ in ARMS}
        if unknown:
            parser.error('Unknown arms: {}'.format(sorted(unknown)))
        ARMS[:] = [row for row in ARMS if row[0] in keep]
    check = args.reference == 'exp3-medium' and args.steps == 500000
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]

    runs = {}  # arm -> seed -> dict
    for arm, label, color in ARMS:
        for seed in seeds:
            folder = root / '{}-s{}'.format(arm, seed)
            run = load_run(folder, args.steps) if folder.exists() else None
            if run is None:
                if folder.exists() or arm in ('E1', 'IH', 'IS'):
                    print('skip {} seed {} (missing or incomplete up to {} steps)'.format(arm, seed, args.steps))
                continue
            runs.setdefault(arm, {})[seed] = {'run': run, 'metrics': run_metrics(run, args.steps),
                                              'extra': extras(folder, args.steps)}
    used = sorted({s for per in runs.values() for s in per})
    md = ['# {}: E1 vs IBRL (seeds {})'.format(args.title, ', '.join(map(str, used))), '',
          'Run root: `{}`. Length: {:,} steps. Metrics as in Exp 3 (trailing-5 thresholds; unreached = censored '
          'at the run length / N^T_end). N^T = steps the teacher executed. Mean ± sample SD over seeds.'.format(
              root, args.steps), '']
    summary = {'root': str(root), 'title': args.title, 'steps': args.steps, 'seeds': used, 'arms': {}}

    if 'E1' in runs and check:
        ref = exp3_reference()
        e1 = runs['E1']
        md += ['## Reproduction check: E1 here vs Exp 3 E1 (medium teacher, 5 seeds)', '',
               'Pre-registered rule: each value within the Exp 3 mean ± 2 SD.', '',
               '| Metric | ' + ' | '.join('Here s{}'.format(s) for s in sorted(e1)) +
               ' | Here mean ± SD | Exp 3 mean ± SD | Exp 3 range (mean ± 2 SD) |',
               '|---|' + '---|' * len(e1) + '---|---|---|']
        checks = []
        for key, name, scale in CHECK_KEYS:
            r = ref[key]
            lo, hi = r['mean'] - 2 * r['sd'], r['mean'] + 2 * r['sd']
            digits = 3 if scale == 1 else 1
            cells = []
            for s in sorted(e1):
                v = e1[s]['metrics'][key]
                ok = lo <= v <= hi
                checks.append(ok)
                cells.append(('{:.{d}f}' if ok else '**{:.{d}f}**').format(v / scale, d=digits))
            vals = [e1[s]['metrics'][key] for s in sorted(e1)]
            md.append('| {} | {} | {} | {:.{d}f} ± {:.{d}f} | {:.{d}f}–{:.{d}f} |'.format(
                name, ' | '.join(cells), fmt_ms(vals, scale, digits), r['mean'] / scale, r['sd'] / scale,
                lo / scale, hi / scale, d=digits))
        md += ['', 'Bold = outside the Exp 3 mean ± 2 SD. {}/{} values inside.'.format(sum(checks), len(checks)), '']
        summary['reproduction'] = {'inside': int(sum(checks)), 'total': len(checks), 'reference': ref}

    md += ['## E1 vs IBRL', '',
           '| Arm | n | Average | Last 5 | Steps to 50% (k) | Steps to 90% (k) | Reached 90% | N^T to 90% (k) | '
           'N^T total (k) | Teacher share | Teacher queries (k) | TD-target teacher answers (M) | '
           'TD target picks teacher | Budget spent at (k steps) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for arm, label, color in ARMS:
        if arm not in runs:
            continue
        per = runs[arm]
        col = lambda k: [per[s]['metrics'][k] for s in sorted(per)]
        last = lambda k: [per[s]['extra'][k][-1] if np.isfinite(per[s]['extra'][k]).any() else 0.0 for s in sorted(per)]
        bf = [per[s]['extra']['boot_total'][-1] for s in sorted(per) if np.isfinite(per[s]['extra']['boot_total']).any()]
        spent = [budget_spent_at(per[s]['extra']) for s in sorted(per)]
        budgeted = any(np.isfinite(per[s]['extra']['budget_remaining']).any() for s in sorted(per))
        spent_cell = ('-' if not budgeted else
                      ', '.join('never' if x is None else '{:.0f}'.format(x / 1e3) for x in spent))
        md.append('| {} | {} | {} | {} | {} | {} | {}/{} | {} | {} | {} | {} | {} | {} | {} |'.format(
            label, len(per), fmt_ms(col('average'), 1, 3), fmt_ms(col('last5'), 1, 3), fmt_ms(col('steps50'), 1e3, 0),
            fmt_ms(col('steps90'), 1e3, 0), sum(col('reached90')), len(per), fmt_ms(col('nt90'), 1e3, 1),
            fmt_ms(col('nt_end'), 1e3, 1), fmt_ms(np.array(col('teacher_fraction')) * 100, 1, 1) + '%',
            fmt_ms(last('queries'), 1e3, 1), fmt_ms(last('boot_queries'), 1e6, 2),
            '-' if not bf else fmt_ms(np.array(bf) * 100, 1, 1) + '%', spent_cell))
        summary['arms'][arm] = {'per_seed': {s: per[s]['metrics'] for s in sorted(per)},
                                'teacher_queries': last('queries'), 'teacher_answers_td_target': last('boot_queries'),
                                'budget_spent_at': spent if budgeted else None}
    md += ['', 'Teacher queries = `exec/teacher_queries`: acting queries for E1/IH/IS (E1 asks only when the '
           'teacher executes); for the budgeted arms (IHB/ISB) every paid answer, acting and TD target, each '
           '(state, goal) paid once. TD-target teacher answers: per sampled batch row for IH/IS (not deduplicated), '
           'paid answers for IHB/ISB.']
    if 'E1' in runs:
        md += ['', '### Paired by seed (E1 − IBRL)', '',
               '| Comparison | seeds | Steps to 90% (k), per seed | E1 faster in | N^T to 90% (k), per seed | E1 uses less teacher in |',
               '|---|---|---|---|---|---|']
        for arm, label, _ in ARMS[1:]:
            if arm not in runs:
                continue
            common = sorted(set(runs['E1']) & set(runs[arm]))
            d90 = [(runs['E1'][s]['metrics']['steps90'] - runs[arm][s]['metrics']['steps90']) / 1e3 for s in common]
            dnt = [(runs['E1'][s]['metrics']['nt90'] - runs[arm][s]['metrics']['nt90']) / 1e3 for s in common]
            md.append('| E1 − {} | {} | {} | {}/{} | {} | {}/{} |'.format(
                label, len(common), ', '.join('{:+.0f}'.format(x) for x in d90), sum(x < 0 for x in d90), len(common),
                ', '.join('{:+.1f}'.format(x) for x in dnt), sum(x < 0 for x in dnt), len(common)))
    pairs = [(b, v) for b, v in (('E1', 'E1K10'), ('E1', 'E1MX'), ('E1K10', 'E1MX'),
                                 ('IS', 'ISK10'), ('IS', 'ISMX'), ('ISK10', 'ISMX')) if b in runs and v in runs]
    if pairs:
        name = {a: l for a, l, _ in ARMS}
        md += ['', '### C4: segment length within the same rule (variant − base, paired by seed)', '',
               '| Variant − base | seeds | Steps to 90% (k), per seed | Variant faster in | Average, per seed | '
               'Last 5, per seed | N^T to 90% (k), per seed |', '|---|---|---|---|---|---|---|']
        for b, v in pairs:
            common = sorted(set(runs[b]) & set(runs[v]))
            d = lambda k, sc=1.0: [(runs[v][x]['metrics'][k] - runs[b][x]['metrics'][k]) / sc for x in common]
            d90 = d('steps90', 1e3)
            md.append('| {} − {} | {} | {} | {}/{} | {} | {} | {} |'.format(
                name[v], name[b], len(common), ', '.join('{:+.0f}'.format(x) for x in d90),
                sum(x < 0 for x in d90), len(common), ', '.join('{:+.3f}'.format(x) for x in d('average')),
                ', '.join('{:+.3f}'.format(x) for x in d('last5')),
                ', '.join('{:+.1f}'.format(x) for x in d('nt90', 1e3))))
    assisted_arms = [a for a, *_ in ARMS if a in runs and all(np.isfinite(runs[a][s]['extra']['assisted']).any()
                                                              for s in runs[a])]
    if assisted_arms:
        md += ['', '## Student + teacher evaluation (fairness check D1)', '',
               'Same 25 resets as the learner-only evaluation; at every step the arm\'s own online critic (min twin) '
               'picks the student or the teacher action, whichever has the larger Q. Training is unchanged. '
               'Thresholds on the trailing-5 curve, censored at the run length.', '',
               '| Arm | n | Learner only: average | Student + teacher: average | Student + teacher: steps to 90% (k) | '
               'Student + teacher: last 5 | Teacher share in this evaluation, last 5 |', '|---|---|---|---|---|---|---|']
        summary['assisted'] = {}
        for arm, label, _ in ARMS:
            if arm not in assisted_arms:
                continue
            per = runs[arm]
            avg, s90, last5, share = [], [], [], []
            for s in sorted(per):
                e = per[s]['extra']
                y = np.nan_to_num(e['assisted'], nan=0.0)
                avg.append(float(np.mean(y)))
                t = trailing5(y)[:len(y)] if len(y) >= 5 else np.full(len(y), np.nan)
                hit = np.flatnonzero(t >= 0.9)
                s90.append(float(e['grid'][hit[0]]) if len(hit) else float(args.steps))
                last5.append(float(np.mean(y[-5:])))
                share.append(float(np.nanmean(e['assisted_teacher'][-5:])))
            md.append('| {} | {} | {} | {} | {} | {} | {} |'.format(
                label, len(per), fmt_ms([per[s]['metrics']['average'] for s in sorted(per)], 1, 3), fmt_ms(avg, 1, 3),
                fmt_ms(s90, 1e3, 0), fmt_ms(last5, 1, 3), fmt_ms(np.array(share) * 100, 1, 1) + '%'))
            summary['assisted'][arm] = {'average': avg, 'steps90': s90, 'last5': last5, 'teacher_share_last5': share}
        md += ['', '![student + teacher](fig_assisted.png)']
    md += ['', 'Exp 3 seed SD of steps to 90% is about 8k.', '', '![curves](fig_compare.png)', '']
    (out / 'summary.md').write_text('\n'.join(md))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float) + '\n')

    fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
    for arm, label, color in ARMS:
        if arm not in runs:
            continue
        per = runs[arm]
        grid = per[sorted(per)[0]]['run']['grid'] / 1e3
        ys = np.array([smooth(per[s]['run']['y']) for s in sorted(per)])
        mean = np.nanmean(ys, axis=0)
        ax[0].plot(grid, mean, color=color, lw=2, label='{} (n={})'.format(label, len(per)))
        if len(per) > 1:
            sd = np.nanstd(ys, axis=0, ddof=1)
            ax[0].fill_between(grid, mean - sd, mean + sd, color=color, alpha=0.15)
        # Success vs N^T: at each evaluation step, mean N^T over seeds (x) and mean ± SD success (y).
        nts = np.array([per[s]['run']['nt'] for s in sorted(per)]) / 1e3
        band(ax[1], np.nanmean(nts, axis=0), ys, color, label)
        egrid = per[sorted(per)[0]]['extra']['grid'] / 1e3
        band(ax[2], egrid, np.array([per[s]['extra']['teacher_fraction'] for s in sorted(per)]), color, label)
        boots = np.array([per[s]['extra']['boot_window'] for s in sorted(per)])
        if np.isfinite(boots).any():
            band(ax[3], egrid, boots, color, label)
    if check:
        ref = exp3_reference()
        for key, y in (('steps50', 0.5), ('steps90', 0.9)):
            ax[0].errorbar(ref[key]['mean'] / 1e3, y, xerr=2 * ref[key]['sd'] / 1e3, fmt='kD', ms=5, capsize=4,
                           label='Exp 3 E1 (5 seeds): steps to 50% / 90%, mean ± 2 SD' if y == 0.5 else None)
        ax[1].errorbar(ref['nt90']['mean'] / 1e3, 0.9, xerr=2 * ref['nt90']['sd'] / 1e3, fmt='kD', ms=5, capsize=4,
                       label='Exp 3 E1: N^T to 90%, mean ± 2 SD')
    ax[0].set(xlabel='Training steps (k)', ylabel='Learner-only success (trailing-5)', ylim=(-0.02, 1.02),
              title='Success vs training steps (mean ± SD over seeds)')
    ax[1].set(xlabel='Teacher-executed steps N^T (k)', ylabel='Success (trailing-5)', ylim=(-0.02, 1.02),
              title='Success vs teacher budget (mean ± SD over seeds)')
    ax[2].set(xlabel='Training steps (k)', ylabel='Fraction of steps the teacher executed', ylim=(-0.02, 1.02),
              title='Teacher execution fraction (mean ± SD)')
    ax[3].set(xlabel='Training steps (k)', ylabel='Fraction of TD targets using the teacher action',
              ylim=(-0.02, 1.02), title='IBRL bootstrap: TD target picks teacher (mean ± SD)')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(args.title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / 'fig_compare.png', dpi=130)
    if assisted_arms:
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
        for arm, label, color in ARMS:
            if arm not in assisted_arms:
                continue
            per = runs[arm]
            grid = per[sorted(per)[0]]['extra']['grid'] / 1e3
            for y_key, a, style in (('assisted', ax[0], '-'),):
                ys = np.array([smooth(np.nan_to_num(per[s]['extra'][y_key], nan=0.0)) for s in sorted(per)])
                mean = np.nanmean(ys, axis=0)
                a.plot(grid, mean, color=color, lw=2, ls=style, label='{}: student + teacher'.format(label))
                if len(per) > 1:
                    sd = np.nanstd(ys, axis=0, ddof=1)
                    a.fill_between(grid, mean - sd, mean + sd, color=color, alpha=0.15)
            ys = np.array([smooth(per[s]['run']['y']) for s in sorted(per)])
            ax[0].plot(per[sorted(per)[0]]['run']['grid'] / 1e3, np.nanmean(ys, axis=0), color=color, lw=1.2,
                       ls='--', label='{}: learner only'.format(label))
            band(ax[1], grid, np.array([per[s]['extra']['assisted_teacher'] for s in sorted(per)]), color, label)
        ax[0].set(xlabel='Training steps (k)', ylabel='Success (trailing-5)', ylim=(-0.02, 1.02),
                  title='Student + teacher (solid) vs learner only (dashed), mean ± SD')
        ax[1].set(xlabel='Training steps (k)', ylabel='Fraction of evaluation steps', ylim=(-0.02, 1.02),
                  title='Teacher share in the student + teacher evaluation (mean ± SD)')
        for a in ax:
            a.grid(alpha=0.3)
            a.legend(fontsize=8)
        fig.suptitle(args.title + ': student + teacher evaluation', fontsize=12)
        fig.tight_layout()
        fig.savefig(out / 'fig_assisted.png', dpi=130)
    print('\n'.join(md))
    print('wrote', out / 'summary.md', out / 'summary.json', out / 'fig_compare.png')


if __name__ == '__main__':
    main()
