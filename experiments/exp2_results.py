"""Experiment 2 tables and figure from finished runs. Reads only; no GPU.

  python experiments/exp2_results.py [--root artifacts] [--out assets/exp2]
  python experiments/exp2_results.py --teacher weak     # weak teacher, writes assets/exp2_weak

Writes summary.md, per_seed.csv, curves.csv, fig_exp2.png (one panel per question)
and fig_exp2_overview.png (all arms, means only),
each figure also as vector PDF. Same look as assets/fix300/fig_fetchpush_styled.png. Only runs that reached
1M steps count; arms that have not been run yet are listed as missing.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STEPS = np.arange(5000, 1000001, 5000)
INK, MUTED = '#1A1A1A', '#898781'
TEACHER_SUCCESS = {'medium': .54, 'weak': .18}  # teachers/*.npz, 100 episodes each
TEACHER = 'medium'  # set by --teacher
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'pdf.fonttype': 42, 'axes.linewidth': 1})
# name: (label, plan section, colour, line style)
ARMS = {
    'learner': ('Learner only', 'Exp 2: RL reference', MUTED, '-'),
    'rand30': ('Random 30%', 'Exp 2: random mixing', '#a9cbf3', '-'),
    'rand40': ('Random 40%', 'Exp 2: random mixing', '#6fa4e8', '-'),
    'rand50': ('Random 50%', 'extra (not in the plan)', '#2a78d6', '-'),
    'rand60': ('Random 60%', 'extra: higher teacher share', '#1b56a3', '-'),
    'rand70': ('Random 70%', 'extra: higher teacher share', '#0d2f5e', '-'),
    'hard': ('Q-filter (hard)', 'Exp 2: execution-only method', '#eb6834', '-'),
    'soft': ('Q-filter (soft, T=0.2)', 'Exp 3b: fixed-temperature control', '#1baf7a', '-'),
    'yoked': ("Random, hard's schedule", 'Exp 2: random mixing matched to hard over time', '#2a78d6', '--'),
    'bc': ('Live Q-filter BC', 'Exp 2: live-expert Q-filtered BC', '#4a3aa7', '-'),
    'hardbc': ('Q-filter (hard) + live BC', 'Exp 2: execution plus imitation', INK, '-'),
}
PAIRS = [
    ('Does teacher execution help?', 'rand50', 'learner'),
    ('More teacher execution: 60% vs 50%', 'rand60', 'rand50'),
    ('More teacher execution: 70% vs 50%', 'rand70', 'rand50'),
    ('Does Q choose better than chance (soft)?', 'soft', 'rand40'),
    ('Does Q choose better than chance (hard, same fraction over time)?', 'hard', 'yoked'),
    ('Hard vs Random 30% (reference only: hard uses the teacher less early on)', 'hard', 'rand30'),
    ('Plan question 2: Q for execution vs Q for imitation', 'hard', 'bc'),
    ('Does adding imitation help hard execution?', 'hardbc', 'hard'),
    ('Does adding hard execution help imitation?', 'hardbc', 'bc'),
]
PANELS = [('Does teacher execution help?', ['learner', 'rand30', 'rand40', 'rand50', 'rand60', 'rand70']),
          ('Does Q choose better than chance?', ['rand40', 'soft', 'yoked', 'hard']),
          ('Q for execution or for imitation?', ['learner', 'hard', 'bc', 'hardbc'])]
# Weak teacher (teachers/weak.npz): a subset of arms; Learner only is shared (it never uses a teacher).
WEAK_ARMS = ['learner', 'rand30', 'rand40', 'rand50', 'rand60', 'rand70', 'hard', 'soft']
WEAK_PAIRS = [('Does teacher execution help?', 'rand50', 'learner'),
              ('More teacher execution: 70% vs 30%', 'rand70', 'rand30'),
              ('Hard vs Random 30%', 'hard', 'rand30'),
              ('Soft vs Random 40%', 'soft', 'rand40'),
              ('Soft vs hard', 'soft', 'hard')]
WEAK_PANELS = [('Does teacher execution help?', ['learner', 'rand30', 'rand40', 'rand50', 'rand60', 'rand70']),
               ('Does Q choose better than chance?', ['rand30', 'rand40', 'soft', 'hard'])]

def folder_name(arm, seed):
    weak = TEACHER == 'weak' and arm != 'learner'
    return 's1-{}{}-{}'.format('weak-' if weak else '', arm, seed)


def smooth(curve):
    """Trailing 5-point mean, as in the fix300 report; the first four points are undefined."""
    return np.concatenate([np.full(4, np.nan), np.convolve(curve, np.ones(5) / 5, 'valid')])


def load(folder):
    """None unless the run finished all evaluations."""
    path, success, teacher, queries = folder / 'metrics.jsonl', {}, {}, 0
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue  # A run that is still writing.
        step = row['train_env_steps']
        if row.get('eval/success_rate') is not None:
            success[step] = row['eval/success_rate']
        if row.get('exec/teacher_fraction') is not None:
            teacher[step] = row['exec/teacher_fraction']
        queries = row.get('exec/teacher_queries', queries)
    if any(int(s) not in success for s in STEPS):
        return None
    curve = np.asarray([success[int(s)] for s in STEPS])
    def reach(level):
        hit = np.flatnonzero(np.nan_to_num(smooth(curve)) >= level - 1e-9)
        return int(STEPS[hit[0]] // 1000) if len(hit) else None
    share = lambda limit: float(np.mean([v for s, v in teacher.items() if s <= limit])) if teacher else 0.
    return {'curve': curve, 'average': float(curve.mean()), 'final': float(curve[-1]),
            'last5': float(curve[-5:].mean()), 'reach50_k': reach(.5), 'reach90_k': reach(.9),
            'teacher_first_100k': share(100000), 'teacher_all': share(1000000), 'queries': int(queries)}


def spread(values, form='{:.3f}'):
    sd = np.std(values, ddof=1) if len(values) > 1 else float('nan')
    return (form + ' ± ' + form).format(np.mean(values), sd)


def spread_steps(values):
    hits = [v for v in values if v is not None]
    if not hits:
        return 'never'
    text = spread(hits, '{:.0f}') + 'k' if len(hits) > 1 else '{}k'.format(hits[0])
    return text if len(hits) == len(values) else text + ' ({} of {} seeds)'.format(len(hits), len(values))


def finish(axis):
    level = TEACHER_SUCCESS[TEACHER]
    axis.axhline(level, color='#555555', ls=':', lw=1.3, zorder=1, label='Teacher ({:.0%})'.format(level))
    axis.set(xlim=(0, 1), ylim=(-.03, 1.05), xlabel='Environment training interactions (millions)')
    axis.grid(alpha=.25)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)


def save(figure, stem):
    for suffix in ('.png', '.pdf'):
        figure.savefig(str(stem) + suffix, dpi=300, bbox_inches='tight')


def overview(data, done, out):
    figure, axis = plt.subplots(figsize=(10.5, 5.2))
    means = {arm: np.mean([smooth(r['curve']) for r in data[arm].values()], axis=0) for arm in done}
    for arm in sorted(done, key=lambda a: -np.nanmean(means[a])):
        label, _, colour, style = ARMS[arm]
        axis.plot(STEPS / 1e6, means[arm], color=colour, ls=style, lw=2.3, label=label)
    reference = Path('assets/fix300/curves_mean_sd.csv')
    if reference.exists() and TEACHER == 'medium':
        with reference.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r['method'] == 'qfilter' and r['smoothed_mean']]
        axis.plot([int(r['env_steps']) / 1e6 for r in rows], [float(r['smoothed_mean']) for r in rows],
                  color='#555555', ls='-.', lw=1.8, label='Reference: Q-filter on fixed demos\n(20% demos, no live teacher)')
    finish(axis)
    axis.set_ylabel('Success rate (learner only)')
    axis.set_title('Experiment 2 | FetchPush | ' + TEACHER.capitalize() + ' teacher | Mean over seeds | Trailing 5 evaluations', fontsize=12)
    axis.legend(title='Highest average success first', loc='center left', bbox_to_anchor=(1.01, .5), frameon=False, fontsize=9)
    save(figure, out / 'fig_exp2_overview')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='artifacts')
    parser.add_argument('--out')
    parser.add_argument('--teacher', choices=sorted(TEACHER_SUCCESS), default='medium')
    args = parser.parse_args()
    global TEACHER, PAIRS, PANELS
    TEACHER = args.teacher
    arms = list(ARMS)
    if TEACHER == 'weak':
        arms, PAIRS, PANELS = WEAK_ARMS, WEAK_PAIRS, WEAK_PANELS
    out = Path(args.out or ('assets/exp2' if TEACHER == 'medium' else 'assets/exp2_' + TEACHER))
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for arm in arms:
        loaded = {seed: load(Path(args.root) / folder_name(arm, seed)) for seed in range(5)}
        data[arm] = {seed: run for seed, run in loaded.items() if run}
    done = [arm for arm in arms if data[arm]]
    if not done:
        raise SystemExit('No finished runs under ' + args.root)

    text = ['# Experiment 2 results (generated by experiments/exp2_results.py)', '',
            'Teacher: teachers/{}.npz ({:.0%}). '.format(TEACHER, TEACHER_SUCCESS[TEACHER]) +
            'FetchPush-v2, 1M steps, learner-only evaluation (25 episodes every 5k steps). Mean ± sample SD over seeds.',
            'Average = mean success over the whole curve. Steps to 50% / 90% use the trailing 5-point mean.', '',
            '| Arm | Part of the plan | Seeds | Average success | Steps to 50% | Steps to 90% | Success @1M | Teacher share 0-100k / all |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for arm in done:
        runs = list(data[arm].values())
        text.append('| {} | {} | {} | {} | {} | {} | {} | {:.0%} / {:.0%} |'.format(
            ARMS[arm][0], ARMS[arm][1], len(runs), spread([r['average'] for r in runs]),
            spread_steps([r['reach50_k'] for r in runs]), spread_steps([r['reach90_k'] for r in runs]),
            spread([r['final'] for r in runs]), np.mean([r['teacher_first_100k'] for r in runs]),
            np.mean([r['teacher_all'] for r in runs])))
    text += ['', '## Paired comparisons (same seed)', '',
             'Average = whole curve. End = mean of the last five evaluations.', '',
             '| Question | Difference | Average | Seeds better | End | Seeds better |', '| --- | --- | --- | --- | --- | --- |']
    for question, a, b in PAIRS:
        seeds = sorted(set(data[a]) & set(data[b]))
        if seeds:
            cells = []
            for key in ('average', 'last5'):
                d = [data[a][s][key] - data[b][s][key] for s in seeds]
                cells += [spread(d, '{:+.3f}').replace('± +', '± '), '{} of {}'.format(sum(x > 1e-9 for x in d), len(d))]
            text.append('| {} | {} − {} | {} |'.format(question, ARMS[a][0], ARMS[b][0], ' | '.join(cells)))
    missing = ['{} ({}/5)'.format(ARMS[a][0], len(data[a])) for a in arms if len(data[a]) < 5]
    text += ['', 'Incomplete arms: ' + (', '.join(missing) if missing else 'none') + '.', '', '![curves](fig_exp2.png)', '', '![overview](fig_exp2_overview.png)']
    (out / 'summary.md').write_text('\n'.join(text) + '\n', encoding='utf-8')

    with (out / 'per_seed.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        keys = ['average', 'reach50_k', 'reach90_k', 'last5', 'final', 'teacher_first_100k', 'teacher_all', 'queries']
        writer.writerow(['arm', 'seed'] + keys)
        for arm in done:
            for seed, run in data[arm].items():
                writer.writerow([arm, seed] + [run[k] for k in keys])
    with (out / 'curves.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['arm', 'seed', 'env_steps', 'success_rate'])
        for arm in done:
            for seed, run in data[arm].items():
                writer.writerows([arm, seed, int(s), v] for s, v in zip(STEPS, run['curve']))

    panels = [(t, [a for a in arms if a in done]) for t, arms in PANELS]
    panels = [p for p in panels if len(p[1]) > 1] or [('Finished arms', done)]
    figure, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.6), sharey=True, squeeze=False)
    for index, (axis, (title, arms)) in enumerate(zip(axes[0], panels)):
        for arm in arms:
            label, _, colour, style = ARMS[arm]
            curves = np.asarray([smooth(r['curve']) for r in data[arm].values()])[:, 4:]
            x, mean = STEPS[4:] / 1e6, curves.mean(0)
            if len(curves) > 1:
                sd = curves.std(0, ddof=1)
                axis.fill_between(x, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=colour, alpha=.18, lw=0)
            axis.plot(x, mean, color=colour, ls=style, lw=2.3, label='{} (n={})'.format(label, len(curves)))
        finish(axis)
        axis.set_title('({}) {}'.format('abc'[index], title), fontsize=12)
        axis.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2, frameon=False, fontsize=9)
    axes[0][0].set_ylabel('Success rate (learner only)')
    figure.suptitle('Experiment 2 | FetchPush | ' + TEACHER.capitalize() + ' teacher | Mean ± sample SD | Trailing 5 evaluations per seed', fontsize=13, y=.99)
    figure.subplots_adjust(wspace=.14, top=.86)
    save(figure, out / 'fig_exp2')
    overview(data, done, out)
    print('\n'.join(text))
    print('saved ' + str(out))


if __name__ == '__main__':
    main()
