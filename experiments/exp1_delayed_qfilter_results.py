"""Aggregate Experiment 1 (delayed Q-filter) results, plots, and W&B summary."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import wandb

ROOT = Path(os.environ['SPRED_REPO_ROOT'])
sys.path.insert(0, str(ROOT))

ARM_SPECS = (
    ('no_bc', 'No BC (λ_BC = 0, demo critic)', None, '#7f7f7f', 'qfilter-no_bc'),
    ('100k', 'Q-filter open @ 100k', 100000, '#1f77b4', 'qfilter-open100k'),
    ('200k', 'Q-filter open @ 200k', 200000, '#ff7f0e', 'qfilter-open200k'),
    ('300k', 'Q-filter open @ 300k', 300000, '#2ca02c', 'qfilter-open300k'),
    ('500k', 'Q-filter open @ 500k', 500000, '#d62728', 'qfilter-open500k'),
    ('always_bc', 'Always BC (0–1M, no Q-filter)', None, '#9467bd', 'qfilter-always_bc'),
)
T_CRIT_95 = {2: 12.706205, 3: 4.302653, 4: 3.182446, 5: 2.776445}


def load_eval_curve(directory, steps):
    groups = {}
    for line in (directory / 'evaluation.jsonl').read_text().splitlines():
        record = json.loads(line)
        groups.setdefault(record['train_env_steps'], []).append(record)
    assert sorted(groups) == list(steps) and all(len(v) == 25 for v in groups.values()), str(directory)
    return np.asarray([float(np.mean([v['success'] for v in groups[s]])) for s in steps], dtype=np.float64)


def load_diagnostics(directory):
    rows = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text().splitlines()]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', default=str(Path(os.environ['SPRED_OUTPUT_ROOT']) / 'exp1-delayed-qfilter'))
    parser.add_argument('--baseline-root', default=str(Path(os.environ['SPRED_OUTPUT_ROOT']) / 'fetchpush-partial-20261207'),
                        help='Optional existing immediate (0k) Q-filter baseline root for reference overlay')
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()

    out = Path(args.run_root).resolve()
    steps = np.arange(5000, 1000001, 5000)
    raw_rows = []
    results = {}
    curves = {}
    diag_by_arm = {}

    for arm, label, start_step, color, dir_prefix in ARM_SPECS:
        seed_curves = []
        completed_seeds = []
        activated_steps = []
        arm_diags = []
        for seed in range(5):
            directory = out / ('{}-seed{}'.format(dir_prefix, seed))
            run_json = directory / 'run.json'
            if not run_json.exists():
                continue
            state = json.loads(run_json.read_text())
            if state.get('status') != 'completed' or state.get('train_env_steps') != 1000000:
                continue
            y = load_eval_curve(directory, steps)
            seed_curves.append(y)
            completed_seeds.append(seed)
            activated_steps.append(state.get('filter_activated_env_step'))
            arm_diags.append(load_diagnostics(directory))
            for step, score in zip(steps, y):
                raw_rows.append(dict(arm=arm, filter_start_env_steps=start_step, seed=seed,
                                     train_env_steps=int(step), success_rate=float(score)))
        if not seed_curves:
            continue
        arr = np.asarray(seed_curves)
        endpoint = arr[:, -1]
        auc = np.trapz(arr, steps / 1e6, axis=1)
        n = len(completed_seeds)
        sd_ep = float(endpoint.std(ddof=1)) if n > 1 else 0.0
        sd_auc = float(auc.std(ddof=1)) if n > 1 else 0.0
        t_crit = T_CRIT_95.get(n)
        ci_ep = (endpoint.mean() + np.array([-1.0, 1.0]) * t_crit * sd_ep / np.sqrt(n)).tolist() if t_crit else None
        results[arm] = {
            'label': label,
            'filter_start_env_steps': start_step,
            'completed_seeds': completed_seeds,
            'num_completed_seeds': n,
            'filter_activated_env_steps': activated_steps,
            'endpoint_per_seed': endpoint.tolist(),
            'endpoint_mean': float(endpoint.mean()),
            'endpoint_sample_sd': sd_ep,
            'endpoint_t95_unclipped': ci_ep,
            'auc_per_seed': auc.tolist(),
            'auc_mean': float(auc.mean()),
            'auc_sample_sd': sd_auc,
        }
        curves[arm] = arr
        diag_by_arm[arm] = arm_diags

    # Optional reference overlay from immediate Q-filter (0k, seeds 0..3) if available.
    baseline_curves = None
    baseline_root = Path(args.baseline_root)
    if baseline_root.exists():
        b_seeds, b_vals = [], []
        for seed in range(5):
            d = baseline_root / ('qfilter-seed' + str(seed))
            if (d / 'run.json').exists():
                st = json.loads((d / 'run.json').read_text())
                if st.get('status') == 'completed' and st.get('train_env_steps') == 1000000:
                    b_vals.append(load_eval_curve(d, steps))
                    b_seeds.append(seed)
        if b_vals:
            baseline_curves = np.asarray(b_vals)
            b_ep = baseline_curves[:, -1]
            b_auc = np.trapz(baseline_curves, steps / 1e6, axis=1)
            results['0k_reference'] = {
                'label': 'Q-filter @ 0k (reference, {} seeds)'.format(len(b_seeds)),
                'filter_start_env_steps': 0,
                'completed_seeds': b_seeds,
                'num_completed_seeds': len(b_seeds),
                'endpoint_per_seed': b_ep.tolist(),
                'endpoint_mean': float(b_ep.mean()),
                'endpoint_sample_sd': float(b_ep.std(ddof=1)) if len(b_seeds) > 1 else 0.0,
                'auc_per_seed': b_auc.tolist(),
                'auc_mean': float(b_auc.mean()),
                'auc_sample_sd': float(b_auc.std(ddof=1)) if len(b_seeds) > 1 else 0.0,
            }

    if raw_rows:
        with (out / 'seed-curves.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=raw_rows[0].keys())
            writer.writeheader()
            writer.writerows(raw_rows)

    plot_paths = []
    for smooth in (False, True):
        fig, ax = plt.subplots(figsize=(9.5, 5.8), layout='constrained')
        if baseline_curves is not None:
            vals = baseline_curves
            grid = steps
            if smooth:
                vals = np.array([np.convolve(v, np.ones(5) / 5, mode='valid') for v in vals])
                grid = steps[4:]
            m, s = vals.mean(0), vals.std(0, ddof=1) if len(vals) > 1 else np.zeros(len(grid))
            ax.plot(grid / 1e6, m, color='#444444', ls='--', lw=1.8,
                    label='Q-filter @ 0k ref (n={})'.format(len(baseline_curves)))
            ax.fill_between(grid / 1e6, m - s, m + s, color='#444444', alpha=0.10, linewidth=0)
        for arm, label, start_step, color, _ in ARM_SPECS:
            if arm not in curves:
                continue
            vals = curves[arm]
            grid = steps
            if smooth:
                vals = np.array([np.convolve(v, np.ones(5) / 5, mode='valid') for v in vals])
                grid = steps[4:]
            m = vals.mean(0)
            s = vals.std(0, ddof=1) if len(vals) > 1 else np.zeros(len(grid))
            ax.plot(grid / 1e6, m, color=color, lw=2.0, label='{} (n={})'.format(label, len(vals)))
            ax.fill_between(grid / 1e6, m - s, m + s, color=color, alpha=0.14, linewidth=0)
            if start_step is not None:
                ax.axvline(start_step / 1e6, color=color, ls=':', alpha=0.45, lw=1.0)
        ax.set(xlabel='Environment training interactions (millions)', ylabel='Success rate',
               xlim=(0, 1), ylim=(-0.05, 1.05),
               title='Experiment 1: Delayed Q-filter on FetchPush-v2 | mean ± sample SD'
                     + (' | trailing 5 evals' if smooth else ' | raw evals'))
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
        for ext in ('png', 'pdf'):
            p = out / ('exp1-learning-curves' + ('-trailing5' if smooth else '-raw') + '.' + ext)
            fig.savefig(p, dpi=180)
            plot_paths.append(p)
        plt.close(fig)

    # Mechanism diagnostics plot: acceptance fraction, Q-gap mean, BC loss, RL vs BC grad norms.
    diag_keys = (
        ('train/accepted_demo_fraction', 'Accepted demo fraction (actual mask)'),
        ('train/q_gap_positive_fraction', 'Q-gap > 0 fraction (critic preference)'),
        ('train/bc_loss', 'BC loss'),
        ('train/actor_bc_grad_norm', 'Actor BC grad norm'),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout='constrained')
    for ax, (key, title) in zip(axes.ravel(), diag_keys):
        for arm, label, start_step, color, _ in ARM_SPECS:
            if arm not in diag_by_arm:
                continue
            per_seed = [{r['train_env_steps']: r[key] for r in rows if key in r} for rows in diag_by_arm[arm]]
            per_seed = [m for m in per_seed if m]
            if per_seed:
                common_steps = sorted(set.intersection(*(set(m) for m in per_seed)))
                if common_steps:
                    arr = np.asarray([[m[s] for s in common_steps] for m in per_seed], dtype=np.float64)
                    ax.plot(np.asarray(common_steps) / 1e6, arr.mean(0), color=color, lw=1.6, label=label)
                    if start_step is not None:
                        ax.axvline(start_step / 1e6, color=color, ls=':', alpha=0.45, lw=1.0)
        ax.set(xlabel='Train env steps (M)', title=title)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    diag_png = out / 'exp1-mechanism-diagnostics.png'
    fig.savefig(diag_png, dpi=180)
    plot_paths.append(diag_png)
    plt.close(fig)

    (out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')

    if not args.no_wandb and os.environ.get('WANDB_MODE') == 'online':
        run = wandb.init(
            project=os.environ['WANDB_PROJECT'],
            entity=os.environ.get('WANDB_ENTITY') or None,
            mode='online',
            name='FetchPush-exp1-delayed-qfilter-results',
            job_type='analysis',
            group='exp1-delayed-qfilter/formal',
            tags=['exp1-delayed-qfilter', 'analysis'],
            dir=os.environ['WANDB_DIR'],
            config={'arms': [a[0] for a in ARM_SPECS], 'results': results},
        )
        run.log({p.stem: wandb.Image(str(p)) for p in plot_paths if p.suffix == '.png'})
        table = wandb.Table(columns=['arm', 'step', 'mean_success', 'sample_sd', 'n_seeds'])
        for arm, _, _, _, _ in ARM_SPECS:
            if arm not in curves:
                continue
            n = len(curves[arm])
            for i, step in enumerate(steps):
                table.add_data(arm, int(step), float(curves[arm][:, i].mean()),
                               float(curves[arm][:, i].std(ddof=1)) if n > 1 else 0.0, n)
        run.log({'exp1_mean_sd_curves': table})
        artifact = wandb.Artifact('exp1-delayed-qfilter-results', type='results')
        for p in plot_paths + [out / 'results.json', out / 'seed-curves.csv']:
            if p.exists():
                artifact.add_file(str(p))
        run.log_artifact(artifact)
        (out / 'results-wandb-url.txt').write_text(run.url + '\n')
        run.finish()


if __name__ == '__main__':
    main()
