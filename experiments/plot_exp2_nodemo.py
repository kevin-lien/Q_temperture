"""Plot Exp 2 (No Fixed Demos) learning curves for Medium (54%, 500k) and Weak (18%, 1M)
teachers, including all 8 original arms plus Live Q-filter BC [1:1] (bc_eq).
"""
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


SEEDS = (0, 1, 2, 3, 4)

STYLE = {
    'rand30': ('Random 30%', '#9ecae1', '-', 1.8),
    'rand40': ('Random 40%', '#4292c6', '-', 2.0),
    'rand50': ('Random 50%', '#2171b5', '-', 2.0),
    'rand60': ('Random 60%', '#084594', '-', 2.3),
    'rand70': ('Random 70%', '#08265c', '--', 2.0),
    'soft':   ('Q-filter (soft, T=0.2)', '#1b9e77', '-', 2.2),
    'hard':   ('Q-filter (hard)', '#e66101', '-', 2.2),
    'bc':     ('Live Q-filter BC (1:7.81)', '#7570b3', '-.', 2.2),
    'bc_eq':  ('Live Q-filter BC (1:1)', '#d7191c', '-', 2.6),
}


def load_arm_curves(root: Path, arm: str, max_step: int, seeds=SEEDS, ma_window: int = 5):
    seed_series = []
    common_steps = None
    for s in seeds:
        mj = root / f's1-{arm}-{s}' / 'metrics.jsonl'
        pts = {}
        for line in mj.read_text().splitlines():
            r = json.loads(line)
            step = r.get('train_env_steps')
            val = r.get('eval/success_rate')
            if step is not None and val is not None and step <= max_step:
                pts[int(step)] = float(val)
        steps = sorted(pts.keys())
        common_steps = set(steps) if common_steps is None else (common_steps & set(steps))
        seed_series.append(pts)

    steps = np.array(sorted(common_steps), dtype=np.int64)
    raw = np.array([[pts[int(st)] for st in steps] for pts in seed_series], dtype=np.float64)
    # Trailing moving average per seed (min_periods=ma_window) matching repo statistics contract
    kernel = np.ones(ma_window, dtype=np.float64) / ma_window
    smoothed = np.array([np.convolve(row, kernel, mode='valid') for row in raw])
    smooth_steps = steps[ma_window - 1:]
    mean = smoothed.mean(axis=0)
    sd = smoothed.std(axis=0, ddof=1)
    # Raw curve average & endpoint (unsmoothed, matching results.json)
    raw_avg = raw.mean(axis=1).mean()
    raw_final = raw[:, -1].mean()
    return {
        'steps_k': smooth_steps / 1000.0,
        'mean': mean,
        'sd': sd,
        'avg': raw_avg,
        'final': raw_final,
    }


def style_axes(ax, max_k, teacher_pct):
    ax.axhline(teacher_pct / 100.0, color='#555555', linestyle=':', linewidth=1.4,
               label=f'Teacher ({teacher_pct}%)', zorder=1)
    ax.set_xlim(0, max_k)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.22, linewidth=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlabel('Training environment steps (k)', fontsize=11)


def plot_campaign(title_tag: str, teacher_pct: int, max_step: int,
                  base_root: Path, bc_eq_root: Path, out_stem: Path, copy_dir: Path):
    arms_order = ('rand30', 'rand40', 'rand50', 'rand60', 'rand70', 'soft', 'hard', 'bc', 'bc_eq')
    data = {}
    for arm in arms_order:
        root = bc_eq_root if arm == 'bc_eq' else base_root
        data[arm] = load_arm_curves(root, arm, max_step)

    max_k = max_step / 1000.0

    # --- 1. Two-panel figure ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True, constrained_layout=True)
    fig.suptitle(
        f'Exp 2 (No Fixed Demos) | {title_tag} | FetchPush-v2 | 5 seeds (0–4), mean ± SD (trailing-5)',
        fontsize=13, fontweight='medium',
    )

    style_axes(ax1, max_k, teacher_pct)
    ax1.set_title('(a) Random Teacher Execution Rate (30%–70%)', fontsize=12)
    ax1.set_ylabel('Learner-only success rate (25 eval eps)', fontsize=11)
    for arm in ('rand30', 'rand40', 'rand50', 'rand60', 'rand70'):
        lbl, color, ls, lw = STYLE[arm]
        d = data[arm]
        ax1.plot(d['steps_k'], d['mean'], color=color, linestyle=ls, linewidth=lw,
                 label=f"{lbl} (avg={d['avg']:.3f})")
        ax1.fill_between(d['steps_k'], np.clip(d['mean'] - d['sd'], 0, 1),
                         np.clip(d['mean'] + d['sd'], 0, 1), color=color, alpha=0.14, linewidth=0)
    ax1.legend(loc='lower right', fontsize=9.2, framealpha=0.92)

    style_axes(ax2, max_k, teacher_pct)
    ax2.set_title('(b) Q-filter Execution & Live BC (1:1 vs 1:7.81) vs Random', fontsize=12)
    # Pick top random + mid random for clean visual reference
    ref_randoms = ('rand60', 'rand40')
    for arm in (*ref_randoms, 'soft', 'hard', 'bc', 'bc_eq'):
        lbl, color, ls, lw = STYLE[arm]
        d = data[arm]
        z = 5 if arm == 'bc_eq' else 3
        ax2.plot(d['steps_k'], d['mean'], color=color, linestyle=ls, linewidth=lw, zorder=z,
                 label=f"{lbl} (avg={d['avg']:.3f})")
        ax2.fill_between(d['steps_k'], np.clip(d['mean'] - d['sd'], 0, 1),
                         np.clip(d['mean'] + d['sd'], 0, 1), color=color, alpha=0.15, linewidth=0, zorder=z - 1)
    ax2.legend(loc='lower right', fontsize=9.2, framealpha=0.92)

    png_path = Path(str(out_stem) + '.png')
    pdf_path = Path(str(out_stem) + '.pdf')
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)

    # --- 2. Overview all-9-arms figure sorted by curve avg ---
    fig, ax = plt.subplots(figsize=(11.5, 5.2), constrained_layout=True)
    style_axes(ax, max_k, teacher_pct)
    ax.set_title(f'Exp 2 (No Fixed Demos) | {title_tag} | All 9 Arms (5 seeds, trailing-5)', fontsize=12.5)
    ax.set_ylabel('Learner-only success rate (25 eval eps)', fontsize=11)
    sorted_arms = sorted(arms_order, key=lambda a: data[a]['avg'], reverse=True)
    for arm in sorted_arms:
        lbl, color, ls, lw = STYLE[arm]
        d = data[arm]
        z = 5 if arm == 'bc_eq' else 3
        ax.plot(d['steps_k'], d['mean'], color=color, linestyle=ls, linewidth=lw, zorder=z,
                label=f"{lbl} (avg={d['avg']:.3f})")
        ax.fill_between(d['steps_k'], np.clip(d['mean'] - d['sd'], 0, 1),
                        np.clip(d['mean'] + d['sd'], 0, 1), color=color, alpha=0.12, linewidth=0, zorder=z - 1)
    ax.legend(title='Sorted by curve avg', bbox_to_anchor=(1.01, 0.5), loc='center left',
              fontsize=9.3, title_fontsize=10, frameon=False)

    ov_png = Path(str(out_stem) + '_overview.png')
    ov_pdf = Path(str(out_stem) + '_overview.pdf')
    fig.savefig(ov_png, dpi=200)
    fig.savefig(ov_pdf)
    plt.close(fig)

    copy_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(png_path, copy_dir / png_path.name)
    shutil.copy2(ov_png, copy_dir / ov_png.name)

    print(f"=== {title_tag} ===")
    for arm in sorted_arms:
        d = data[arm]
        print(f"  {arm:<6} | {STYLE[arm][0]:<26} | avg={d['avg']:.3f} | final={d['final']:.3f}")


def main():
    art = Path('/tmp2/ronaldou/Q_temperture/artifacts')
    copy_dir = Path('/home/ronaldou/.gemini/antigravity/brain/469fa67d-e785-4694-b55e-a66296bf8961')

    plot_campaign(
        title_tag='54% Medium Teacher',
        teacher_pct=54,
        max_step=500000,
        base_root=art / 'exp2-nodemo',
        bc_eq_root=art / 'exp2-nodemo-bc-eq-medium',
        out_stem=art / 'exp2-nodemo' / 'fig_exp2_nodemo_medium_500k_with_bc_eq',
        copy_dir=copy_dir,
    )
    plot_campaign(
        title_tag='18% Weak Teacher',
        teacher_pct=18,
        max_step=1000000,
        base_root=art / 'exp2-nodemo-weak',
        bc_eq_root=art / 'exp2-nodemo-bc-eq-weak',
        out_stem=art / 'exp2-nodemo-weak' / 'fig_exp2_nodemo_weak_1m_with_bc_eq',
        copy_dir=copy_dir,
    )


if __name__ == '__main__':
    main()
