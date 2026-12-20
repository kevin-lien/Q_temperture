"""exp_final_3b, StackCube, BC n200 teacher only: soft LQBC vs RL + BC (no Q-filter) across λ₂.

Top row: learning curves per λ₂ (mean ± sample SD over seeds). Bottom row: last-5 and AUC vs λ₂ (completed runs,
mean ± sample SD) and the sample SD of each per λ₂ (stability). CPU only.

  CUDA_VISIBLE_DEVICES="" python experiments/exp_final_fig_n200.py [--teacher n200] [--out PATH]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import exp_final_results as R  # noqa: E402

ARMS = ["soft_lqbc", "const_bc"]


def done_stats(runs: dict):
    """(auc list, last5 list) over completed runs."""
    a, l5 = [], []
    for v in runs.values():
        if v["status"] == "done":
            x, y = R.auc_last5(v["rows"])
            if x is not None:
                a.append(x); l5.append(y)
    return a, l5


def ms(v: list):
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) >= 2 else np.nan, len(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="n200")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t = args.teacher
    out = Path(args.out) if args.out else R.OUT3B / f"fig_exp_final_3b_{t}.png"
    data = R.load_3b()
    sr = R.teacher_sr().get(t)
    plt = R._plt()
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(20, 9.5))
    gs = GridSpec(2, 30, figure=fig, height_ratios=[1, 1.05], hspace=0.42, wspace=2.2)
    top = [fig.add_subplot(gs[0, 6 * j:6 * j + 6]) for j in range(5)]
    bot = [fig.add_subplot(gs[1, 0:10]), fig.add_subplot(gs[1, 10:20]), fig.add_subplot(gs[1, 20:30])]

    # top: curves
    for j, l in enumerate(R.LAMS):
        ax = top[j]
        for arm in ARMS:
            runs = data[(t, arm, l)]
            m = R._mean_sd(runs, "eval/success_rate")
            if m is None:
                continue
            x, mu, sd, n = m
            ax.plot(x, mu, color=R.COLOR[arm], lw=2, label=R._lab(arm, runs, n))
            ax.fill_between(x, mu - sd, mu + sd, color=R.COLOR[arm], alpha=0.15, lw=0)
        if sr is not None:
            ax.axhline(sr, color="k", ls=":", lw=1)
        ax.set_title(f"λ₂ = {R.LAM_S(l)}", fontsize=12)
        ax.set_xlabel("Train env steps (M)")
        if j == 0:
            ax.set_ylabel("Student-alone eval success")
        else:
            ax.set_yticklabels([])
        R._style(ax)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    # bottom: last-5 / AUC vs λ, SD per λ
    xs = np.arange(len(R.LAMS))
    stats = {arm: [done_stats(data[(t, arm, l)]) for l in R.LAMS] for arm in ARMS}
    for k, (ax, key, ttl) in enumerate([(bot[0], 1, "Last-5 eval success"), (bot[1], 0, "AUC (mean eval success over 3M)")]):
        for i, arm in enumerate(ARMS):
            v = [ms(s[key]) for s in stats[arm]]
            mu = np.array([a for a, _, _ in v]); sd = np.array([b for _, b, _ in v])
            off = (i - 0.5) * 0.08
            ax.errorbar(xs + off, mu, yerr=np.nan_to_num(sd), color=R.COLOR[arm], marker="o", ms=7, lw=2, capsize=4,
                        label=f"{R.NAME[arm]} (n per λ: {', '.join(str(n) for _, _, n in v)})")
        if sr is not None:
            ax.axhline(sr, color="k", ls=":", lw=1, label=f"teacher alone ({sr:.1%})")
        ax.set_xticks(xs, [R.LAM_S(l) for l in R.LAMS])
        ax.set_xlabel("λ₂ (BC coefficient)")
        ax.set_title(ttl, fontsize=12)
        ax.set_ylim(-0.02, 1.08)
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = bot[2]
    w = 0.2
    for i, arm in enumerate(ARMS):
        for k, (key, hatch, mname) in enumerate([(0, None, "AUC"), (1, "//", "last-5")]):
            sd = [ms(s[key])[1] for s in stats[arm]]
            pos = xs + (2 * k + i - 1.5) * w
            ax.bar(pos, np.nan_to_num(sd), width=w * 0.92, color=R.COLOR[arm], alpha=0.85 if k == 0 else 0.45,
                   hatch=hatch, edgecolor="white", lw=0.5, label=f"{R.NAME[arm]}, SD of {mname}")
            for p, s in zip(pos, sd):
                if np.isfinite(s):
                    ax.text(p, s + 0.008, f"{s:.2f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(xs, [R.LAM_S(l) for l in R.LAMS])
    ax.set_xlabel("λ₂ (BC coefficient)")
    ax.set_title("Seed-to-seed spread (sample SD, lower = more stable)", fontsize=12)
    ax.set_ylim(0, 0.75)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    done, alls = R._count(data[(t, a, l)] for a in ARMS for l in R.LAMS)
    fin = "" if done == alls else "NOT FINISHED | "
    fig.suptitle(f"{fin}{R.TNAME[t]} teacher: soft LQBC vs RL + BC (no Q-filter) across λ₂, {R.TASK_TITLE}\n"
                 f"Mean ± sample SD over seeds | {done} of {alls} runs complete (summary panels use completed runs)",
                 fontsize=13)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
