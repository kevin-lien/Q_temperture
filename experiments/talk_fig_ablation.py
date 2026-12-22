"""Ablation figures for the final talk (Q-filter ablation, Q-normalisation mechanism).

  python experiments/talk_fig_ablation.py   # -> results/talk/fig_qfilter.png, fig_why.png
CPU only. Same runs as results/exp_final_3b/stackcube and results/exp_final_3b/stackcube/qnorm.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_final_qnorm_results as qn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R3B = ROOT / "runs" / "tmp2" / "exp_final_3b"
OUT = ROOT / "results" / "talk"
SEEDS = [0, 1, 2]
LAMS = [0.1, 0.3, 1, 3, 10]
CONST, SOFT, INK, MUTED = "#D55E00", "#0072B2", "#16212B", "#5F6B77"


def auc(d: Path):
    p = d / "metrics.jsonl"
    if not p.exists():
        return None
    sr = [r["eval/success_rate"] for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())
          if "eval/success_rate" in r]
    return float(np.mean(sr)) if sr else None


def ms(vals):
    v = [x for x in vals if x is not None]
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0, len(v)) if v else (np.nan, np.nan, 0)


def style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9AA3AC")
    ax.tick_params(colors=MUTED, labelsize=9)


def lam_axis(ax, lams):
    ax.set_xscale("log")
    ax.set_xticks(lams)
    ax.set_xticklabels([f"{l:g}" for l in lams])
    ax.minorticks_off()
    ax.set_xlabel("BC weight λ₂ (log scale)", fontsize=10, color=MUTED)


def fig_qfilter(path: Path) -> dict:
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharey=True)
    for ax, (t, title) in zip(axes, [("n75", "Weak BC teacher (alone 12%)"), ("n200", "Good BC teacher (alone 44%)")]):
        for arm, lab, c, mk in [("const_bc", "RL + constant BC (ours)", CONST, "o"), ("soft_lqbc", "Soft LQBC (Q-filter)", SOFT, "s")]:
            st = [ms([auc(R3B / t / f"{arm}-l{l:g}-s{s}") for s in SEEDS]) for l in LAMS]
            m, sd = np.array([x[0] for x in st]), np.array([x[1] for x in st])
            ax.fill_between(LAMS, m - sd, m + sd, color=c, alpha=0.13, lw=0)
            ax.plot(LAMS, m, color=c, lw=2.4 if arm == "const_bc" else 1.8, marker=mk, ms=6, label=lab)
            out[(t, arm)] = {l: round(float(x[0]), 3) for l, x in zip(LAMS, st)}
        m, sd, n = ms([auc(R3B / t / f"soft_shuffle-l1-s{s}") for s in SEEDS])
        ax.errorbar([1], [m], yerr=[sd], fmt="D", color=INK, ms=7, capsize=3, zorder=6,
                    label="Q-filter weights shuffled (λ₂ = 1)")
        out[(t, "shuffle")] = round(float(m), 3)
        ax.set_title(title, fontsize=12, loc="left", color=INK)
        lam_axis(ax, LAMS)
        ax.set_ylim(0, 1)
        style(ax)
    axes[0].set_ylabel("AUC (mean success over 3M steps)", fontsize=10, color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return out


def fig_why(path: Path) -> dict:
    d = qn.load()
    out = {}
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.9))
    # left: BC share of the actor loss during training, lambda2 = 10, with and without Q-normalisation
    for key, lab, c, ls in [("const", "constant BC", CONST, "-"), ("qnorm", "constant BC + Q-norm", CONST, "--"),
                            ("softqn", "soft LQBC + Q-norm", SOFT, "--")]:
        r = qn._curve(d[key][10], lambda r, k=key: qn.bc_share(r, 10, k in ("qnorm", "softqn")))
        if r is None:
            continue
        x, m, sd, n = r
        a.fill_between(x, m - sd, m + sd, color=c, alpha=0.12, lw=0)
        a.plot(x, m, color=c, ls=ls, lw=2.2 if key == "const" else 1.8, label=lab)
        out[("share10", key)] = (round(float(np.nanmean(m[:3])), 3), round(float(np.nanmean(m[-5:])), 3))
    a.set_title("BC share of the actor loss (λ₂ = 10)", fontsize=12, loc="left", color=INK)
    a.set_xlabel("environment steps (millions)", fontsize=10, color=MUTED)
    a.set_ylim(0, 1)
    a.set_xlim(0, 3)
    style(a)
    # right: AUC vs lambda2
    for key, lab, c, ls, mk in [("const", "constant BC", CONST, "-", "o"), ("soft", "soft LQBC", SOFT, "-", "s"),
                                ("qnorm", "constant BC + Q-norm", CONST, "--", "o"),
                                ("softqn", "soft LQBC + Q-norm", SOFT, "--", "s")]:
        lams = sorted(d[key])
        st = [qn.stat(d[key][l], "auc") for l in lams]
        m = np.array([x[0] if x[0] is not None else np.nan for x in st])
        sd = np.array([x[1] if x[1] is not None else 0 for x in st])
        b.fill_between(lams, m - sd, m + sd, color=c, alpha=0.10, lw=0)
        b.plot(lams, m, color=c, ls=ls, marker=mk, ms=5, lw=2.2 if key == "const" else 1.6,
               mfc="white" if ls == "--" else c, label=lab)
        out[("auc", key)] = {l: round(float(v), 3) for l, v in zip(lams, m)}
    b.set_title("AUC vs BC weight", fontsize=12, loc="left", color=INK)
    lam_axis(b, [0.1, 1, 10, 100])
    b.set_ylim(0, 1)
    b.set_ylabel("AUC (mean success over 3M)", fontsize=10, color=MUTED)
    style(b)
    hb, lb = b.get_legend_handles_labels()
    fig.legend(hb, lb, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in {**fig_qfilter(OUT / "fig_qfilter.png"), **fig_why(OUT / "fig_why.png")}.items():
        print(k, v)


if __name__ == "__main__":
    main()
