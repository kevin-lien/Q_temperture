"""3-panel learning-curve figure for the StackCube BC-25 no-demo Live BC filter ablation (CPU only)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/exp5-stackcube-bc25-nodemo-bc-ablation")
OUT = Path("results/exp5/stackcube_bc25_nodemo_bc_ablation/fig_bc_ablation_3panel.png")
SEEDS = (0, 1, 2, 3)
TEACHER_SR = 0.2285

STYLES = {
    "lqbc":       ("Live Q-filter BC (λ₂=1.0)",      "#9467bd", "-"),
    "lqbc_l15":   ("Live Q-filter BC (λ₂=1.5)",      "#e377c2", "-"),
    "bc_qgate":   ("Live Q-filter BC (q_mean≥0.05)", "#17becf", "-"),
    "bc_rand30":  ("Live BC Random 30%",             "#1f77b4", "-"),
    "bc_rand50":  ("Live BC Random 50%",             "#2ca02c", "-"),
    "bc_rand70":  ("Live BC Random 70%",             "#ff7f0e", "-"),
    "bc_all":     ("Live BC All (100%, λ₂=1.0)",     "#d62728", "-"),
    "bc_all_l05": ("Live BC All (100%, λ₂=0.5)",     "#8c564b", "--"),
}

PANELS = [
    ("Q-filter vs. All-Open (λ₂ scaling)", ["lqbc", "lqbc_l15", "bc_all", "bc_all_l05"]),
    ("Q-filter vs. Random Acceptance",     ["lqbc", "bc_rand30", "bc_rand50", "bc_rand70", "bc_all_l05"]),
    ("Q-gate (q_mean ≥ 0.05) vs. Q-filter", ["lqbc", "bc_qgate", "bc_all"]),
]


def trailing(x: np.ndarray, k: int = 5) -> np.ndarray:
    return np.asarray([x[max(0, i - k + 1): i + 1].mean() for i in range(len(x))])


def load_arm(arm: str):
    curves = []
    steps_ref = None
    for s in SEEDS:
        mj = ROOT / f"s{s}-{arm}" / "metrics.jsonl"
        recs = [json.loads(line) for line in mj.read_text().splitlines() if line.strip()]
        sr = np.asarray([r["eval/success_rate"] for r in recs], dtype=float)
        st = np.asarray([r["train_env_steps"] for r in recs], dtype=float) / 1e6
        curves.append(trailing(sr))
        steps_ref = st
    n = min(len(c) for c in curves)
    arr = np.stack([c[:n] for c in curves])
    return steps_ref[:n], arr.mean(0), arr.std(0, ddof=1)


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5), sharey=True)
    for ax, (title, arms) in zip(axes, PANELS):
        for arm in arms:
            label, color, ls = STYLES[arm]
            steps, mu, sd = load_arm(arm)
            ax.plot(steps, mu, color=color, ls=ls, lw=2.0, label=f"{label} (n={len(SEEDS)})")
            ax.fill_between(steps, np.clip(mu - sd, 0.0, 1.0), np.clip(mu + sd, 0.0, 1.0), color=color, alpha=0.14)
        ax.axhline(TEACHER_SR, color="#444444", ls=":", lw=1.6, label=f"BC-25 teacher ({TEACHER_SR:.1%})")
        ax.set(xlabel="Train env steps (M)", title=title, ylim=(-0.03, 0.92))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper left")
    axes[0].set_ylabel("Eval success (trailing-5, mean ± 1 SD)")
    fig.suptitle("StackCube-v1 (Sparse) — BC-25 Teacher, NO Preloaded Demos: Live BC Filter Ablation (4 seeds × 3M)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
