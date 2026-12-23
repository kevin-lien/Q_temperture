"""Generate clean 1x2 exp_001 figures (n75 and 18pctRL) with const_bc added,
dropping unneeded arms (lqbc, e1, tgrl), and using the same unified Okabe-Ito
color palette as results/exp_plot/.

Outputs (leaves original fig_exp_001.png untouched):
  - results/exp_001/fig_exp_001_const_bc.png
  - results/exp_001/18pctRL/fig_exp_001_const_bc.png

Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
      /tmp2/ronaldou/Q_temperture/environments/maniskill3-b21/bin/python experiments/plot_exp_001_const_bc.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2"
ANCHORS = ROOT / "results" / "exp_001" / "exp6_anchors"

# Same unified Okabe-Ito color code as experiments/plot_exp_plot.py
ARM_STYLE = {
    "const_bc":  ("RL + const BC (w=0.33)", "#D55E00", 2.5, "-",  5),
    "soft_lqbc": ("Soft LQBC (T=0.3)",      "#0072B2", 2.0, "-",  4),
    "jsrl":      ("JSRL",                   "#009E73", 2.0, "-",  3),
    "sac":       ("SAC (no teacher)",       "#7F7F7F", 1.8, "-.", 2),
}
ARM_ORDER = ("const_bc", "soft_lqbc", "jsrl", "sac")


def load_run(run_dir: Path) -> Optional[Dict]:
    mj = run_dir / "metrics.jsonl"
    if not mj.exists():
        return None
    rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    ev = [r for r in rows if r.get("eval/success_rate") is not None and r.get("train_env_steps") is not None]
    if not ev:
        return None
    return {
        "steps": np.asarray([float(r["train_env_steps"]) for r in ev], dtype=float),
        "sr": np.asarray([float(r["eval/success_rate"]) for r in ev], dtype=float),
        "tfrac": np.asarray([float(r.get("exec/teacher_fraction", 0.0) or 0.0) for r in ev], dtype=float),
    }


def mean_sd(runs: List[Dict], key: str):
    max_n = max(len(r[key]) for r in runs)
    longest = max(runs, key=lambda r: len(r[key]))
    x = longest["steps"][:max_n] / 1e6
    arr = np.full((len(runs), max_n), np.nan, dtype=float)
    for i, r in enumerate(runs):
        m = len(r[key])
        arr[i, :m] = r[key][:m]
    mu = np.nanmean(arr, axis=0)
    counts = np.sum(~np.isnan(arr), axis=0)
    sd = np.zeros(max_n, dtype=float)
    valid = counts > 1
    if np.any(valid):
        sd[valid] = np.nanstd(arr[:, valid], axis=0, ddof=1)
    auc = float(np.nanmean(np.nanmean(arr, axis=1)))
    return x, mu, sd, auc


def plot_setting(
    title: str,
    teacher_sr: float,
    teacher_label: str,
    arm_dirs: Dict[str, Sequence[Path]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), sharex=True)
    missing = []

    for arm in ARM_ORDER:
        runs = [r for d in arm_dirs[arm] if (r := load_run(d)) is not None]
        if not runs:
            missing.append(arm)
            continue
        label_base, color, lw, ls, z = ARM_STYLE[arm]
        x, mu, sd, auc = mean_sd(runs, "sr")
        axes[0].plot(x, mu, color=color, lw=lw, ls=ls, zorder=z, label=f"{label_base} (n={len(runs)}, AUC={auc:.3f})")
        if len(runs) > 1:
            axes[0].fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.14, lw=0, zorder=z - 1)

        xt, mut, sdt, _ = mean_sd(runs, "tfrac")
        axes[1].plot(xt, mut, color=color, lw=lw, ls=ls, zorder=z, label=f"{label_base} (n={len(runs)})")
        if len(runs) > 1:
            axes[1].fill_between(xt, np.clip(mut - sdt, 0, 1), np.clip(mut + sdt, 0, 1), color=color, alpha=0.12, lw=0, zorder=z - 1)

    axes[0].axhline(teacher_sr, color="#222222", ls="--", lw=1.5, zorder=1, label=teacher_label)
    axes[0].set(
        title="Student-alone eval success rate (end, no noise)",
        xlabel="Train env steps (M)",
        ylabel="Success rate (mean ± SD)",
        xlim=(0.0, 3.0),
        ylim=(-0.02, 1.04),
    )
    axes[1].set(
        title="Training: fraction of env steps executed by teacher",
        xlabel="Train env steps (M)",
        ylabel="Teacher execution fraction",
        xlim=(0.0, 3.0),
        ylim=(-0.02, 1.04),
    )
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(fontsize=9.2, loc="upper left", frameon=True, framealpha=0.88, edgecolor="none")
    axes[1].legend(fontsize=9.2, loc="upper right", frameon=True, framealpha=0.88, edgecolor="none")

    if missing:
        title += f" | [MISSING ON THIS SERVER: {', '.join(missing)}]"
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {out_path.relative_to(ROOT)} (missing={missing})")


def main() -> None:
    seeds = (0, 1, 2, 3)

    # 1. exp_001 (n75, BC 15.0%)
    plot_setting(
        title="exp_001: StackCube-v1 (Sparse, BC teacher n75 15.0%, zero-demo, SAC) | Mean ± sample SD",
        teacher_sr=0.150,
        teacher_label="Teacher alone (BC n75, 15.0%)",
        arm_dirs={
            "const_bc":  [RUNS / "exp_001" / "main" / f"const_bc_n75_s{s}" for s in seeds],
            "soft_lqbc": [ANCHORS / f"soft_lqbc_n75_s{s}" for s in seeds],
            "jsrl":      [RUNS / "exp_001" / "main" / f"jsrl_n75_s{s}" for s in seeds],
            "sac":       [ANCHORS / f"sac_s{s}" for s in seeds],
        },
        out_path=ROOT / "results" / "exp_001" / "fig_exp_001_const_bc.png",
    )

    # 2. exp_001/18pctRL (RL 13.9%)
    plot_setting(
        title="exp_001: StackCube-v1 (Sparse, RL teacher 18pctRL 13.9%, zero-demo, SAC) | Mean ± sample SD",
        teacher_sr=0.138671875,
        teacher_label="Teacher alone (RL 18pctRL, 13.9%)",
        arm_dirs={
            "const_bc":  [RUNS / "exp_001_18pctRL" / "main" / f"const_bc_18pctRL_s{s}" for s in seeds],
            "soft_lqbc": [RUNS / "exp_001_18pctRL" / "main" / f"soft_lqbc_18pctRL_s{s}" for s in seeds],
            "jsrl":      [RUNS / "exp_001_18pctRL" / "main" / f"jsrl_18pctRL_s{s}" for s in seeds],
            "sac":       [ANCHORS / f"sac_s{s}" for s in seeds],
        },
        out_path=ROOT / "results" / "exp_001" / "18pctRL" / "fig_exp_001_const_bc.png",
    )


if __name__ == "__main__":
    main()
