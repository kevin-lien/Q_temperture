"""Aggregate and plot ManiSkill3 StackCube-v1 Experiment 2 (no-demo) learning curves."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = [
    ("rand30", "Random 30%", "#8c564b", "--"),
    ("rand40", "Random 40%", "#2ca02c", "--"),
    ("rand50", "Random 50%", "#d62728", "--"),
    ("rand60", "Random 60%", "#17becf", "--"),
    ("rand70", "Random 70%", "#e377c2", "--"),
    ("soft", "Soft Q-filter (T=0.2)", "#1f77b4", "-"),
    ("hard", "Hard Q-filter", "#9467bd", "-"),
    ("bc", "Live Q-filter BC", "#ff7f0e", "-."),
]


def load_arm_curves(run_root: Path, arm: str, seeds: list[int], metric: str, max_steps: int | None):
    seed_series = {}
    for seed in seeds:
        mp = run_root / f"s{seed}-{arm}" / "metrics.jsonl"
        if not mp.exists():
            continue
        pts = {}
        for line in mp.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            st = int(row["train_env_steps"])
            if max_steps is not None and st > max_steps:
                continue
            if row.get(metric) is not None:
                pts[st] = float(row[metric])
        if pts:
            seed_series[seed] = pts
    if not seed_series:
        return None
    common_steps = sorted(set.intersection(*(set(v.keys()) for v in seed_series.values())))
    if not common_steps:
        return None
    arr = np.asarray([[seed_series[s][st] for st in common_steps] for s in sorted(seed_series)], dtype=np.float64)
    return {
        "steps": np.asarray(common_steps, dtype=np.float64),
        "mean": arr.mean(axis=0),
        "sd": arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1]),
        "n_seeds": arr.shape[0],
        "seeds": sorted(seed_series),
        "raw": arr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        default="/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/exp2-nodemo-5m",
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--teacher-sr", type=float, default=None)
    parser.add_argument("--out-fig", required=True)
    parser.add_argument("--title", default="ManiSkill3 StackCube-v1 Experiment 2 (No Fixed Demo)")
    args = parser.parse_args()

    run_root = Path(args.run_root).resolve()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    for ax, metric, ylabel in (
        (axes[0], "eval/success_rate", "Standalone eval success_at_end"),
        (axes[1], "exec/teacher_fraction", "Teacher execution fraction"),
    ):
        for arm, label, color, ls in ARMS:
            data = load_arm_curves(run_root, arm, seeds, metric, args.max_steps)
            if data is None:
                continue
            x = data["steps"] / 1e6
            lw = 2.2 if arm in ("soft", "hard", "bc") else 1.5
            ax.plot(x, data["mean"], label=f"{label} (n={data['n_seeds']})", color=color, linestyle=ls, linewidth=lw)
            if data["n_seeds"] > 1:
                ax.fill_between(
                    x,
                    np.clip(data["mean"] - data["sd"], 0.0, 1.0),
                    np.clip(data["mean"] + data["sd"], 0.0, 1.0),
                    color=color,
                    alpha=0.14,
                )
        if metric == "eval/success_rate" and args.teacher_sr is not None:
            ax.axhline(args.teacher_sr, color="black", linestyle=":", linewidth=1.4, label=f"Teacher ({args.teacher_sr:.1%})")
        ax.set_xlabel("Train env steps (millions)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.02, 1.04)
        ax.grid(True, alpha=0.3)

    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.suptitle(args.title, fontsize=12)
    fig.tight_layout()
    out_path = Path(args.out_fig).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
