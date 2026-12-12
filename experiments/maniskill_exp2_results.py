"""Aggregate and plot ManiSkill3 StackCube-v1 Experiment 2 (no-demo) learning curves."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = [
    ("bc", "Live Q-filter BC", "#9467bd", "-"),
    ("rand50", "Random 50%", "#1f77b4", "-"),
    ("soft", "Q-filter (soft, T=0.2)", "#2ca02c", "-"),
    ("rand30", "Random 30%", "#ff7f0e", "-"),
    ("rand70", "Random 70%", "#8c564b", "-"),
    ("hard", "Q-filter (hard)", "#d62728", "-"),
    ("rand40", "Random 40%", "#17becf", "-"),
    ("rand60", "Random 60%", "#e377c2", "-"),
]


def load_arm_curves(run_root: Path, arm: str, seeds: list[int], metric: str, max_steps: int | None, ma_window: int = 1):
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
    steps = np.asarray(common_steps, dtype=np.float64)
    if ma_window > 1 and arr.shape[1] >= ma_window:
        kernel = np.ones(ma_window, dtype=np.float64) / ma_window
        arr = np.asarray([np.convolve(row, kernel, mode="valid") for row in arr], dtype=np.float64)
        steps = steps[ma_window - 1:]
    return {
        "steps": steps,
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
        default=str(Path(os.environ.get("SPRED_OUTPUT_ROOT", str(ROOT / "artifacts"))) / "maniskill-stackcube" / "exp2-nodemo-5m"),
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--teacher-sr", type=float, default=None)
    parser.add_argument("--ma-window", type=int, default=5)
    parser.add_argument("--out-fig", required=True)
    parser.add_argument("--title", default="Sparse StackCube-v1 Exp 2")
    args = parser.parse_args()

    run_root = Path(args.run_root).resolve()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    # Left panel: Eval success rate (trailing-5 MA)
    ax = axes[0]
    for arm, label, color, ls in ARMS:
        data = load_arm_curves(run_root, arm, seeds, "eval/success_rate", args.max_steps, ma_window=args.ma_window)
        if data is None:
            continue
        x = data["steps"] / 1e6
        ax.plot(x, data["mean"], label=f"{label} (n={data['n_seeds']})", color=color, linestyle=ls, linewidth=2.0)
        if data["n_seeds"] > 1:
            ax.fill_between(
                x,
                np.clip(data["mean"] - data["sd"], 0.0, 1.0),
                np.clip(data["mean"] + data["sd"], 0.0, 1.0),
                color=color,
                alpha=0.16,
                linewidth=0,
            )
    if args.teacher_sr is not None:
        ax.axhline(args.teacher_sr, color="#555555", linestyle=":", linewidth=1.4, label=f"Teacher ({args.teacher_sr:.1%})")
    ax.set_title(args.title, fontsize=11.5)
    ax.set_xlabel("Train env steps (M)")
    ax.set_ylabel(f"Eval success rate (trailing-{args.ma_window} MA)" if args.ma_window > 1 else "Eval success rate")
    ax.set_xlim(left=0.0)
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.8, frameon=False)

    # Right panel: Teacher execution fraction
    ax = axes[1]
    n_ref = len(seeds)
    for arm, label, color, ls in ARMS:
        data = load_arm_curves(run_root, arm, seeds, "exec/teacher_fraction", args.max_steps, ma_window=1)
        if data is None:
            continue
        n_ref = data["n_seeds"]
        x = data["steps"] / 1e6
        ax.plot(x, data["mean"], label=label, color=color, linestyle=ls, linewidth=2.0)
        if data["n_seeds"] > 1:
            ax.fill_between(
                x,
                np.clip(data["mean"] - data["sd"], 0.0, 1.0),
                np.clip(data["mean"] + data["sd"], 0.0, 1.0),
                color=color,
                alpha=0.16,
                linewidth=0,
            )
    ax.set_title(f"Teacher Execution Fraction ({n_ref} seeds, mean ± sample SD)", fontsize=11.5)
    ax.set_xlabel("Train env steps (M)")
    ax.set_ylabel("Teacher execution fraction")
    ax.set_xlim(left=0.0)
    ax.set_ylim(-0.03, 0.80)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.8, frameon=False)

    fig.tight_layout()
    out_path = Path(args.out_fig).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
