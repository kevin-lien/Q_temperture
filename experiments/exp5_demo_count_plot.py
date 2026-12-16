"""exp5 demo-count (roadmap/exp5_demo_count.md): EXP_B-style two-panel figure for one N.

Left:  student-alone eval success (eval/success_rate, episode end, no noise), mean +- sample SD over seeds.
Right: fraction of training steps executed by the teacher (exec/teacher_fraction), mean over seeds.
The teacher's own success is drawn as a dotted line on the left panel.

  python experiments/exp5_demo_count_plot.py --root <run root of one N> --n-demos 100 \
      --teacher-success 0.240 --out results/exp5/demo_count/partial/n100/fig_n100.png [--seeds 0,1,2] [--partial]

Run directories are <root>/s<seed>-<arm> (scripts/run_maniskill_compare.sh). --partial also plots runs that
are still running (the title then says NOT FINISHED).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ARMS = (  # arm, legend name, color
    ("ibrl_soft", "IBRL soft", "#1f77e4"),
    ("e1", "E1 (ours)", "#d62728"),
    ("lqbc", "Live Q-filter BC", "#f0a30a"),
    ("td3", "TD3, no teacher", "#7f7f7f"),
)


def load(run_dir: Path, partial: bool):
    rj, mj = run_dir / "run.json", run_dir / "metrics.jsonl"
    if not (rj.exists() and mj.exists()):
        return None
    status = json.loads(rj.read_text()).get("status")
    if status != "completed" and not partial:
        return None
    rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    ev = [r for r in rows if r.get("eval/success_rate") is not None]
    if not ev:
        return None
    return {
        "steps": np.asarray([float(r["train_env_steps"]) for r in ev]),
        "sr": np.asarray([float(r["eval/success_rate"]) for r in ev]),
        "frac": np.asarray([float(r.get("exec/teacher_fraction", 0.0) or 0.0) for r in ev]),
        "completed": status == "completed",
    }


def collect(root: Path, seeds, partial: bool):
    data = {}
    for arm, *_ in ARMS:
        runs = [r for r in (load(root / f"s{s}-{arm}", partial) for s in seeds) if r is not None]
        if runs:
            data[arm] = runs
    return data


def plot(data, n_demos: int, teacher_success, out: Path, finished: bool) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    n_seeds = max((len(r) for r in data.values()), default=0)
    for arm, name, color in ARMS:
        runs = data.get(arm)
        if not runs:
            continue
        n = min(len(r["sr"]) for r in runs)
        x = runs[0]["steps"][:n] / 1e6
        sr = np.stack([r["sr"][:n] for r in runs])
        mu = sr.mean(0)
        sd = sr.std(0, ddof=1) if len(runs) > 1 else np.zeros(n)
        axes[0].plot(x, mu, color=color, lw=2, label=f"{name}, {n_demos} demos (n={len(runs)})")
        if len(runs) > 1:
            axes[0].fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15)
        axes[1].plot(x, np.stack([r["frac"][:n] for r in runs]).mean(0), color=color, lw=2)
    if teacher_success is not None:
        axes[0].axhline(teacher_success, color="#444444", ls=":", lw=1.2,
                        label=f"MLP BC teacher alone, {n_demos} demos {teacher_success:.2f}")
    axes[0].set(title="Student alone success (no noise)", xlabel="Train env steps (M)", ylim=(-0.02, 1.02))
    axes[1].set(title="Training: fraction of steps executed by the teacher", xlabel="Train env steps (M)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9, loc="upper left", frameon=False)
    prefix = "" if finished else "NOT FINISHED | "
    fig.suptitle(f"{prefix}exp5 demo-count StackCube, {n_demos} demos train the MLP teacher and sit in the replay"
                 f" | Mean ± sample SD | seeds per arm: {n_seeds}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--n-demos", type=int, required=True)
    ap.add_argument("--teacher-success", type=float, default=None)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--partial", action="store_true", help="also plot runs that are still running")
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    data = collect(Path(a.root), seeds, a.partial)
    if not data:
        raise SystemExit(f"no runs with evaluations under {a.root} (seeds {seeds})")
    finished = all(r["completed"] for runs in data.values() for r in runs) and \
        all(len(data.get(arm, [])) == len(seeds) for arm, *_ in ARMS)
    out = plot(data, a.n_demos, a.teacher_success, Path(a.out), finished)
    for arm, runs in data.items():
        print(f"{arm}: {len(runs)} run(s), last step {max(r['steps'][-1] for r in runs) / 1e6:.2f}M, "
              f"last success {np.mean([r['sr'][-1] for r in runs]):.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
