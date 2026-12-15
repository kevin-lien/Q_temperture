"""exp5 FetchPush: tables and the three-panel figure, in the same format as the StackCube exp5 results
(experiments/maniskill_compare_results.py: same arms, colours, trailing-5 curves, thresholds and table columns).

Works while the batch is still running (each curve is cut at the shortest seed of its arm; the title says
"in progress"). CPU only.

  scripts/exp5_fetch.sh plot --teacher bc50                  # progress figure -> runs/exp5-fetchpush/bc50/progress/
  scripts/exp5_fetch.sh plot --teacher bc50 --final          # all runs done -> results/exp5/fetchpush_bc50/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.5, 0.8, 0.9)
# Same labels and colours as the StackCube exp5 figure (maniskill_compare_results.NEW_ARMS).
ARMS = [
    ("jsrl_curriculum", "JSRL-Curriculum (training returns)", "#cc79a7"),
    ("ibrl_soft", "IBRL (soft, T=0.2)", "#ff7f0e"),
    ("e1", "EMA linear (ours)", "#2ca02c"),
    ("lqbc", "Live Q-filter BC", "#9467bd"),
    ("a0", "A0 student only", "#7f7f7f"),
]


def trailing(x: np.ndarray, k: int = 5) -> np.ndarray:
    return np.asarray([x[max(0, i - k + 1): i + 1].mean() for i in range(len(x))])


def load_run(d: Path, max_steps: int):
    """Evaluation rows of one Fetch run (partial runs allowed). None if it has no evaluation yet."""
    mj = d / "metrics.jsonl"
    if not mj.exists():
        return None
    rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    ev = [r for r in rows if r.get("eval/success_rate") is not None]
    if not ev:
        return None
    steps = np.asarray([int(r["train_env_steps"]) for r in ev])
    sr = np.asarray([float(r["eval/success_rate"]) for r in ev])
    teacher = np.asarray([float(r.get("exec/teacher_steps_total", 0.0)) for r in ev])
    # Teacher execution fraction over each evaluation interval (5k steps), from the running total.
    d_steps = np.diff(np.concatenate([[0], steps]))
    d_teach = np.diff(np.concatenate([[0.0], teacher]))
    frac = d_teach / np.maximum(d_steps, 1)
    queries = float(ev[-1].get("exec/teacher_queries", np.nan))
    boot = float(ev[-1].get("exec/teacher_boot_queries", 0.0) or 0.0)
    return {"steps": steps, "sr": sr, "teacher": teacher, "frac": frac, "max_steps": max_steps,
            "queries": queries + boot, "done": int(steps[-1]) >= max_steps}


def per_seed_metrics(run) -> dict:
    sm = trailing(run["sr"])
    out = {"average": float(run["sr"].mean()), "final": float(run["sr"][-5:].mean()),
           "teacher_total": float(run["teacher"][-1]), "queries": run["queries"], "last_step": int(run["steps"][-1])}
    for x in THRESHOLDS:
        hit = np.nonzero(sm >= x)[0]
        out[f"steps_{x}"] = float(run["steps"][hit[0]]) if len(hit) else float(run["max_steps"])
        out[f"reached_{x}"] = bool(len(hit))
        out[f"teacher_{x}"] = float(run["teacher"][hit[0]]) if len(hit) else float(run["teacher"][-1])
    return out


def fmt(v, scale=1.0, nd=3):
    v = np.asarray(v, dtype=float) / scale
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{nd}f} ± {sd:.{nd}f}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", choices=("bc50", "bc25"), required=True)
    ap.add_argument("--run-root", default=None, help="default runs/exp5-fetchpush/<teacher>")
    ap.add_argument("--out", default=None, help="default: <run-root>/progress, or results/exp5/fetchpush_<teacher> with --final")
    ap.add_argument("--final", action="store_true", help="require every planned run to be complete")
    a = ap.parse_args(argv)
    root = Path(a.run_root or ROOT / "runs" / "exp5-fetchpush" / a.teacher)
    plan = json.loads((root / "plan.json").read_text())
    max_steps, seeds = int(plan["steps"]), list(plan["seeds"])
    teacher_sr = float(plan["teacher_record"]["success_at_end"])
    n_demos = int(plan["teacher_record"]["num_demos"])

    data, missing = {}, []
    for arm, _, _ in ARMS:
        if arm not in plan["arms"]:
            continue
        runs = {s: load_run(root / f"{arm}-s{s}", max_steps) for s in seeds}
        missing += [f"{arm}-s{s}" for s, r in runs.items() if r is None or not r["done"]]
        runs = {s: r for s, r in runs.items() if r is not None}
        if runs:
            data[arm] = runs
    if not data:
        raise SystemExit(f"no evaluation rows yet under {root}")
    complete = not missing
    if a.final and not complete:
        raise SystemExit("not complete yet: " + ", ".join(missing))
    cut, excluded = None, []
    if not complete:
        # Runs that started late (the second wave of the queue) would cut everything to a few thousand steps:
        # leave out, for now, every run that has not reached half the furthest run's step.
        furthest = max(int(r["steps"][-1]) for runs in data.values() for r in runs.values())
        for arm in list(data):
            for s in [s for s, r in data[arm].items() if int(r["steps"][-1]) < furthest // 2]:
                excluded.append(f"{arm}-s{s}")
                del data[arm][s]
            if not data[arm]:
                del data[arm]
        # Arms run at different speeds (IBRL and LQBC ask the teacher every step): compare every remaining run
        # only up to the step all of them have reached, otherwise "Final (last 5)" mixes training lengths.
        cut = min(int(r["steps"][-1]) for runs in data.values() for r in runs.values())
        for runs in data.values():
            for r in runs.values():
                keep = r["steps"] <= cut
                for k in ("steps", "sr", "teacher", "frac"):
                    r[k] = r[k][keep]
                r["max_steps"] = cut
    out = Path(a.out) if a.out else (ROOT / "results" / "exp5" / f"fetchpush_{a.teacher}" if a.final else root / "progress")
    out.mkdir(parents=True, exist_ok=True)
    styles = {arm: (label, color) for arm, label, color in ARMS}

    # ---- table (same columns as results/exp5/stackcube_*/summary.md)
    lines = ["| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | "
             "Teacher steps total (M) | Teacher steps at 0.9 (M) | Teacher queries total (M) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for arm, runs in data.items():
        m = {s: per_seed_metrics(r) for s, r in runs.items()}
        summary[arm] = {"label": styles[arm][0], "per_seed": m}
        col = lambda k: [v[k] for v in m.values()]  # noqa: E731
        lines.append(f"| {styles[arm][0]} | {len(m)} | {fmt(col('average'))} | {fmt(col('final'))} | "
                     f"{fmt(col('steps_0.5'), 1e6, 2)} | {fmt(col('steps_0.9'), 1e6, 2)} | {sum(col('reached_0.9'))}/{len(m)} | "
                     f"{fmt(col('teacher_total'), 1e6, 2)} | {fmt(col('teacher_0.9'), 1e6, 2)} | {fmt(col('queries'), 1e6, 2)} |")
    plines = ["| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |",
              "|---|---|---|---|---|"]
    for x, y in (("e1", "ibrl_soft"), ("e1", "lqbc"), ("e1", "jsrl_curriculum")):
        if x in summary and y in summary:
            common = sorted(set(summary[x]["per_seed"]) & set(summary[y]["per_seed"]))
            dd = np.asarray([summary[x]["per_seed"][s]["average"] - summary[y]["per_seed"][s]["average"] for s in common])
            den = [summary[y]["per_seed"][s]["teacher_total"] for s in common]
            ratio = ("n/a (no teacher)" if min(den) <= 0 else
                     str(np.round([summary[x]["per_seed"][s]["teacher_total"] / v for s, v in zip(common, den)], 2).tolist()))
            plines.append(f"| {styles[x][0]} − {styles[y][0]} | {len(common)} | {dd.mean():+.3f} | "
                          f"{int((dd > 0).sum())}/{len(common)} | {ratio} |")
    state = ("complete" if complete else "IN PROGRESS: runs cut at the common step {:,}; left out for now "
             "(less than half the furthest run): {}".format(cut, ", ".join(excluded) or "none"))
    md = [f"# FetchPush: method comparison ({a.teacher}, {state})", "",
          f"Seeds: {seeds}. Mean ± sample SD over seeds. Teacher: `{plan['teacher']}` "
          f"({teacher_sr:.1%}); {n_demos} expert demos preloaded into every arm's replay and not counted. "
          "Teacher steps = steps the teacher executed; teacher queries also count LQBC labels and IBRL TD-target "
          "answers. Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted "
          "at the last step (see the Reached column). Same definitions as results/exp5/stackcube_*.", "",
          *lines, "", "## Paired comparisons", "", *plines, ""]
    (out / "summary.md").write_text("\n".join(md))
    (out / "summary.json").write_text(json.dumps({"state": state, "teacher": plan["teacher"],
                                                  "teacher_success": teacher_sr, "arms": summary}, indent=2) + "\n")

    # ---- figure (same three panels as results/exp5/stackcube_*/fig_compare.png)
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    for arm, runs in data.items():
        label, color = styles[arm]
        n = min(len(r["sr"]) for r in runs.values())
        steps = next(iter(runs.values()))["steps"][:n] / 1e6
        curves = np.stack([trailing(r["sr"])[:n] for r in runs.values()])
        mu = curves.mean(0)
        sd = curves.std(0, ddof=1) if len(curves) > 1 else np.zeros(n)
        axes[0].plot(steps, mu, color=color, label=f"{label} (n={len(runs)})")
        axes[0].fill_between(steps, mu - sd, mu + sd, color=color, alpha=0.15)
        teach = np.stack([r["teacher"][:n] for r in runs.values()]).mean(0) / 1e6
        axes[1].plot(teach, mu, color=color, label=label)
        axes[2].plot(steps, np.stack([r["frac"][:n] for r in runs.values()]).mean(0), color=color, label=label)
    tlabel = f"BC-{a.teacher[2:]} teacher ({teacher_sr:.1%})"
    axes[0].axhline(teacher_sr, color="#444444", ls=":", lw=1.6, label=tlabel)
    axes[1].axhline(teacher_sr, color="#444444", ls=":", lw=1.6)
    axes[0].set(xlabel="Train env steps (M)", ylabel="Eval success (trailing-5)", title="Learning curves")
    axes[1].set(xlabel="Teacher steps executed (M)", ylabel="Eval success (trailing-5)", title="Success vs teacher budget")
    axes[2].set(xlabel="Train env steps (M)", ylabel="Teacher execution fraction (per 5k steps)",
                title="Teacher execution fraction")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    n_seeds = len(seeds) if complete else "/".join(str(len(data[a])) for a in data)
    title = (f"FetchPush-v2 (Sparse) — BC-{a.teacher[2:]} Teacher + {n_demos} Preloaded Demos "
             f"({n_seeds} seeds × {max_steps / 1e6:g}M)")
    if not complete:
        title += "  [IN PROGRESS, up to {:.2f}M]".format(cut / 1e6)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "fig_compare.png", dpi=130)
    print(f"{state}\nwrote {out / 'fig_compare.png'}, {out / 'summary.md'}, {out / 'summary.json'}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
