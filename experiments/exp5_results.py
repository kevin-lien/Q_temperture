"""Exp 5 results: aggregate runs/<root>/<group>/s<seed>-<arm> (or <group>/s<seed>) metrics.jsonl into
curves (mean, 95% t-CI over seeds), final success (mean of the last 3 evaluations), steps to reach 0.5 / 0.9,
a markdown table and a figure. Usage:
  python experiments/exp5_results.py --root runs/exp5/StackCube-v1/d10 --out results/exp5/stackcube_d10 --title "StackCube, 10 demos"
  python experiments/exp5_results.py --root runs/exp5/calib/StackCube-v1_d10 --layout cfg --out results/exp5/calib
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np

T95 = {1: float("nan"), 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def load_run(d: Path):
    m = d / "metrics.jsonl"
    if not m.exists():
        return None
    steps, succ = [], []
    for line in m.open():
        r = json.loads(line)
        steps.append(int(r["train_env_steps"]))
        succ.append(float(r["eval/success_rate"]))
    rj = d / "run.json"
    status = json.loads(rj.read_text()).get("status") if rj.exists() else "?"
    return np.asarray(steps), np.asarray(succ), status


def collect(root: Path, layout: str):
    """-> {arm: {seed: (steps, succ, status)}}"""
    out: dict = {}
    if layout == "arm":  # root/s<seed>-<arm>
        for d in sorted(root.glob("s*-*")):
            seed, arm = d.name.split("-", 1)
            r = load_run(d)
            if r is not None:
                out.setdefault(arm, {})[int(seed[1:])] = r
    else:  # root/<cfg>/s<seed>
        for cfg in sorted(p for p in root.iterdir() if p.is_dir()):
            for d in sorted(cfg.glob("s*")):
                r = load_run(d)
                if r is not None:
                    out.setdefault(cfg.name, {})[int(d.name[1:])] = r
    return out


def ci95(x: np.ndarray):
    n = len(x)
    if n < 2:
        return float("nan")
    return T95.get(n, 1.96) * x.std(ddof=1) / math.sqrt(n)


def first_reach(steps, succ, thr):
    idx = np.where(succ >= thr)[0]
    return int(steps[idx[0]]) if len(idx) else None


def summarize(runs: dict, max_steps: int):
    rows = []
    curves = {}
    for arm, seeds in runs.items():
        finals, r50, r90, grids = [], [], [], []
        common = None
        for s, (steps, succ, status) in sorted(seeds.items()):
            finals.append(succ[-3:].mean())
            r50.append(first_reach(steps, succ, 0.5) or max_steps)
            r90.append(first_reach(steps, succ, 0.9) or max_steps)
            common = steps if common is None or len(steps) < len(common) else common
        for s, (steps, succ, status) in sorted(seeds.items()):
            grids.append(succ[: len(common)])
        g = np.stack(grids)
        curves[arm] = (common, g.mean(0), np.array([ci95(g[:, i]) for i in range(g.shape[1])]), g)
        f = np.asarray(finals)
        rows.append({"arm": arm, "seeds": len(seeds), "final_mean": f.mean(), "final_ci": ci95(f), "final_sd": f.std(ddof=1) if len(f) > 1 else 0.0,
                     "auc": float(g.mean()), "steps_to_0.5": float(np.median(r50)), "steps_to_0.9": float(np.median(r90)),
                     "n_reach_0.9": int(sum(1 for v in r90 if v < max_steps)), "max_step": int(common[-1]),
                     "statuses": sorted({seeds[s][2] for s in seeds})})
    return rows, curves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", choices=("arm", "cfg"), default="arm")
    ap.add_argument("--title", default="")
    ap.add_argument("--max-steps", type=int, default=1_000_000)
    args = ap.parse_args()
    runs = collect(Path(args.root), args.layout)
    if not runs:
        raise SystemExit(f"no runs under {args.root}")
    rows, curves = summarize(runs, args.max_steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# {args.title or args.root}", "", f"Root: `{args.root}`. Final = mean of the last 3 evaluations; CI = 95% t-interval over seeds; "
             "steps-to-x = median over seeds of the first evaluation at or above x (censored at max steps).", "",
             "| arm | seeds | final success (mean ± 95% CI) | SD | curve mean | steps to 0.5 | steps to 0.9 | seeds reaching 0.9 | last step | status |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["final_mean"]):
        lines.append(f"| {r['arm']} | {r['seeds']} | {r['final_mean']:.3f} ± {r['final_ci']:.3f} | {r['final_sd']:.3f} | {r['auc']:.3f} | "
                     f"{r['steps_to_0.5']:,.0f} | {r['steps_to_0.9']:,.0f} | {r['n_reach_0.9']}/{r['seeds']} | {r['max_step']:,} | {','.join(r['statuses'])} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    (out / "results.json").write_text(json.dumps(rows, indent=2, default=float) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for arm, (steps, mean, ci, g) in curves.items():
            ax.plot(steps, mean, label=f"{arm} (n={g.shape[0]})")
            if not np.isnan(ci).all():
                ax.fill_between(steps, np.clip(mean - ci, 0, 1), np.clip(mean + ci, 0, 1), alpha=0.15)
        ax.set_xlabel("environment steps")
        ax.set_ylabel("success rate (student only)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(args.title or args.root)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig_curves.png", dpi=130)
    except Exception as exc:  # matplotlib missing in some envs
        print("no figure:", exc)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
