"""exp5 demo-count (roadmap/exp5_demo_count.md): one table and one figure across N.

For every N and arm (seeds averaged), with x_k = eval/success_rate at the k-th evaluation (student alone, episode end):
  Avg      = (1/K) * sum_k x_k                       (curve average)
  L5       = mean of the last 5 x_k
  T_theta  = first train-env step where the trailing-5 mean of x_k >= theta (theta = 0.5, 0.6, 0.9);
             runs that never reach theta count as the last step (Reached column)
  N^T      = teacher-executed environment steps (exec/teacher_steps_total at the end; 0 for LQBC and TD3)
  Delta_A  = Avg(A) - Avg(IBRL soft), paired by seed and averaged
SR(mu_N)   = the teacher's own end-of-episode success, read from teachers/exp5_demo_count/stackcube_n<N>.json.

  python experiments/exp5_demo_count_summary.py --root <dir with n<N>/ subdirs> --ns 10,25,50,75,100 \
      --seeds 0 --out results/exp5/demo_count/partial [--teachers-dir teachers/exp5_demo_count]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ARMS = (
    ("ibrl_soft", "IBRL soft", "#1f77e4"),
    ("e1", "E1 (ours)", "#d62728"),
    ("lqbc", "Live Q-filter BC", "#f0a30a"),
    ("td3", "TD3, no teacher", "#7f7f7f"),
)
THETAS = (0.5, 0.6, 0.9)


def load(run_dir: Path):
    rj, mj = run_dir / "run.json", run_dir / "metrics.jsonl"
    if not (rj.exists() and mj.exists()):
        return None
    st = json.loads(rj.read_text())
    if st.get("status") != "completed":
        return None
    rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    ev = [r for r in rows if r.get("eval/success_rate") is not None]
    if not ev:
        return None
    steps = np.asarray([float(r["train_env_steps"]) for r in ev])
    sr = np.asarray([float(r["eval/success_rate"]) for r in ev])
    teach = [float(r["exec/teacher_steps_total"]) for r in rows if r.get("exec/teacher_steps_total") is not None]
    return {"steps": steps, "sr": sr, "teacher_steps": teach[-1] if teach else 0.0,
            "max_steps": float(st.get("max_env_steps", steps[-1]))}


def metrics(run) -> dict:
    sr, steps = run["sr"], run["steps"]
    trail = np.asarray([sr[max(0, i - 4): i + 1].mean() for i in range(len(sr))])
    out = {"avg": float(sr.mean()), "l5": float(sr[-5:].mean()), "teacher_steps": run["teacher_steps"]}
    for th in THETAS:
        hit = np.nonzero(trail >= th)[0]
        out[f"t{th}"] = float(steps[hit[0]]) if len(hit) else float(run["max_steps"])
        out[f"r{th}"] = bool(len(hit))
    return out


def teacher_sr(teachers_dir: Path, n: int):
    p = teachers_dir / f"stackcube_n{n}.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text())
    return meta.get("success_at_end", meta.get("eval_success_rate"))


def summarize(root: Path, ns, seeds, teachers_dir: Path) -> dict:
    table = {}
    for n in ns:
        row = {"teacher_sr": teacher_sr(teachers_dir, n), "arms": {}}
        for arm, *_ in ARMS:
            per = {s: metrics(r) for s in seeds if (r := load(root / f"n{n}" / f"s{s}-{arm}")) is not None}
            if per:
                row["arms"][arm] = {"seeds": sorted(per), "per_seed": per,
                                    **{k: float(np.mean([m[k] for m in per.values()]))
                                       for k in next(iter(per.values())) if not k.startswith("r")},
                                    **{f"reached_{th}": sum(m[f"r{th}"] for m in per.values()) for th in THETAS}}
        ib = row["arms"].get("ibrl_soft")
        for arm in row["arms"]:
            a = row["arms"][arm]
            common = [s for s in a["seeds"] if ib and s in ib["per_seed"]]
            a["delta_vs_ibrl"] = float(np.mean([a["per_seed"][s]["avg"] - ib["per_seed"][s]["avg"] for s in common])) \
                if common else None
        table[n] = row
    return table


def write_md(table, seeds, out: Path):
    lines = ["# exp5 demo-count: StackCube, N expert demos train the MLP BC teacher and sit in the replay", "",
             f"**NOT FINISHED (pilot): seeds {seeds}, 3M env steps.** Roadmap: `roadmap/exp5_demo_count.md`. "
             "A single seed gives no verdict (roadmap section 6).", "",
             "Symbols: x_k = student-alone eval success at evaluation k (128 episodes, episode end); "
             "Avg = mean_k x_k; L5 = mean of the last 5 x_k; T_θ = first step where the trailing-5 mean of x_k ≥ θ "
             "(never reached → counted as 3.00M, marked *); Δ = Avg(arm) − Avg(IBRL soft) (same seed); "
             "N^T = teacher-executed env steps; SR(μ_N) = teacher's own end success (512 eps).", "",
             "| N | SR(μ_N) | Arm | Avg | L5 | T_0.5 (M) | T_0.6 (M) | T_0.9 (M) | Δ vs IBRL | N^T (M) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, row in sorted(table.items(), reverse=True):
        tsr = "—" if row["teacher_sr"] is None else f"{row['teacher_sr']:.3f}"
        for arm, name, _ in ARMS:
            a = row["arms"].get(arm)
            if not a:
                continue
            k = len(a["seeds"])
            ts = [f"{a[f't{th}'] / 1e6:.2f}" + ("" if a[f"reached_{th}"] == k else "*") for th in THETAS]
            d = "—" if arm == "ibrl_soft" or a["delta_vs_ibrl"] is None else f"{a['delta_vs_ibrl']:+.3f}"
            lines.append(f"| {n} | {tsr} | {name} | {a['avg']:.3f} | {a['l5']:.3f} | {' | '.join(ts)} | {d} | "
                         f"{a['teacher_steps'] / 1e6:.2f} |")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps({str(n): r for n, r in table.items()}, indent=2) + "\n")
    return "\n".join(lines)


def plot(table, seeds, out: Path) -> Path:
    ns = sorted(table)
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.8))
    for arm, name, color in ARMS:
        xs = [n for n in ns if arm in table[n]["arms"]]
        if not xs:
            continue
        for ax, key in ((axes[0], "avg"), (axes[1], "l5")):
            ax.plot(xs, [table[n]["arms"][arm][key] for n in xs], "o-", color=color, lw=2, label=name)
        axes[2].plot(xs, [table[n]["arms"][arm]["t0.6"] / 1e6 for n in xs], "o-", color=color, lw=2, label=name)
    tx = [n for n in ns if table[n]["teacher_sr"] is not None]
    for ax in axes[:2]:
        ax.plot(tx, [table[n]["teacher_sr"] for n in tx], "k:", marker="s", lw=1.2, label="BC teacher alone SR(μ_N)")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set(title="Curve average Avg (whole 3M run)", ylabel="success")
    axes[1].set(title="Final success L5 (last 5 evals)", ylabel="success")
    axes[2].set(title="Steps to trailing-5 success ≥ 0.6 (3.0 = never)", ylabel="train env steps (M)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("N expert demos (teacher training set = replay preload)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9, frameon=False, loc="best")
    fig.suptitle(f"NOT FINISHED | exp5 demo-count StackCube: performance vs number of expert demos | seeds: {seeds}",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = out / "fig_demo_count.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--ns", default="10,25,50,75,100")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teachers-dir", default="teachers/exp5_demo_count")
    a = ap.parse_args(argv)
    ns = [int(x) for x in a.ns.split(",") if x.strip()]
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    table = summarize(Path(a.root), ns, seeds, Path(a.teachers_dir))
    if not any(r["arms"] for r in table.values()):
        raise SystemExit(f"no completed runs under {a.root}")
    out = Path(a.out)
    print(write_md(table, seeds, out))
    print(f"wrote {out / 'summary.md'}, {out / 'summary.json'}, {plot(table, seeds, out)}")


if __name__ == "__main__":
    main()
