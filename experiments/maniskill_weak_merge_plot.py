"""Merged figure: weak-teacher (13.9%) sparse StackCube-v1, no demos, 3M steps.

Puts the teammate's Exp 2 arms (maniskill_exp2 runner) and the C5 arms (maniskill_compare
runner: E1, IBRL soft) on one figure. Both sides use the same teacher (teachers/stackcube_18pct.pt),
env, learner and 3M budget; only the runner differs. Every curve and number here is recomputed
from metrics.jsonl the same way for both sides:

  success     = moving average over the last 5 evals (window 5, so curves start at the 5th eval)
  curve avg   = mean of the raw eval success over all evals up to --max-steps
  last-5      = mean of the last 5 raw evals
  first >= x  = first train step where the smoothed success reaches x
  N^T         = teacher-executed steps; exec/teacher_steps_total if logged, otherwise the
                cumulative sum of exec/teacher_fraction x (steps since the previous log row)

CPU only, e.g.
  python experiments/maniskill_weak_merge_plot.py \
      --exp2-root /tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/exp2-nodemo-sparse-weak-3m \
      --c5-root   /tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube \
      --seeds 0,1,2 --out-dir results/exp2/stackcube_weak/weak_merged
Optional: --ablation-root <exp2-nodemo-sparse-weak-3m-bc-ablation> adds the Live BC gating arms.
A missing run directory is skipped with a warning, so the script also works on partial data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# (key, run dir name under its root, label, color, linestyle, source)
#   source: exp2 -> <exp2-root>/s{seed}-<dir>, c5 -> <c5-root>/<sub>/s{seed}-<dir>, abl -> <ablation-root>/...
EXP2 = [
    ("bc", "bc", "Live Q-filter BC", "#9467bd", "-"),
    ("rand30", "rand30", "Random 30%", "#ff7f0e", ":"),
    ("rand50", "rand50", "Random 50%", "#1f77b4", ":"),
    ("rand70", "rand70", "Random 70%", "#8c564b", ":"),
    ("soft", "soft", "Q-filter soft T=0.2 (no bootstrap)", "#bcbd22", "--"),
    ("hard", "hard", "Q-filter hard (no bootstrap)", "#d62728", "--"),
]
C5 = [
    ("e1", "c5-weak", "e1_k1", "E1 EMA (ours)", "#2ca02c", "-"),
    ("ibrl_soft", "c5-weak-ibrl", "ibrl_soft", "IBRL soft (Q-filter + bootstrap)", "#e6550d", "-"),
]
ABL = [
    ("bc_rand30", "bc_rand30", "Live BC Random 30%", "#7b4173", "-."),
    ("bc_qgate", "bc_qgate", "Live Q-filter BC (off while Q≈0)", "#de9ed6", "-."),
]
WINDOW = 5


def load(path: Path, max_steps: int):
    if not path.exists():
        print(f"[skip] {path} not found")
        return None
    ev, last_step, nt_cum, last_tf = [], 0, 0.0, np.nan
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        st = int(r.get("train_env_steps", 0))
        if st > max_steps:
            break
        if "exec/teacher_fraction" in r and "exec/teacher_steps_total" not in r:
            nt_cum += float(r["exec/teacher_fraction"]) * max(st - last_step, 0)
            last_step = st
        if "exec/teacher_fraction" in r:
            last_tf = float(r["exec/teacher_fraction"])  # eval rows may not carry it; use the latest value
        if "eval/success_rate" in r:
            nt = r.get("exec/teacher_steps_total")
            ev.append((st, float(r["eval/success_rate"]), last_tf,
                       float(nt) if nt is not None else nt_cum))
    if not ev:
        print(f"[skip] {path} has no eval rows")
        return None
    a = np.array(ev, dtype=float)
    return {"x": a[:, 0], "raw": a[:, 1], "tf": a[:, 2], "nt": a[:, 3]}


def smooth(v):
    return np.convolve(v, np.ones(WINDOW) / WINDOW, mode="valid") if len(v) >= WINDOW else v[-1:]


def gather(arms, path_of, seeds, max_steps):
    out = []
    for key, sub, label, color, ls in arms:
        runs = [d for d in (load(path_of(sub, s), max_steps) for s in seeds) if d is not None]
        if not runs:
            continue
        n = min(len(d["x"]) for d in runs)
        runs = [{k: v[:n] for k, v in d.items()} for d in runs]
        out.append(dict(key=key, label=label, color=color, ls=ls, runs=runs))
    return out


def first(x, y, th):
    hit = np.nonzero(y >= th)[0]
    return x[hit[0]] / 1e6 if len(hit) else None


def band(ax, x, Y, color, ls, label, lw=2.2):
    mu = Y.mean(0)
    ax.plot(x, mu, color=color, ls=ls, lw=lw, label=label)
    if len(Y) > 1:
        sd = Y.std(0, ddof=1)
        ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=.13, lw=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp2-root", required=True, help="teammate run root with s{seed}-<arm>/metrics.jsonl")
    p.add_argument("--c5-root", required=True, help="folder holding c5-weak/ and c5-weak-ibrl/")
    p.add_argument("--ablation-root", default=None, help="optional Live BC gating ablation run root")
    p.add_argument("--seeds", default="0,1,2", help="same seeds for every arm (C5 has 0,1,2)")
    p.add_argument("--max-steps", type=int, default=3_000_000)
    p.add_argument("--teacher-sr", type=float, default=0.139)
    p.add_argument("--out-dir", default="results/exp2/stackcube_weak/weak_merged")
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    e2, c5r = Path(a.exp2_root), Path(a.c5_root)

    groups = gather([(k, d, l, c, s) for k, d, l, c, s in EXP2], lambda d, s: e2 / f"s{s}-{d}" / "metrics.jsonl", seeds, a.max_steps)
    groups += gather([(k, f"{sub}/{d}", l, c, s) for k, sub, d, l, c, s in C5],
                     lambda d, s: c5r / d.split("/")[0] / f"s{s}-{d.split('/')[1]}" / "metrics.jsonl", seeds, a.max_steps)
    if a.ablation_root:
        ab = Path(a.ablation_root)
        groups += gather([(k, d, l, c, s) for k, d, l, c, s in ABL], lambda d, s: ab / f"s{s}-{d}" / "metrics.jsonl", seeds, a.max_steps)
    if not groups:
        raise SystemExit("no runs found; check the roots")

    fig, ax = plt.subplots(1, 3, figsize=(20, 6.2), dpi=130)
    rows, seed_rows = [], []
    for g in groups:
        runs, n = g["runs"], len(g["runs"])
        x = runs[0]["x"][WINDOW - 1:] / 1e6
        S = np.array([smooth(d["raw"]) for d in runs])
        band(ax[0], x, S, g["color"], g["ls"], f"{g['label']} (n={n})")
        T = np.array([d["tf"] for d in runs])
        if not np.all(np.isnan(T)):
            band(ax[1], runs[0]["x"] / 1e6, np.nan_to_num(T), g["color"], g["ls"], g["label"])
        for i, d in enumerate(runs):
            ax[2].plot(d["nt"][WINDOW - 1:] / 1e6, smooth(d["raw"]), color=g["color"], ls=g["ls"], lw=1.3, alpha=.8,
                       label=g["label"] if i == 0 else None)
        l5 = np.array([d["raw"][-WINDOW:].mean() for d in runs])
        ca = np.array([d["raw"].mean() for d in runs])
        f6 = [first(runs[0]["x"][WINDOW - 1:], s, .6) for s in S]
        f9 = [first(runs[0]["x"][WINDOW - 1:], s, .9) for s in S]
        tf_end = np.nanmean([d["tf"][-1] for d in runs])
        ntm = np.mean([d["nt"][-1] for d in runs]) / 1e6

        def avg(v):
            got = [t for t in v if t is not None]
            if not got:
                return "not reached"
            miss = len(v) - len(got)
            return f"{np.mean(got):.2f}M" + (f" ({miss}/{len(v)} not reached)" if miss else "")
        sd = lambda v: f" ± {v.std(ddof=1):.3f}" if len(v) > 1 else ""
        rows.append(f"| {g['label']} | {n} | {l5.mean():.3f}{sd(l5)} | {ca.mean():.3f}{sd(ca)} | {avg(f6)} | {avg(f9)} | {tf_end:.2f} | {ntm:.2f}M |")
        for s_, d, s6, s9 in zip(seeds, runs, f6, f9):
            fm = lambda t: f"{t:.2f}M" if t is not None else "not reached"
            seed_rows.append(f"| {g['label']} | {s_} | {d['raw'][-WINDOW:].mean():.3f} | {d['raw'].mean():.3f} | {fm(s6)} | {fm(s9)} | {d['nt'][-1] / 1e6:.2f}M |")

    ax[0].axhline(a.teacher_sr, color="#555", ls=":", lw=1.2, label=f"Teacher ({a.teacher_sr:.1%})")
    ax[0].set(title=f"Student eval success (trailing-{WINDOW} MA), mean ± SD", xlabel="Train env steps (M)",
              ylabel="Eval success rate", ylim=(-.02, 1.02), xlim=(0, a.max_steps / 1e6 * 1.02))
    ax[1].set(title="Teacher execution fraction, mean ± SD", xlabel="Train env steps (M)", ylim=(-.02, .8),
              xlim=(0, a.max_steps / 1e6 * 1.02))
    ax[2].set(title="Success vs teacher-executed steps N^T (per seed)", xlabel="Teacher-executed steps N^T (M)",
              ylim=(-.02, 1.02))
    for b in ax:
        b.grid(alpha=.3)
    ax[0].legend(fontsize=7.5, loc="lower right", frameon=False)
    ax[1].legend(fontsize=7.5, loc="upper right", frameon=False)
    ax[2].legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.suptitle(f"Sparse StackCube-v1, weak teacher {a.teacher_sr:.1%}, no demos, {a.max_steps / 1e6:g}M steps, "
                 f"seeds {a.seeds}  —  solid: C5 runner / teammate BC;  dotted/dashed: teammate Exp 2 runner", fontsize=11)
    fig.tight_layout()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_weak_merged.png")

    md = ["# Weak-teacher StackCube (13.9%), merged: teammate Exp 2 + C5", "",
          f"Seeds {a.seeds}, {a.max_steps / 1e6:g}M steps, sparse reward, no demos, teacher `teachers/stackcube_18pct.pt`.",
          "All numbers recomputed from metrics.jsonl with one method (see the script docstring); they can differ",
          "slightly from each side's own tables, which used other smoothing and seed sets.", "",
          "| Arm | n | last-5 success | curve avg | first ≥ 0.6 | first ≥ 0.9 | final teacher share | N^T |",
          "|---|---|---|---|---|---|---|---|"] + rows + ["",
          "| Arm | seed | last-5 | curve avg | first ≥ 0.6 | first ≥ 0.9 | N^T |", "|---|---|---|---|---|---|---|"] + seed_rows + [
          "", "![merged](fig_weak_merged.png)"]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nSaved {out / 'fig_weak_merged.png'} and {out / 'results.md'}")


if __name__ == "__main__":
    main()
