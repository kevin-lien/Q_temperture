"""C6-b figure and tables: E1 vs Live Q-filter BC vs IBRL soft vs PPO (no teacher) on PokeCube-v1
(roadmap_ibrl_compare_harder.md §11): pd_ee_delta_pose, sparse reward, no demos, teacher 17.4%, 6M steps.

CPU only:  CUDA_VISIBLE_DEVICES="" .envs/spred-fetchpush/bin/python experiments/maniskill_c6b_plot.py
Reads $C6B_ROOT (default /tmp2/kevinlien/Q_temperture/artifacts/maniskill-pokecube/c6b)/s{seed}-<arm>/metrics.jsonl
and writes assets/ibrl_compare/pokecube_c6b/{fig_c6b.png,results.md}; while runs are in progress it writes
assets/ibrl_compare/pokecube_c6b_partial/{fig_partial.png,partial.md} instead (running runs dashed).
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("C6B_ROOT", "/tmp2/kevinlien/Q_temperture/artifacts/maniskill-pokecube/c6b"))
SEEDS = (0, 1, 2)
MAX_STEPS = 6.0
TEACHER_SR = 0.174
ARMS = [  # arm, label, colour
    ("e1_k1", "E1 EMA (ours)", "#2ca02c"),
    ("lqbc", "Live Q-filter BC", "#9467bd"),
    ("ibrl_soft", "IBRL soft (Q-filter T=0.2 + soft bootstrap)", "#ff7f0e"),
    ("ppo_sparse", "PPO, no teacher", "#7f7f7f"),
]
STAGES = [("eval/is_peg_grasped_once", "Stage 1: peg grasped (once per episode)"),
          ("eval/is_peg_cube_fit_once", "Stage 2: peg aligned with cube (once)"),
          ("eval/is_cube_placed_once", "Stage 3: cube reached goal (once)")]


def trailing5(x):
    return np.array([x[max(0, i - 4): i + 1].mean() for i in range(len(x))])


def load(path):
    ev = [json.loads(line) for line in open(path)]
    ev = [r for r in ev if "eval/success_rate" in r]
    g = lambda k, dv=0.0: np.array([r.get(k, dv) for r in ev], dtype=float)
    d = dict(x=g("train_env_steps") / 1e6, sr=trailing5(g("eval/success_rate")), raw=g("eval/success_rate"),
             tf=g("exec/teacher_fraction"), nt=g("exec/teacher_steps_total") / 1e6,
             q=g("exec/teacher_queries"), boot=g("exec/teacher_boot_queries"))
    for k, _ in STAGES:
        d[k] = trailing5(g(k, np.nan))
    return d


def first(d, th, key="sr"):
    return next((x for x, y in zip(d["x"], d[key]) if y >= th), None)


def fmt(v):
    return f"{v:.2f}M" if v is not None else "not reached"


def mean_first(vals):
    got = [v for v in vals if v is not None]
    if not got:
        return "not reached"
    miss = len(vals) - len(got)
    return f"{np.mean(got):.2f}M" + (f" ({miss}/{len(vals)} not reached)" if miss else "")


def main():
    data = {}
    for arm, *_ in ARMS:
        for s in SEEDS:
            f = ROOT / f"s{s}-{arm}" / "metrics.jsonl"
            if f.exists():
                d = load(f)
                if len(d["x"]):
                    data[(arm, s)] = d
    done = lambda d: d["x"][-1] >= MAX_STEPS - 0.01
    finished = all((a, s) in data and done(data[(a, s)]) for a, *_ in ARMS for s in SEEDS)
    out = Path("assets/ibrl_compare/pokecube_c6b" if finished else "assets/ibrl_compare/pokecube_c6b_partial")
    out.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(2, 3, figsize=(20, 10.5))
    panels = [(axs[0, 0], "sr", "Student eval success (trailing-5), mean ± SD; thin dashed = running")] + \
             [(ax, k, t) for ax, (k, t) in zip((axs[0, 1], axs[0, 2], axs[1, 0]), STAGES)]
    a_tf, a_nt = axs[1, 1], axs[1, 2]
    for arm, label, c in ARMS:
        runs = [data[(arm, s)] for s in SEEDS if (arm, s) in data]
        full = [d for d in runs if done(d)]
        for ax, key, _ in panels:
            for d in runs:
                if not done(d) or len(full) < 2:
                    ax.plot(d["x"], d[key], color=c, lw=1.2, ls="-" if done(d) else "--", alpha=.8)
            if len(full) >= 2:
                n = min(len(d["x"]) for d in full)
                S = np.array([d[key][:n] for d in full])
                mu, sd = np.nanmean(S, 0), np.nanstd(S, 0, ddof=1)
                ax.plot(full[0]["x"][:n], mu, color=c, lw=2.3)
                ax.fill_between(full[0]["x"][:n], mu - sd, mu + sd, color=c, alpha=.15)
        n_run = len(runs)
        axs[0, 0].plot([], [], color=c, lw=2, label=f"{label} ({len(full)} done / {n_run} started)")
        for d in runs:
            a_tf.plot(d["x"], d["tf"], color=c, lw=1.3, ls="-" if done(d) else "--")
            if arm != "ppo_sparse":
                a_nt.plot(d["nt"], d["sr"], color=c, lw=1.3, ls="-" if done(d) else "--")
        a_tf.plot([], [], color=c, lw=2, label=label)
        if arm != "ppo_sparse":
            a_nt.plot([], [], color=c, lw=2, label=label)
    axs[0, 0].axhline(TEACHER_SR, color="k", ls=":", lw=1, label=f"Teacher ({TEACHER_SR:.1%})")
    for ax, key, title in panels:
        ax.set(title=title, xlabel="Train env steps (M)", xlim=(0, MAX_STEPS + 0.05), ylim=(-0.02, 1.02))
        ax.grid(alpha=.3)
    a_tf.set(title="Teacher execution fraction", xlabel="Train env steps (M)", xlim=(0, MAX_STEPS + 0.05), ylim=(-0.02, 0.8))
    a_nt.set(title="Success vs teacher-executed steps", xlabel="Teacher-executed steps N^T (M)", ylim=(-0.02, 1.02))
    for a in (a_tf, a_nt):
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    axs[0, 0].legend(fontsize=8, loc="upper left")
    title = "C6-b — PokeCube-v1 (pd_ee_delta_pose), sparse reward, no demos, teacher 17.4%, 3 seeds × 6M"
    fig.suptitle(title if finished else "NOT FINISHED — " + title, fontsize=13, color="#000000" if finished else "#b00000")
    fig.tight_layout()
    fig.savefig(out / ("fig_c6b.png" if finished else "fig_partial.png"), dpi=100)

    summ, per_seed = [], []
    for arm, label, _ in ARMS:
        runs = {s: data[(arm, s)] for s in SEEDS if (arm, s) in data}
        for s, d in runs.items():
            status = "done" if done(d) else f"{d['x'][-1]:.2f}M"
            per_seed.append(
                f"| {label} | {s} | {status} | {d['sr'][-1]:.3f} | {fmt(first(d, 0.1))} | {fmt(first(d, 0.3))} | "
                f"{fmt(first(d, 0.6))} | {d['eval/is_peg_grasped_once'][-1]:.2f} | {d['eval/is_peg_cube_fit_once'][-1]:.2f} | "
                f"{d['eval/is_cube_placed_once'][-1]:.2f} | {d['tf'][-1]:.2f} | {d['nt'][-1]:.2f}M |")
        full = [d for d in runs.values() if done(d)]
        if full:
            l5 = np.array([d["sr"][-1] for d in full])
            sd = f" ± {l5.std(ddof=1):.3f}" if len(full) > 1 else ""
            summ.append(
                f"| {label} | {len(full)} | {l5.mean():.3f}{sd} | {np.mean([d['sr'].mean() for d in full]):.3f} | "
                f"{mean_first([first(d, 0.1) for d in full])} | {mean_first([first(d, 0.3) for d in full])} | "
                f"{mean_first([first(d, 0.6) for d in full])} | "
                f"{np.mean([d['eval/is_peg_cube_fit_once'][-1] for d in full]):.2f} | "
                f"{np.mean([d['eval/is_cube_placed_once'][-1] for d in full]):.2f} | "
                f"{np.mean([d['tf'][-1] for d in full]):.2f} | {np.mean([d['nt'][-1] for d in full]):.2f}M |")
    head = f"# C6-b {'results' if finished else 'partial — 尚未完成'}: PokeCube-v1, teacher 17.4%, sparse, no demos, 6M"
    txt = [head, "", "Success and stage rates = trailing-5 of the 128-episode student-only evaluation every 50k steps.", "",
           "| Arm | n done | last-5 success | curve avg | first ≥ 0.1 | first ≥ 0.3 | first ≥ 0.6 | aligned (last) | placed (last) | final teacher share | N^T |",
           "|---|---|---|---|---|---|---|---|---|---|---|"] + summ + ["", "## Per seed", "",
           "| Arm | seed | status | success | first ≥ 0.1 | first ≥ 0.3 | first ≥ 0.6 | grasped | aligned | placed | teacher share | N^T |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"] + per_seed + ["",
           f"![C6-b]({'fig_c6b.png' if finished else 'fig_partial.png'})"]
    (out / ("results.md" if finished else "partial.md")).write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
