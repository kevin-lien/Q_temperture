"""C6 figure and tables: E1 teacher segments 1 vs 2 vs 3 vs geometric mean 2 on weak-teacher StackCube
(roadmap_ibrl_compare_harder.md §10). Control e1_k1 and reference lqbc come from C5 (run root c5-weak).

CPU only:  CUDA_VISIBLE_DEVICES="" .envs/spred-fetchpush/bin/python experiments/maniskill_c6_plot.py
Reads $MANISKILL_OUTPUT_ROOT/{c5-weak,c6-weak}/s{0,1,2}-<arm>/metrics.jsonl and writes
assets/ibrl_compare/stackcube_c6/{fig_c6.png,results.md}. Runs still in progress are drawn dashed and the
title says NOT FINISHED.
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

M = Path(os.environ.get("MANISKILL_OUTPUT_ROOT", "/tmp2/kevinlien/Q_temperture/artifacts/maniskill-stackcube"))
OUT = Path("assets/ibrl_compare/stackcube_c6")
SEEDS = (0, 1, 2)
MAX_STEPS = 3.0
ARMS = [  # arm, label, colour, run root
    ("e1_k1", "E1, segment 1 (control, C5)", "#2ca02c", M / "c5-weak"),
    ("e1_k2", "E1, segment 2", "#1f77b4", M / "c6-weak"),
    ("e1_k3", "E1, segment 3", "#d62728", M / "c6-weak"),
    ("e1_geo2", "E1, segment geometric mean 2", "#8c564b", M / "c6-weak"),
    ("lqbc", "Live Q-filter BC (reference, C5)", "#9467bd", M / "c5-weak"),
]


def trailing5(x):
    return np.array([x[max(0, i - 4): i + 1].mean() for i in range(len(x))])


def load(path):
    rows = [json.loads(line) for line in open(path)]
    ev = [r for r in rows if "eval/success_rate" in r]
    g = lambda k, dv=0.0: np.array([r.get(k, dv) for r in ev], dtype=float)
    return dict(x=g("train_env_steps") / 1e6, raw=g("eval/success_rate"), sr=trailing5(g("eval/success_rate")),
                tf=g("exec/teacher_fraction"), nt=g("exec/teacher_steps_total") / 1e6,
                seg=g("exec/segment_mean_length", np.nan))


def first(d, th):
    return next((x for x, y in zip(d["x"], d["sr"]) if y >= th), None)


def curve_avg(d, upto=None):
    keep = d["x"] <= (upto if upto is not None else 1e9)
    return float(d["sr"][keep].mean()) if keep.any() else float("nan")


def fmt(v):
    return f"{v:.2f}M" if v is not None else "not reached"


def mean_first(vals):
    got = [v for v in vals if v is not None]
    if not got:
        return "not reached"
    miss = len(vals) - len(got)
    return f"{np.mean(got):.2f}M" + (f" ({miss}/{len(vals)} not reached)" if miss else "")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for arm, _, _, root in ARMS:
        for s in SEEDS:
            f = root / f"s{s}-{arm}" / "metrics.jsonl"
            if f.exists():
                d = load(f)
                if len(d["x"]):
                    data[(arm, s)] = d
    done = lambda d: d["x"][-1] >= MAX_STEPS - 0.01
    finished = all((a, s) in data and done(data[(a, s)]) for a, *_ in ARMS for s in SEEDS)

    fig, ax = plt.subplots(2, 2, figsize=(16, 11))
    a_full, a_zoom, a_tf, a_nt = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    for arm, label, c, _ in ARMS:
        runs = [data[(arm, s)] for s in SEEDS if (arm, s) in data]
        full = [d for d in runs if done(d)]
        for d in runs:
            if not done(d):  # still running: thin dashed
                for a in (a_full, a_zoom):
                    a.plot(d["x"], d["sr"], color=c, lw=1, ls="--", alpha=.7)
            a_nt.plot(d["nt"], d["sr"], color=c, lw=1.2, alpha=.75, ls="-" if done(d) else "--")
        a_nt.plot([], [], color=c, lw=2, label=label)
        if full:
            n = min(len(d["x"]) for d in full)
            x = full[0]["x"][:n]
            S = np.array([d["sr"][:n] for d in full])
            mu = S.mean(0)
            sd = S.std(0, ddof=1) if len(full) > 1 else 0 * mu
            for a in (a_full, a_zoom):
                a.plot(x, mu, color=c, lw=2.3, label=f"{label} (n={len(full)})")
                a.fill_between(x, mu - sd, mu + sd, color=c, alpha=.13)
            T = np.array([d["tf"][:n] for d in full])
            a_tf.plot(x, T.mean(0), color=c, lw=2.3, label=label)
        elif runs:
            for a in (a_full, a_zoom):
                a.plot([], [], color=c, lw=1, ls="--", label=f"{label} (running)")
        for d in runs:
            if not done(d):
                a_tf.plot(d["x"], d["tf"], color=c, lw=1, ls="--", alpha=.7)
    for a in (a_full, a_zoom):
        a.axhline(0.139, color="k", ls=":", lw=1, label="Teacher (13.9%)")
        a.set(ylim=(-0.02, 1.02), xlabel="Train env steps (M)")
        a.grid(alpha=.3)
    a_full.set(title="Student eval success (trailing-5 MA), mean ± SD", xlim=(0, 3.05))
    a_zoom.set(title="Same, first 1.5M steps (main C6 metric: steps to 0.3 / 0.6)", xlim=(0, 1.5))
    a_tf.set(title="Teacher execution fraction (mean over seeds)", xlabel="Train env steps (M)", xlim=(0, 3.05),
             ylim=(-0.02, 0.6))
    a_nt.set(title="Success vs teacher-executed steps (per seed)", xlabel="Teacher-executed steps N^T (M)",
             ylim=(-0.02, 1.02))
    for a in (a_tf, a_nt):
        a.grid(alpha=.3)
    a_full.legend(fontsize=8, loc="lower right")
    a_tf.legend(fontsize=8)
    a_nt.legend(fontsize=8, loc="lower right")
    title = "C6 — E1 teacher segments 1 / 2 / 3 / geometric mean 2: sparse StackCube-v1, weak teacher 13.9%, no demos, 3 seeds × 3M"
    if not finished:
        title = "NOT FINISHED — " + title
    fig.suptitle(title, fontsize=12, color="#000000" if finished else "#b00000")
    fig.tight_layout()
    fig.savefig(OUT / "fig_c6.png", dpi=105)

    # ---- tables
    summ, per_seed, paired = [], [], []
    for arm, label, _, _ in ARMS:
        runs = {s: data[(arm, s)] for s in SEEDS if (arm, s) in data}
        full = {s: d for s, d in runs.items() if done(d)}
        for s, d in runs.items():
            status = "done" if done(d) else f"{d['x'][-1]:.2f}M"
            seg = d["seg"][np.isfinite(d["seg"])][-1] if np.isfinite(d["seg"]).any() else float("nan")
            per_seed.append(
                f"| {label} | {s} | {status} | {d['sr'][-1]:.3f} | "
                f"{fmt(first(d, 0.3))} | {fmt(first(d, 0.6))} | {fmt(first(d, 0.9))} | {curve_avg(d, 1.5):.3f} | "
                f"{d['tf'][-1]:.2f} | {d['nt'][-1]:.2f}M | {seg:.2f} |")
        if full:
            v = list(full.values())
            l5 = np.array([d["sr"][-1] for d in v])
            sd = f" ± {l5.std(ddof=1):.3f}" if len(v) > 1 else ""
            summ.append(
                f"| {label} | {len(v)} | {l5.mean():.3f}{sd} | {np.mean([curve_avg(d) for d in v]):.3f} | "
                f"{np.mean([curve_avg(d, 1.5) for d in v]):.3f} | {mean_first([first(d, 0.3) for d in v])} | "
                f"{mean_first([first(d, 0.6) for d in v])} | {mean_first([first(d, 0.9) for d in v])} | "
                f"{np.mean([d['tf'][-1] for d in v]):.2f} | {np.mean([d['nt'][-1] for d in v]):.2f}M |")
        if arm in ("e1_k2", "e1_k3", "e1_geo2"):
            wins, cells = 0, []
            for s in SEEDS:
                if s not in full or ("e1_k1", s) not in data or not done(data[("e1_k1", s)]):
                    continue
                d, k1 = full[s], data[("e1_k1", s)]
                f_new, f_k1 = first(d, 0.6), first(k1, 0.6)
                faster = f_new is not None and f_k1 is not None and f_new <= 0.9 * f_k1
                better = curve_avg(d, 1.5) - curve_avg(k1, 1.5)
                win = faster or better >= 0.05
                wins += win
                cells.append(f"s{s}: to 0.6 {fmt(f_new)} vs {fmt(f_k1)}, avg≤1.5M {better:+.3f}{' ✓' if win else ''}")
            if cells:
                paired.append(f"| {label} | {'; '.join(cells)} | {wins}/{len(cells)} | "
                              f"{'**H6 holds**' if wins >= 2 else 'no'} |")
    txt = [f"# C6 results{'' if finished else ' — 尚未完成 (partial)'}: E1 teacher segments, StackCube weak teacher (13.9%), no demos", "",
           "Success = trailing-5 mean of the 128-episode student-only evaluation every 50k steps. Control `e1_k1` and reference `lqbc` are the C5 runs.", "",
           "| Arm | n | last-5 success | curve avg | curve avg ≤ 1.5M | first ≥ 0.3 | first ≥ 0.6 | first ≥ 0.9 | final teacher share | N^T |",
           "|---|---|---|---|---|---|---|---|---|---|"] + summ + ["",
           "## H6 criterion (§10.5): to 0.6 at least 10% sooner, or curve avg ≤ 1.5M at least 0.05 higher, than e1_k1 of the same seed; holds if 2 of 3 seeds", "",
           "| Arm | per seed | seeds passing | H6 |", "|---|---|---|---|"] + paired + ["",
           "## Per seed", "",
           "| Arm | seed | status | last-5 | first ≥ 0.3 | first ≥ 0.6 | first ≥ 0.9 | curve avg ≤ 1.5M | final teacher share | N^T | mean segment length |",
           "|---|---|---|---|---|---|---|---|---|---|---|"] + per_seed + ["", "![C6](fig_c6.png)"]
    (OUT / "results.md").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
