"""Learning-curve figures for the final talk (slides 55-56): eval success vs env steps, mean +- sample SD over seeds.

  python experiments/talk_fig_curves.py      # -> results/talk/fig_curves_stackcube.png, fig_curves_other.png
CPU only. Reads the same runs as the main table (exp_final_3a_ii, exp_final_3b, EXP_J1, EXP_M1, EXP_M2).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2"
OUT = ROOT / "results" / "talk"
SEEDS = [0, 1, 2]

# Okabe-Ito (colorblind-safe); our final method in vermilion, drawn thickest and on top.
STYLE = {
    "const_bc": ("RL + constant BC (ours)", "#D55E00", 2.6, "-"),
    "soft_lqbc": ("Soft LQBC (Q-filter)", "#0072B2", 1.8, "-"),
    "jsrl": ("JSRL (teacher acts)", "#009E73", 1.8, "-"),
    "e1": ("E1 (teacher acts, fading)", "#CC79A7", 1.8, "-"),
    "sac": ("SAC, no teacher", "#7F7F7F", 1.6, "--"),
}
ORDER = ["sac", "e1", "jsrl", "soft_lqbc", "const_bc"]


def rows(d: Path) -> list:
    p = d / "metrics.jsonl"
    if not p.exists():
        return []
    return [r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())
            if "eval/success_rate" in r and "train_env_steps" in r]


def jsrl_n75(s: int) -> Path:
    d = RUNS / "exp_final_3a_ii" / "n75" / f"jsrl-s{s}"
    return d if rows(d) else RUNS / "EXP_J1" / "n75" / f"jsrl-s{s}"


A3, B3 = RUNS / "exp_final_3a_ii", RUNS / "exp_final_3b"
SAC_STACK, SAC_PEG = ROOT / "results" / "exp_001" / "exp6_anchors", ROOT / "results" / "exp_002" / "sac" / "run_data"
M1, M2 = RUNS / "EXP_M1" / "antmaze-umaze-n100", RUNS / "EXP_M2" / "pen-n5"
PANELS = {
    "stack_rl": dict(title="StackCube, RL teacher (alone 15%)", teacher=0.15, steps=3, arms={
        "const_bc": [A3 / "rl14" / f"const_bc-s{s}" for s in SEEDS],
        "soft_lqbc": [A3 / "rl14" / f"soft_lqbc-s{s}" for s in SEEDS],
        "jsrl": [A3 / "rl14" / f"jsrl-s{s}" for s in SEEDS],
        "sac": [SAC_STACK / f"sac_s{s}" for s in SEEDS]}),
    "stack_bc": dict(title="StackCube, BC teacher (alone 12%)", teacher=0.12, steps=3, arms={
        "const_bc": [B3 / "n75" / f"const_bc-l1-s{s}" for s in SEEDS],
        "soft_lqbc": [B3 / "n75" / f"soft_lqbc-l1-s{s}" for s in SEEDS],
        "jsrl": [jsrl_n75(s) for s in SEEDS],
        "sac": [SAC_STACK / f"sac_s{s}" for s in SEEDS]}),
    "peg_rl": dict(title="PegInsertion, RL teacher (alone 19%)", teacher=0.19, steps=4, arms={
        "const_bc": [A3 / "peg_rl22" / f"const_bc-s{s}" for s in SEEDS],
        "soft_lqbc": [A3 / "peg_rl22" / f"soft_lqbc-s{s}" for s in SEEDS],
        "jsrl": [A3 / "peg_rl22" / f"jsrl-s{s}" for s in SEEDS],
        "sac": [SAC_PEG / f"sac_s{s}" for s in SEEDS]}),
    "antmaze_bc": dict(title="AntMaze, BC teacher (alone 19%)", teacher=0.19, steps=2, arms={
        a: [M1 / f"{a}-s{s}" for s in SEEDS] for a in ["const_bc", "soft_lqbc", "jsrl", "e1", "sac"]}),
    "pen_bc": dict(title="Adroit Pen, BC teacher (alone 27%)", teacher=0.27, steps=1, arms={
        a: [M2 / f"{a}-s{s}" for s in SEEDS] for a in ["const_bc", "soft_lqbc", "jsrl", "e1", "sac"]}),
}


def mean_sd(dirs: list):
    curves = [rows(d) for d in dirs]
    curves = [c for c in curves if c]
    if not curves:
        return None
    steps = sorted({r["train_env_steps"] for c in curves for r in c})
    idx = {x: i for i, x in enumerate(steps)}
    Y = np.full((len(curves), len(steps)), np.nan)
    for g, c in enumerate(curves):
        for r in c:
            Y[g, idx[r["train_env_steps"]]] = r["eval/success_rate"]
    keep = np.sum(~np.isnan(Y), 0) == len(curves)        # only steps every seed reached
    Y, x = Y[:, keep], np.array(steps)[keep] / 1e6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sd = np.nanstd(Y, 0, ddof=1) if len(curves) >= 2 else np.zeros(Y.shape[1])
    auc = float(np.mean(np.nanmean(Y, 1)))
    return x, Y.mean(0), sd, len(curves), auc


def panel(ax, key: str, legend: bool) -> dict:
    p = PANELS[key]
    aucs = {}
    for arm in ORDER:
        if arm not in p["arms"]:
            continue
        r = mean_sd(p["arms"][arm])
        if r is None:
            continue
        x, mu, sd, n, auc = r
        aucs[arm] = (auc, n)
        name, color, lw, ls = STYLE[arm]
        ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.13, lw=0)
        ax.plot(x, mu, color=color, lw=lw, ls=ls, label=f"{name}", zorder=5 if arm == "const_bc" else 3)
    ax.axhline(p["teacher"], color="#16212B", lw=1.0, ls=":", label="teacher alone")
    ax.set_title(p["title"], fontsize=12, loc="left", color="#16212B")
    ax.set_xlim(0, p["steps"])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("environment steps (millions)", fontsize=10, color="#5F6B77")
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9AA3AC")
    ax.tick_params(colors="#5F6B77", labelsize=9)
    return aucs


def figure(keys: list, path: Path, size: tuple) -> dict:
    fig, axes = plt.subplots(1, len(keys), figsize=size, sharey=True)
    out = {}
    for i, (ax, k) in enumerate(zip(axes, keys)):
        out[k] = panel(ax, k, legend=(i == len(keys) - 1))
        if i == 0:
            ax.set_ylabel("eval success rate", fontsize=10, color="#5F6B77")
    handles, labels = {}, {}
    for ax in axes:                                  # one shared legend below, our method first
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [STYLE[a][0] for a in reversed(ORDER)] + ["teacher alone"]
    labs = [l for l in order if l in handles]
    fig.legend([handles[l] for l in labs], labs, loc="lower center", ncol=len(labs), frameon=False, fontsize=10 if len(labs) <= 5 else 9)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = figure(["stack_rl", "stack_bc"], OUT / "fig_curves_stackcube.png", (10, 4.0))
    res |= figure(["peg_rl", "antmaze_bc", "pen_bc"], OUT / "fig_curves_other.png", (12, 3.9))
    for k, v in res.items():
        print(k, {a: f"AUC {auc:.3f} n={n}" for a, (auc, n) in v.items()})


if __name__ == "__main__":
    main()
