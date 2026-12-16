"""Tables and figures for the StackCube IBRL / RLPD / EMA comparison (roadmap/roadmap_ibrl_compare.md sections 5-7).

Reads <root>/s{seed}-{arm}/{run.json,metrics.jsonl}; optionally adds finished Exp 2 runs (--exp2-root) as
reference arms. CPU only.

  python experiments/maniskill_compare_results.py --root $MANISKILL_OUTPUT_ROOT/ibrl-compare \
      [--exp2-root <Exp 2 run root>] --out results/exp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NEW_ARMS = [
    ("jsrl_random", "JSRL-Random", "#0072b2", "-"),
    ("jsrl_curriculum", "JSRL-Curriculum (training returns)", "#cc79a7", "-"),
    ("ibrl_hard", "IBRL (hard)", "#d62728", "-"),
    ("ibrl_soft", "IBRL (soft, T=0.2)", "#ff7f0e", "-"),
    ("e1", "EMA linear (ours)", "#2ca02c", "-"),
    ("e1b", "EMA + teacher bootstrap", "#98df8a", "-"),
    ("e2", "EMA teacher-relative", "#17becf", "-"),
    ("e3", "EMA square", "#bcbd22", "-"),
    ("rlpd", "RLPD (demos offline)", "#1f77b4", "-"),
    ("r50", "Random 50% (anchor)", "#7f7f7f", "-"),
    ("d_e1_hboot_nf", "E1-QB: EMA + hard bootstrap, noise-free probes", "#006d2c", "-"),
    ("d_e1_lboot", "E1 + lazy bootstrap (no extra query)", "#9467bd", "--"),
    ("e1_k1", "E1 EMA linear p0=0.6 (ours)", "#2ca02c", "-"),
    ("qs_k1", "Q-filter (soft, T=0.2)", "#ff7f0e", "-"),
    ("lqbc", "Live Q-filter BC (λ2=1.0)", "#9467bd", "-"),
    ("lqbc_l15", "Live Q-filter BC (λ2=1.5)", "#e377c2", "-"),
    ("bc_qgate", "Live Q-filter BC (q_mean>=0.05)", "#17becf", "-"),
    ("bc_rand30", "Live BC Random 30%", "#1f77b4", "-"),
    ("bc_rand50", "Live BC Random 50%", "#2ca02c", "-"),
    ("bc_rand70", "Live BC Random 70%", "#ff7f0e", "-"),
    ("bc_all", "Live BC All (100%, λ2=1.0)", "#d62728", "-"),
    ("bc_all_l05", "Live BC All (100%, λ2=0.5)", "#8c564b", "--"),
    ("td3", "TD3 (no teacher)", "#7f7f7f", "--"),
    ("qh_k1", "Q-filter (hard)", "#d62728", "-"),
]
EXP2_ARMS = [
    ("bc", "Exp 2 Live Q-filter BC", "#9467bd", ":"),
    ("rand50", "Exp 2 Random 50%", "#7f7f7f", ":"),
    ("soft", "Exp 2 Q-filter soft", "#ff7f0e", ":"),
    ("hard", "Exp 2 Q-filter hard", "#d62728", ":"),
]
THRESHOLDS = (0.5, 0.8, 0.9)


def load_run(d: Path):
    rj, mj = d / "run.json", d / "metrics.jsonl"
    if not (rj.exists() and mj.exists()):
        return None
    st = json.loads(rj.read_text())
    if st.get("status") != "completed":
        return None
    rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("eval/success_rate") is not None]
    if not rows:
        return None
    steps = np.asarray([int(r["train_env_steps"]) for r in rows])
    sr = np.asarray([float(r["eval/success_rate"]) for r in rows])
    # The 200 demos are shared by every arm (replay preload for IBRL/E1, offline data for RLPD),
    # so they are not teacher steps. Only teacher rollouts used as offline data would count.
    offline_path = str(st.get("offline_data") or "")
    offline = 0.0 if (not offline_path or "demos" in Path(offline_path).name) else float(st.get("teacher_offline_steps", 0) or 0)
    if rows[0].get("exec/teacher_steps_total") is not None:
        exec_steps = np.asarray([float(r.get("exec/teacher_steps_total", 0.0)) for r in rows])
    else:  # Exp 2 rows: fraction of all executed steps so far
        exec_steps = np.asarray([float(r.get("exec/teacher_fraction_total", 0.0)) for r in rows]) * steps
    frac = np.asarray([float(r.get("exec/teacher_fraction", np.nan)) for r in rows])
    p = np.asarray([float(r.get("exec/p", np.nan)) for r in rows])
    return {"steps": steps, "sr": sr, "teacher": exec_steps + offline, "frac": frac, "p": p, "max_steps": int(st.get("max_env_steps", steps[-1])),
            "queries": float(st.get("teacher_queries_total", np.nan) or np.nan)}


def trailing(x: np.ndarray, k: int = 5) -> np.ndarray:
    return np.asarray([x[max(0, i - k + 1): i + 1].mean() for i in range(len(x))])


def per_seed_metrics(run) -> dict:
    sm = trailing(run["sr"])
    out = {"average": float(run["sr"].mean()), "final": float(run["sr"][-5:].mean()),
           "teacher_total": float(run["teacher"][-1]), "queries": run["queries"]}
    for x in THRESHOLDS:
        hit = np.nonzero(sm >= x)[0]
        out[f"steps_{x}"] = float(run["steps"][hit[0]]) if len(hit) else float(run["max_steps"])
        out[f"reached_{x}"] = bool(len(hit))
        out[f"teacher_{x}"] = float(run["teacher"][hit[0]]) if len(hit) else float(run["teacher"][-1])
    return out


def collect(root: Path, arms, seeds):
    data = {}
    for arm, *_ in arms:
        runs = {s: load_run(root / f"s{s}-{arm}") for s in seeds}
        runs = {s: r for s, r in runs.items() if r is not None}
        if runs:
            data[arm] = runs
    return data


def fmt(v, scale=1.0, nd=3):
    v = np.asarray(v, dtype=float) / scale
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.{nd}f} ± {sd:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--exp2-root", default=None)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/exp4")
    ap.add_argument("--title", default=None, help="optional figure suptitle")
    ap.add_argument("--teacher-success", type=float, default=None,
                    help="optional teacher success rate (0..1) drawn as a horizontal dotted line")
    ap.add_argument("--teacher-label", default="Teacher", help="legend label for --teacher-success")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    styles = {}
    data = {}
    for arm, label, color, ls in NEW_ARMS:
        styles[arm] = (label, color, ls)
    data.update(collect(Path(a.root), NEW_ARMS, seeds))
    if a.exp2_root:
        for arm, label, color, ls in EXP2_ARMS:
            styles["x2_" + arm] = (label, color, ls)
        for arm, runs in collect(Path(a.exp2_root), EXP2_ARMS, seeds).items():
            data["x2_" + arm] = runs
    if not data:
        raise SystemExit("no completed runs found")

    # ---- table
    lines = ["| Arm | n | Average | Final (last 5) | Steps to 0.5 (M) | Steps to 0.9 (M) | Reached 0.9 | Teacher steps total (M) | Teacher steps at 0.9 (M) |",
             "|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for arm, runs in data.items():
        m = {s: per_seed_metrics(r) for s, r in runs.items()}
        summary[arm] = {"label": styles[arm][0], "per_seed": m}
        col = lambda k: [v[k] for v in m.values()]  # noqa: E731
        lines.append(f"| {styles[arm][0]} | {len(m)} | {fmt(col('average'))} | {fmt(col('final'))} | "
                     f"{fmt(col('steps_0.5'), 1e6, 2)} | {fmt(col('steps_0.9'), 1e6, 2)} | {sum(col('reached_0.9'))}/{len(m)} | "
                     f"{fmt(col('teacher_total'), 1e6, 2)} | {fmt(col('teacher_0.9'), 1e6, 2)} |")

    # ---- paired comparisons (section 7): same seed differences of the curve average
    def paired(x, y):
        if x not in summary or y not in summary:
            return None
        common = sorted(set(summary[x]["per_seed"]) & set(summary[y]["per_seed"]))
        if not common:
            return None
        d = np.asarray([summary[x]["per_seed"][s]["average"] - summary[y]["per_seed"][s]["average"] for s in common])
        den = [summary[y]["per_seed"][s]["teacher_total"] for s in common]
        ratio = ("n/a (no teacher)" if min(den) <= 0 else
                 str(np.round([summary[x]["per_seed"][s]["teacher_total"] / v for s, v in zip(common, den)], 2).tolist()))
        return f"| {styles[x][0]} − {styles[y][0]} | {len(common)} | {d.mean():+.3f} | {int((d > 0).sum())}/{len(common)} | {ratio} |"

    best_ibrl = max((a_ for a_ in ("ibrl_hard", "ibrl_soft") if a_ in summary),
                    key=lambda k: np.mean([v["average"] for v in summary[k]["per_seed"].values()]), default=None)
    pairs = [("e1", best_ibrl), ("e1", "rlpd"), ("ibrl_hard", "x2_hard"), ("ibrl_soft", "x2_soft"),
             ("e1", "r50"), ("e1b", "e1"), ("r50", "x2_rand50")]
    plines = ["| Comparison | seeds | Mean curve-average diff | Seeds better | Teacher steps ratio per seed |", "|---|---|---|---|---|"]
    plines += [r for r in (paired(x, y) for x, y in pairs if y) if r]

    md = ["# StackCube: method comparison", "", f"Seeds: {seeds}. Mean ± sample SD over seeds. "
          "Teacher steps = steps the teacher executed. Demos, when supplied, are shared by all arms and not counted. "
          "Steps to x: first eval where the trailing-5 success >= x; runs that never reach x are counted at the last step (see the Reached column).", f"Best IBRL (pre-registered comparator for Q1): {best_ibrl}", "",
          *lines, "", "## Paired comparisons (roadmap section 7)", "", *plines, ""]
    (out / "summary.md").write_text("\n".join(md))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # ---- figures
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    for arm, runs in data.items():
        label, color, ls = styles[arm]
        n = min(len(r["sr"]) for r in runs.values())
        steps = next(iter(runs.values()))["steps"][:n] / 1e6
        curves = np.stack([trailing(r["sr"])[:n] for r in runs.values()])
        mu, sd = curves.mean(0), curves.std(0, ddof=1) if len(curves) > 1 else np.zeros(n)
        axes[0].plot(steps, mu, color=color, ls=ls, label=f"{label} (n={len(runs)})")
        axes[0].fill_between(steps, mu - sd, mu + sd, color=color, alpha=0.15)
        teach = np.stack([r["teacher"][:n] for r in runs.values()]).mean(0) / 1e6
        axes[1].plot(teach, mu, color=color, ls=ls, label=label)
        frac = np.stack([r["frac"][:n] for r in runs.values()])
        if np.isfinite(frac).any():
            axes[2].plot(steps, np.nanmean(frac, 0), color=color, ls=ls, label=label)
    if a.teacher_success is not None:
        tlabel = f"{a.teacher_label} ({a.teacher_success:.1%})"
        axes[0].axhline(a.teacher_success, color="#444444", ls=":", lw=1.6, label=tlabel)
        axes[1].axhline(a.teacher_success, color="#444444", ls=":", lw=1.6)
    axes[0].set(xlabel="Train env steps (M)", ylabel="Eval success (trailing-5)", title="Learning curves")
    axes[1].set(xlabel="Teacher steps executed (M)", ylabel="Eval success (trailing-5)", title="Success vs teacher budget")
    axes[2].set(xlabel="Train env steps (M)", ylabel="Teacher execution fraction", title="Teacher execution fraction")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    if a.title:
        fig.suptitle(a.title, fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        fig.tight_layout()
    fig.savefig(out / "fig_compare.png", dpi=150)
    print("\n".join(md))
    print(f"wrote {out}/summary.md, summary.json, fig_compare.png")


if __name__ == "__main__":
    main()
