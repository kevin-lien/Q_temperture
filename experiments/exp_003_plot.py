"""exp_003 plotting and summary script: BC weight (lambda2) sensitivity sweep
(Soft LQBC T=0.3 vs. RL + BC without Q-filter, const_bc w=1.0).

Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" python experiments/exp_003_plot.py \
      --root runs/tmp2/exp_003/stackcube_18pctRL/main \
      --out-dir results/exp_003/stackcube_18pctRL [--partial]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ARMS = (
    ("soft_lqbc", "Soft LQBC (T=0.3, ours)", "#1f77b4", "o", "-"),
    ("const_bc", "RL + BC (no Q-filter, w=1.0)", "#d62728", "s", "-"),
)


def load_run(run_dir: Path, partial: bool) -> Optional[Dict]:
    rj, mj = run_dir / "run.json", run_dir / "metrics.jsonl"
    if not (rj.exists() and mj.exists()):
        return None
    st = json.loads(rj.read_text())
    status = st.get("status")
    if status != "completed" and not partial:
        return None
    rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    ev = [r for r in rows if r.get("eval/success_rate") is not None]
    if not ev:
        return None
    sr = np.asarray([float(r["eval/success_rate"]) for r in ev])
    return {
        "completed": status == "completed",
        "steps": np.asarray([float(r["train_env_steps"]) for r in ev]) / 1e6,
        "sr": sr,
        "auc": float(sr.mean()),
        "last5": float(sr[-5:].mean()),
    }


def _fmt_ms(vals: Sequence[float]) -> str:
    if not vals:
        return "—"
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 1:
        return f"{arr[0]:.3f} (n=1)"
    return f"{arr.mean():.3f} ± {arr.std(ddof=1):.3f} (n={len(arr)})"


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="runs/tmp2/exp_003/stackcube_18pctRL/main")
    ap.add_argument("--reuse-soft-l1-dir", default="runs/tmp2/exp_001_18pctRL/main")
    ap.add_argument("--setting", default="stackcube_18pctRL")
    ap.add_argument("--teacher-sr", type=float, default=0.138671875)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--lambdas", default="0.01,0.03,0.1,0.3,1.0,3.0,10.0,30.0")
    ap.add_argument("--out-dir", default="results/exp_003/stackcube_18pctRL")
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.root)
    reuse_root = Path(args.reuse_soft_l1_dir)
    out_dir = Path(args.out_dir)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lambdas_str = [x.strip() for x in args.lambdas.split(",") if x.strip()]
    lambdas = [float(x) for x in lambdas_str]

    data: Dict[str, Dict[str, Dict[int, Dict]]] = {a: {l: {} for l in lambdas_str} for a, *_ in ARMS}
    for arm, *_ in ARMS:
        for l_str in lambdas_str:
            for s in seeds:
                d = root / f"{arm}_l{l_str}_s{s}"
                if args.setting == "stackcube_18pctRL" and arm == "soft_lqbc" and l_str == "1.0" and not (d / "run.json").exists():
                    d = reuse_root / f"soft_lqbc_18pctRL_s{s}"
                r = load_run(d, args.partial)
                if r is not None:
                    data[arm][l_str][s] = r

    total_expected = len(ARMS) * len(lambdas_str) * len(seeds)
    completed_count = sum(
        1 for arm, *_ in ARMS for l_str in lambdas_str for r in data[arm][l_str].values() if r["completed"]
    )
    finished = completed_count == total_expected
    prefix = "" if finished else "NOT FINISHED | "

    # 1. Main figure: Last-5 SR & AUC vs log(lambda2)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True)
    for arm, label, color, marker, ls in ARMS:
        xs, l5_mu, l5_sd, auc_mu, auc_sd = [], [], [], [], []
        for l_val, l_str in zip(lambdas, lambdas_str):
            runs = list(data[arm][l_str].values())
            if not runs:
                continue
            xs.append(l_val)
            l5s = [r["last5"] for r in runs]
            aucs = [r["auc"] for r in runs]
            l5_mu.append(float(np.mean(l5s)))
            l5_sd.append(float(np.std(l5s, ddof=1)) if len(l5s) > 1 else 0.0)
            auc_mu.append(float(np.mean(aucs)))
            auc_sd.append(float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0)
        if xs:
            xs_a = np.asarray(xs)
            axes[0].errorbar(xs_a, l5_mu, yerr=l5_sd if max(l5_sd) > 0 else None,
                             color=color, marker=marker, ls=ls, lw=2.2, ms=7, capsize=4, label=label)
            axes[1].errorbar(xs_a, auc_mu, yerr=auc_sd if max(auc_sd) > 0 else None,
                             color=color, marker=marker, ls=ls, lw=2.2, ms=7, capsize=4, label=label)

    for ax, ttl, ylab in (
        (axes[0], "Final Success Rate (last-5 eval mean)", "Last-5 success rate"),
        (axes[1], "Learning Curve Area (AUC)", "Mean success rate (AUC)"),
    ):
        ax.set_xscale("log")
        ax.set_xticks(lambdas)
        ax.set_xticklabels(lambdas_str)
        ax.axhline(args.teacher_sr, color="#333333", ls=":", lw=1.3, label=f"Teacher ({args.teacher_sr:.1%})")
        if ax is axes[0]:
            ax.axhline(0.85, color="#888888", ls="--", lw=1.0, alpha=0.6, label="High-perf threshold (0.85)")
        ax.set(title=ttl, xlabel=r"BC weight $\lambda_2$ (log scale)", ylabel=ylab, ylim=(-0.02, 1.04))
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=9, loc="lower left", frameon=False)

    seed_lbl = f"seeds={args.seeds} (n={len(seeds)})"
    fig.suptitle(f"{prefix}exp_003 ({args.setting}): Soft LQBC vs. RL+BC (no Q-filter) across $\\lambda_2$ | {seed_lbl}", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_sweep = out_dir / "fig_exp_003_lambda_sweep.png"
    fig.savefig(fig_sweep, dpi=150)
    plt.close(fig)

    # 2. Per-lambda learning curves grid
    ncols = 4 if len(lambdas_str) > 6 else 3
    nrows = int(np.ceil(len(lambdas_str) / ncols))
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.0 * nrows), sharex=True, sharey=True)
    axes_flat = np.asarray(axes2).reshape(-1)
    for idx, l_str in enumerate(lambdas_str):
        ax = axes_flat[idx]
        for arm, label, color, _, ls in ARMS:
            runs = list(data[arm][l_str].values())
            if not runs:
                continue
            max_n = max(len(r["sr"]) for r in runs)
            x = max(runs, key=lambda r: len(r["sr"]))["steps"][:max_n]
            arr = np.full((len(runs), max_n), np.nan)
            for i, r in enumerate(runs):
                arr[i, : len(r["sr"])] = r["sr"]
            mu = np.nanmean(arr, axis=0)
            ax.plot(x, mu, color=color, ls=ls, lw=2.0, label=f"{label} (n={len(runs)})")
            if len(runs) > 1:
                sd = np.nanstd(arr, axis=0, ddof=1)
                ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.14)
        ax.axhline(args.teacher_sr, color="#333333", ls=":", lw=1.1)
        ax.set_title(rf"$\lambda_2 = {l_str}$", fontsize=11)
        ax.set_ylim(-0.02, 1.04)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if idx % ncols == 0:
            ax.set_ylabel("Eval success rate")
        if idx >= (nrows - 1) * ncols:
            ax.set_xlabel("Train env steps (M)")
        if idx == 0:
            ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    for j in range(len(lambdas_str), len(axes_flat)):
        axes_flat[j].set_visible(False)
    fig2.suptitle(f"{prefix}exp_003 ({args.setting}): Learning Curves by $\\lambda_2$ | {seed_lbl}", fontsize=12.5)
    fig2.tight_layout(rect=(0, 0, 1, 0.94))
    fig_curves = out_dir / "fig_exp_003_curves.png"
    fig2.savefig(fig_curves, dpi=150)
    plt.close(fig2)

    # 3. Markdown & JSON tables
    summary = {"setting": args.setting, "completed_runs": completed_count, "total_expected_runs": total_expected, "arms": {}}
    lines = []
    if not finished:
        lines.append("> **尚未完成 / NOT FINISHED** — 僅含目前已完成或進行中的部分結果。\n")
    lines.append(f"# exp_003 數值彙整表（`{args.setting}`，seeds `{args.seeds}`）\n")
    lines.append("| $\\lambda_2$ | `soft_lqbc` AUC | `soft_lqbc` Last-5 | `const_bc` (no Q-filter) AUC | `const_bc` (no Q-filter) Last-5 |")
    lines.append("|---:|---:|---:|---:|---:|")
    for l_str in lambdas_str:
        s_runs = list(data["soft_lqbc"][l_str].values())
        c_runs = list(data["const_bc"][l_str].values())
        lines.append(
            f"| `{l_str}` | {_fmt_ms([r['auc'] for r in s_runs])} | {_fmt_ms([r['last5'] for r in s_runs])} "
            f"| {_fmt_ms([r['auc'] for r in c_runs])} | {_fmt_ms([r['last5'] for r in c_runs])} |"
        )
    for arm, *_ in ARMS:
        summary["arms"][arm] = {
            l_str: {
                "auc": {s: r["auc"] for s, r in data[arm][l_str].items()},
                "last5": {s: r["last5"] for s, r in data[arm][l_str].items()},
            }
            for l_str in lambdas_str
        }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {fig_sweep}, {fig_curves}, results.md, results.json ({completed_count}/{total_expected} completed, finished={finished})")


if __name__ == "__main__":
    main()
