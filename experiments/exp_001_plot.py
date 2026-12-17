"""exp_001 plotting and results script: merges exp6 anchors (sac, lqbc, soft_lqbc on n75)
with exp_001 new SAC baselines (e1, jsrl, tgrl on n75).

Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" python experiments/exp_001_plot.py \
      --root runs/tmp2/exp_001/main \
      --anchor-root results/exp_001/exp6_anchors \
      --out-dir results/exp_001 [--partial]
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

TEACHER_SUCCESS_N75 = 0.150

# (arm_key, display_name, color, linestyle, source_group, dir_pattern)
ARMS_SPEC = (
    ("soft_lqbc", "SAC + Soft LQBC (T=0.3, ours)", "#1f77b4", "-", "anchor", "soft_lqbc_n75_s{s}"),
    ("lqbc", "SAC + Hard LQBC (ours)", "#d62728", "-", "anchor", "lqbc_n75_s{s}"),
    ("e1", "SAC + E1 (EMA schedule)", "#2ca02c", "-", "new", "e1_n75_s{s}"),
    ("jsrl", "SAC + JSRL (Curriculum)", "#ff7f0e", "-", "new", "jsrl_n75_s{s}"),
    ("tgrl", "SAC + TGRL (ICML'23)", "#9467bd", "-", "new", "tgrl_n75_s{s}"),
    ("sac", "SAC (no teacher)", "#7f7f7f", "--", "anchor", "sac_s{s}"),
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
    return {
        "completed": status == "completed",
        "steps": np.asarray([float(r["train_env_steps"]) for r in ev]),
        "sr": np.asarray([float(r["eval/success_rate"]) for r in ev]),
        "sr_once": np.asarray([float(r.get("eval/success_once", 0.0)) for r in ev]),
        "tfrac": np.asarray([float(r.get("exec/teacher_fraction", 0.0) or 0.0) for r in ev]),
        "teacher_steps_total": float(st.get("teacher_steps_total", 0) or 0),
        "teacher_queries_total": float(st.get("teacher_queries_total", 0) or 0),
    }


def _mean_sd(runs: List[Dict], key: str):
    max_n = max(len(r[key]) for r in runs)
    longest = max(runs, key=lambda r: len(r[key]))
    x = longest["steps"][:max_n] / 1e6
    arr = np.full((len(runs), max_n), np.nan, dtype=float)
    for i, r in enumerate(runs):
        m = len(r[key])
        arr[i, :m] = r[key][:m]
    mu = np.nanmean(arr, axis=0)
    counts = np.sum(~np.isnan(arr), axis=0)
    sd = np.zeros(max_n, dtype=float)
    valid = counts > 1
    if np.any(valid):
        sd[valid] = np.nanstd(arr[:, valid], axis=0, ddof=1)
    return x, mu, sd


def _fmt_ms(vals: Sequence[float]) -> str:
    if not vals:
        return "—"
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 1:
        return f"{arr[0]:.3f} (n=1)"
    return f"{arr.mean():.3f} ± {arr.std(ddof=1):.3f} (n={len(arr)})"


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="runs/tmp2/exp_001/main")
    ap.add_argument("--anchor-root", default="results/exp_001/exp6_anchors")
    ap.add_argument("--out-dir", default="results/exp_001")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    root = Path(args.root)
    anchor_root = Path(args.anchor_root)
    out_dir = Path(args.out_dir)

    data: Dict[str, Dict[int, Dict]] = {}
    for arm, _, _, _, src, pat in ARMS_SPEC:
        base = anchor_root if src == "anchor" else root
        data[arm] = {}
        for s in seeds:
            r = load_run(base / pat.format(s=s), args.partial)
            if r is not None:
                data[arm][s] = r

    total_expected = len(ARMS_SPEC) * len(seeds)
    completed_count = sum(1 for runs in data.values() for r in runs.values() if r["completed"])
    finished = completed_count == total_expected

    # Plot 1x2 figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharex=True)
    for arm, name, color, ls, _, _ in ARMS_SPEC:
        runs = list(data[arm].values())
        if not runs:
            continue
        x, mu, sd = _mean_sd(runs, "sr")
        axes[0].plot(x, mu, color=color, ls=ls, lw=2.2, label=f"{name} (n={len(runs)})")
        if len(runs) > 1:
            axes[0].fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.14)

        xt, mut, sdt = _mean_sd(runs, "tfrac")
        axes[1].plot(xt, mut, color=color, ls=ls, lw=2.0, label=f"{name} (n={len(runs)})")
        if len(runs) > 1:
            axes[1].fill_between(xt, np.clip(mut - sdt, 0, 1), np.clip(mut + sdt, 0, 1), color=color, alpha=0.12)

    axes[0].axhline(TEACHER_SUCCESS_N75, color="#333333", ls=":", lw=1.4, label=f"BC teacher n75 ({TEACHER_SUCCESS_N75:.1%})")
    axes[0].set(title="Student-alone eval success rate (end, no noise)", xlabel="Train env steps (M)", ylabel="Success rate", ylim=(-0.02, 1.02))
    axes[1].set(title="Training: fraction of env steps executed by teacher", xlabel="Train env steps (M)", ylabel="Teacher execution fraction", ylim=(-0.02, 1.02))
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9, loc="upper left", frameon=False)
    axes[1].legend(fontsize=9, loc="upper right", frameon=False)

    prefix = "" if finished else "NOT FINISHED | "
    fig.suptitle(
        f"{prefix}exp_001: SAC-backbone Baselines vs Hard/Soft LQBC on sparse StackCube-v1 (n75 teacher 15.0%, zero-demo) | Mean ± sample SD",
        fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "fig_exp_001.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # Summary JSON & Markdown
    summary = {"completed_runs": completed_count, "total_expected_runs": total_expected, "arms": {}}
    lines = []
    if not finished:
        lines.append("> **尚未完成 / NOT FINISHED** — 僅含目前已完成或進行中的部分結果。\n")
    lines.append("# exp_001 數值彙整表（`StackCube-v1` sparse，老師 `n75` 15.0%，統一 SAC 骨幹）\n")
    lines.append("| 組別 | 來源 | 成功啟動 (last-5 ≥ 0.5) | 曲線平均 AUC | 最終成功率 (last-5) | 老師執行總步數 | 老師查詢總次數 | 各 seed last-5 |")
    lines.append("|---|---|---|---|---|---|---|---|")

    for arm, name, _, _, src, _ in ARMS_SPEC:
        runs = data[arm]
        aucs = {s: float(r["sr"].mean()) for s, r in runs.items()}
        l5s = {s: float(r["sr"][-5:].mean()) for s, r in runs.items()}
        tsteps = [r["teacher_steps_total"] for r in runs.values()]
        tqueries = [r["teacher_queries_total"] for r in runs.values()]
        solved = sum(1 for v in l5s.values() if v >= 0.5)
        summary["arms"][arm] = {
            "name": name,
            "source": src,
            "seeds": sorted(runs.keys()),
            "solved_count": solved,
            "auc": aucs,
            "last5": l5s,
            "teacher_steps_mean": float(np.mean(tsteps)) if tsteps else None,
            "teacher_queries_mean": float(np.mean(tqueries)) if tqueries else None,
        }
        ts_str = f"{np.mean(tsteps)/1e6:.2f}M" if tsteps else "—"
        tq_str = f"{np.mean(tqueries)/1e6:.2f}M" if tqueries else "—"
        per_s = ", ".join(f"{l5s[s]:.3f}" for s in sorted(l5s)) if l5s else "—"
        src_lbl = "exp6 anchor" if src == "anchor" else "exp_001"
        lines.append(
            f"| `{arm}` ({name}) | {src_lbl} | {solved}/{len(runs)} | {_fmt_ms(list(aucs.values()))} | "
            f"{_fmt_ms(list(l5s.values()))} | {ts_str} | {tq_str} | `{per_s}` |"
        )

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {fig_path}, results.md, results.json ({completed_count}/{total_expected} completed, finished={finished})")


if __name__ == "__main__":
    main()
