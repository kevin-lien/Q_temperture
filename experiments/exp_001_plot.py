"""exp_001 plotting and results script: merges exp6 anchors (sac, lqbc, soft_lqbc)
with exp_001 new SAC baselines (e1, jsrl, tgrl) for one teacher tag (default n75).

Anchor curves exist in the repo only for n75 (results/exp_001/exp6_anchors/) and for
sac (teacher-free, shared by every tag). For other tags, lqbc / soft_lqbc rows in the
table are filled from the per-seed AUC / last-5 in results/exp6/results.json (no curve).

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

TEACHER_SUCCESS_DEFAULT = {
    "n50": 0.066,
    "n75": 0.150,
    "n100": 0.240,
    "n150": 0.377,
    "n200": 0.488,
    "18pctRL": 0.138671875,
}

# (arm_key, display_name, color, linestyle, source_group, dir_pattern)
ARMS_SPEC = (
    ("soft_lqbc", "SAC + Soft LQBC (T=0.3, ours)", "#1f77b4", "-", "anchor", "soft_lqbc_{tag}_s{s}"),
    ("lqbc", "SAC + Hard LQBC (ours)", "#d62728", "-", "anchor", "lqbc_{tag}_s{s}"),
    ("const_bc", "SAC + Const BC (w=0.33)", "#17becf", "-", "new", "const_bc_{tag}_s{s}"),
    ("e1", "SAC + E1 (EMA schedule)", "#2ca02c", "-", "new", "e1_{tag}_s{s}"),
    ("jsrl", "SAC + JSRL (Curriculum)", "#ff7f0e", "-", "new", "jsrl_{tag}_s{s}"),
    ("tgrl", "SAC + TGRL (ICML'23)", "#9467bd", "-", "new", "tgrl_{tag}_s{s}"),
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
    ap.add_argument("--teacher-tag", default="n75")
    ap.add_argument("--teacher-json", default=None, help="teacher .json with success_at_end")
    ap.add_argument("--exp6-results", default="results/exp6/results.json",
                    help="exp6 results.json; fallback numbers for lqbc/soft_lqbc when no anchor curves")
    ap.add_argument("--arms", default="e1 jsrl tgrl", help="new arms that were run (space separated)")
    args = ap.parse_args(argv)
    tag = args.teacher_tag
    new_arms = [a for a in args.arms.split() if a]
    teacher_sr = TEACHER_SUCCESS_DEFAULT.get(tag)
    if args.teacher_json and Path(args.teacher_json).exists():
        teacher_sr = float(json.loads(Path(args.teacher_json).read_text())["success_at_end"])
    exp6 = {}
    if args.exp6_results and Path(args.exp6_results).exists():
        exp6 = json.loads(Path(args.exp6_results).read_text()).get("teachers", {}).get(tag, {})
    arms_spec = [a for a in ARMS_SPEC if a[4] == "anchor" or a[0] in new_arms]

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    root = Path(args.root)
    anchor_root = Path(args.anchor_root)
    out_dir = Path(args.out_dir)

    data: Dict[str, Dict[int, Dict]] = {}
    for arm, _, _, _, src, pat in arms_spec:
        use_new = arm in new_arms
        base = root if use_new else anchor_root
        data[arm] = {}
        for s in seeds:
            r = load_run(base / pat.format(s=s, tag=tag), args.partial)
            if r is not None:
                data[arm][s] = r

    # "finished" = every new run completed (anchors are fixed inputs)
    total_expected = len(new_arms) * len(seeds)
    completed_count = sum(1 for a in new_arms for r in data.get(a, {}).values() if r["completed"])
    finished = completed_count == total_expected

    # Plot 1x2 figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharex=True)
    for arm, name, color, ls, _, _ in arms_spec:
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

    if teacher_sr is not None:
        tkind = "RL teacher" if "RL" in tag else "BC teacher"
        axes[0].axhline(teacher_sr, color="#333333", ls=":", lw=1.4, label=f"{tkind} {tag} ({teacher_sr:.1%})")
    axes[0].set(title="Student-alone eval success rate (end, no noise)", xlabel="Train env steps (M)", ylabel="Success rate", ylim=(-0.02, 1.02))
    axes[1].set(title="Training: fraction of env steps executed by teacher", xlabel="Train env steps (M)", ylabel="Teacher execution fraction", ylim=(-0.02, 1.02))
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9, loc="upper left", frameon=False)
    axes[1].legend(fontsize=9, loc="upper right", frameon=False)

    prefix = "" if finished else "NOT FINISHED | "
    sr_lbl = f" {teacher_sr:.1%}" if teacher_sr is not None else ""
    missing = [a for a in ("soft_lqbc", "lqbc") if not data.get(a)]
    note = f" | {', '.join(missing)}: table only (exp6 results.json)" if missing and exp6 else ""
    fig.suptitle(
        f"{prefix}exp_001: SAC-backbone Baselines vs Hard/Soft LQBC on sparse StackCube-v1 ({tag} teacher{sr_lbl}, zero-demo) | Mean ± sample SD{note}",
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
    lines.append(f"# exp_001 數值彙整表（`StackCube-v1` sparse，老師 `{tag}`{sr_lbl}，統一 SAC 骨幹）\n")
    lines.append("| 組別 | 來源 | 成功啟動 (last-5 ≥ 0.5) | 曲線平均 AUC | 最終成功率 (last-5) | 老師執行總步數 | 老師查詢總次數 | 各 seed last-5 |")
    lines.append("|---|---|---|---|---|---|---|---|")

    for arm, name, _, _, src, _ in arms_spec:
        if arm in new_arms:
            src = "new"
        runs = data[arm]
        aucs = {s: float(r["sr"].mean()) for s, r in runs.items()}
        l5s = {s: float(r["sr"][-5:].mean()) for s, r in runs.items()}
        tsteps = [r["teacher_steps_total"] for r in runs.values()]
        tqueries = [r["teacher_queries_total"] for r in runs.values()]
        if not runs and src == "anchor" and arm in exp6:
            # no anchor curves in the repo for this tag: numbers from exp6 results.json
            aucs = {int(s): float(v) for s, v in exp6[arm]["auc"].items()}
            l5s = {int(s): float(v) for s, v in exp6[arm]["last5"].items()}
            tsteps, tqueries = [0.0] * len(aucs), []
            src = "exp6_table"
        solved = sum(1 for v in l5s.values() if v >= 0.5)
        summary["arms"][arm] = {
            "name": name,
            "source": src,
            "seeds": sorted(l5s.keys()),
            "solved_count": solved,
            "auc": aucs,
            "last5": l5s,
            "teacher_steps_mean": float(np.mean(tsteps)) if tsteps else None,
            "teacher_queries_mean": float(np.mean(tqueries)) if tqueries else None,
        }
        ts_str = f"{np.mean(tsteps)/1e6:.2f}M" if tsteps else "—"
        tq_str = f"{np.mean(tqueries)/1e6:.2f}M" if tqueries else "—"
        per_s = ", ".join(f"{l5s[s]:.3f}" for s in sorted(l5s)) if l5s else "—"
        src_lbl = {"anchor": "exp6 anchor", "exp6_table": "exp6 results.json（無曲線）"}.get(src, "exp_001")
        lines.append(
            f"| `{arm}` ({name}) | {src_lbl} | {solved}/{len(l5s)} | {_fmt_ms(list(aucs.values()))} | "
            f"{_fmt_ms(list(l5s.values()))} | {ts_str} | {tq_str} | `{per_s}` |"
        )

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {fig_path}, results.md, results.json ({completed_count}/{total_expected} completed, finished={finished})")


if __name__ == "__main__":
    main()
