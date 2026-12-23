"""exp_002 plotting and results script: PegInsertionSide-v1 (peg_bc25, 4M steps, 4 seeds).

Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" python experiments/exp_002_plot.py \
      --root runs/tmp2/exp_002/main --out-dir results/exp_002 [--partial]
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

TEACHER_SUCCESS_PEG25 = 0.264

ARMS_SPEC = (
    ("soft_lqbc", "SAC + Soft LQBC (T=0.3, ours)", "#1f77b4", "-"),
    ("lqbc", "SAC + Hard LQBC (ours)", "#d62728", "-"),
    ("const_bc", "SAC + Const BC (w=0.33)", "#17becf", "-"),
    ("e1", "SAC + E1 (EMA schedule)", "#2ca02c", "-"),
    ("jsrl", "SAC + JSRL (Curriculum)", "#ff7f0e", "-"),
    ("tgrl", "SAC + TGRL (ICML'23)", "#9467bd", "-"),
    ("sac", "SAC (no teacher)", "#7f7f7f", "--"),
)
SHARED_ARMS = ("sac",)  # teacher-free arms, stored once under --sac-root and shared by every teacher version


def load_run(run_dir: Path, partial: bool, max_steps: int = 4_000_000) -> Optional[Dict]:
    rj, mj = run_dir / "run.json", run_dir / "metrics.jsonl"
    if not (rj.exists() and mj.exists()):
        return None
    st = json.loads(rj.read_text())
    status = st.get("status")
    if status != "completed" and not partial:
        return None
    rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    ev = [r for r in rows if r.get("eval/success_rate") is not None and float(r["train_env_steps"]) <= max_steps + 25_000]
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
    ap.add_argument("--root", default="runs/tmp2/exp_002/main")
    ap.add_argument("--out-dir", default="results/exp_002")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--teacher-tag", default="peg_bc25")
    ap.add_argument("--teacher-json", default=None)
    ap.add_argument("--sac-root", default="runs/tmp2/exp_002_sac/main",
                    help="Run root of the shared pure-SAC baseline (no teacher); missing runs are simply skipped")
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args(argv)

    teacher_sr = TEACHER_SUCCESS_PEG25 if args.teacher_tag == "peg_bc25" else None
    if args.teacher_json and Path(args.teacher_json).exists():
        tj = json.loads(Path(args.teacher_json).read_text())
        val = tj.get("eval_success_rate", tj.get("success_at_end"))
        if val is not None:
            teacher_sr = float(val)
    tkind = "RL teacher" if ("td3" in args.teacher_tag.lower() or "rl" in args.teacher_tag.lower()) else "BC teacher"

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    root = Path(args.root)
    out_dir = Path(args.out_dir)

    sac_root = Path(args.sac_root)
    data: Dict[str, Dict[int, Dict]] = {}
    for arm, *_ in ARMS_SPEC:
        data[arm] = {}
        arm_root = sac_root if arm in SHARED_ARMS else root
        for s in seeds:
            r = load_run(arm_root / f"{arm}_s{s}", args.partial)
            if r is not None:
                data[arm][s] = r

    total_expected = len(ARMS_SPEC) * len(seeds)
    completed_count = sum(1 for runs in data.values() for r in runs.values() if r["completed"])
    finished = completed_count == total_expected

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharex=True)
    for arm, name, color, ls in ARMS_SPEC:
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
        axes[0].axhline(teacher_sr, color="#333333", ls=":", lw=1.4, label=f"{tkind} {args.teacher_tag} ({teacher_sr:.1%})")
    axes[0].set(title="Student-alone eval success rate (end, no noise)", xlabel="Train env steps (M)", ylabel="Success rate", ylim=(-0.02, 1.02))
    axes[1].set(title="Training: fraction of env steps executed by teacher", xlabel="Train env steps (M)", ylabel="Teacher execution fraction", ylim=(-0.02, 1.02))
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9, loc="upper left", frameon=False)
    axes[1].legend(fontsize=9, loc="upper right", frameon=False)

    prefix = "" if finished else "NOT FINISHED | "
    sr_lbl = f" {teacher_sr:.1%}" if teacher_sr is not None else ""
    fig.suptitle(
        f"{prefix}exp_002: PegInsertionSide-v1 sparse ({args.teacher_tag}{sr_lbl}, zero-demo, SAC, 4M) | Mean ± sample SD",
        fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "fig_exp_002.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {"completed_runs": completed_count, "total_expected_runs": total_expected, "arms": {}}
    lines = []
    if not finished:
        lines.append("> **尚未完成 / NOT FINISHED** — 僅含目前已完成或進行中的部分結果。\n")
    lines.append(f"# exp_002 數值彙整表（`PegInsertionSide-v1` sparse，老師 `{args.teacher_tag}`{sr_lbl}，統一 SAC 骨幹，4M 步）\n")
    lines.append("`sac` 不使用老師，所有老師版本共用同一組 run（`--sac-root`）。\n")
    lines.append("| 組別 | 成功啟動 (last-5 ≥ 0.5) | 曲線平均 AUC | 最終成功率 (last-5) | 老師執行總步數 | 老師查詢總次數 | 各 seed last-5 |")
    lines.append("|---|---|---|---|---|---|---|")

    for arm, name, _, _ in ARMS_SPEC:
        runs = data[arm]
        aucs = {s: float(r["sr"].mean()) for s, r in runs.items()}
        l5s = {s: float(r["sr"][-5:].mean()) for s, r in runs.items()}
        tsteps = [r["teacher_steps_total"] for r in runs.values()]
        tqueries = [r["teacher_queries_total"] for r in runs.values()]
        solved = sum(1 for v in l5s.values() if v >= 0.5)
        summary["arms"][arm] = {
            "name": name,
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
        lines.append(
            f"| `{arm}` ({name}) | {solved}/{len(runs)} | {_fmt_ms(list(aucs.values()))} | "
            f"{_fmt_ms(list(l5s.values()))} | {ts_str} | {tq_str} | `{per_s}` |"
        )

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {fig_path}, results.md, results.json ({completed_count}/{total_expected} completed, finished={finished})")


if __name__ == "__main__":
    main()
