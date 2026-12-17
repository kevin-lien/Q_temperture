"""exp6 plotting and analysis script (roadmap/exp6_sac_lqbc.md).

Produces:
  - fig_exp6_overview.png       : 2x5 grid (row 1: eval/success_rate; row 2: hard accept rate & soft weight)
  - fig_exp6_accept_overlay.png : cross-teacher overlay of hard accept rate & soft weight (H1/H2)
  - results.json / results.md   : mean +- SD tables, per-seed tables, and Section 6 criterion checks

Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" python experiments/exp6_sac_lqbc_plot.py \
      --root runs/tmp2/exp6-sac-lqbc/main --out-dir results/exp6 [--partial]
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
from scipy.stats import spearmanr  # noqa: E402

TEACHERS = ("n50", "n75", "n100", "n150", "n200")
TEACHER_SUCCESS = {
    "n50": 0.066,
    "n75": 0.150,
    "n100": 0.240,
    "n150": 0.377,
    "n200": 0.488,
}
TEACHER_COLORS = {
    "n50": "#8c564b",
    "n75": "#e377c2",
    "n100": "#1f77b4",
    "n150": "#ff7f0e",
    "n200": "#2ca02c",
}
ARM_STYLE = {
    "sac": ("SAC (no teacher)", "#7f7f7f", "--"),
    "lqbc": ("SAC + Hard LQBC", "#d62728", "-"),
    "soft_lqbc": ("SAC + Soft LQBC", "#1f77b4", "-"),
}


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
        "status": status,
        "completed": status == "completed",
        "temperature": st.get("temperature"),
        "steps": np.asarray([float(r["train_env_steps"]) for r in ev]),
        "sr": np.asarray([float(r["eval/success_rate"]) for r in ev]),
        "sr_once": np.asarray([float(r.get("eval/success_once", 0.0)) for r in ev]),
        "acc": np.asarray([float(r.get("bc/accept_rate_hard", np.nan)) for r in ev]),
        "sw_mean": np.asarray([float(r.get("bc/soft_weight_mean", np.nan)) for r in ev]),
        "sw_std": np.asarray([float(r.get("bc/soft_weight_std", np.nan)) for r in ev]),
        "q_mean": np.asarray([float(r.get("train/q_mean", np.nan)) for r in ev]),
    }


def collect(root: Path, seeds: Sequence[int], partial: bool) -> Dict:
    data: Dict = {"sac": {}, "teachers": {t: {"lqbc": {}, "soft_lqbc": {}} for t in TEACHERS}}
    for s in seeds:
        r = load_run(root / f"sac_s{s}", partial)
        if r is not None:
            data["sac"][s] = r
        for t in TEACHERS:
            for arm in ("lqbc", "soft_lqbc"):
                r = load_run(root / f"{arm}_{t}_s{s}", partial)
                if r is not None:
                    data["teachers"][t][arm][s] = r
    return data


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


def plot_overview(data: Dict, out: Path, finished: bool, temp_label: str) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(22, 8.2), sharex=True)
    sac_runs = list(data["sac"].values())

    for col, t in enumerate(TEACHERS):
        ax_sr = axes[0, col]
        ax_bc = axes[1, col]

        if sac_runs:
            x, mu, sd = _mean_sd(sac_runs, "sr")
            lbl, c, ls = ARM_STYLE["sac"]
            ax_sr.plot(x, mu, color=c, ls=ls, lw=2, label=f"{lbl} (n={len(sac_runs)})")
            if len(sac_runs) > 1:
                ax_sr.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=c, alpha=0.15)

        for arm in ("lqbc", "soft_lqbc"):
            runs = list(data["teachers"][t][arm].values())
            if not runs:
                continue
            lbl, c, ls = ARM_STYLE[arm]
            x, mu, sd = _mean_sd(runs, "sr")
            ax_sr.plot(x, mu, color=c, ls=ls, lw=2, label=f"{lbl} (n={len(runs)})")
            if len(runs) > 1:
                ax_sr.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=c, alpha=0.15)

            # Bottom panel: hard accept rate for both, plus soft weight mean for soft_lqbc
            x_a, mu_a, sd_a = _mean_sd(runs, "acc")
            ax_bc.plot(x_a, mu_a, color=c, ls="-", lw=1.8, label=f"{arm} hard acc")
            if len(runs) > 1:
                ax_bc.fill_between(x_a, np.clip(mu_a - sd_a, 0, 1), np.clip(mu_a + sd_a, 0, 1), color=c, alpha=0.12)
            if arm == "soft_lqbc":
                x_w, mu_w, sd_w = _mean_sd(runs, "sw_mean")
                ax_bc.plot(x_w, mu_w, color="#17becf", ls="--", lw=1.8, label="soft weight mean")
                if len(runs) > 1:
                    ax_bc.fill_between(x_w, np.clip(mu_w - sd_w, 0, 1), np.clip(mu_w + sd_w, 0, 1), color="#17becf", alpha=0.12)

        ts = TEACHER_SUCCESS[t]
        ax_sr.axhline(ts, color="#333333", ls=":", lw=1.2, label=f"BC teacher {t} ({ts:.1%})")
        ax_sr.set_title(f"{t} (teacher {ts:.1%})", fontsize=11, fontweight="bold")
        ax_sr.set_ylim(-0.02, 1.02)
        ax_sr.grid(alpha=0.25)
        ax_sr.spines[["top", "right"]].set_visible(False)

        ax_bc.set_ylim(-0.02, 0.75)
        ax_bc.set_xlabel("Train env steps (M)")
        ax_bc.grid(alpha=0.25)
        ax_bc.spines[["top", "right"]].set_visible(False)

        if col == 0:
            ax_sr.set_ylabel("Eval success rate (end)")
            ax_bc.set_ylabel("BC accept rate / weight")
            ax_sr.legend(fontsize=8, loc="upper left", frameon=False)
            ax_bc.legend(fontsize=8, loc="upper right", frameon=False)

    prefix = "" if finished else "NOT FINISHED | "
    fig.suptitle(
        f"{prefix}exp6: SAC + Hard/Soft LQBC on sparse StackCube-v1 (γ=0.99, zero-demo, {temp_label}) | Mean ± sample SD",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_accept_overlay(data: Dict, out: Path, finished: bool, temp_label: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), sharex=True)
    for t in TEACHERS:
        c = TEACHER_COLORS[t]
        ts = TEACHER_SUCCESS[t]
        lbl = f"{t} ({ts:.1%})"

        lq_runs = list(data["teachers"][t]["lqbc"].values())
        if lq_runs:
            x, mu, sd = _mean_sd(lq_runs, "acc")
            axes[0].plot(x, mu, color=c, lw=2, label=f"{lbl} (n={len(lq_runs)})")
            if len(lq_runs) > 1:
                axes[0].fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=c, alpha=0.12)

        sf_runs = list(data["teachers"][t]["soft_lqbc"].values())
        if sf_runs:
            x, mu, sd = _mean_sd(sf_runs, "sw_mean")
            axes[1].plot(x, mu, color=c, lw=2, label=f"{lbl} (n={len(sf_runs)})")
            if len(sf_runs) > 1:
                axes[1].fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=c, alpha=0.12)

            x2, mu2, sd2 = _mean_sd(sf_runs, "sw_std")
            axes[2].plot(x2, mu2, color=c, lw=2, label=f"{lbl} (n={len(sf_runs)})")
            if len(sf_runs) > 1:
                axes[2].fill_between(x2, np.clip(mu2 - sd2, 0, 1), np.clip(mu2 + sd2, 0, 1), color=c, alpha=0.12)

    axes[0].set(title="Hard LQBC: E[1[ΔQ > 0]]", xlabel="Train env steps (M)", ylabel="Accept rate", ylim=(-0.02, 0.75))
    axes[1].set(title=f"Soft LQBC ({temp_label}): E[σ(ΔQ / T)]", xlabel="Train env steps (M)", ylabel="Mean soft weight", ylim=(-0.02, 0.75))
    axes[2].set(title=f"Soft LQBC ({temp_label}): Std[σ(ΔQ / T)]", xlabel="Train env steps (M)", ylabel="Std of soft weight", ylim=(-0.02, 0.52))
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=9, loc="upper right", frameon=False)
    prefix = "" if finished else "NOT FINISHED | "
    fig.suptitle(f"{prefix}exp6: BC Accept Rate & Soft Weight Dynamics across Teacher Strengths | Mean ± sample SD", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def summarize(data: Dict, seeds: Sequence[int]) -> Dict:
    def _late_mask(r: Dict) -> np.ndarray:
        m = r["steps"] >= 2_000_000
        return m if m.any() else np.ones_like(r["steps"], dtype=bool)

    sac_auc = {s: float(r["sr"].mean()) for s, r in data["sac"].items()}
    sac_last5 = {s: float(r["sr"][-5:].mean()) for s, r in data["sac"].items()}

    summary: Dict = {
        "sac": {
            "seeds": sorted(data["sac"].keys()),
            "auc": sac_auc,
            "last5": sac_last5,
        },
        "teachers": {},
        "criteria": {},
    }

    lq_late_acc_means = []
    sf_late_sw_means = []
    sf_late_acc_means = []
    teacher_strengths_lq = []
    teacher_strengths_sf = []

    soft_wins_auc = 0
    hard_wins_auc = 0
    soft_wins_last5 = 0
    hard_wins_last5 = 0

    for t in TEACHERS:
        ts_entry: Dict = {"teacher_success": TEACHER_SUCCESS[t]}
        for arm in ("lqbc", "soft_lqbc"):
            runs = data["teachers"][t][arm]
            aucs = {s: float(r["sr"].mean()) for s, r in runs.items()}
            last5s = {s: float(r["sr"][-5:].mean()) for s, r in runs.items()}
            late_acc = {s: float(np.nanmean(r["acc"][_late_mask(r)])) for s, r in runs.items()}
            late_sw = {s: float(np.nanmean(r["sw_mean"][_late_mask(r)])) for s, r in runs.items()}
            late_sw_std = {s: float(np.nanmean(r["sw_std"][_late_mask(r)])) for s, r in runs.items()}
            # Criterion 1 vs SAC
            shared_sac = sorted(set(runs.keys()) & set(sac_auc.keys()))
            vs_sac_wins = sum(1 for s in shared_sac if aucs[s] > sac_auc[s])
            auc_diff_sac = (
                float(np.mean([aucs[s] for s in shared_sac]) - np.mean([sac_auc[s] for s in shared_sac]))
                if shared_sac else None
            )
            ts_entry[arm] = {
                "seeds": sorted(runs.keys()),
                "auc": aucs,
                "last5": last5s,
                "late_accept_hard": late_acc,
                "late_soft_weight_mean": late_sw,
                "late_soft_weight_std": late_sw_std,
                "auc_diff_vs_sac": auc_diff_sac,
                "wins_vs_sac": vs_sac_wins,
                "n_shared_sac": len(shared_sac),
                "c1_effective_accel": bool(
                    auc_diff_sac is not None and auc_diff_sac >= 0.05 and len(shared_sac) >= 4 and vs_sac_wins >= 3
                ),
            }
            if runs:
                if arm == "lqbc":
                    teacher_strengths_lq.append(TEACHER_SUCCESS[t])
                    lq_late_acc_means.append(float(np.mean(list(late_acc.values()))))
                else:
                    teacher_strengths_sf.append(TEACHER_SUCCESS[t])
                    sf_late_sw_means.append(float(np.mean(list(late_sw.values()))))
                    sf_late_acc_means.append(float(np.mean(list(late_acc.values()))))

        # Criterion 4: paired soft_lqbc - lqbc
        shared = sorted(set(data["teachers"][t]["lqbc"].keys()) & set(data["teachers"][t]["soft_lqbc"].keys()))
        if shared:
            d_auc = [ts_entry["soft_lqbc"]["auc"][s] - ts_entry["lqbc"]["auc"][s] for s in shared]
            d_l5 = [ts_entry["soft_lqbc"]["last5"][s] - ts_entry["lqbc"]["last5"][s] for s in shared]
            m_auc = float(np.mean(d_auc))
            m_l5 = float(np.mean(d_l5))
            pos_auc = sum(1 for d in d_auc if d > 0)
            neg_auc = sum(1 for d in d_auc if d < 0)
            pos_l5 = sum(1 for d in d_l5 if d > 0)
            neg_l5 = sum(1 for d in d_l5 if d < 0)
            if len(shared) >= 4 and pos_auc >= 3 and m_auc >= 0.03:
                soft_wins_auc += 1
            if len(shared) >= 4 and neg_auc >= 3 and m_auc <= -0.03:
                hard_wins_auc += 1
            if len(shared) >= 4 and pos_l5 >= 3 and m_l5 >= 0.03:
                soft_wins_last5 += 1
            if len(shared) >= 4 and neg_l5 >= 3 and m_l5 <= -0.03:
                hard_wins_last5 += 1
            ts_entry["paired_soft_minus_hard"] = {
                "seeds": shared,
                "auc_diff_mean": m_auc,
                "auc_soft_wins": pos_auc,
                "last5_diff_mean": m_l5,
                "last5_soft_wins": pos_l5,
            }
        summary["teachers"][t] = ts_entry

    # Criterion 2: n50 lqbc last5 >= sac last5 - 0.05
    n50_lq = summary["teachers"]["n50"]["lqbc"]["last5"]
    c2_pass = None
    if n50_lq and sac_last5:
        c2_pass = bool(np.mean(list(n50_lq.values())) >= np.mean(list(sac_last5.values())) - 0.05)

    # Criterion 3: Spearman rho >= 0.8 across n50..n200
    rho_hard = float(spearmanr(teacher_strengths_lq, lq_late_acc_means).statistic) if len(lq_late_acc_means) == 5 else None
    rho_soft_w = float(spearmanr(teacher_strengths_sf, sf_late_sw_means).statistic) if len(sf_late_sw_means) == 5 else None
    rho_soft_acc = float(spearmanr(teacher_strengths_sf, sf_late_acc_means).statistic) if len(sf_late_acc_means) == 5 else None

    summary["criteria"] = {
        "c2_n50_no_degradation": c2_pass,
        "c3_spearman_hard_accept": rho_hard,
        "c3_spearman_soft_weight": rho_soft_w,
        "c3_spearman_soft_hard_accept": rho_soft_acc,
        "c3_pass_hard": bool(rho_hard is not None and rho_hard >= 0.8),
        "c3_pass_soft": bool(rho_soft_w is not None and rho_soft_w >= 0.8),
        "c4_soft_wins_auc": soft_wins_auc,
        "c4_hard_wins_auc": hard_wins_auc,
        "c4_soft_wins_last5": soft_wins_last5,
        "c4_hard_wins_last5": hard_wins_last5,
    }
    return summary


def write_results_md(summary: Dict, out: Path, finished: bool) -> None:
    lines = []
    if not finished:
        lines.append("> **尚未完成 / NOT FINISHED** — 僅為目前已完成或進行中的部分結果。\n")
    lines.append("# exp6 數值彙整表\n")
    lines.append("## 1. 效能與後期 BC Accept Rate（2.0M–3.0M 平均）\n")
    lines.append("| 老師 | 老師成功率 | 組別 | 曲線平均 (AUC) | 最終成功率 (last-5) | 後期 Hard Accept | 後期 Soft Weight | 後期 Soft Std |")
    lines.append("|---|---|---|---|---|---|---|---|")

    sac_a = list(summary["sac"]["auc"].values())
    sac_l = list(summary["sac"]["last5"].values())
    lines.append(f"| — | — | `sac` | {_fmt_ms(sac_a)} | {_fmt_ms(sac_l)} | — | — | — |")

    for t in TEACHERS:
        te = summary["teachers"][t]
        ts = f"{te['teacher_success']:.1%}"
        for arm in ("lqbc", "soft_lqbc"):
            ae = te[arm]
            lines.append(
                f"| `{t}` | {ts} | `{arm}` | {_fmt_ms(list(ae['auc'].values()))} | "
                f"{_fmt_ms(list(ae['last5'].values()))} | {_fmt_ms(list(ae['late_accept_hard'].values()))} | "
                f"{_fmt_ms(list(ae['late_soft_weight_mean'].values()))} | {_fmt_ms(list(ae['late_soft_weight_std'].values()))} |"
            )

    lines.append("\n## 2. 配對差（`soft_lqbc − lqbc`）\n")
    lines.append("| 老師 | AUC 差值 | AUC soft 勝出 seeds | Last-5 差值 | Last-5 soft 勝出 seeds |")
    lines.append("|---|---|---|---|---|")
    for t in TEACHERS:
        p = summary["teachers"][t].get("paired_soft_minus_hard")
        if p:
            n = len(p["seeds"])
            lines.append(
                f"| `{t}` | {p['auc_diff_mean']:+.3f} | {p['auc_soft_wins']}/{n} | "
                f"{p['last5_diff_mean']:+.3f} | {p['last5_soft_wins']}/{n} |"
            )

    c = summary["criteria"]
    lines.append("\n## 3. 判讀標準自動檢核（roadmap §6）\n")
    lines.append(f"- **C2（`n50` 不劣化）**：`{c['c2_n50_no_degradation']}`")
    lines.append(f"- **C3（H2 單調性 Spearman ρ ≥ 0.8）**：hard accept ρ = `{c['c3_spearman_hard_accept']}` (`{c['c3_pass_hard']}`), soft weight ρ = `{c['c3_spearman_soft_weight']}` (`{c['c3_pass_soft']}`)")
    lines.append(
        f"- **C4（Soft vs. Hard 勝負）**：AUC soft 勝 `{c['c4_soft_wins_auc']}/5`、hard 勝 `{c['c4_hard_wins_auc']}/5`；"
        f"Last-5 soft 勝 `{c['c4_soft_wins_last5']}/5`、hard 勝 `{c['c4_hard_wins_last5']}/5`"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="runs/tmp2/exp6-sac-lqbc/main")
    ap.add_argument("--out-dir", default="results/exp6")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    root = Path(args.root)
    out_dir = Path(args.out_dir)
    data = collect(root, seeds, args.partial)

    # Detect temperature from completed/partial soft_lqbc runs
    temps = {
        r["temperature"]
        for t in TEACHERS
        for r in data["teachers"][t]["soft_lqbc"].values()
        if r.get("temperature") is not None
    }
    temp_label = f"T={next(iter(temps)):g}" if len(temps) == 1 else f"T={sorted(temps)}"

    total_expected = len(seeds) * (1 + 2 * len(TEACHERS))
    completed_count = sum(1 for r in data["sac"].values() if r["completed"]) + sum(
        1 for t in TEACHERS for arm in ("lqbc", "soft_lqbc") for r in data["teachers"][t][arm].values() if r["completed"]
    )
    finished = completed_count == total_expected

    plot_overview(data, out_dir / "fig_exp6_overview.png", finished, temp_label)
    plot_accept_overlay(data, out_dir / "fig_exp6_accept_overlay.png", finished, temp_label)
    summary = summarize(data, seeds)
    summary["completed_runs"] = completed_count
    summary["total_expected_runs"] = total_expected
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_results_md(summary, out_dir / "results.md", finished)
    print(f"Wrote exp6 plots and tables to {out_dir} ({completed_count}/{total_expected} completed, finished={finished})")


if __name__ == "__main__":
    main()
