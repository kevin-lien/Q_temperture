"""Analysis & plotting for Soft IBRL (ibrl_soft) under unified SAC + zero-demo protocol.

Reads runs/tmp2/exp_ibrl_sac/main/ and writes (CPU-only):
  - results/exp_ibrl_sac/results.json
  - results/exp_ibrl_sac/results.md
  - results/exp_ibrl_sac/fig_ibrl_sac.png

Usage:
  CUDA_VISIBLE_DEVICES="" /tmp2/ronaldou/Q_temperture/environments/maniskill3-b21/bin/python \
      experiments/exp_ibrl_sac_results.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = ROOT / "runs" / "tmp2" / "exp_ibrl_sac" / "main"
DEFAULT_OUT = ROOT / "results" / "exp_ibrl_sac"

SETTINGS: List[Dict[str, Any]] = [
    dict(key="stackcube_rl14", label="StackCube | RL (14.5%)", task="StackCube-v1", kind="RL", teacher_sr=0.145, max_steps=3_000_000),
    dict(key="stackcube_n75", label="StackCube | BC (12.3%)", task="StackCube-v1", kind="BC", teacher_sr=0.123, max_steps=3_000_000),
    dict(key="peginsertion_peg_rl22", label="PegInsertion | RL (18.6%)", task="PegInsertionSide-v1", kind="RL", teacher_sr=0.186, max_steps=4_000_000),
    dict(key="peginsertion_peg_bc25", label="PegInsertion | BC (26.4%)", task="PegInsertionSide-v1", kind="BC", teacher_sr=0.264, max_steps=4_000_000),
    dict(key="antmaze_td3_19pct", label="AntMaze | RL (22.5%)", task="AntMaze-UMaze", kind="RL", teacher_sr=0.225, max_steps=2_000_000),
    dict(key="antmaze_n100", label="AntMaze | BC (19.1%)", task="AntMaze-UMaze", kind="BC", teacher_sr=0.191, max_steps=2_000_000),
    dict(key="adroit_pen_n5", label="Adroit Pen | BC (27.3%)", task="Adroit Pen", kind="BC", teacher_sr=0.273, max_steps=1_000_000),
]
SEEDS = (0, 1, 2)
SENSITIVITY = [("stackcube_n75", "10.0", 0), ("stackcube_rl14", "10.0", 0)]


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def _read_metrics(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _mean_sd(vals: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not vals:
        return None, None
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return m, sd


def _fmt(m: Optional[float], sd: Optional[float], n: int) -> str:
    if m is None:
        return "—"
    if sd is None or n <= 1:
        return f"{m:.3f} (n={n})"
    return f"{m:.3f} ± {sd:.3f}"


def summarize_run(run_dir: Path, expected_steps: int) -> Dict[str, Any]:
    rj = _read_json(run_dir / "run.json")
    rows = _read_metrics(run_dir / "metrics.jsonl")
    ev = [r for r in rows if "eval/success_rate" in r and "train_env_steps" in r]
    status = rj.get("status", "missing")
    nums = [
        float(v)
        for r in ev
        for v in r.values()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    nans = sum(1 for v in nums if not math.isfinite(v))
    sr = [float(r["eval/success_rate"]) for r in ev]
    once = [float(r["eval/success_once"]) for r in ev]
    dep_sr = [float(r["eval_deployed/success_rate"]) for r in ev if "eval_deployed/success_rate" in r]
    dep_tf = [float(r["eval_deployed/teacher_fraction"]) for r in ev if "eval_deployed/teacher_fraction" in r]
    exec_tf = [float(r["exec/teacher_fraction"]) for r in ev if "exec/teacher_fraction" in r]
    boot_tf = [float(r["exec/boot_teacher_fraction"]) for r in ev if "exec/boot_teacher_fraction" in r]
    steps_done = int(rj.get("train_env_steps", 0))
    ok = status == "completed" and steps_done >= expected_steps and nans == 0 and len(ev) > 0
    return {
        "status": status,
        "ok": ok,
        "train_env_steps": steps_done,
        "nans": nans,
        "num_evals": len(ev),
        "auc": float(np.mean(sr)) if sr else None,
        "last5": float(np.mean(sr[-5:])) if sr else None,
        "once_auc": float(np.mean(once)) if once else None,
        "once_last5": float(np.mean(once[-5:])) if once else None,
        "deployed_auc": float(np.mean(dep_sr)) if dep_sr else None,
        "deployed_last5": float(np.mean(dep_sr[-5:])) if dep_sr else None,
        "deployed_teacher_frac_mean": float(np.mean(dep_tf)) if dep_tf else None,
        "exec_teacher_frac_mean": float(np.mean(exec_tf)) if exec_tf else None,
        "exec_teacher_frac_total": rj.get("teacher_fraction_total"),
        "boot_teacher_frac_mean": float(np.mean(boot_tf)) if boot_tf else None,
        "boot_teacher_frac_last5": float(np.mean(boot_tf[-5:])) if boot_tf else None,
        "teacher_steps_total": rj.get("teacher_steps_total"),
        "teacher_queries_total": rj.get("teacher_queries_total"),
        "teacher_boot_queries": rj.get("teacher_boot_queries"),
        "elapsed_seconds": rj.get("elapsed_seconds"),
        "steps_curve": [int(r["train_env_steps"]) for r in ev],
        "sr_curve": sr,
        "deployed_sr_curve": dep_sr,
        "exec_tf_curve": exec_tf,
        "boot_tf_curve": boot_tf,
    }


def _curve_mean_sd(runs: List[Dict[str, Any]], curve_key: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    curves = [(np.asarray(r["steps_curve"], dtype=float), np.asarray(r[curve_key], dtype=float))
              for r in runs if r[curve_key] and len(r["steps_curve"]) == len(r[curve_key])]
    if not curves:
        return None
    all_steps = sorted({float(x) for xs, _ in curves for x in xs})
    idx = {x: i for i, x in enumerate(all_steps)}
    mat = np.full((len(curves), len(all_steps)), np.nan)
    for row_i, (xs, ys) in enumerate(curves):
        for x, y in zip(xs, ys):
            mat[row_i, idx[float(x)]] = y
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu = np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0, ddof=1)
    cnt = np.sum(~np.isnan(mat), axis=0)
    sd = np.where(cnt >= 2, sd, np.nan)
    return np.asarray(all_steps) / 1e6, mu, sd, len(curves)


def load_all(main_root: Path) -> Tuple[Dict[str, Any], int, int]:
    summary: Dict[str, Any] = {"settings": {}, "sensitivity_T10": {}}
    completed = 0
    total = 0
    for spec in SETTINGS:
        key = spec["key"]
        per_seed = {}
        for s in SEEDS:
            total += 1
            r = summarize_run(main_root / key / f"T0.3_s{s}", spec["max_steps"])
            if r["ok"]:
                completed += 1
            per_seed[str(s)] = r
        done_runs = [r for r in per_seed.values() if r["ok"] and r["auc"] is not None]
        auc_m, auc_sd = _mean_sd([r["auc"] for r in done_runs])
        l5_m, l5_sd = _mean_sd([r["last5"] for r in done_runs])
        dep_auc_m, dep_auc_sd = _mean_sd([r["deployed_auc"] for r in done_runs if r["deployed_auc"] is not None])
        dep_l5_m, dep_l5_sd = _mean_sd([r["deployed_last5"] for r in done_runs if r["deployed_last5"] is not None])
        exec_tf_m, _ = _mean_sd([r["exec_teacher_frac_total"] for r in done_runs if r["exec_teacher_frac_total"] is not None])
        boot_tf_m, _ = _mean_sd([r["boot_teacher_frac_mean"] for r in done_runs if r["boot_teacher_frac_mean"] is not None])
        t_steps_m, _ = _mean_sd([r["teacher_steps_total"] for r in done_runs if r["teacher_steps_total"] is not None])
        summary["settings"][key] = {
            **spec,
            "n_done": len(done_runs),
            "n_total": len(SEEDS),
            "solved_count": sum(1 for r in done_runs if (r["last5"] or 0.0) >= 0.5),
            "auc_mean": auc_m,
            "auc_sd": auc_sd,
            "last5_mean": l5_m,
            "last5_sd": l5_sd,
            "deployed_auc_mean": dep_auc_m,
            "deployed_auc_sd": dep_auc_sd,
            "deployed_last5_mean": dep_l5_m,
            "deployed_last5_sd": dep_l5_sd,
            "exec_teacher_frac_total_mean": exec_tf_m,
            "boot_teacher_frac_mean": boot_tf_m,
            "teacher_steps_total_mean": t_steps_m,
            "seeds": per_seed,
        }
    for key, temp, s in SENSITIVITY:
        total += 1
        spec = next(x for x in SETTINGS if x["key"] == key)
        r = summarize_run(main_root / key / f"T{temp}_s{s}", spec["max_steps"])
        if r["ok"]:
            completed += 1
        summary["sensitivity_T10"][f"{key}_s{s}"] = r
    return summary, completed, total


def plot_figure(summary: Dict[str, Any], out_path: Path, completed: int, total: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.8))
    axes_flat = axes.flat

    for idx, spec in enumerate(SETTINGS):
        ax = axes_flat[idx]
        entry = summary["settings"][spec["key"]]
        runs = [r for r in entry["seeds"].values() if r["sr_curve"]]
        ms_stu = _curve_mean_sd(runs, "sr_curve")
        ms_dep = _curve_mean_sd(runs, "deployed_sr_curve")
        if ms_stu is not None:
            x, mu, sd, n = ms_stu
            ax.plot(x, mu, color="#1f77b4", lw=2.3, label=f"Student only μ_π (n={n}, AUC={entry['auc_mean']:.3f})" if entry["auc_mean"] is not None else f"Student only (n={n})")
            ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color="#1f77b4", alpha=0.16, lw=0)
        if ms_dep is not None:
            x, mu, sd, n = ms_dep
            ax.plot(x, mu, color="#ff7f0e", lw=1.9, ls="--", label=f"Deployed IBRL (AUC={entry['deployed_auc_mean']:.3f})" if entry["deployed_auc_mean"] is not None else "Deployed IBRL")
            ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color="#ff7f0e", alpha=0.12, lw=0)
        ax.axhline(spec["teacher_sr"], color="#333333", ls=":", lw=1.3, label=f"Teacher alone ({spec['teacher_sr']:.1%})")
        ax.set_title(spec["label"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Train env steps (M)", fontsize=9)
        ax.set_ylabel("Eval success rate", fontsize=9)
        ax.set_xlim(0, spec["max_steps"] / 1e6 * 1.02)
        ax.set_ylim(-0.02, 1.03)
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7.5, loc="best", frameon=False)

    # Panel 8: T=0.3 vs T=10.0 sensitivity on StackCube s0 (n75 & rl14)
    ax = axes_flat[7]
    for key, label, color in [
        ("stackcube_n75", "n75 (BC)", "#1f77b4"),
        ("stackcube_rl14", "rl14 (RL)", "#2ca02c"),
    ]:
        r03 = summary["settings"][key]["seeds"]["0"]
        r10 = summary["sensitivity_T10"].get(f"{key}_s0", {})
        if r03.get("sr_curve"):
            ax.plot(np.asarray(r03["steps_curve"]) / 1e6, r03["sr_curve"], color=color, lw=2.0, ls="-",
                    label=f"{label} T=0.3 (AUC={r03['auc']:.3f})")
        if r10.get("sr_curve"):
            ax.plot(np.asarray(r10["steps_curve"]) / 1e6, r10["sr_curve"], color=color, lw=2.0, ls="--",
                    label=f"{label} T=10.0 (AUC={r10['auc']:.3f})")
    ax.set_title("StackCube s0: T=0.3 vs T=10.0 (Q-scaled)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Train env steps (M)", fontsize=9)
    ax.set_ylabel("Student eval success rate", fontsize=9)
    ax.set_xlim(0, 3.06)
    ax.set_ylim(-0.02, 1.03)
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.5, loc="best", frameon=False)

    prefix = "NOT FINISHED | " if completed < total else ""
    fig.suptitle(
        f"{prefix}Soft IBRL (ibrl_soft, T=0.3, SAC zero-demo, Mean ± sample SD, {completed}/{total} runs complete)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_markdown(summary: Dict[str, Any], out_path: Path, completed: int, total: int) -> None:
    status_line = "✅ Complete" if completed == total else f"🔄 Partial ({completed}/{total} runs complete — NOT FINISHED)"
    lines = [
        "# exp_ibrl_sac: Soft IBRL under Unified SAC + Zero-Demo Protocol",
        "",
        f"> Status: {status_line}",
        f"> Raw runs: `runs/tmp2/exp_ibrl_sac/main/`",
        f"> Re-plot: `CUDA_VISIBLE_DEVICES=\"\" /tmp2/ronaldou/Q_temperture/environments/maniskill3-b21/bin/python experiments/exp_ibrl_sac_results.py`",
        "",
        "![Soft IBRL](fig_ibrl_sac.png)",
        "",
        "## Main Results (`T = 0.3`, seeds `0, 1, 2`, Mean ± sample SD)",
        "",
        "| Setting | Teacher SR | Done | Student AUC | Student Last-5 | Solved | Deployed AUC | Deployed Last-5 | Exec Teacher Frac | Boot Teacher Frac | Teacher Exec Steps (M) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    aucs = []
    dep_aucs = []
    for spec in SETTINGS:
        e = summary["settings"][spec["key"]]
        if e["auc_mean"] is not None:
            aucs.append(e["auc_mean"])
        if e["deployed_auc_mean"] is not None:
            dep_aucs.append(e["deployed_auc_mean"])
        exec_f = f"{e['exec_teacher_frac_total_mean']:.3f}" if e["exec_teacher_frac_total_mean"] is not None else "—"
        boot_f = f"{e['boot_teacher_frac_mean']:.3f}" if e["boot_teacher_frac_mean"] is not None else "—"
        t_steps = f"{e['teacher_steps_total_mean']/1e6:.2f}" if e["teacher_steps_total_mean"] is not None else "—"
        lines.append(
            f"| {e['label']} | {e['teacher_sr']:.1%} | {e['n_done']}/{e['n_total']} | "
            f"{_fmt(e['auc_mean'], e['auc_sd'], e['n_done'])} | "
            f"{_fmt(e['last5_mean'], e['last5_sd'], e['n_done'])} | "
            f"{e['solved_count']}/{e['n_done']} | "
            f"{_fmt(e['deployed_auc_mean'], e['deployed_auc_sd'], e['n_done'])} | "
            f"{_fmt(e['deployed_last5_mean'], e['deployed_last5_sd'], e['n_done'])} | "
            f"{exec_f} | {boot_f} | {t_steps} |"
        )
    if len(aucs) == len(SETTINGS):
        lines.append(
            f"| **7-Setting Average** | — | {completed}/{total} | **{np.mean(aucs):.3f}** | — | — | **{np.mean(dep_aucs):.3f}** | — | — | — | — |"
        )

    lines += [
        "",
        "## Per-Seed Breakdown (`T = 0.3`)",
        "",
        "| Setting | Seed | Status | Steps | Student AUC | Student Last-5 | Deployed AUC | Deployed Last-5 | Exec Teacher Frac | Boot Teacher Frac |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for spec in SETTINGS:
        e = summary["settings"][spec["key"]]
        for s in SEEDS:
            r = e["seeds"][str(s)]
            auc_s = f"{r['auc']:.3f}" if r["auc"] is not None else "—"
            l5_s = f"{r['last5']:.3f}" if r["last5"] is not None else "—"
            da_s = f"{r['deployed_auc']:.3f}" if r["deployed_auc"] is not None else "—"
            dl_s = f"{r['deployed_last5']:.3f}" if r["deployed_last5"] is not None else "—"
            et_s = f"{r['exec_teacher_frac_total']:.3f}" if r["exec_teacher_frac_total"] is not None else "—"
            bt_s = f"{r['boot_teacher_frac_mean']:.3f}" if r["boot_teacher_frac_mean"] is not None else "—"
            lines.append(
                f"| {spec['key']} | s{s} | {r['status']} | {r['train_env_steps']} | {auc_s} | {l5_s} | {da_s} | {dl_s} | {et_s} | {bt_s} |"
            )

    lines += [
        "",
        "## Temperature Sensitivity Check (`T = 10.0` Q-scaled vs `T = 0.3`, StackCube seed 0)",
        "",
        "| Setting | T | Status | Student AUC | Student Last-5 | Deployed AUC | Deployed Last-5 | Exec Teacher Frac | Boot Teacher Frac |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, temp_10, s in SENSITIVITY:
        r03 = summary["settings"][key]["seeds"][str(s)]
        r10 = summary["sensitivity_T10"].get(f"{key}_s{s}", {})
        for temp_label, r in [("0.3", r03), (temp_10, r10)]:
            auc_s = f"{r.get('auc'):.3f}" if r.get("auc") is not None else "—"
            l5_s = f"{r.get('last5'):.3f}" if r.get("last5") is not None else "—"
            da_s = f"{r.get('deployed_auc'):.3f}" if r.get("deployed_auc") is not None else "—"
            dl_s = f"{r.get('deployed_last5'):.3f}" if r.get("deployed_last5") is not None else "—"
            et_s = f"{r.get('exec_teacher_frac_total'):.3f}" if r.get("exec_teacher_frac_total") is not None else "—"
            bt_s = f"{r.get('boot_teacher_frac_mean'):.3f}" if r.get("boot_teacher_frac_mean") is not None else "—"
            lines.append(
                f"| {key} (s{s}) | {temp_label} | {r.get('status', 'missing')} | {auc_s} | {l5_s} | {da_s} | {dl_s} | {et_s} | {bt_s} |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-root", default=str(MAIN_ROOT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    summary, completed, total = load_all(Path(args.main_root))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Strip raw curve arrays from results.json to keep JSON compact and readable
    json_payload = json.loads(json.dumps(summary))
    for e in json_payload["settings"].values():
        for r in e["seeds"].values():
            for k in ("steps_curve", "sr_curve", "deployed_sr_curve", "exec_tf_curve", "boot_tf_curve"):
                r.pop(k, None)
    for r in json_payload["sensitivity_T10"].values():
        for k in ("steps_curve", "sr_curve", "deployed_sr_curve", "exec_tf_curve", "boot_tf_curve"):
            r.pop(k, None)
    json_payload["completed_runs"] = completed
    json_payload["total_expected_runs"] = total

    (out_dir / "results.json").write_text(json.dumps(json_payload, indent=2) + "\n")
    write_markdown(summary, out_dir / "results.md", completed, total)
    plot_figure(summary, out_dir / "fig_ibrl_sac.png", completed, total)
    print(f"Wrote {out_dir} ({completed}/{total} completed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
