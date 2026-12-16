"""EXP_B2 results (roadmap/EXP_B2_tiger_vs_ibrl.md section 6). CPU only.

  python experiments/exp_b2_results.py --root runs/tmp2/EXP_B2 [--partial]
Reads <root>/formal/<arm>-s<seed>/, writes results/EXP_B2/{fig_EXP_B2.png, results.md, results.json, seeds.csv}
(with --partial or when runs are missing: results/EXP_B2/partial/, marked NOT FINISHED).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("ibrl_soft", "tiger_soft", "ibrl_hard", "tiger_hard", "tiger_soft_nopre")
LABEL = {"ibrl_soft": "A IBRL soft", "tiger_soft": "B TIGER+IBRL soft", "ibrl_hard": "C IBRL hard",
         "tiger_hard": "D TIGER+IBRL hard", "tiger_soft_nopre": "E TIGER+IBRL soft, no pretraining"}
COLOR = dict(zip(ARMS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")))  # fixed per arm
SEEDS = (0, 1, 2)
STEPS = 1_000_000   # budget per run (cut from 3M on 2026-12-14)
CUT = STEPS + 12_500   # evals land at 1,000,192; rows past this (3M runs stopped after 1M) are dropped
PAIRS = (("H1/H2 soft", "tiger_soft", "ibrl_soft"), ("H1/H2 hard", "tiger_hard", "ibrl_hard"),
         ("H4 pretraining", "tiger_soft", "tiger_soft_nopre"), ("H5 online guidance", "tiger_soft_nopre", "ibrl_soft"))


def load(run_dir: Path):
    rp, mp = run_dir / "run.json", run_dir / "metrics.jsonl"
    if not rp.exists() or not mp.exists():
        return None
    run = json.loads(rp.read_text())
    rows = [json.loads(x) for x in mp.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["train_env_steps"] <= CUT]
    run["truncated"] = (run_dir / "truncated.json").exists()
    return run, rows


def steps_to(steps: np.ndarray, sr: np.ndarray, x: float, w: int = 3):
    """First eval step where the trailing mean of w evals is >= x (None if never)."""
    for i in range(w - 1, len(sr)):
        if sr[i - w + 1:i + 1].mean() >= x:
            return int(steps[i])
    return None


def run_metrics(run, rows, key="eval_deployed/success"):
    st = np.array([r["train_env_steps"] for r in rows], dtype=float)
    sr = np.array([r.get(key, np.nan) for r in rows], dtype=float)
    ss = np.array([r.get("eval_student/success", np.nan) for r in rows], dtype=float)
    fe = run.get("final_eval") or {}
    done = run.get("status") == "completed" or (run.get("truncated") and len(st) > 0 and st[-1] >= STEPS)
    # F = mean of the last 3 evals at the budget (950k, 975k, 1M; 3 x 128 episodes), the same for every run:
    # the 3M seed-0 runs stopped after 1M have no 512-episode final eval at 1M. F512 is kept as a supplement.
    return {"S50": steps_to(st, sr, 0.5), "S90": steps_to(st, sr, 0.9),
            "AUC_1M": float(np.nanmean(sr[st <= CUT])),
            "F": float(np.nanmean(sr[-3:])) if done else None,
            "F_student": float(np.nanmean(ss[-3:])) if done else None,
            "F512": fe.get("eval_deployed/success"), "F512_student": fe.get("eval_student/success"),
            "step0": float(sr[0]) if len(sr) else None,
            "last_step": int(st[-1]) if len(st) else 0, "completed": bool(done), "truncated": bool(run.get("truncated"))}


def paired(a_runs, b_runs, metric):
    """Per-seed differences A - B over seeds present in both."""
    d = []
    for s in SEEDS:
        if s in a_runs and s in b_runs:
            va, vb = a_runs[s][metric], b_runs[s][metric]
            if va is not None and vb is not None:
                d.append(va - vb)
    return d


def s50_rel(a_runs, b_runs):
    """Per-seed S50 comparison; a threshold never reached counts as the full budget."""
    out = []
    for s in SEEDS:
        if s in a_runs and s in b_runs:
            va = a_runs[s]["S50"] or STEPS
            vb = b_runs[s]["S50"] or STEPS
            out.append((va, vb))
    return out


def verdicts(M):
    res = {}
    for name, new, base in PAIRS:
        A, B = M.get(new, {}), M.get(base, {})
        d_auc = paired(A, B, "AUC_1M")
        d_f = paired(A, B, "F")
        s50 = s50_rel(A, B)
        n = len(d_auc)
        if n == 0:
            res[name] = {"n_seeds": 0}
            continue
        earlier = sum(1 for a, b in s50 if a < b)
        mean_a = float(np.mean([a for a, _ in s50]))
        mean_b = float(np.mean([b for _, b in s50]))
        s50_cut = 1.0 - mean_a / mean_b if mean_b > 0 else 0.0
        h1 = (earlier >= math.ceil(2 * n / 3) and s50_cut >= 0.20 and float(np.mean(d_auc)) >= 0.03
              and sum(x > 0 for x in d_auc) >= math.ceil(2 * n / 3))
        h2 = bool(d_f) and float(np.mean(d_f)) >= -0.03
        res[name] = {"new": new, "base": base, "n_seeds": n, "S50_earlier_seeds": earlier, "S50_mean_new": mean_a,
                     "S50_mean_base": mean_b, "S50_cut": s50_cut, "AUC_1M_diff": d_auc,
                     "AUC_1M_diff_mean": float(np.mean(d_auc)), "F_diff": d_f,
                     "F_diff_mean": float(np.mean(d_f)) if d_f else None,
                     "H1_speedup": bool(h1), "H2_final_not_worse": bool(h2),
                     "preliminary": n < 3}
    return res


def fmt(x, p=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{p}f}"
    return str(x)


def kfmt(x):
    return "沒到" if x is None else f"{x / 1e3:.0f}k"


def plot(runs, bc_ref, out_png: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    panels = [("eval_deployed/success", "Deployed policy success (IBRL selection), mean ± SD"),
              ("eval_student/success", "Student alone success, mean ± SD"),
              ("exec/teacher_frac", "Training: fraction of steps executing the BC action"),
              ("train/q_over_qmax", "Critic Q mean / Q_max")]
    for ax, (key, ttl) in zip(axes.flat, panels):
        for arm in ARMS:
            curves = [(np.array([r["train_env_steps"] for r in rows]), np.array([r.get(key, np.nan) if r.get(key) is not None else np.nan for r in rows], dtype=float))
                      for (run, rows) in runs.get(arm, {}).values()]
            if not curves:
                continue
            L = min(len(c[0]) for c in curves)
            st = curves[0][0][:L]
            Y = np.stack([c[1][:L] for c in curves])
            mu = np.nanmean(Y, 0)
            ax.plot(st / 1e6, mu, color=COLOR[arm], lw=2, label=f"{LABEL[arm]} (n={len(curves)})")
            if len(curves) > 1:
                sd = np.nanstd(Y, 0, ddof=1)
                ax.fill_between(st / 1e6, mu - sd, mu + sd, color=COLOR[arm], alpha=0.15, lw=0)
        if key.startswith("eval"):
            for name, v, ls in (("BC chunk mode", bc_ref.get("chunk"), "--"), ("BC step mode", bc_ref.get("step"), ":")):
                if v is not None:
                    ax.axhline(v, color="#666666", ls=ls, lw=1, label=f"{name} {v:.2f}")
            ax.set_ylim(-0.02, 1.02)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("Train env steps (M)")
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(fontsize=8, loc="lower right", frameon=False)
    axes[1, 0].legend(fontsize=8, loc="upper right", frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    runs, M = {}, {}
    for arm in ARMS:
        for s in SEEDS:
            got = load(root / "formal" / f"{arm}-s{s}")
            if got is None:
                continue
            m = run_metrics(*got)
            if not m["completed"]:   # in-progress runs would cut the mean curves to their length; left out
                continue
            runs.setdefault(arm, {})[s] = got
            M.setdefault(arm, {})[s] = m
    n_done = sum(1 for a in M.values() for m in a.values() if m["completed"])
    finished = n_done == len(ARMS) * len(SEEDS) and not args.partial
    out_dir = ROOT / "results" / "EXP_B2" / ("" if finished else "partial")
    bc_ref = {}
    bce = root / "bc" / "bc_eval.json"
    if bce.exists():
        b = json.loads(bce.read_text())
        bc_ref = {"chunk": b["chunk_mode"]["success_at_end"], "step": b["step_mode"]["success_at_end"]}
    title = "EXP_B2 — StackCube, 200 demos, flow BC teacher, Table-4 backbone, 1M steps"
    if not finished:
        title += f"   [NOT FINISHED: {n_done}/15 runs completed]"
    plot(runs, bc_ref, out_dir / "fig_EXP_B2.png", title)
    V = verdicts(M)
    res = {"finished": finished, "completed_runs": n_done, "per_run": {a: {str(s): m for s, m in d.items()} for a, d in M.items()},
           "verdicts": V, "bc_reference": bc_ref}
    (out_dir / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    with (out_dir / "seeds.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "completed", "truncated_3M_run", "last_step", "step0", "S50", "S90", "AUC_1M",
                    "F_deployed_last3", "F_student_last3", "F512_deployed", "F512_student"])
        for a, d in M.items():
            for s, m in sorted(d.items()):
                w.writerow([a, s, m["completed"], m["truncated"], m["last_step"], m["step0"], m["S50"], m["S90"],
                            m["AUC_1M"], m["F"], m["F_student"], m["F512"], m["F512_student"]])
    lines = ["# EXP_B2 results" + ("" if finished else f" — NOT FINISHED ({n_done}/15 runs completed)"), "",
             "Deployed policy = IBRL selection between student and BC (each arm's own rule). Rolling mean of 3 evals for S50/S90.", "",
             "F = mean of the last 3 evals at 1M (950k/975k/1M, 384 episodes); F512 = 512-episode final eval "
             "(missing for the seed-0 runs of A/B/C, which were 3M runs stopped after 1M).", "",
             "| 組 | seeds | 0 步 | S50 | S90 | AUC 0–1M | F（部署） | F（學生） | F512（部署） |",
             "|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        d = M.get(a, {})
        if not d:
            continue
        ms = [d[s] for s in sorted(d)]

        def mean_sd(k):
            v = [m[k] for m in ms if m[k] is not None]
            if not v:
                return "—"
            return f"{np.mean(v):.3f}" + (f" ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else "")
        lines.append(f"| {LABEL[a]} | {','.join(str(s) for s in sorted(d))} | {mean_sd('step0')} | "
                     f"{' / '.join(kfmt(m['S50']) for m in ms)} | {' / '.join(kfmt(m['S90']) for m in ms)} | "
                     f"{mean_sd('AUC_1M')} | {mean_sd('F')} | {mean_sd('F_student')} | {mean_sd('F512')} |")
    lines += ["", "## 判讀（roadmap §6）", ""]
    for name, v in V.items():
        if not v.get("n_seeds"):
            lines.append(f"- {name}: 尚無配對資料")
            continue
        tag = "（初步，seed 不足 3）" if v["preliminary"] else ""
        lines.append(f"- {name}{tag}：{LABEL[v['new']]} vs {LABEL[v['base']]}，S50 平均 {kfmt(v['S50_mean_new'])} vs "
                     f"{kfmt(v['S50_mean_base'])}（少 {100 * v['S50_cut']:.0f}%，{v['S50_earlier_seeds']}/{v['n_seeds']} seeds 較早），"
                     f"AUC 0–1M 差 {v['AUC_1M_diff_mean']:+.3f}，F 差 {fmt(v['F_diff_mean'])} → "
                     f"H1 加速 {'成立' if v['H1_speedup'] else '不成立'}，H2 最終不變差 {'成立' if v['H2_final_not_worse'] else '不成立'}")
    lines += ["", f"BC 參考：chunk 模式 {fmt(bc_ref.get('chunk'))}、逐步模式 {fmt(bc_ref.get('step'))}（512 回合）。", "",
              "![EXP_B2](fig_EXP_B2.png)", ""]
    (out_dir / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
