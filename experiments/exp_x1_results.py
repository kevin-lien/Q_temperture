"""exp_x1 step X6: metrics, pre-registered verdicts (H1-H4), tables and figure
(roadmap/exp_x1_progress_self_bc.md section 5). CPU only.

  AUC            mean of all evaluations with train_env_steps <= --max-steps
  steps to X     first step at which the mean of 3 consecutive evaluations is >= X (unreached = max steps, flagged)
  final          final_eval.json (512 episodes, new seeds)
Writes <out>/results.json, <out>/results.md, <out>/fig_exp_x1.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ARMS = [  # (arm, group, label, colour: dataviz reference categorical slots 1-5 in order)
    ("ibrl_hard", "A", "IBRL hard", "#257de0"),
    ("d_e1_hboot_nf", "B", "E1-QB", "#f47230"),
    ("x1_rand_sbc", "C", "IBRL + random matched self-BC", "#00b894"),
    ("x1_prog_sbc", "D", "IBRL + progress self-BC", "#f2a600"),
    ("x1_succ_sbc", "E", "IBRL + success-only self-BC", "#ee7fac"),
]
THRESHOLDS = ("teacher", 0.5, 0.8)


def load_rows(path: Path) -> List[Dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def steps_to(steps: np.ndarray, sr: np.ndarray, x: float) -> Optional[int]:
    if len(sr) < 3:
        return None
    m = np.convolve(sr, np.ones(3) / 3, mode="valid")
    hit = np.flatnonzero(m >= x)
    return None if hit.size == 0 else int(steps[hit[0] + 2])


def run_metrics(d: Path, max_steps: int, teacher: float) -> Optional[Dict]:
    rj, mj = d / "run.json", d / "metrics.jsonl"
    if not (rj.exists() and mj.exists()):
        return None
    st = json.loads(rj.read_text())
    if st.get("status") != "completed":
        return None
    from experiments.exp_x1_smoke_check import check_run
    checked = check_run(d, st["arm"], max_steps, 512)
    if checked["fails"]:
        raise ValueError((d, checked["fails"]))
    rows = [r for r in load_rows(mj) if r.get("eval/success_rate") is not None and r["train_env_steps"] <= max_steps + 25_600]
    steps = np.array([r["train_env_steps"] for r in rows])
    sr = np.array([r["eval/success_rate"] for r in rows])
    out = {"sps": checked["avg_sps"], "steps": steps.tolist(), "sr": sr.tolist(), "auc": float(sr.mean()),
           "final": (st.get("final_eval") or {}).get("eval/success_rate"),
           "teacher_steps": st.get("teacher_steps_total", 0), "teacher_queries": st.get("teacher_queries_total", 0),
           "teacher_boot_queries": st.get("teacher_boot_queries", 0), "elapsed_s": st.get("elapsed_seconds"),
           "sbc_rows": st.get("self_bc_rows_total")}
    for th in THRESHOLDS:
        x = teacher if th == "teacher" else th
        s = steps_to(steps, sr, x)
        out[f"to_{th}"] = s
        out[f"to_{th}_or_max"] = s if s is not None else max_steps
    for key in ("sbc/teacher_src_frac", "sbc/from_failed_ep_frac", "sbc/accept_rate", "sbc/rows_added"):
        out[key] = [r.get(key) for r in rows]
    return out


def mean_sd(v: List[float]) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def paired(res: Dict, a: str, b: str, key: str, seeds: List[int]) -> Dict:
    d = [res[a][s][key] - res[b][s][key] for s in seeds if s in res[a] and s in res[b]
         and res[a][s][key] is not None and res[b][s][key] is not None]
    return {"differences": d, "sd": float(np.std(d, ddof=1)) if len(d)>1 else None, "mean": float(np.mean(d)) if d else None, "wins": int(sum(x > 0 for x in d)), "n": len(d)}


def verdicts(res: Dict, seeds: List[int]) -> Dict:
    v = {}
    da = paired(res, "x1_prog_sbc", "ibrl_hard", "auc", seeds)
    weak = da["mean"] is not None and da["mean"] >= 0.05 and da["wins"] >= 2
    s80 = {arm: [res[arm][s]["to_0.8_or_max"] for s in seeds if s in res[arm]] for arm in ("x1_prog_sbc", "ibrl_hard")}
    red = (1 - np.mean(s80["x1_prog_sbc"]) / np.mean(s80["ibrl_hard"])) if all(s80.values()) else None
    strong = da["mean"] is not None and (da["mean"] >= 0.10 or (red is not None and red >= 0.30))
    v["H1_weak"] = {"rule": "AUC(D) - AUC(A) mean >= 0.05 and D > A on >= 2 of 3 seeds", **da, "pass": bool(weak)}
    v["H1_strong"] = {"rule": "AUC mean >= +0.10 or steps to 80% (smoothed) >= 30% fewer", "auc_diff": da["mean"],
                      "steps80_reduction": None if red is None else float(red), "pass": bool(strong)}
    for name, other in (("H2", "x1_rand_sbc"), ("H3", "x1_succ_sbc")):
        dd = paired(res, "x1_prog_sbc", other, "auc", seeds)
        v[name] = {"rule": f"AUC(D) - AUC({other}) mean >= 0.03 and D wins >= 2 of 3 seeds", **dd,
                   "pass": bool(dd["mean"] is not None and dd["mean"] >= 0.03 and dd["wins"] >= 2)}
    fd = [res["x1_prog_sbc"][s]["final"] for s in seeds if s in res["x1_prog_sbc"]]
    fa = [res["ibrl_hard"][s]["final"] for s in seeds if s in res["ibrl_hard"]]
    ok = all(x is not None for x in fd + fa) and fd and fa
    v["H4"] = {"rule": "final 512-episode success: mean(D) >= mean(A) - 0.03",
               "D": float(np.mean(fd)) if ok else None, "A": float(np.mean(fa)) if ok else None,
               "pass": bool(ok and np.mean(fd) >= np.mean(fa) - 0.03)}
    v["go_to_exp_x2"] = bool(v["H1_weak"]["pass"] and v["H2"]["pass"] and v["H4"]["pass"])
    return v


def plot(res: Dict, seeds: List[int], teacher: float, max_steps: int, path: Path, title_note: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2.2, 1]})
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, linewidth=0.6)
    ax = axes[0]
    for arm, grp, label, color in ARMS:
        runs = [res[arm][s] for s in seeds if s in res.get(arm, {})]
        if not runs:
            continue
        n = min(len(r["sr"]) for r in runs)
        x = np.array(runs[0]["steps"][:n]) / 1e6
        y = np.array([r["sr"][:n] for r in runs])
        m = y.mean(0)
        lw = 2.6 if arm == "x1_prog_sbc" else 1.8
        ax.plot(x, m, color=color, linewidth=lw, label=f"{grp}  {label} (n={len(runs)})")
        if len(runs) > 1:
            sd = y.std(0, ddof=1)
            ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=color, alpha=0.12, linewidth=0)
    ax.axhline(teacher, color="#666666", linestyle="--", linewidth=1)
    ax.text(0.01, teacher + 0.015, f"BC teacher {teacher:.1%}", color="#666666", fontsize=9)
    ax.set(xlim=(0, max_steps / 1e6), ylim=(0, 1.02), xlabel="environment steps (M)",
           ylabel="student success rate (128 episodes, mean ± SD over seeds)",
           title=f"exp_x1: StackCube, 45.9% BC teacher, 200 demos{title_note}")
    ax.legend(frameon=False, loc="lower right", fontsize=9)

    ax = axes[1]
    runs = [res["x1_prog_sbc"][s] for s in seeds if s in res.get("x1_prog_sbc", {})]
    if runs:
        n = min(len(r["steps"]) for r in runs)
        x = np.array(runs[0]["steps"][:n]) / 1e6
        for key, label, color in (("sbc/teacher_src_frac", "teacher-executed", "#257de0"),
                                  ("sbc/from_failed_ep_frac", "from failed episodes", "#f47230")):
            y = np.array([[np.nan if v is None else v for v in r[key][:n]] for r in runs])
            m = np.nanmean(y, 0)
            ax.plot(x, m, color=color, linewidth=1.8, label=label)
        ax.legend(frameon=False, loc="best", fontsize=9)
    ax.set(ylim=(0, 1.02), xlabel="environment steps (M)", ylabel="fraction of rows added in the window",
           title="D: where the imitated rows come from")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "exp_x1"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-steps", type=int, default=1_000_000)
    ap.add_argument("--teacher-success", type=float, default=0.458984375)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    root, out = Path(args.root), Path(args.out)
    res: Dict[str, Dict[int, Dict]] = {}
    for arm, *_ in ARMS:
        for s in seeds:
            m = run_metrics(root / f"s{s}-{arm}", args.max_steps, args.teacher_success)
            if m is not None:
                res.setdefault(arm, {})[s] = m
    complete = all(len(res.get(arm, {})) == len(seeds) for arm, *_ in ARMS)
    if not res:
        sys.exit(f"no completed runs under {root}")
    v = verdicts(res, seeds) if complete else None
    out.mkdir(parents=True, exist_ok=True)
    if not complete:
        out = out / "partial"
        out.mkdir(exist_ok=True)
    note = "" if complete else "  [NOT FINISHED]"
    plot(res, seeds, args.teacher_success, args.max_steps, out / "fig_exp_x1.png", note)

    summ = {}
    for arm, grp, label, _ in ARMS:
        runs = res.get(arm, {})
        summ[arm] = {"group": grp, "label": label, "seeds": sorted(runs),
                     **{k: [runs[s][k] for s in sorted(runs)] for k in
                        ("auc", "final", "to_teacher", "to_0.5", "to_0.8", "teacher_steps", "teacher_queries",
                         "teacher_boot_queries", "elapsed_s", "sbc_rows", "sps")}}
    (out / "results.json").write_text(json.dumps({"complete": complete, "verdicts": v, "arms": summ}, indent=2) + "\n")

    def fmt_steps(vals):
        reached = [x for x in vals if x is not None]
        miss = len(vals) - len(reached)
        if not reached:
            return "未到"
        s = f"{np.mean(reached) / 1e3:.0f}k" + (f" ± {np.std(reached, ddof=1) / 1e3:.0f}k" if len(reached) > 1 else "")
        return s + (f"（{miss} 個 seed 未到）" if miss else "")

    lines = [f"# exp_x1 結果表{'' if complete else '（⚠️ 尚未完成／NOT FINISHED）'}", "",
             f"> 產生：`python experiments/exp_x1_results.py --root {root}`。AUC＝0–{args.max_steps // 1000}k 所有評估的平均；"
             "到 X% 的步數＝連續 3 次評估平均第一次 ≥ X%；最終＝訓練後 512 episode、新 seed。mean ± SD（樣本 SD）。", "",
             "| 組 | 方法 | seeds | AUC | 最終（512） | 到老師 45.9% | 到 50% | 到 80% | 老師執行步數 | 時間（分） |",
             "|---|---|---:|---|---|---|---|---|---:|---:|"]
    for arm, grp, label, _ in ARMS:
        r = summ[arm]
        if not r["seeds"]:
            lines.append(f"| {grp} | {label} | 0 | — | — | — | — | — | — | — |")
            continue
        el = [x for x in r["elapsed_s"] if x]
        lines.append(f"| {grp} | {label} | {len(r['seeds'])} | {mean_sd(r['auc'])} | {mean_sd(r['final'])} | "
                     f"{fmt_steps(r['to_teacher'])} | {fmt_steps(r['to_0.5'])} | {fmt_steps(r['to_0.8'])} | "
                     f"{np.mean(r['teacher_steps']):,.0f} | {np.mean(el) / 60 if el else float('nan'):.0f} |")
    lines += ["", "## 每個 seed", "", "| 組 | seed | AUC | 最終 | 到 80% | self-BC 列數 |", "|---|---:|---:|---:|---:|---:|"]
    for arm, grp, _, _ in ARMS:
        for s in sorted(res.get(arm, {})):
            r = res[arm][s]
            final = "—" if r["final"] is None else f"{r['final']:.3f}"
            to80 = "未到" if r["to_0.8"] is None else f"{r['to_0.8'] / 1e3:.0f}k"
            rows_s = "—" if r["sbc_rows"] is None else str(r["sbc_rows"])
            lines.append(f"| {grp} | {s} | {r['auc']:.3f} | {final} | {to80} | {rows_s} |")
    if v:
        ok = lambda b: "✅ 成立" if b else "❌ 不成立"  # noqa: E731
        lines += ["", "## 判讀（事先定好的標準）", "", "| 假設 | 規則 | 結果 | 判定 |", "|---|---|---|---|"]
        for key in ("H1_weak", "H1_strong", "H2", "H3", "H4"):
            x = v[key]
            if key in ("H1_weak", "H2", "H3"):
                got = f"差 {x['mean']:+.3f}，D 贏 {x['wins']}/{x['n']}"
            elif key == "H1_strong":
                red = x["steps80_reduction"]
                got = f"AUC 差 {x['auc_diff']:+.3f}；到 80% 少 {red:.0%}" if red is not None else f"AUC 差 {x['auc_diff']:+.3f}"
            else:
                got = f"D {x['D']:.3f} vs A {x['A']:.3f}" if x["D"] is not None else "缺資料"
            lines.append(f"| {key} | {x['rule']} | {got} | {ok(x['pass'])} |")
        lines += ["", f"**進 exp_x2（H1 弱 ＋ H2 ＋ H4）：{'是' if v['go_to_exp_x2'] else '否'}**"]
    lines += ["", f"原始資料：`{root}`", ""]
    (out / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
