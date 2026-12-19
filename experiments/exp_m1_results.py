"""Figures and tables for EXP_M1 (D4RL AntMaze-UMaze) and EXP_M2 (D4RL Adroit Pen), CPU only.

  python experiments/exp_m1_results.py m1     # -> results/EXP_M1/{fig_EXP_M1.png, results.md, results.json}
  python experiments/exp_m1_results.py m2     # -> results/EXP_M2/...

Per run: AUC = mean eval success_at_end over all evals; last-5 = mean of the last 5 evals; once-5 = the same for
success_once; started = last-5 >= 0.5; N^T = env steps executed by the teacher; queries = teacher calls (the BC arms
ask the teacher at every env step). Pairwise rule (exp_001's, applied to 3 seeds): a difference >= 0.03 and the same
direction in all seeds with the same seed number.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["sac", "const_bc", "lqbc", "soft_lqbc", "e1", "jsrl", "tgrl"]
EN = {"sac": "SAC (no teacher)", "const_bc": "SAC + const-weight BC (no Q-filter)", "lqbc": "Hard LQBC (ours)",
      "soft_lqbc": "Soft LQBC T=0.3 (ours)", "e1": "E1 (ours)", "jsrl": "JSRL", "tgrl": "TGRL"}
COLOR = {"sac": "#7f7f7f", "const_bc": "#8c564b", "lqbc": "#2ca02c", "soft_lqbc": "#17becf", "e1": "#d62728",
         "jsrl": "#9467bd", "tgrl": "#ff7f0e"}
EXPS = {
    "m1": dict(name="EXP_M1", run_root=ROOT / "runs" / "tmp2" / "EXP_M1", task="antmaze-umaze",
               sets=["n100", "n300"], steps=2_000_000, title="D4RL AntMaze-UMaze"),
    "m2": dict(name="EXP_M2", run_root=ROOT / "runs" / "tmp2" / "EXP_M2", task="pen",
               sets=["n5"], steps=1_000_000, title="D4RL Adroit Pen (sparse)"),
}
SEEDS = [0, 1, 2]


def run_dir(cfg, tag, arm, seed):
    """Plain SAC ignores the teacher: it runs once per seed under the first setting and is shared."""
    t = cfg["sets"][0] if arm == "sac" else tag
    return cfg["run_root"] / f"{cfg['task']}-{t}" / f"{arm}-s{seed}"


def load(d: Path):
    rj, mj = d / "run.json", d / "metrics.jsonl"
    if not rj.exists() or not mj.exists():
        return None
    run = json.loads(rj.read_text())
    rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    ev = [r for r in rows if "eval/success_rate" in r]
    if not ev:
        return None
    sr = np.array([r["eval/success_rate"] for r in ev])
    once = np.array([r.get("eval/success_once", np.nan) for r in ev])
    last = rows[-1]
    nt = float(last.get("exec/teacher_steps_total", 0.0) or 0.0)
    q = float(last.get("exec/teacher_queries", 0.0) or 0.0)
    if run.get("arm") in ("lqbc", "soft_lqbc", "const_bc"):
        q = float(run.get("train_env_steps") or last["train_env_steps"])   # one teacher label per env step
    return dict(status=run.get("status"), steps=np.array([r["train_env_steps"] for r in ev]), sr=sr, once=once,
                tf=[(r["train_env_steps"], r.get("exec/teacher_fraction", 0.0) or 0.0) for r in rows
                    if "exec/teacher_fraction" in r],
                auc=float(sr.mean()), last5=float(sr[-5:].mean()), once5=float(np.nanmean(once[-5:])), nt=nt, q=q,
                done=run.get("status") == "completed")


def ms(x):
    x = [v for v in x if v is not None]
    if not x:
        return "—"
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f} (n={len(x)})" if len(x) > 1 else f"{x[0]:.3f} (n=1)"


def main(key: str) -> None:
    cfg = EXPS[key]
    out = ROOT / "results" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    data = {tag: {a: {s: load(run_dir(cfg, tag, a, s)) for s in SEEDS} for a in ARMS} for tag in cfg["sets"]}
    teachers = {}
    for tag in cfg["sets"]:
        p = ROOT / "teachers" / ("maze" if key == "m1" else "adroit") / f"{cfg['task']}_{tag}.json"
        teachers[tag] = json.loads(p.read_text()) if p.exists() else None

    # ---------------------------------------------------------------- tables
    md = [f"# {cfg['name']} 數值彙整表（{cfg['title']}，統一 SAC 骨幹，0 demo）", "",
          "自動產生：`python experiments/exp_m1_results.py " + key + "`。AUC = 全部評估點 success_at_end 平均；"
          "last-5 = 最後 5 次評估平均；once-5 = 最後 5 次 success_once；成功啟動 = last-5 ≥ 0.5。", ""]
    js = {}
    for tag in cfg["sets"]:
        t = teachers[tag]
        md += [f"## 老師 {tag}" + (f"（{t['episodes']} 條 D4RL 軌跡，256 局成功率 {t['confirm_end']:.3f}）" if t else ""), "",
               "| 組別 | 完成 | 成功啟動 | AUC | last-5 | once-5 | 老師執行 N^T | 老師查詢 | 各 seed last-5 |",
               "|---|---|---|---|---|---|---|---|---|"]
        js[tag] = {}
        for a in ARMS:
            rs = [data[tag][a][s] for s in SEEDS]
            have = [r for r in rs if r is not None]
            if not have:
                continue
            done = sum(r["done"] for r in have)
            st = sum(r["last5"] >= 0.5 for r in have)
            md.append(f"| `{a}` | {done}/{len(SEEDS)} | {st}/{len(have)} | {ms([r['auc'] for r in have])} | "
                      f"{ms([r['last5'] for r in have])} | {ms([r['once5'] for r in have])} | "
                      f"{np.mean([r['nt'] for r in have]) / 1e6:.2f}M | {np.mean([r['q'] for r in have]) / 1e6:.2f}M | "
                      + ", ".join("—" if r is None else f"{r['last5']:.2f}" for r in rs) + " |")
            js[tag][a] = {f"s{s}": (None if r is None else {k: r[k] for k in ("auc", "last5", "once5", "nt", "q", "done")})
                          for s, r in zip(SEEDS, rs)}
        # pairwise: ours vs each other arm, exp_001 rule
        md += ["", "| 比較（同 seed 配對） | ΔAUC | AUC 同向 seeds | Δlast-5 | last-5 同向 seeds | 判定（≥0.03 且全部 seed 同向） |",
               "|---|---|---|---|---|---|"]
        for a in ("soft_lqbc", "lqbc"):
            for b in ARMS:
                if b == a or (a == "lqbc" and b == "soft_lqbc"):   # soft vs hard is listed once
                    continue
                pairs = [(data[tag][a][s], data[tag][b][s]) for s in SEEDS]
                pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                if len(pairs) < 2:
                    continue
                res = []
                for k in ("auc", "last5"):
                    d = [x[k] - y[k] for x, y in pairs]
                    win = sum(v > 0 for v in d)
                    lose = sum(v < 0 for v in d)
                    res.append((float(np.mean(d)), win, lose))
                verdict = []
                for (dm, w, l), name in zip(res, ("AUC", "last-5")):
                    if dm >= 0.03 and w == len(pairs):
                        verdict.append(f"{name} `{a}` 勝")
                    elif dm <= -0.03 and l == len(pairs):
                        verdict.append(f"{name} `{b}` 勝")
                    else:
                        verdict.append(f"{name} 不分勝負")
                md.append(f"| `{a}` vs `{b}` | {res[0][0]:+.3f} | {res[0][1]}/{len(pairs)} | {res[1][0]:+.3f} | "
                          f"{res[1][1]}/{len(pairs)} | {'；'.join(verdict)} |")
        md.append("")
    (out / "results.md").write_text("\n".join(md))
    (out / "results.json").write_text(json.dumps(dict(teachers=teachers, runs=js), indent=1, default=float))

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = len(cfg["sets"])
    fig, axes = plt.subplots(2, ns, figsize=(6.6 * ns, 8.0), squeeze=False)
    n_done = n_all = 0
    for j, tag in enumerate(cfg["sets"]):
        for a in ARMS:
            rs = [data[tag][a][s] for s in SEEDS]
            have = [r for r in rs if r is not None]
            if a != "sac" or j == 0:
                n_all += len(SEEDS)
                n_done += sum(r["done"] for r in have)
            if not have:
                continue
            L = min(len(r["sr"]) for r in have)
            st = have[0]["steps"][:L] / 1e6
            Y = np.array([r["sr"][:L] for r in have])
            mu = Y.mean(0)
            k = sum(not r["done"] for r in have)
            lab = f"{EN[a]} (n={len(have)}" + (f", {k} running)" if k else ")")
            axes[0][j].plot(st, mu, color=COLOR[a], lw=2, label=lab)
            if len(have) >= 2:
                sd = Y.std(0, ddof=1)
                axes[0][j].fill_between(st, mu - sd, mu + sd, color=COLOR[a], alpha=0.13, lw=0)
            tf = [r["tf"] for r in have if r["tf"]]
            if tf:
                Lt = min(len(x) for x in tf)
                T = np.array([[v for _, v in x[:Lt]] for x in tf])
                axes[1][j].plot(np.array([s for s, _ in tf[0][:Lt]]) / 1e6, T.mean(0), color=COLOR[a], lw=2, label=EN[a])
        t = teachers[tag]
        if t:
            axes[0][j].axhline(t["confirm_end"], color="#555555", ls=":", lw=1,
                               label=f"BC teacher alone {t['confirm_end']:.2f}")
        axes[0][j].set_title(f"{cfg['title']}, teacher {tag}: student success at end", fontsize=10)
        axes[1][j].set_title(f"teacher {tag}: fraction of env steps executed by the teacher", fontsize=10)
        axes[0][j].set_ylim(-0.02, 1.02)
        axes[1][j].set_ylim(-0.02, 1.02)
        for i in (0, 1):
            ax = axes[i][j]
            ax.set_xlabel("Train env steps (M)")
            ax.set_xlim(0, cfg["steps"] / 1e6)
            ax.grid(alpha=0.25, lw=0.5)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7.5, loc="best", frameon=False)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    fig.suptitle(f"{cfg['name']}: {cfg['title']}, SAC learner, zero demos | Mean ± sample SD | "
                 f"{n_done} of {n_all} runs complete", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / f"fig_{cfg['name']}.png", dpi=110)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "m1")
