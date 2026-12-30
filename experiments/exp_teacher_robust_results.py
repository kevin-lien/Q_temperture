"""exp_teacher_robust: tables, verdict and figure from the run log (or the JSON) of exp_teacher_robustness.py.

  python experiments/exp_teacher_robust_results.py --log runs/exp_teacher_robust/formal.log \
      --out results/exp_teacher_robust
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

PATTERNS = ("alone", "noise0.1", "step_rand05", "step_rand10", "step_rand25", "step_rand50", "seg10_rand50")
PAIRS = {  # task -> (RL tag, BC tag, label, episodes)
    "stack": ("rl14", "n75", "StackCube", 1024),
    "peg": ("peg_rl22", "peg_bc25", "PegInsertion", 1024),
    "maze": ("td3_19pct", "n100", "AntMaze", 256),
}
STORED = {"rl14": 0.139, "n75": 0.150, "peg_rl22": 0.221, "peg_bc25": 0.264, "td3_19pct": 0.225, "n100": 0.191}
FLOOR = 0.02
LINE = re.compile(r"^(\w+):(\S+) (\S+): end ([\d.]+) once ([\d.]+)")


def load(log: Path | None, js: Path | None) -> dict:
    data: dict = {}
    if js is not None:
        for key, row in json.loads(js.read_text())["teachers"].items():
            data[key] = {p: (v["success_at_end"], v["success_once"]) for p, v in row["patterns"].items()}
        return data
    for line in log.read_text().splitlines():
        m = LINE.match(line.strip())
        if m:
            data.setdefault(f"{m[1]}:{m[2]}", {})[m[3]] = (float(m[4]), float(m[5]))
    return data


def ratio_se(p1: float, p0: float, n: int) -> float:
    """Delta-method SE of p1/p0 for two independent binomial rates over n episodes each."""
    if p0 <= 0:
        return float("nan")
    r = p1 / p0
    var = (p1 * (1 - p1) / n) / p0 ** 2 + (r ** 2) * (p0 * (1 - p0) / n) / p0 ** 2
    return math.sqrt(max(var, 0.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = load(args.log, args.json)
    args.out.mkdir(parents=True, exist_ok=True)

    res = {"floor": FLOOR, "tasks": {}}
    md = ["# exp_teacher_robust 數值表", "",
          "$`S_p`$：干擾 $`p`$ 下的 success at end；$`R_p = S_p / S_{\\text{alone}}`$；"
          "$`D_p = R_p^{\\text{RL}} - R_p^{\\text{BC}}`$；括號為 delta method 近似 SE（二項分布）。", ""]
    for task, (rl, bc, label, n) in PAIRS.items():
        a, b = data[f"{task}:{rl}"], data[f"{task}:{bc}"]
        rows = {}
        for p in PATTERNS:
            s_rl, s_bc = a[p][0], b[p][0]
            r_rl, r_bc = s_rl / a["alone"][0], s_bc / b["alone"][0]
            se = 0.0 if p == "alone" else math.hypot(ratio_se(s_rl, a["alone"][0], n), ratio_se(s_bc, b["alone"][0], n))
            floored = s_rl <= FLOOR and s_bc <= FLOOR
            rows[p] = {"S_rl": s_rl, "S_bc": s_bc, "once_rl": a[p][1], "once_bc": b[p][1],
                       "R_rl": r_rl, "R_bc": r_bc, "D": r_rl - r_bc, "D_se": se, "floor": floored}
        res["tasks"][task] = {"label": label, "rl": rl, "bc": bc, "episodes": n, "rows": rows,
                              "alone_vs_stored": {rl: [a["alone"][0], STORED[rl]], bc: [b["alone"][0], STORED[bc]]}}
        md += [f"## {label}（RL `{rl}`、BC `{bc}`，每格 {n} 回合）", "",
               "| 干擾 | $`S`$ RL | $`S`$ BC | $`R`$ RL | $`R`$ BC | $`D`$ (SE) | 地板 |", "|---|---:|---:|---:|---:|---:|:-:|"]
        for p, r in rows.items():
            md.append(f"| `{p}` | {r['S_rl']:.3f} | {r['S_bc']:.3f} | {r['R_rl']:.2f} | {r['R_bc']:.2f} | "
                      f"{r['D']:+.2f} ({r['D_se']:.2f}) | {'✓' if r['floor'] else ''} |")
        md.append("")

    # pre-registered verdict (roadmap/exp_teacher_robust.md, revised after smoke)
    d10 = {t: v["rows"]["step_rand10"]["D"] for t, v in res["tasks"].items()}
    n_pos = sum(d >= 0.15 for d in d10.values())
    n_neg = sum(d <= -0.15 for d in d10.values())
    n_small = sum(d < 0.05 for d in d10.values())
    if n_pos >= 2 and n_neg == 0:
        verdict = "H 成立"
    elif n_small >= 2:
        verdict = "H 不成立"
    else:
        verdict = "不確定（部分支持）"
    res["verdict"] = {"D_step_rand10": d10, "n_ge_0.15": n_pos, "n_le_-0.15": n_neg, "n_lt_0.05": n_small,
                      "verdict": verdict}
    md += ["## 判讀（主要指標 $`D_{\\text{step\\_rand10}}`$）", "",
           "| 任務 | $`D`$ |", "|---|---:|"] + [f"| {res['tasks'][t]['label']} | {d:+.2f} |" for t, d in d10.items()]
    md += ["", f"至少 2 個任務 ≥ 0.15：{n_pos} 個；有任務 ≤ −0.15：{n_neg} 個；< 0.05：{n_small} 個 → **{verdict}**", ""]
    (args.out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    (args.out / "results.md").write_text("\n".join(md) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
    xs, keys = [0, 5, 10, 25, 50], ["alone", "step_rand05", "step_rand10", "step_rand25", "step_rand50"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (task, v) in zip(axes, res["tasks"].items()):
        rr = [v["rows"][k]["R_rl"] for k in keys]
        rb = [v["rows"][k]["R_bc"] for k in keys]
        ax.axhline(1.0, color=ink2, lw=1, ls=(0, (3, 3)), zorder=1)
        ax.plot(xs, rr, color=blue, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3,
                label=f"RL teacher ({v['rows']['alone']['S_rl']:.0%} alone)")
        ax.plot(xs, rb, color=orange, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3,
                label=f"BC teacher ({v['rows']['alone']['S_bc']:.0%} alone)")
        ax.axvspan(8.5, 11.5, color="#f2f2f2", zorder=0)
        ax.set_title(v["label"], color=ink, fontsize=11, loc="left")
        ax.set_xticks(xs)
        ax.set_xticklabels(["0", "5", "10", "25", "50"])
        ax.set_xlabel("random actions per step (%)", color=ink2, fontsize=9)
        ax.grid(axis="y", color=grid, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bdbdbd")
        ax.tick_params(colors=ink2, labelsize=9)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[0].set_ylabel("success retained  $S_p / S_{alone}$", color=ink2, fontsize=9)
    axes[0].set_ylim(-0.05, 1.75)
    fig.tight_layout()
    fig.savefig(args.out / "fig_exp_teacher_robust.png", dpi=200)
    print(verdict, d10)


if __name__ == "__main__":
    main()
