"""Figure and tables for EXP_M1-c: AntMaze-UMaze with the TD3 teacher vs EXP_M1's BC teacher n100 (CPU only).

  python experiments/exp_m1c_results.py     # -> results/EXP_M1/td3_19pct/{fig_EXP_M1c.png, results.md, results.json}

Plan and pre-registered criteria: roadmap/EXP_M1_td3_teacher.md §6. Metrics as in exp_m1_results.py:
AUC = mean eval success_at_end over all evals (K = 40), last-5 = mean of the last 5 evals, once-5 = the same for
success_once, started = last-5 >= 0.5. "A beats B" = same-seed paired mean difference >= 0.03 and the same direction
in every seed.

TD3-teacher runs are read from runs/tmp2/EXP_M1/antmaze-umaze-td3_19pct/<arm>-s<seed>/. The BC-teacher numbers (and
plain SAC, which ignores the teacher and is shared) come from results/EXP_M1/results.json, because the BC runs were
made on another machine. If raw BC runs are present under runs/tmp2/EXP_M1/antmaze-umaze-n100/, their curves are
drawn too (dashed).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp_m1_results import COLOR, EN, load, ms  # noqa: E402

TAG, BC = "td3_19pct", "n100"
ARMS = ["const_bc", "lqbc", "soft_lqbc", "e1", "jsrl", "tgrl"]   # sac is shared from EXP_M1
SEEDS = [0, 1, 2]
RUN_ROOT = ROOT / "runs" / "tmp2" / "EXP_M1"
OUT = ROOT / "results" / "EXP_M1" / TAG
KEYS = ("auc", "last5", "once5", "nt", "q", "done")


def paired(a: dict, b: dict, k: str):
    """mean difference a - b over seeds present in both, wins, losses, n"""
    d = [a[s][k] - b[s][k] for s in a if a.get(s) and b.get(s)]
    return (float(np.mean(d)) if d else float("nan")), sum(v > 0 for v in d), sum(v < 0 for v in d), len(d)


def verdict(dm, w, l, n, a, b) -> str:
    if n >= 2 and dm >= 0.03 and w == n:
        return f"`{a}` 勝"
    if n >= 2 and dm <= -0.03 and l == n:
        return f"`{b}` 勝"
    return "不分勝負"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bcj = json.loads((ROOT / "results" / "EXP_M1" / "results.json").read_text())
    bc_teacher = bcj["teachers"][BC]
    bc = bcj["runs"][BC]                                   # arm -> s0.. -> {auc, last5, ...}
    t = json.loads((ROOT / "teachers" / "maze" / f"antmaze-umaze_{TAG}.json").read_text())
    s_t = float(t["eval_success_rate"])

    raw = {a: {s: load(RUN_ROOT / f"antmaze-umaze-{TAG}" / f"{a}-s{s}") for s in SEEDS} for a in ARMS}
    td3 = {a: {f"s{s}": (None if r is None else {k: r[k] for k in KEYS}) for s, r in raw[a].items()} for a in ARMS}
    td3["sac"] = bc["sac"]                                 # shared plain SAC (no teacher)
    n_done = sum(r is not None and r["done"] for a in ARMS for r in raw[a].values())

    md = ["# EXP_M1-c 數值彙整表（AntMaze-UMaze，TD3 老師 vs BC 老師 n100）", "",
          "自動產生：`python experiments/exp_m1c_results.py`。計畫與事先定好的判讀標準：`roadmap/EXP_M1_td3_teacher.md` §6。",
          "AUC = 全部 40 次評估的 success_at_end 平均；last-5 = 最後 5 次平均；once-5 = 最後 5 次 success_once 平均；"
          "成功啟動 = last-5 ≥ 0.5。「A 勝 B」= 同 seed 配對差 ≥ 0.03 且全部 seed 同向。"
          "`sac` 不用老師，兩邊共用 EXP_M1 的結果。", "",
          f"完成 {n_done}/{len(ARMS) * len(SEEDS)} 個 TD3 老師 run。", "",
          "## 老師", "",
          "| 老師 | success_at_end | success_once | 局數 | 來源 |", "|---|---|---|---|---|",
          f"| BC n100 | {bc_teacher['confirm_end']:.3f} | {bc_teacher['confirm_once']:.3f} | {bc_teacher['confirm_episodes']} | "
          f"{bc_teacher['episodes']} 條 D4RL 軌跡 BC |",
          f"| TD3 `{TAG}` | {s_t:.3f} | {t['eval_success_once']:.3f} | {t['eval_episodes_verified']} | "
          f"TD3 + `{t['reward_mode']}` dense reward，第 {t['train_env_steps']:,} 步快照 |", ""]

    # ---- main table, TD3 teacher
    md += ["## TD3 老師", "",
           "| 組別 | 完成 | 成功啟動 | AUC | last-5 | once-5 | 老師執行 N^T | 老師查詢 | 各 seed last-5 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for a in ["sac"] + ARMS:
        rs = [td3[a].get(f"s{s}") for s in SEEDS]
        have = [r for r in rs if r]
        if not have:
            continue
        md.append(f"| `{a}`{' (共用)' if a == 'sac' else ''} | {sum(bool(r['done']) for r in have)}/{len(SEEDS)} | "
                  f"{sum(r['last5'] >= 0.5 for r in have)}/{len(have)} | {ms([r['auc'] for r in have])} | "
                  f"{ms([r['last5'] for r in have])} | {ms([r['once5'] for r in have])} | "
                  f"{np.mean([r['nt'] for r in have]) / 1e6:.2f}M | {np.mean([r['q'] for r in have]) / 1e6:.2f}M | "
                  + ", ".join("—" if r is None else f"{r['last5']:.2f}" for r in rs) + " |")

    # ---- BC vs TD3, per arm
    md += ["", "## BC 老師 n100 vs TD3 老師（同一方法）", "",
           "| 組別 | AUC BC | AUC TD3 | 差（TD3 − BC） | last-5 BC | last-5 TD3 | 成功啟動 BC | 成功啟動 TD3 |",
           "|---|---|---|---|---|---|---|---|"]
    for a in ["sac"] + ARMS:
        b = [v for v in bc.get(a, {}).values() if v]
        r = [v for v in td3[a].values() if v]
        if not b or not r:
            continue
        mb, mr = np.mean([v["auc"] for v in b]), np.mean([v["auc"] for v in r])
        md.append(f"| `{a}` | {mb:.3f} | {mr:.3f} | {mr - mb:+.3f} | {np.mean([v['last5'] for v in b]):.3f} | "
                  f"{np.mean([v['last5'] for v in r]):.3f} | {sum(v['last5'] >= 0.5 for v in b)}/{len(b)} | "
                  f"{sum(v['last5'] >= 0.5 for v in r)}/{len(r)} |")

    # ---- pairwise inside each teacher
    md += ["", "## 配對比較（同 seed）", "",
           "| 老師 | 比較 | ΔAUC | AUC 同向 | Δlast-5 | last-5 同向 | 判定 AUC | 判定 last-5 |", "|---|---|---|---|---|---|---|---|"]
    pw = {}
    for name, runs in (("BC n100", bc), ("TD3", td3)):
        for a in ("soft_lqbc", "lqbc"):
            for b in ["sac"] + ARMS:
                if b == a or (a == "lqbc" and b == "soft_lqbc") or a not in runs or b not in runs:
                    continue
                r1, r2 = paired(runs[a], runs[b], "auc"), paired(runs[a], runs[b], "last5")
                if r1[3] < 2:
                    continue
                pw[(name, a, b)] = r1
                md.append(f"| {name} | `{a}` vs `{b}` | {r1[0]:+.3f} | {r1[1]}/{r1[3]} | {r2[0]:+.3f} | {r2[1]}/{r2[3]} | "
                          f"{verdict(*r1, a, b)} | {verdict(*r2, a, b)} |")

    # ---- pre-registered hypotheses (roadmap §6)
    md += ["", "## 事先定好的判讀（roadmap §6）", ""]
    h1b, h1t = pw.get(("BC n100", "soft_lqbc", "jsrl")), pw.get(("TD3", "soft_lqbc", "jsrl"))
    if h1b and h1t:
        ok = h1t[0] - h1b[0] >= 0.03 and verdict(*h1t, "soft_lqbc", "jsrl") == "`soft_lqbc` 勝"
        md.append(f"1. **H1**（soft_lqbc 對 jsrl 的領先變大）：BC ΔAUC {h1b[0]:+.3f} → TD3 {h1t[0]:+.3f}（{h1t[1]}/{h1t[3]} 同向），"
                  f"差距變化 {h1t[0] - h1b[0]:+.3f} → **{'成立' if ok else '不成立'}**")
    h2b, h2t = pw.get(("BC n100", "soft_lqbc", "const_bc")), pw.get(("TD3", "soft_lqbc", "const_bc"))
    if h2b and h2t:
        v = verdict(*h2t, "soft_lqbc", "const_bc")
        if v == "`soft_lqbc` 勝":
            res = "成立"
        elif v == "不分勝負" and h2t[0] - h2b[0] >= 0.10:
            res = "部分成立：差距縮小"
        else:
            res = "不成立"
        md.append(f"2. **H2**（TD3 老師下 soft_lqbc 勝 const_bc）：BC ΔAUC {h2b[0]:+.3f} → TD3 {h2t[0]:+.3f}"
                  f"（{h2t[1]}/{h2t[3]} 同向，判定 {v}），差距變化 {h2t[0] - h2b[0]:+.3f} → **{res}**")
    beat = []
    for a in ARMS:
        r = [v for v in td3[a].values() if v]
        if len(r) >= 2 and np.mean([v["last5"] for v in r]) >= s_t + 0.05 and sum(v["last5"] > s_t for v in r) >= 2:
            beat.append(f"`{a}`")
    md.append(f"3. **超越老師**（last-5 ≥ s_T + 0.05 = {s_t + 0.05:.3f} 且 ≥ 2/3 seeds > s_T）：{'、'.join(beat) or '無'}")
    win_sac = [f"`{a}`" for a in ARMS if verdict(*paired(td3[a], td3["sac"], "auc"), a, "sac") == f"`{a}` 勝"]
    md.append(f"4. **AUC 勝純 SAC**：{'、'.join(win_sac) or '無'}")
    md.append("")
    (OUT / "results.md").write_text("\n".join(md))
    (OUT / "results.json").write_text(json.dumps(dict(teacher_td3=t, teacher_bc=bc_teacher, runs_td3=td3,
                                                      runs_bc_n100=bc), indent=1, default=float))

    # ---- figure: curves (TD3, + BC dashed if raw runs exist) | AUC bars BC vs TD3 | teacher-executed fraction
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw=dict(width_ratios=[1.5, 1.1, 1.0]))
    for a in ARMS:
        for tag, ls, alpha in ((TAG, "-", 0.13), (BC, "--", 0.0)):
            rs = [load(RUN_ROOT / f"antmaze-umaze-{tag}" / f"{a}-s{s}") for s in SEEDS] if tag == BC else list(raw[a].values())
            have = [r for r in rs if r is not None]
            if not have:
                continue
            L = min(len(r["sr"]) for r in have)
            x, Y = have[0]["steps"][:L] / 1e6, np.array([r["sr"][:L] for r in have])
            k = sum(not r["done"] for r in have)
            lab = f"{EN[a]} ({'TD3' if tag == TAG else 'BC'}, n={len(have)}" + (f", {k} running)" if k else ")")
            ax[0].plot(x, Y.mean(0), color=COLOR[a], lw=2 if tag == TAG else 1.2, ls=ls, label=lab)
            if alpha and len(have) >= 2:
                sd = Y.std(0, ddof=1)
                ax[0].fill_between(x, Y.mean(0) - sd, Y.mean(0) + sd, color=COLOR[a], alpha=alpha, lw=0)
            if tag == TAG:
                tf = [r["tf"] for r in have if r["tf"]]
                if tf and a in ("e1", "jsrl"):
                    Lt = min(len(v) for v in tf)
                    T = np.array([[v for _, v in z[:Lt]] for z in tf])
                    ax[2].plot(np.array([s for s, _ in tf[0][:Lt]]) / 1e6, T.mean(0), color=COLOR[a], lw=2, label=EN[a])
    ax[0].axhline(0.0, color=COLOR["sac"], lw=2, label="SAC (no teacher), EXP_M1, n=3")
    ax[0].axhline(s_t, color="#555555", ls=":", lw=1, label=f"TD3 teacher alone {s_t:.2f}")
    ax[0].axhline(bc_teacher["confirm_end"], color="#aaaaaa", ls=":", lw=1,
                  label=f"BC teacher n100 alone {bc_teacher['confirm_end']:.2f}")
    ax[0].set_title("Student success at end (solid: TD3 teacher, dashed: BC teacher)", fontsize=10)
    ax[0].set_xlabel("Train env steps (M)")
    ax[0].set_xlim(0, 2.0)
    # bars
    order = ["sac"] + ARMS
    xs = np.arange(len(order))
    for off, runs, name, hatch in ((-0.2, bc, "BC teacher n100", "//"), (0.2, td3, "TD3 teacher", "")):
        vals = [[v["auc"] for v in runs.get(a, {}).values() if v] for a in order]
        ax[1].bar(xs + off, [np.mean(v) if v else 0 for v in vals], 0.38, color=[COLOR[a] for a in order],
                  alpha=0.45 if hatch else 0.9, hatch=hatch, edgecolor="white", label=name)
        for i, v in enumerate(vals):
            ax[1].scatter([xs[i] + off] * len(v), v, s=10, color="#222222", zorder=3)
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(order, rotation=30, fontsize=8.5)
    ax[1].set_title("AUC per method (left/hatched: BC teacher, right: TD3 teacher; dots = seeds)", fontsize=10)
    ax[2].set_title("TD3 teacher: fraction of env steps executed by the teacher", fontsize=10)
    ax[2].set_xlabel("Train env steps (M)")
    ax[2].set_xlim(0, 2.0)
    for a_ in ax:
        a_.set_ylim(-0.02, 1.02)
        a_.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        if a_.get_legend_handles_labels()[0]:
            a_.legend(fontsize=7, loc="best", frameon=False)
    fig.suptitle(f"EXP_M1-c: D4RL AntMaze-UMaze, TD3 teacher ({s_t:.2f}) vs BC teacher n100 "
                 f"({bc_teacher['confirm_end']:.2f}), SAC learner, sparse, zero demos | Mean ± sample SD | "
                 f"{n_done} of {len(ARMS) * len(SEEDS)} TD3 runs complete", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_EXP_M1c.png", dpi=110)
    plt.close(fig)
    print(f"wrote {OUT}")
    print("\n".join(md[md.index("## 事先定好的判讀（roadmap §6）"):]))


if __name__ == "__main__":
    main()
