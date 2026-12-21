"""exp_final_3b_qnorm results (roadmap/exp_final_3b_qnorm.md). CPU only.

StackCube, BC teacher n75. Groups: const_bc lambda2 0.1-10 (exp_final_3b), const_bc lambda2 30, 100 (this experiment),
const_bc + Q normalisation lambda2 1, 10 (this experiment), soft_lqbc lambda2 0.1-10 (exp_final_3b, reference),
phase 2: soft_lqbc + Q normalisation lambda2 1, 3, 10 (this experiment; does the Q-filter beat const BC under Q-norm?).
Writes results/exp_final_3b/stackcube/qnorm/{fig_exp_final_3b_qnorm.png, results.md, results.json}.
    python experiments/exp_final_qnorm_results.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2"
R3B, RQN = RUNS / "exp_final_3b" / "n75", RUNS / "exp_final_3b_qnorm" / "n75"
OUT = ROOT / "results" / "exp_final_3b" / "stackcube" / "qnorm"
SEEDS = [0, 1, 2]
TEACHER_SR = 0.123          # n75, local 512-episode check (exp_final teacher_check)
LS = lambda l: f"{l:g}"     # noqa: E731

# (key, label, colour, linestyle, {lambda2: dir template with {s}})
GROUPS = [
    ("const", "RL + BC (const 0.33), no Q-norm", "#d9480f", "-",
     {**{l: str(R3B / f"const_bc-l{LS(l)}-s{{s}}") for l in (0.1, 0.3, 1, 3, 10)},
      **{l: str(RQN / f"const_bc_plain-l{LS(l)}-s{{s}}") for l in (30, 100)}}),
    ("qnorm", "RL + BC (const 0.33) + Q-norm (TD3+BC style)", "#1864ab", "-",
     {l: str(RQN / f"const_bc_qnorm-l{LS(l)}-s{{s}}") for l in (1, 10)}),
    ("soft", "soft LQBC (reference)", "#868e96", "--",
     {l: str(R3B / f"soft_lqbc-l{LS(l)}-s{{s}}") for l in (0.1, 0.3, 1, 3, 10)}),
    ("softqn", "soft LQBC + Q-norm (phase 2)", "#7048e8", "-",
     {l: str(RQN / f"soft_lqbc_qnorm-l{LS(l)}-s{{s}}") for l in (1, 3, 10)}),
]
N_NEW = 21                  # phase 1: 12 (qnorm 1/10, plain 30/100); phase 2: 9 (softqn 1/3/10)


def _run(d: Path) -> dict:
    run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()] \
        if (d / "metrics.jsonl").exists() else []
    ev = [r for r in rows if "eval/success_rate" in r]
    out = dict(status="done" if run.get("status") == "completed" else ("missing" if not run else "running"), rows=ev)
    if ev:
        sr = [r["eval/success_rate"] for r in ev]
        out.update(auc=float(np.mean(sr)), last5=float(np.mean(sr[-5:])), q_end=ev[-1].get("train/q_mean"))
    return out


def load() -> dict:
    return {k: {l: {s: _run(Path(t.format(s=s))) for s in SEEDS} for l, t in lam.items()} for k, *_, lam in GROUPS}


def stat(runs: dict, key: str, done_only: bool = True):
    v = [r[key] for r in runs.values() if key in r and (r["status"] == "done" or not done_only)]
    if not v:
        return None, None, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None), len(v)


def fmt(m, sd, n) -> str:
    if m is None:
        return "—"
    return f"{m:.3f}" + (f" ± {sd:.3f}" if sd is not None else "") + f" (n={n})"


def bc_share(r: dict, lam: float, qnorm: bool) -> list:
    """(step, share) with share = lam*bc_loss / (|rl_loss| / norm + lam*bc_loss): a loss-size proxy of how much of the
    actor loss is BC; norm = max(|q_mean|, 1) for the Q-normalised group (the logged rl_loss is the raw one)."""
    out = []
    for x in r["rows"]:
        if "bc/bc_loss" not in x or "bc/rl_loss" not in x:
            continue
        rl = abs(x["bc/rl_loss"]) / (max(abs(x.get("train/q_mean", 0.0)), 1.0) if qnorm else 1.0)
        bc = lam * x["bc/bc_loss"]
        out.append((x["train_env_steps"], bc / (rl + bc) if rl + bc > 0 else np.nan))
    return out


def _curve(runs: dict, fn):
    series = [fn(r) for r in runs.values() if r["rows"]]
    series = [s for s in series if s]
    if not series:
        return None
    steps = sorted({x for s in series for x, _ in s})
    Y = np.full((len(series), len(steps)), np.nan)
    ix = {x: i for i, x in enumerate(steps)}
    for g, s in enumerate(series):
        for x, y in s:
            Y[g, ix[x]] = y
    m = np.nanmean(Y, 0)
    cnt = np.sum(~np.isnan(Y), 0)
    sd = np.where(cnt >= 2, np.nanstd(Y, 0, ddof=1) if len(series) > 1 else np.nan, np.nan)
    return np.array(steps) / 1e6, m, sd, len(series)


def figure(d: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    n_new = sum(r["status"] == "done" for k in ("const", "qnorm", "softqn") for l, rs in d[k].items()
                if k != "const" or l in (30, 100) for r in rs.values())
    for col, metric in ((0, "auc"), (1, "last5")):
        a = ax[0, col]
        for k, lab, c, ls, _ in GROUPS:
            pts = [(l, *stat(rs, metric)) for l, rs in sorted(d[k].items())]
            pts = [p for p in pts if p[1] is not None]
            if not pts:
                continue
            xs = [p[0] for p in pts]
            a.errorbar(xs, [p[1] for p in pts], yerr=[p[2] or 0 for p in pts], color=c, ls=ls, marker="o", ms=6,
                       lw=2, capsize=4, label=lab)
            for x, m, _, n in pts:
                if n < 3:
                    a.annotate(f"n={n}", (x, m), textcoords="offset points", xytext=(4, -12), fontsize=7, color=c)
        a.axhline(TEACHER_SR, color="#2f9e44", ls=":", lw=1.5, label=f"BC teacher n75 ({TEACHER_SR})")
        a.set_xscale("log")
        a.set(xlabel="λ₂ (BC weight)", ylabel="AUC (mean eval success)" if metric == "auc" else "last-5 eval success",
              ylim=(-0.02, 1.02), title=("AUC" if metric == "auc" else "Last-5") + " vs λ₂ (mean ± sample SD, done runs)")
        a.grid(alpha=0.3, which="both")
    ax[0, 0].legend(fontsize=8, loc="lower right")
    # Q value at the end of training vs lambda2
    a = ax[0, 2]
    for k, lab, c, ls, _ in [g for g in GROUPS if g[0] in ("const", "qnorm", "softqn")]:
        pts = [(l, *stat(rs, "q_end")) for l, rs in sorted(d[k].items())]
        pts = [p for p in pts if p[1] is not None]
        if pts:
            a.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] or 0 for p in pts], color=c, ls=ls,
                       marker="o", lw=2, capsize=4, label=lab)
    a.set_xscale("log")
    a.set(xlabel="λ₂", ylabel="train/q_mean at the end", title="Final Q value vs λ₂")
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=8)
    # bottom row: curves at lambda2 10 and 1 (const vs qnorm), and the BC share of the actor loss
    pairs = [("const", 10, "#d9480f", "-"), ("qnorm", 10, "#1864ab", "-"), ("const", 1, "#d9480f", ":"),
             ("qnorm", 1, "#1864ab", ":"), ("const", 100, "#862e9c", "-"), ("softqn", 10, "#7048e8", "-"),
             ("softqn", 1, "#7048e8", ":")]
    for k, l, c, ls in pairs:
        rs = d[k].get(l, {})
        nm = {"const": "no Q-norm", "qnorm": "Q-norm", "softqn": "soft + Q-norm"}[k] + f" λ₂ {LS(l)}"
        for a, fn in ((ax[1, 0], lambda r: [(x["train_env_steps"], x["eval/success_rate"]) for x in r["rows"]]),
                      (ax[1, 1], lambda r: [(x["train_env_steps"], x["train/q_mean"]) for x in r["rows"] if "train/q_mean" in x]),
                      (ax[1, 2], lambda r, l=l, k=k: bc_share(r, l, k in ("qnorm", "softqn")))):
            cv = _curve(rs, fn)
            if cv is None:
                continue
            x, m, sd, n = cv
            a.plot(x, m, color=c, ls=ls, lw=2, label=f"{nm} (n={n})")
            ok = ~np.isnan(sd)
            if ok.any():
                a.fill_between(x[ok], (m - sd)[ok], (m + sd)[ok], color=c, alpha=0.12)
    ax[1, 0].axhline(TEACHER_SR, color="#2f9e44", ls=":", lw=1.5)
    ax[1, 0].set(xlabel="env steps (M)", ylabel="eval success", ylim=(-0.02, 1.02), title="Learning curves")
    ax[1, 1].set(xlabel="env steps (M)", ylabel="train/q_mean", title="Q value during training")
    ax[1, 2].set(xlabel="env steps (M)", ylabel="λ₂·BC / (|RL| + λ₂·BC)", ylim=(-0.02, 1.02),
                 title="BC share of the actor loss (loss-size proxy)")
    for a in ax[1]:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f"exp_final_3b_qnorm | StackCube, BC teacher n75 (0.123) | Mean ± sample SD | {n_new} of {N_NEW} new runs complete")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def paired(d: dict, l: float, metric: str, ka: str = "const", kb: str = "qnorm"):
    """paired per-seed difference ka - kb at lambda2 l (done seeds only)."""
    a, b = d[ka].get(l, {}), d[kb].get(l, {})
    common = [s for s in SEEDS if a.get(s, {}).get("status") == "done" and b.get(s, {}).get("status") == "done"]
    if not common:
        return None
    diff = [a[s][metric] - b[s][metric] for s in common]
    return dict(seeds=common, diff=diff, mean=float(np.mean(diff)), n_pos=sum(x > 0 for x in diff))


def write_md(d: dict) -> None:
    lines = ["# exp_final_3b_qnorm results", "",
             "StackCube, BC teacher n75 (local 0.123), sparse reward, zero demos, SAC, 3M steps, seeds 0–2. "
             "AUC = mean of all eval success rates; last-5 = mean of the last 5. Q-norm = the actor's RL term divided "
             "by max(mean|Q(s,a_π)|, 1) (TD3+BC style). const_bc λ₂ 0.1–10 and soft LQBC are from exp_final_3b.", "",
             "| group | λ₂ | done | AUC | last-5 | Q at end |", "|---|---|---|---|---|---|"]
    for k, lab, *_ in GROUPS:
        for l, rs in sorted(d[k].items()):
            n = sum(r["status"] == "done" for r in rs.values())
            lines.append(f"| {lab} | {LS(l)} | {n}/3 | {fmt(*stat(rs, 'auc'))} | {fmt(*stat(rs, 'last5'))} | "
                         f"{fmt(*stat(rs, 'q_end'))} |")
    lines += ["", "## Pre-registered judgement (roadmap §1)", "",
              "| 假設 | 判定 | 根據 |", "|---|---|---|"]
    p10 = {m: paired(d, 10, m) for m in ("auc", "last5")}
    if all(p and len(p["seeds"]) == 3 for p in p10.values()):
        ok = all(p["mean"] >= 0.10 and p["n_pos"] >= 2 for p in p10.values())
        q1 = "成立" if ok else "不成立"
    else:
        q1 = "pending"
    fmtp = lambda p: "—" if not p else f"{p['mean']:+.3f}（{p['n_pos']}/{len(p['seeds'])} seeds 為正）"  # noqa: E731
    lines.append(f"| Q1：Q 正規化在 λ₂ 10 讓 AUC 和 last-5 都低 ≥ 0.10 | {q1} | 原本 − 正規化：AUC {fmtp(p10['auc'])}，last-5 {fmtp(p10['last5'])} |")
    p1 = paired(d, 1, "last5")
    q2 = "pending" if not (p1 and p10["last5"] and len(p1["seeds"]) == 3 and len(p10["last5"]["seeds"]) == 3) else (
        "是" if p10["last5"]["mean"] > p1["mean"] else "否")
    lines.append(f"| Q2（描述）：last-5 差 λ₂ 10 > λ₂ 1 | {q2} | λ₂ 1：{fmtp(p1)}；λ₂ 10：{fmtp(p10['last5'])} |")
    a10, a30, a100 = (stat(d["const"].get(l, {}), "auc") for l in (10, 30, 100))
    q3 = "pending" if a30[2] < 3 or a10[2] < 3 else (
        f"λ₂ 30 − λ₂ 10 = {a30[0] - a10[0]:+.3f}" + ("" if a100[2] < 3 else f"；λ₂ 100 − λ₂ 10 = {a100[0] - a10[0]:+.3f}"))
    lines.append(f"| Q3（描述）：不正規化時 λ₂ 30 和 10 差 < 0.05，λ₂ 100 才掉 | {q3} | AUC 平均 |")
    lines.append("| Q4（描述）：BC 佔 actor loss 的比例，原本隨 Q 長大下降、正規化後不降 | 看圖右下 | 損失大小的近似，不是梯度 |")
    # phase 2: soft LQBC + Q-norm vs const BC + Q-norm (paired, lambda2 1 and 10)
    q5p = {l: paired(d, l, "auc", "softqn", "qnorm") for l in (1, 10)}
    if all(p and len(p["seeds"]) == 3 for p in q5p.values()):
        win = [l for l, p in q5p.items() if p["mean"] >= 0.05 and p["n_pos"] >= 2]
        q5 = ("成立（λ₂ " + "、".join(LS(l) for l in win) + "）") if win else "不成立"
    else:
        q5 = "pending"
    lines.append(f"| Q5：Q 正規化下 soft LQBC 在 λ₂ 1 或 10 的 AUC 比 RL+BC 高 ≥ 0.05（≥ 2/3 seeds） | {q5} | "
                 f"soft − const（都加 Q 正規化）：λ₂ 1 {fmtp(q5p[1])}；λ₂ 10 {fmtp(q5p[10])} |")
    s10 = stat(d["softqn"].get(10, {}), "last5")
    q6 = "pending" if s10[2] < 3 else ("是" if s10[0] < 0.5 else "否")
    lines.append(f"| Q6（描述）：soft + Q 正規化 λ₂ 10 也卡住（last-5 < 0.5） | {q6} | last-5 {fmt(*s10)} |")
    best = lambda k: max(((l, stat(rs, "auc")) for l, rs in d[k].items() if stat(rs, "auc")[2] == 3),  # noqa: E731
                         key=lambda t: t[1][0], default=None)
    bs = {k: best(k) for k in ("const", "qnorm", "soft", "softqn")}
    lines.append("| Q7（描述）：各組最好的 λ₂ 的 AUC | — | " + "；".join(
        f"{k} λ₂ {LS(v[0])} {v[1][0]:.3f}" if v else f"{k} —" for k, v in bs.items()) + " |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    js = {k: {LS(l): {str(s): {kk: r.get(kk) for kk in ("status", "auc", "last5", "q_end")} for s, r in rs.items()}
              for l, rs in d[k].items()} for k in d}
    (OUT / "results.json").write_text(json.dumps(js, indent=1))


def main() -> int:
    d = load()
    OUT.mkdir(parents=True, exist_ok=True)
    figure(d, OUT / "fig_exp_final_3b_qnorm.png")
    write_md(d)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
