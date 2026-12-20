"""exp_final results: figures + pre-registered tables for exp_final_3a_ii (roadmap/exp_final_3a_ii.md) and
exp_final_3b (roadmap/exp_final_3b.md).

  python experiments/exp_final_results.py [3a|3b|all] [stack|peg|all]
      -> results/exp_final_3a_ii/{stackcube,peginsertion}/, results/exp_final_3b/{stackcube,peginsertion}/
CPU only. Also imported by experiments/running_status.py for the live figures (live=True).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2"
R3A, R3B, RCH = RUNS / "exp_final_3a_ii", RUNS / "exp_final_3b", RUNS / "exp_final"
RES3A, RES3B = ROOT / "results" / "exp_final_3a_ii", ROOT / "results" / "exp_final_3b"
OUT3A, OUT3B = RES3A / "stackcube", RES3B / "stackcube"
E001 = ROOT / "results" / "exp_001"
EXP6_JSON = ROOT / "results" / "exp6" / "results.json"
J1 = RUNS / "EXP_J1"
SEEDS = [0, 1, 2]
STEPS = 3_000_000
A_TEACHERS = ["rl14", "rl47"]
A_ARMS = ["soft_lqbc", "const_bc", "lqbc", "jsrl"]
B_TEACHERS = ["n75", "n200"]
LAMS = [0.1, 0.3, 1, 3, 10]
B_ARMS = ["soft_lqbc", "const_bc"]
STORED_SR = {"rl14": 0.139, "rl47": None, "n75": 0.150, "n200": 0.488,
             "peg_rl22": 0.221, "peg_rl46": None, "peg_bc25": 0.264, "peg_bc50": 0.459}
TNAME = {"rl14": "RL-14 (weak RL)", "rl47": "RL-47 (good RL)", "n75": "BC n75 (weak BC)", "n200": "BC n200 (good BC)",
         "peg_rl22": "Peg RL-22 (weak RL)", "peg_rl46": "Peg RL-46 (good RL)", "peg_bc25": "Peg BC-25 (weak BC)",
         "peg_bc50": "Peg BC-50 (good BC)"}
TASK = "stack"
TASK_TITLE = "sparse StackCube (exp6 setting, zero demo, SAC, 3M)"
SAC_DIR = E001 / "exp6_anchors"            # sac_s{seed}: teacher-free SAC of the same setting (other machine)
SAC_NOTE = "exp6 anchors"
TASKS = {
    "stack": dict(A=["rl14", "rl47"], B=["n75", "n200"], steps=3_000_000, sub="stackcube",
                  title="sparse StackCube (exp6 setting, zero demo, SAC, 3M)", sac=E001 / "exp6_anchors",
                  sac_note="exp6 anchors"),
    "peg": dict(A=["peg_rl22", "peg_rl46"], B=["peg_bc25", "peg_bc50"], steps=4_000_000, sub="peginsertion",
                title="sparse PegInsertionSide (exp_002 setting, zero demo, SAC, 4M)",
                sac=ROOT / "results" / "exp_002" / "sac" / "run_data", sac_note="exp_002 SAC, other machine"),
}


def set_task(task: str) -> None:
    """Point the module globals at one task (stack | peg)."""
    global TASK, A_TEACHERS, B_TEACHERS, STEPS, OUT3A, OUT3B, TASK_TITLE, SAC_DIR, SAC_NOTE
    c = TASKS[task]
    TASK, A_TEACHERS, B_TEACHERS, STEPS = task, list(c["A"]), list(c["B"]), int(c["steps"])
    OUT3A, OUT3B, TASK_TITLE = RES3A / c["sub"], RES3B / c["sub"], c["title"]
    SAC_DIR, SAC_NOTE = c["sac"], c["sac_note"]
NAME = {"soft_lqbc": "soft LQBC (ours)", "const_bc": "RL + BC, no Q-filter (w 0.33)", "lqbc": "hard LQBC",
        "jsrl": "JSRL", "sac": "SAC (no teacher)", "soft_shuffle": "soft weights shuffled in batch"}
COLOR = {"soft_lqbc": "#1f77b4", "const_bc": "#2ca02c", "lqbc": "#d62728", "jsrl": "#ff7f0e", "sac": "#7f7f7f",
         "soft_shuffle": "#9467bd"}
LAM_S = lambda l: f"{l:g}"  # noqa: E731


# ---------------------------------------------------------------- loading
def _rows(d: Path) -> list:
    p = d / "metrics.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _status(d: Path) -> str:
    p = d / "run.json"
    if not p.exists():
        return "queued"
    st = json.loads(p.read_text()).get("status")
    return {"completed": "done", "failed": "failed"}.get(st, "running")


def _run(d: Path) -> dict:
    return dict(rows=_rows(d), status=_status(d))


def teacher_sr() -> dict:
    """Teacher-alone success_at_end measured on this machine (512 episodes, seed 90000), else the stored value."""
    sr = dict(STORED_SR)
    for p in (RCH / "teacher_check" / "teacher_check.json", RCH / "rl47_teacher" / "check" / "teacher_check.json",
              RCH / "teacher_check_peg" / "teacher_check.json", RCH / "peg_rl46_teacher" / "check" / "teacher_check.json"):
        if p.exists():
            for t in json.loads(p.read_text())["teachers"]:
                sr[t["tag"]] = float(t["success_at_end"])
    return sr


def load_3a() -> dict:
    """{(teacher, arm): {seed: run}}; sac = teacher-free SAC of the same setting (other machine)."""
    d = {(t, a): {s: _run(R3A / t / f"{a}-s{s}") for s in SEEDS} for t in A_TEACHERS for a in A_ARMS}
    d[("any", "sac")] = {s: dict(rows=_rows(SAC_DIR / f"sac_s{s}"), status="done") for s in SEEDS}
    return d


def load_3b() -> dict:
    """{(teacher, arm, lam): {seed: run}}; soft_shuffle only at lam 1."""
    d = {(t, a, l): {s: _run(R3B / t / f"{a}-l{LAM_S(l)}-s{s}") for s in SEEDS}
         for t in B_TEACHERS for a in B_ARMS for l in LAMS}
    for t in B_TEACHERS:
        d[(t, "soft_shuffle", 1)] = {s: _run(R3B / t / f"soft_shuffle-l1-s{s}") for s in SEEDS}
    return d


# ---------------------------------------------------------------- per-run numbers
def _ev(rows: list) -> list:
    return [r for r in rows if "eval/success_rate" in r and "train_env_steps" in r]


def auc_last5(rows: list):
    sr = [r["eval/success_rate"] for r in _ev(rows)]
    return (float(np.mean(sr)), float(np.mean(sr[-5:]))) if sr else (None, None)


def bc_weight(rows: list, arm: str, late: bool = False):
    """Weight actually applied to the BC term: soft σ(ΔQ/T) mean (soft_lqbc, soft_shuffle), hard accept rate (lqbc),
    0.33 (const_bc). late = mean over evals in 2M-3M."""
    if arm == "const_bc":
        return 0.33
    key = "bc/accept_rate_hard" if arm == "lqbc" else "bc/soft_weight_mean"
    w = [r[key] for r in _ev(rows) if key in r and (not late or r["train_env_steps"] >= 2_000_000)]
    return float(np.mean(w)) if w else None


def summarize(runs: dict, arm: str) -> dict:
    done = [s for s, v in runs.items() if v["status"] == "done" and auc_last5(v["rows"])[0] is not None]
    return dict(done=done, n=len(runs),
                auc={s: auc_last5(runs[s]["rows"])[0] for s in done},
                last5={s: auc_last5(runs[s]["rows"])[1] for s in done},
                w={s: bc_weight(runs[s]["rows"], arm) for s in done},
                w_late={s: bc_weight(runs[s]["rows"], arm, late=True) for s in done},
                teacher_steps={s: (_ev(runs[s]["rows"])[-1].get("exec/teacher_steps_total", 0.0)) for s in done})


def _m(d: dict):
    v = [x for x in d.values() if x is not None]
    return float(np.mean(v)) if v else None


def _fmt(d: dict) -> str:
    v = [x for x in d.values() if x is not None]
    if not v:
        return "—"
    return f"{np.mean(v):.3f}" + (f" ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else "")


def compare(x: dict, y: dict, metric: str = "auc") -> tuple:
    """Paired by seed: 'win' if mean diff >= 0.03 and >= 2 of 3 seeds ahead; 'lose' mirrored; else 'tie'."""
    common = [s for s in SEEDS if s in x[metric] and s in y[metric]]
    if len(common) < len(SEEDS):
        return "pending", None, common
    d = [x[metric][s] - y[metric][s] for s in common]
    m = float(np.mean(d))
    if m >= 0.03 and sum(v > 0 for v in d) >= 2:
        return "win", m, common
    if m <= -0.03 and sum(v < 0 for v in d) >= 2:
        return "lose", m, common
    return "tie", m, common


# ---------------------------------------------------------------- curves
def _mean_sd(runs: dict, key: str, scale: float = 1.0):
    curves = []
    for v in runs.values():
        ev = [r for r in _ev(v["rows"]) if key in r]
        if ev:
            curves.append((np.array([r["train_env_steps"] for r in ev], float), np.array([r[key] for r in ev], float)))
    if not curves:
        return None
    steps = sorted({x for c in curves for x in c[0]})
    idx = {x: i for i, x in enumerate(steps)}
    Y = np.full((len(curves), len(steps)), np.nan)
    for g, (x, y) in enumerate(curves):
        for a, b in zip(x, y):
            Y[g, idx[a]] = b * scale
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu, sd = np.nanmean(Y, 0), np.nanstd(Y, 0, ddof=1)
    cnt = np.sum(~np.isnan(Y), 0)
    return np.array(steps) / 1e6, mu, np.where(cnt >= 2, sd, np.nan), len(curves)


def _style(ax, ylim=(-0.02, 1.02)):
    ax.set_xlim(0, STEPS / 1e6)
    ax.set_ylim(*ylim)
    ax.grid(alpha=0.25, lw=0.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _count(runs_iter) -> tuple:
    done = alls = 0
    for runs in runs_iter:
        alls += len(runs)
        done += sum(v["status"] == "done" for v in runs.values())
    return done, alls


def _lab(arm: str, runs: dict, n: int) -> str:
    k = sum(v["status"] == "running" for v in runs.values())
    return f"{NAME[arm]} (n={n}" + (f", {k} running" if k else "") + ")"


# ---------------------------------------------------------------- 3a_ii
def figure_3a(data: dict, path: Path, live: bool = False) -> None:
    plt = _plt()
    sr = teacher_sr()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), squeeze=False)
    for j, t in enumerate(A_TEACHERS):
        for i, (key, title) in enumerate([("eval/success_rate", "student-alone eval success (end)"),
                                          (None, "weight applied to the BC term")]):
            ax = axes[i][j]
            for arm in A_ARMS + ["sac"]:
                runs = data[("any", "sac")] if arm == "sac" else data[(t, arm)]
                if key is None:
                    if arm in ("jsrl", "sac"):
                        continue
                    if arm == "const_bc":
                        ms = _mean_sd(runs, "eval/success_rate", 0.0)
                        if ms:
                            ax.plot(ms[0], ms[1] + 0.33, color=COLOR[arm], lw=2, label=f"{NAME[arm]} (fixed 0.33)")
                        continue
                    k = "bc/accept_rate_hard" if arm == "lqbc" else "bc/soft_weight_mean"
                else:
                    k = key
                ms = _mean_sd(runs, k)
                if ms is None:
                    continue
                x, mu, sd, n = ms
                ext = arm == "sac"
                ax.plot(x, mu, color=COLOR[arm], lw=1.4 if ext else 2.2, ls="--" if ext else "-",
                        label=(f"{NAME[arm]} (n={n}, {SAC_NOTE})" if ext else _lab(arm, runs, n)))
                if not ext:
                    ax.fill_between(x, mu - sd, mu + sd, color=COLOR[arm], alpha=0.15, lw=0)
            if key is not None and sr.get(t) is not None:
                ax.axhline(sr[t], color="k", ls=":", lw=1, label=f"teacher alone ({sr[t]:.1%}, local 512 ep)")
            ax.set_title(f"{TNAME[t]}: {title}", fontsize=10)
            ax.set_xlabel("Train env steps (M)")
            _style(ax, (-0.02, 1.02) if key else (-0.02, 0.6))
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7.5, loc="best", frameon=False)
    done, alls = _count(v for k, v in data.items() if k[0] != "any")
    head = "NOT FINISHED | " if done < alls else ""
    fig.suptitle(f"{head}exp_final_3a_ii: weak vs good RL teacher, {TASK_TITLE}"
                 f" | Mean ± sample SD | {done} of {alls} runs complete", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def grid_2x2(data3a: dict, data3b: dict) -> dict:
    """AUC per (teacher, arm) for the BC/RL x weak/good grid. BC side: 3b at lambda2 1 (soft, const), local jsrl
    (3a_ii n75 s0 + EXP_J1 n75 s1-2, 3a_ii n200 s0-2), lqbc from exp6 results.json (other time)."""
    out: dict = {}
    for t in A_TEACHERS:
        for a in A_ARMS:
            out[(t, a)] = summarize(data3a[(t, a)], a)["auc"]
    exp6 = json.loads(EXP6_JSON.read_text()) if EXP6_JSON.exists() else {}
    e002 = ROOT / "results" / "exp_002" / "results.json"          # Peg BC-25 (teammate, other machine)
    e002 = json.loads(e002.read_text()) if e002.exists() else {}
    for t in B_TEACHERS:
        for a in B_ARMS:
            out[(t, a)] = summarize(data3b[(t, a, 1)], a)["auc"]
        if t == "peg_bc25":
            lq = e002.get("arms", {}).get("lqbc", {}).get("auc", {})
        else:
            lq = exp6.get("teachers", {}).get(t, {}).get("lqbc", {}).get("auc", {})
        out[(t, "lqbc")] = {int(s): v for s, v in lq.items() if int(s) in SEEDS}
        js = {s: _run(R3A / t / f"jsrl-s{s}") for s in SEEDS}
        if t == "n75":
            for s in (1, 2):
                if js[s]["status"] == "queued":
                    js[s] = _run(J1 / "n75" / f"jsrl-s{s}")
        out[(t, "jsrl")] = summarize(js, "jsrl")["auc"]
    sac = summarize(data3a[("any", "sac")], "sac")["auc"]
    for t in A_TEACHERS + B_TEACHERS:
        out[(t, "sac")] = sac
    return out


def figure_2x2(grid: dict, path: Path) -> None:
    plt = _plt()
    sr = teacher_sr()
    arms = ["soft_lqbc", "const_bc", "lqbc", "jsrl", "sac"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True)
    for ax, t in zip(axes.flat, B_TEACHERS + A_TEACHERS):
        for i, a in enumerate(arms):
            v = [x for x in grid.get((t, a), {}).values() if x is not None]
            if not v:
                ax.text(i, 0.02, "n/a", ha="center", fontsize=8, color="0.5")
                continue
            ax.bar(i, np.mean(v), color=COLOR[a], alpha=0.85,
                   yerr=(np.std(v, ddof=1) if len(v) > 1 else None), capsize=3)
            ax.scatter([i] * len(v), v, color="k", s=10, zorder=3)
            ax.text(i, np.mean(v) + 0.03, f"{np.mean(v):.2f}\n(n={len(v)})", ha="center", fontsize=7.5)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([NAME[a].split(" (")[0].replace("RL + BC, no Q-filter", "RL+BC\n(no Q-filter)")
                            for a in arms], fontsize=8)
        s = f"{sr[t]:.1%}" if sr.get(t) is not None else "?"
        ax.set_title(f"{TNAME[t]}, teacher alone {s}", fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("AUC (mean eval success over 3M)")
    axes[1][0].set_ylabel("AUC (mean eval success over 3M)")
    fig.suptitle(f"Teacher type x quality, {TASK_TITLE} | bars: mean ± sample SD, dots: seeds\n"
                 f"BC row: soft/RL+BC from exp_final_3b (λ₂ 1), hard LQBC from "
                 f"{'exp6' if TASK == 'stack' else 'exp_002 (BC-25 only)'} (other time), SAC: {SAC_NOTE}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def tables_3a(data: dict, data3b: dict) -> tuple:
    sr = teacher_sr()
    S = {k: summarize(v, k[1]) for k, v in data.items()}
    md = ["# exp_final_3a_ii results", "",
          "AUC = mean of all eval success rates; last-5 = mean of the last 5. Seeds 0, 1, 2. "
          f"SAC = {SAC_NOTE} (teacher-free, seeds 0–2). Teacher alone = local 512-episode check. Task: {TASK_TITLE}.", "",
          "| teacher | teacher alone | arm | done | AUC | AUC per seed | last-5 | last-5 per seed | BC weight (mean / 2–3M) | teacher steps (M) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in A_TEACHERS:
        for a in A_ARMS + ["sac"]:
            s = S[("any", "sac")] if a == "sac" else S[(t, a)]
            per = lambda d: ", ".join(f"{d[k]:.3f}" for k in s["done"]) or "—"  # noqa: E731
            w = _m(s["w"])
            wl = _m(s["w_late"])
            ts = _m(s["teacher_steps"])
            md.append(f"| {t} | {'—' if sr.get(t) is None else f'{sr[t]:.3f}'} | {NAME[a]} | {len(s['done'])}/{s['n']} | {_fmt(s['auc'])} | {per(s['auc'])} | "
                      f"{_fmt(s['last5'])} | {per(s['last5'])} | "
                      f"{'—' if w is None else f'{w:.2f} / {wl:.2f}' if wl is not None else f'{w:.2f}'} | "
                      f"{'—' if ts is None else f'{ts / 1e6:.2f}'} |")
    md += ["", "## Pre-registered judgement (roadmap §6: mean paired diff ≥ 0.03 and ≥ 2 of 3 seeds same direction)", ""]
    js: dict = {"summary": {f"{k[0]}:{k[1]}": v for k, v in S.items()}, "teacher_sr": sr}
    rows = ["| teacher | soft LQBC vs | AUC | last-5 |", "|---|---|---|---|"]
    verdict: dict = {}
    for t in A_TEACHERS:
        for b in ["sac", "jsrl", "const_bc", "lqbc"]:
            y = S[("any", "sac")] if b == "sac" else S[(t, b)]
            ca, cl = compare(S[(t, "soft_lqbc")], y), compare(S[(t, "soft_lqbc")], y, "last5")
            verdict[(t, b)] = (ca[0], cl[0])
            f = lambda c: c[0] if c[1] is None else f"**{c[0]}** ({c[1]:+.3f})" if c[0] != "tie" else f"tie ({c[1]:+.3f})"  # noqa: E731
            rows.append(f"| {t} | {NAME[b]} | {f(ca)} | {f(cl)} |")
    md += rows + [""]
    pend = any("pending" in v for v in verdict.values())

    def res(ok: bool) -> str:
        return "pending" if pend else ("**成立**" if ok else "**不成立**")

    h1 = all(verdict[(t, "sac")][0] == "win" for t in A_TEACHERS)
    h2_t = {t: all("lose" not in verdict[(t, b)] for b in ["jsrl", "const_bc", "lqbc"]) for t in A_TEACHERS}
    d3 = {}
    for t in A_TEACHERS:
        x, y = S[(t, "soft_lqbc")]["auc"], S[(t, "const_bc")]["auc"]
        c = [s for s in SEEDS if s in x and s in y]
        d3[t] = float(np.mean([x[s] - y[s] for s in c])) if len(c) == len(SEEDS) else None
    tw, tg = A_TEACHERS
    h3 = None if None in d3.values() else d3[tw] - d3[tg]
    md += ["| 假設 | 判定 | 根據 |", "|---|---|---|",
           f"| H1：兩位老師下 soft LQBC 都勝過 SAC（AUC） | {res(h1)} | " +
           "; ".join(f"{t}: {verdict[(t, 'sac')][0]}" for t in A_TEACHERS) + " |",
           f"| H2：兩位老師下 soft LQBC 都沒被 JSRL / RL+BC / hard LQBC 打敗（AUC 和 last-5） | "
           f"{res(all(h2_t.values()))} | " + "; ".join(f"{t}: {'未被打敗' if v else '被打敗'}" for t, v in h2_t.items()) + " |",
           f"| H3：(soft − RL+BC) AUC 差，{tw} 比 {tg} 大 ≥ 0.03 | "
           f"{'pending' if h3 is None else ('**成立**' if h3 >= 0.03 else '**不成立**')} | "
           + ("—" if h3 is None else f"{tw} {d3[tw]:+.3f}, {tg} {d3[tg]:+.3f}, 差 {h3:+.3f}") + " |"]
    grid = grid_2x2(data, data3b)
    md += ["", "## 2×2：老師種類 × 強度（AUC，描述性，不判定）", "",
           "| arm | " + " | ".join(B_TEACHERS + A_TEACHERS) + " |", "|---|---|---|---|---|"]
    for a in ["soft_lqbc", "const_bc", "lqbc", "jsrl", "sac"]:
        md.append(f"| {NAME[a]} | " + " | ".join(
            (_fmt(grid.get((t, a), {})) + f" (n={len(grid.get((t, a), {}))})") for t in B_TEACHERS + A_TEACHERS) + " |")
    md += ["", "BC 那一側：soft LQBC、RL+BC 取自 exp_final_3b 的 λ₂ = 1；" + (
           "hard LQBC 取自 exp6（其他時間跑）；JSRL n75 = 本實驗 seed 0 + EXP_J1 seed 1–2；SAC 為 exp6 錨點。" if TASK == "stack" else
           "hard LQBC 只有 BC-25（exp_002，隊友機器）；JSRL 為本實驗；SAC 為 exp_002（隊友機器）。")]
    js["verdict"] = {f"{k[0]}:{k[1]}": v for k, v in verdict.items()}
    js["grid_2x2"] = {f"{k[0]}:{k[1]}": v for k, v in grid.items()}
    return js, md, grid


# ---------------------------------------------------------------- 3b
def _lam_curve(data: dict, t: str, arm: str, metric: str):
    mu, sd, n = [], [], []
    for l in LAMS:
        s = summarize(data[(t, arm, l)], arm)[metric]
        v = list(s.values())
        mu.append(np.mean(v) if v else np.nan)
        sd.append(np.std(v, ddof=1) if len(v) > 1 else np.nan)
        n.append(len(v))
    return np.array(mu), np.array(sd), n


def figure_3b(data: dict, path: Path, live: bool = False) -> None:
    plt = _plt()
    sr = teacher_sr()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), squeeze=False)
    for j, t in enumerate(B_TEACHERS):
        for i, (metric, lab) in enumerate([("auc", "AUC (mean eval success over 3M)"), ("last5", "last-5 eval success")]):
            ax = axes[i][j]
            for arm in B_ARMS:
                mu, sd, n = _lam_curve(data, t, arm, metric)
                ok = ~np.isnan(mu)
                if ok.any():
                    ax.errorbar(np.array(LAMS)[ok], mu[ok], yerr=np.nan_to_num(sd[ok]), color=COLOR[arm], marker="o",
                                lw=2, capsize=3, label=f"{NAME[arm]} (n per λ: {', '.join(map(str, n))})")
            sh = summarize(data[(t, "soft_shuffle", 1)], "soft_shuffle")[metric]
            if sh:
                v = list(sh.values())
                ax.errorbar([1.0], [np.mean(v)], yerr=[np.std(v, ddof=1) if len(v) > 1 else 0], color=COLOR["soft_shuffle"],
                            marker="D", ms=8, ls="none", capsize=3, label=f"{NAME['soft_shuffle']} (λ₂ 1, n={len(v)})")
            ax.axhline(0.0, color=COLOR["sac"], ls="--", lw=1.2, label=f"SAC, λ = 0 ({SAC_NOTE}, 0/4 seeds learn)")
            if metric == "last5" and sr.get(t) is not None:
                ax.axhline(sr[t], color="k", ls=":", lw=1, label=f"teacher alone ({sr[t]:.1%})")
            ax.set_xscale("log")
            ax.set_xticks(LAMS)
            ax.set_xticklabels([LAM_S(l) for l in LAMS])
            ax.set_xlabel("λ₂ (BC coefficient)")
            ax.set_ylabel(lab)
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{TNAME[t]}: {lab}", fontsize=10)
            ax.grid(alpha=0.25, lw=0.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.legend(fontsize=7.5, loc="best", frameon=False)
    done, alls = _count(data.values())
    head = "NOT FINISHED | " if done < alls else ""
    fig.suptitle(f"{head}exp_final_3b: soft LQBC vs RL + BC (no Q-filter) across λ₂, {TASK_TITLE} "
                 f"| Mean ± sample SD over seeds | {done} of {alls} runs complete", fontsize=10.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figure_3b_weight(data: dict, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for t, c in zip(B_TEACHERS, ["#1f77b4", "#17becf"]):
        for late, ls in [(False, "-"), (True, "--")]:
            y = []
            for l in LAMS:
                s = summarize(data[(t, "soft_lqbc", l)], "soft_lqbc")["w_late" if late else "w"]
                y.append(_m(s) if s else np.nan)
            ax.plot(LAMS, y, color=c, ls=ls, marker="o", label=f"{t}: {'2–3M' if late else 'whole run'}")
    ax.set_xscale("log")
    ax.set_xticks(LAMS)
    ax.set_xticklabels([LAM_S(l) for l in LAMS])
    ax.set_xlabel("λ₂")
    ax.set_ylabel("soft LQBC mean BC weight σ(ΔQ/T)")
    ax.set_title("H4: does soft LQBC release when λ₂ grows?", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    for ax, t in zip(axes[1:], B_TEACHERS):
        for arm in B_ARMS:
            xs, ys = [], []
            for l in LAMS:
                s = summarize(data[(t, arm, l)], arm)
                for sd in s["done"]:
                    w = s["w"][sd]
                    if w is not None:
                        xs.append(l * w)
                        ys.append(s["auc"][sd])
            if xs:
                ax.scatter(xs, ys, color=COLOR[arm], s=22, label=NAME[arm])
        if ax.collections:
            ax.set_xscale("log")
        ax.set_xlabel("effective BC coefficient λ₂ × mean weight")
        ax.set_ylabel("AUC (per seed)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"{TNAME[t]}: AUC vs effective coefficient", fontsize=10)
        if ax.collections:
            ax.legend(fontsize=8, frameon=False)
    for a in axes:
        a.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def figure_3b_curves(data: dict, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(len(B_TEACHERS), len(LAMS), figsize=(22, 8), squeeze=False, sharey=True)
    for i, t in enumerate(B_TEACHERS):
        for j, l in enumerate(LAMS):
            ax = axes[i][j]
            arms = B_ARMS + (["soft_shuffle"] if l == 1 else [])
            for arm in arms:
                runs = data[(t, arm, l)]
                ms = _mean_sd(runs, "eval/success_rate")
                if ms is None:
                    continue
                x, mu, sd, n = ms
                ax.plot(x, mu, color=COLOR[arm], lw=2, label=_lab(arm, runs, n))
                ax.fill_between(x, mu - sd, mu + sd, color=COLOR[arm], alpha=0.15, lw=0)
            ax.set_title(f"{t}, λ₂ = {LAM_S(l)}", fontsize=10)
            ax.set_xlabel("Train env steps (M)")
            _style(ax)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7, frameon=False, loc="lower right")
    done, alls = _count(data.values())
    fig.suptitle(f"exp_final_3b learning curves, {TASK_TITLE} (student-alone eval success) | Mean ± sample SD | {done} of {alls} runs complete",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _spearman(x: list, y: list):
    if len(x) < 3:
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def tables_3b(data: dict) -> tuple:
    sr = teacher_sr()
    S = {k: summarize(v, k[1]) for k, v in data.items()}
    md = ["# exp_final_3b results", "",
          f"Task: {TASK_TITLE}. AUC = mean of all eval success rates; last-5 = mean of the last 5. Seeds 0, 1, 2. "
          "RL + BC = const_bc (weight 0.33 at every state). Teacher alone = local 512-episode check: "
          + ", ".join(f"{t} {sr[t]:.3f}" for t in B_TEACHERS) + ".", "",
          "| teacher | arm | λ₂ | done | AUC | AUC per seed | last-5 | last-5 per seed | BC weight (mean / 2–3M) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t in B_TEACHERS:
        for a in B_ARMS + ["soft_shuffle"]:
            for l in (LAMS if a != "soft_shuffle" else [1]):
                s = S[(t, a, l)]
                per = lambda d: ", ".join(f"{d[k]:.3f}" for k in s["done"]) or "—"  # noqa: E731
                w, wl = _m(s["w"]), _m(s["w_late"])
                md.append(f"| {t} | {NAME[a]} | {LAM_S(l)} | {len(s['done'])}/{s['n']} | {_fmt(s['auc'])} | {per(s['auc'])} | "
                          f"{_fmt(s['last5'])} | {per(s['last5'])} | "
                          f"{'—' if w is None else f'{w:.2f} / {wl:.2f}' if wl is not None else f'{w:.2f}'} |")
    complete = all(len(S[(t, a, l)]["done"]) == len(SEEDS) for t in B_TEACHERS for a in B_ARMS for l in LAMS)
    js: dict = {"summary": {f"{k[0]}:{k[1]}:{LAM_S(k[2])}": v for k, v in S.items()}, "teacher_sr": sr}

    def A(m, t, l, metric="auc"):
        return _m(S[(t, m, l)][metric])

    out = {}
    for metric in ("auc", "last5"):
        R, best, L = {}, {}, {}
        for m in B_ARMS:
            for t in B_TEACHERS:
                v = [A(m, t, l, metric) for l in LAMS]
                if any(x is None for x in v):
                    continue
                R[(m, t)] = max(v) - min(v)
                best[(m, t)] = LAMS[int(np.argmax(v))]
            bw, bg = B_TEACHERS
            for t, t2 in [(bw, bg), (bg, bw)]:
                if (m, t) in best and (m, t2) in best:
                    L[(m, t)] = A(m, t, best[(m, t)], metric) - A(m, t, best[(m, t2)], metric)
        C = {}
        for m in B_ARMS:
            if all((m, t) in best for t in B_TEACHERS):
                C[m] = min(max(A(m, t, best[(m, t)], metric) - A(m, t, l, metric) for t in B_TEACHERS) for l in LAMS)
        out[metric] = dict(R=R, best=best, L=L, C=C)
    md += ["", f"## Pre-registered judgement (roadmap §6){'' if complete else ' — PARTIAL: not all 60 runs done'}", ""]
    for metric, title in [("auc", "AUC（主要）"), ("last5", "last-5（次要）")]:
        o = out[metric]
        md += [f"### {title}", "", "| 量 | soft LQBC | RL + BC (no Q-filter) |", "|---|---|---|"]
        for t in B_TEACHERS:
            md.append(f"| 全距 R（{t}） | " + " | ".join(
                f"{o['R'][(m, t)]:.3f}" if (m, t) in o["R"] else "pending" for m in B_ARMS) + " |")
        for t in B_TEACHERS:
            md.append(f"| 最佳 λ₂（{t}） | " + " | ".join(
                LAM_S(o["best"][(m, t)]) if (m, t) in o["best"] else "pending" for m in B_ARMS) + " |")
        for t in B_TEACHERS:
            md.append(f"| 換老師損失 L（用另一位老師的最佳 λ 跑 {t}） | " + " | ".join(
                f"{o['L'][(m, t)]:.3f}" if (m, t) in o["L"] else "pending" for m in B_ARMS) + " |")
        md.append("| 共用 λ 損失 C | " + " | ".join(f"{o['C'][m]:.3f}" if m in o["C"] else "pending" for m in B_ARMS) + " |")
        md.append("")
    o = out["auc"]
    ready = all((m, t) in o["R"] for m in B_ARMS for t in B_TEACHERS)
    if ready:
        bw, bg = B_TEACHERS
        h1 = o["best"][("const_bc", bw)] != o["best"][("const_bc", bg)] or \
            max(o["L"][("const_bc", t)] for t in B_TEACHERS) >= 0.05
        h2_each = {t: o["R"][("soft_lqbc", t)] <= o["R"][("const_bc", t)] - 0.05 for t in B_TEACHERS}
        h2 = "**成立**" if all(h2_each.values()) else ("**部分成立**" if any(h2_each.values()) else "**不成立**")
        h3 = o["C"]["soft_lqbc"] <= o["C"]["const_bc"] - 0.03
    rho = {}
    for t in B_TEACHERS:
        ws = [_m(S[(t, "soft_lqbc", l)]["w_late"]) for l in LAMS]
        rho[t] = _spearman(LAMS, ws) if all(w is not None for w in ws) else None
    h4 = lambda r: "pending" if r is None else ("會自己放手" if r <= -0.8 else "不會" if r >= -0.2 else "不明確")  # noqa: E731
    tag = "" if complete else "（部分資料）"
    md += ["### 判定" + tag, "", "| 假設 | 判定 | 根據 |", "|---|---|---|"]
    if ready:
        md += [f"| H1：RL+BC 的最佳 λ 隨老師改變，或換老師損失 ≥ 0.05 | {'**成立**' if h1 else '**不成立**'} | 最佳 λ₂ {bw} "
               f"{LAM_S(o['best'][('const_bc', bw)])}、{bg} {LAM_S(o['best'][('const_bc', bg)])}；L = "
               + ", ".join(f"{t} {o['L'][('const_bc', t)]:.3f}" for t in B_TEACHERS) + " |",
               f"| H2：soft 的全距比 RL+BC 小 ≥ 0.05（兩位老師都要） | {h2} | " + "; ".join(
                   f"{t}: soft {o['R'][('soft_lqbc', t)]:.3f} vs RL+BC {o['R'][('const_bc', t)]:.3f}" for t in B_TEACHERS) + " |",
               f"| H3：soft 的共用 λ 損失比 RL+BC 小 ≥ 0.03 | {'**成立**' if h3 else '**不成立**'} | soft "
               f"{o['C']['soft_lqbc']:.3f} vs RL+BC {o['C']['const_bc']:.3f} |"]
    else:
        md += ["| H1–H3 | pending | 需要每個 λ 至少一個完成的 seed |"]
    md.append("| H4：λ₂ 越大 soft 後期權重越小（Spearman ρ ≤ −0.8） | " + "; ".join(
        f"{t}: {h4(rho[t])}" for t in B_TEACHERS) + " | " + "; ".join(
        f"{t} ρ = {'—' if rho[t] is None else f'{rho[t]:+.2f}'}" for t in B_TEACHERS) + " |")
    md += ["", "### 逐點：soft LQBC vs RL+BC（AUC；平均差 ≥ 0.03 且 3 個 seed 中至少 2 個同向）", "",
           "| teacher | " + " | ".join(f"λ₂ {LAM_S(l)}" for l in LAMS) + " |", "|---|" + "---|" * len(LAMS)]
    for t in B_TEACHERS:
        cells = []
        for l in LAMS:
            c = compare(S[(t, "soft_lqbc", l)], S[(t, "const_bc", l)])
            cells.append(c[0] if c[1] is None else f"{c[0]} ({c[1]:+.3f})")
        md.append(f"| {t} | " + " | ".join(cells) + " |")
    md += ["", "### shuffled 對照組（λ₂ = 1）：soft LQBC vs 權重打亂（AUC）", "", "| teacher | soft vs shuffled | soft vs RL+BC |",
           "|---|---|---|"]
    for t in B_TEACHERS:
        c1 = compare(S[(t, "soft_lqbc", 1)], S[(t, "soft_shuffle", 1)])
        c2 = compare(S[(t, "soft_lqbc", 1)], S[(t, "const_bc", 1)])
        f = lambda c: c[0] if c[1] is None else f"{c[0]} ({c[1]:+.3f})"  # noqa: E731
        md.append(f"| {t} | {f(c1)} | {f(c2)} |")
    md += ["", "判讀方式（roadmap 筆記 2）：soft > shuffled → 挑 state 有用；soft ≈ shuffled > RL+BC → 是權重的時間排程；三者差不多 → 只是 BC 本身。"]
    js["judgement"] = {m: {k: {f"{kk[0]}:{kk[1]}" if isinstance(kk, tuple) else kk: vv for kk, vv in v.items()}
                           for k, v in out[m].items()} for m in out}
    js["h4_rho"] = rho
    return js, md


# ---------------------------------------------------------------- main
def run_3a(d3a=None, d3b=None) -> None:
    d3a, d3b = d3a or load_3a(), d3b or load_3b()
    OUT3A.mkdir(parents=True, exist_ok=True)
    figure_3a(d3a, OUT3A / "fig_exp_final_3a_ii.png")
    js, md, grid = tables_3a(d3a, d3b)
    figure_2x2(grid, OUT3A / "fig_exp_final_teacher_2x2.png")
    (OUT3A / "results.md").write_text("\n".join(md) + "\n")
    (OUT3A / "results.json").write_text(json.dumps(js, indent=1, default=str))
    print(f"wrote {OUT3A}")


def run_3b(d3b=None) -> None:
    d3b = d3b or load_3b()
    OUT3B.mkdir(parents=True, exist_ok=True)
    figure_3b(d3b, OUT3B / "fig_exp_final_3b.png")
    figure_3b_weight(d3b, OUT3B / "fig_exp_final_3b_weight.png")
    figure_3b_curves(d3b, OUT3B / "fig_exp_final_3b_curves.png")
    js, md = tables_3b(d3b)
    (OUT3B / "results.md").write_text("\n".join(md) + "\n")
    (OUT3B / "results.json").write_text(json.dumps(js, indent=1, default=str))
    print(f"wrote {OUT3B}")


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    tasks = [sys.argv[2]] if len(sys.argv) > 2 and sys.argv[2] != "all" else list(TASKS)
    for task in tasks:
        set_task(task)
        d3b = load_3b()
        if which in ("all", "3b"):
            run_3b(d3b)
        if which in ("all", "3a"):
            run_3a(load_3a(), d3b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
