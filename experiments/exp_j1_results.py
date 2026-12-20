"""EXP_J1 results (roadmap/EXP_J1_rollin_lqbc.md): figure + tables for methods A (roll_soft) and B' (qhand) on the
exp_001 setting, with the same-machine references (jsrl n75, soft_lqbc n50) and exp_001's curves (other machines).

  python experiments/exp_j1_results.py            # -> results/EXP_J1/{fig_EXP_J1.png, results.md, results.json}
CPU only. Also imported by experiments/running_status.py for the live figure.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "tmp2" / "EXP_J1"
OUT = ROOT / "results" / "EXP_J1"
E001 = ROOT / "results" / "exp_001"
TAGS = ["n50", "n75"]
TEACHER_SR = {"n50": 0.066, "n75": 0.150}
SEEDS = [1, 2]
STEPS = 3_000_000
OURS = ["roll_soft", "qhand"]
LOCAL = {"n50": ["roll_soft", "qhand", "soft_lqbc"], "n75": ["roll_soft", "qhand", "jsrl"]}
# exp_001 curves in the repo (other machines, seeds 0-3): (arm, folder pattern)
EXTERNAL = {
    "n50": [("jsrl", "n50/run_data/jsrl_n50_s{s}"), ("e1", "n50/run_data/e1_n50_s{s}"), ("tgrl", "n50/run_data/tgrl_n50_s{s}")],
    "n75": [("soft_lqbc", "exp6_anchors/soft_lqbc_n75_s{s}"), ("lqbc", "exp6_anchors/lqbc_n75_s{s}"), ("sac", "exp6_anchors/sac_s{s}")],
}
NAME = {"roll_soft": "A: roll-in soft LQBC (JSRL prefix + soft LQBC)", "qhand": "B': Q-handover + LCB soft LQBC",
        "jsrl": "JSRL", "soft_lqbc": "soft LQBC (T 0.3)", "lqbc": "hard LQBC", "e1": "E1", "tgrl": "TGRL",
        "sac": "SAC (no teacher)"}
COLOR = {"roll_soft": "#e377c2", "qhand": "#2ca02c", "jsrl": "#ff7f0e", "soft_lqbc": "#1f77b4", "lqbc": "#d62728",
         "e1": "#8c564b", "tgrl": "#9467bd", "sac": "#7f7f7f"}


def _rows(d: Path) -> list:
    p = d / "metrics.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _status(d: Path) -> str:
    p = d / "run.json"
    if not p.exists():
        return "queued"
    st = json.loads(p.read_text()).get("status")
    return {"completed": "done", "failed": "failed"}.get(st, "running")


def load() -> dict:
    """{(source, tag, arm): {seed: {"rows": [...], "status": str}}}; source = local | exp_001."""
    out: dict = {}
    for tag in TAGS:
        for arm in LOCAL[tag]:
            out[("local", tag, arm)] = {s: dict(rows=_rows(RUN / tag / f"{arm}-s{s}"), status=_status(RUN / tag / f"{arm}-s{s}"))
                                        for s in SEEDS}
        for arm, pat in EXTERNAL[tag]:
            out[("exp_001", tag, arm)] = {s: dict(rows=_rows(E001 / pat.format(s=s)), status="done") for s in range(4)}
    return out


def _curve(rows: list, key: str) -> tuple:
    ev = [r for r in rows if key in r and "train_env_steps" in r and "eval/success_rate" in r]
    return np.array([r["train_env_steps"] for r in ev], float), np.array([r[key] for r in ev], float)


def _mean_sd(runs: dict, key: str):
    curves = [_curve(v["rows"], key) for v in runs.values()]
    curves = [c for c in curves if len(c[0])]
    if not curves:
        return None
    steps = sorted({x for c in curves for x in c[0]})
    Y = np.full((len(curves), len(steps)), np.nan)
    idx = {x: i for i, x in enumerate(steps)}
    for g, (x, y) in enumerate(curves):
        for a, b in zip(x, y):
            Y[g, idx[a]] = b
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu, sd = np.nanmean(Y, 0), np.nanstd(Y, 0, ddof=1)
    cnt = np.sum(~np.isnan(Y), 0)
    return np.array(steps) / 1e6, mu, np.where(cnt >= 2, sd, np.nan), len(curves)


def figure(data: dict, path: Path, live: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("eval/success_rate", "Student-alone eval success (end)"),
              ("exec/teacher_fraction", "Fraction of env steps executed by teacher"),
              ("bc/soft_weight_mean", "Mean BC weight on live labels")]
    fig, axes = plt.subplots(len(TAGS), 3, figsize=(19, 5.0 * len(TAGS)), squeeze=False)
    n_done = n_all = 0
    for i, tag in enumerate(TAGS):
        for j, (key, title) in enumerate(panels):
            ax = axes[i][j]
            for (src, t, arm), runs in data.items():
                if t != tag:
                    continue
                if src == "local":
                    if j == 0:
                        n_all += len(runs)
                        n_done += sum(v["status"] == "done" for v in runs.values())
                ms = _mean_sd(runs, key)
                if ms is None:
                    continue
                x, mu, sd, n = ms
                ext = src == "exp_001"
                k = sum(v["status"] == "running" for v in runs.values()) if not ext else 0
                lab = f"{NAME[arm]} (n={n}" + (f", {k} running" if k else "") + (", exp_001 other machine)" if ext else ")")
                ax.plot(x, mu, color=COLOR[arm], lw=1.4 if ext else 2.2, ls="--" if ext else "-", alpha=0.75 if ext else 1.0,
                        label=lab)
                if not ext:
                    ax.fill_between(x, mu - sd, mu + sd, color=COLOR[arm], alpha=0.15, lw=0)
            if j == 0:
                ax.axhline(TEACHER_SR[tag], color="k", ls=":", lw=1, label=f"BC teacher {tag} alone ({TEACHER_SR[tag]:.1%})")
            ax.set_title(f"{tag} teacher ({TEACHER_SR[tag]:.1%}): {title}", fontsize=10)
            ax.set_xlabel("Train env steps (M)")
            ax.set_xlim(0, STEPS / 1e6)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.25, lw=0.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if ax.get_legend_handles_labels()[0] and (j == 0 or i == 0):
                ax.legend(fontsize=7.5, loc="best", frameon=False)
    head = "NOT FINISHED | " if n_done < n_all else ""
    fig.suptitle(f"{head}EXP_J1: teacher roll-in + Q-filtered BC vs JSRL, sparse StackCube (exp_001 setting, zero demo, SAC, 3M) "
                 f"| Mean ± sample SD | {n_done} of {n_all} runs complete", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _auc_last5(rows: list):
    sr = [r["eval/success_rate"] for r in rows if "eval/success_rate" in r]
    if not sr:
        return None, None
    return float(np.mean(sr)), float(np.mean(sr[-5:]))


def _usage(rows: list):
    ev = [r for r in rows if "eval/success_rate" in r]
    if not ev:
        return None, None
    steps = ev[-1].get("exec/teacher_steps_total", 0.0)
    w = [r["bc/soft_weight_mean"] for r in ev if "bc/soft_weight_mean" in r]
    return float(steps), (float(np.mean(w)) if w else None)


def tables(data: dict) -> tuple:
    js, md = {}, ["# EXP_J1 results", "", "AUC = mean eval success over all evals; last-5 = mean of the last 5 evals. "
                  "local = this machine (seeds 1, 2); exp_001 = repo curves from other machines (seeds 0–3).", "",
                  "| teacher | source | arm | done | AUC mean | AUC per seed | last-5 mean | last-5 per seed | teacher steps (M) | mean BC weight |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
    for (src, tag, arm), runs in data.items():
        per = {s: _auc_last5(v["rows"]) for s, v in runs.items()}
        use = {s: _usage(v["rows"]) for s, v in runs.items()}
        done = [s for s, v in runs.items() if v["status"] == "done" and per[s][0] is not None]
        a = [per[s][0] for s in done]
        l5 = [per[s][1] for s in done]
        ts = [use[s][0] for s in done if use[s][0] is not None]
        bw = [use[s][1] for s in done if use[s][1] is not None]
        js[f"{src}:{tag}:{arm}"] = dict(done=done, auc={s: per[s][0] for s in done}, last5={s: per[s][1] for s in done},
                                        teacher_steps={s: use[s][0] for s in done}, bc_weight={s: use[s][1] for s in done})
        f = lambda v: "—" if not v else f"{np.mean(v):.3f}" + (f" ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else "")  # noqa: E731
        md.append(f"| {tag} | {src} | {NAME[arm]} | {len(done)}/{len(runs)} | {f(a)} | "
                  f"{', '.join(f'{per[s][0]:.3f}' for s in done) or '—'} | {f(l5)} | "
                  f"{', '.join(f'{per[s][1]:.3f}' for s in done) or '—'} | "
                  f"{(f'{np.mean(ts) / 1e6:.2f}' if ts else '—')} | {(f'{np.mean(bw):.2f}' if bw else '—')} |")
    md += ["", "## Pre-registered comparisons (roadmap: diff ≥ 0.03 and ahead in both seeds 1, 2)", ""]

    def cmp(x, y, metric="auc"):
        if x is None or y is None:
            return "—"
        common = [s for s in SEEDS if s in x[metric] and s in y[metric]]
        if len(common) < 2:
            return f"pending ({len(common)} paired seeds)"
        d = [x[metric][s] - y[metric][s] for s in common]
        m = float(np.mean(d))
        if m >= 0.03 and all(v > 0 for v in d):
            return f"**wins** (+{m:.3f})"
        if m <= -0.03 and all(v < 0 for v in d):
            return f"**loses** ({m:.3f})"
        return f"tie ({m:+.3f})"

    pairs = {"n50": [("jsrl", "exp_001", "indicative: JSRL from another machine"), ("soft_lqbc", "local", "")],
             "n75": [("jsrl", "local", ""), ("soft_lqbc", "exp_001", "indicative: exp6 anchor, other machine")]}
    md += ["| teacher | ours | vs | AUC | last-5 | note |", "|---|---|---|---|---|---|"]
    for tag in TAGS:
        for ours in OURS:
            for other, src, note in pairs[tag]:
                x, y = js.get(f"local:{tag}:{ours}"), js.get(f"{src}:{tag}:{other}")
                md.append(f"| {tag} | {NAME[ours]} | {NAME[other]} ({src}) | {cmp(x, y)} | {cmp(x, y, 'last5')} | {note} |")
    md += ["", "## Adaptivity (user hypothesis): uses the better teacher (n75) more than n50, in both seeds", "",
           "| arm | teacher steps n50 → n75 (M, per seed) | mean BC weight n50 → n75 (per seed) | adapts? |", "|---|---|---|---|"]
    for ours in OURS:
        a, b = js.get(f"local:n50:{ours}"), js.get(f"local:n75:{ours}")
        if not a or not b or any(s not in a["done"] or s not in b["done"] for s in SEEDS):
            md.append(f"| {NAME[ours]} | pending | pending | pending |")
            continue
        ts = [(a["teacher_steps"][s], b["teacher_steps"][s]) for s in SEEDS]
        bw = [(a["bc_weight"][s], b["bc_weight"][s]) for s in SEEDS]
        ok = all(y > x for x, y in ts) and all(y > x for x, y in bw)
        md.append(f"| {NAME[ours]} | " + "; ".join(f"{x / 1e6:.2f} → {y / 1e6:.2f}" for x, y in ts) + " | "
                  + "; ".join(f"{x:.2f} → {y:.2f}" for x, y in bw) + f" | {'yes' if ok else 'no'} |")
    md += ["", "exp_001 JSRL teacher steps for reference: n50 0.39M, n75 0.33M (4 seeds, other machine)."]
    return js, md


def main() -> None:
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    figure(data, OUT / "fig_EXP_J1.png")
    js, md = tables(data)
    (OUT / "results.md").write_text("\n".join(md) + "\n")
    (OUT / "results.json").write_text(json.dumps(js, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
