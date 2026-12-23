"""exp_prefill_4 results (roadmap/exp_prefill_4_antmaze.md): AntMaze-UMaze, 100k teacher prefill + Soft Q-BC, RL 23% and BC 19% teachers.

  python experiments/exp_prefill_antmaze_results.py [--runs DIR]
      -> results/exp_prefill/antmaze/{fig_prefill_antmaze.png, results.md, results.json}
Prefill runs: runs/tmp2/exp_prefill/antmaze/ (else results/exp_prefill/antmaze/run_data/). References (same seeds, paired):
RL teacher td3_19pct = results/EXP_M1/td3_19pct/results.json (curves for const BC / Soft Q-BC / JSRL from
results/exp_plot/run_data/EXP_M1/td3_19pct/); BC teacher n100 = results/EXP_M1/results.json (no curves in repo: table AUC as a
dashed line). AUC = mean eval success_at_end over all 40 evals, last-5 = mean of the last 5, as in exp_m1_results.py. CPU only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2" / "exp_prefill" / "antmaze"
OUT = ROOT / "results" / "exp_prefill" / "antmaze"
CURVES = ROOT / "results" / "exp_plot" / "run_data" / "EXP_M1" / "td3_19pct"
SEEDS = [0, 1, 2]
STEPS = 2_000_000
ARMS = ["const_bc", "soft_lqbc", "jsrl", "e1", "lqbc", "sac"]
NAME = {"const_bc": "RL + const BC (0% exec)", "soft_lqbc": "Soft Q-BC (0% exec)", "jsrl": "JSRL (teacher exec)",
        "e1": "E1", "lqbc": "Hard Q-BC", "sac": "SAC", "prefill": "Prefill-100k + Soft Q-BC (0.1M exec)"}
COLOR = {"const_bc": "#2ca02c", "soft_lqbc": "#1f77b4", "jsrl": "#ff7f0e", "sac": "#7f7f7f", "e1": "#9467bd",
         "lqbc": "#8c564b", "prefill": "#d62728"}


def teachers():
    m1 = json.loads((ROOT / "results/EXP_M1/results.json").read_text())
    m1c = json.loads((ROOT / "results/EXP_M1/td3_19pct/results.json").read_text())
    t_rl = json.loads((ROOT / "teachers/maze/antmaze-umaze_td3_19pct.json").read_text())
    return {
        "td3_19pct": dict(label="RL teacher 23% (TD3 td3_19pct)", teacher_sr=float(t_rl["eval_success_rate"]),
                          ref=m1c["runs_td3"], curves=True),
        "n100": dict(label="BC teacher 19% (n100)", teacher_sr=float(m1["teachers"]["n100"]["confirm_end"]),
                     ref=m1["runs"]["n100"], curves=False),
    }


def rows(d: Path):
    p = d / "metrics.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def curve(rs):
    ev = [r for r in rs if "eval/success_rate" in r]
    return (np.array([r["train_env_steps"] for r in ev], float), np.array([r["eval/success_rate"] for r in ev], float),
            np.array([r.get("eval/success_once", np.nan) for r in ev], float))


def band(curves, grid):
    ys = np.array([np.interp(grid, x, y, left=(y[0] if x[0] - grid[0] < 1_000 else np.nan), right=(y[-1] if x[-1] >= grid[-1] - 60_000 else np.nan)) for x, y in curves])
    sd = np.nanstd(ys, 0, ddof=1) if len(ys) > 1 else np.zeros(len(grid))
    return np.nanmean(ys, 0), sd


def first_ge(x, y, thr):
    return float(x[np.argmax(y >= thr)]) if (y >= thr).any() else None


def paired(pre, ref, arm, key="auc"):
    d = [pre[s][key] - ref[arm][f"s{s}"][key] for s in SEEDS]
    return dict(mean=float(np.mean(d)), per_seed=[round(v, 4) for v in d], wins=int(sum(v > 0 for v in d)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=None)
    a = ap.parse_args(argv)
    runs = Path(a.runs) if a.runs else (RUNS if RUNS.exists() else OUT / "run_data")
    OUT.mkdir(parents=True, exist_ok=True)
    T = teachers()
    JSRL_STEPS = {t: f"{np.mean([c['ref']['jsrl'][f's{s}']['nt'] for s in SEEDS]) / 1e6:.2f}M" for t, c in T.items()}
    grid = np.arange(50_000, STEPS + 1, 50_000)
    res = dict(experiment="exp_prefill_4", task="D4RL AntMaze-UMaze (maze/antmaze-umaze, sparse)", steps=STEPS,
               prefill_steps=100_000, teacher_exec_steps_M=0.1, runs=str(runs), settings={})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
    md_rows, md_seed, md_crit = [], [], []
    for ax, (tag, c) in zip(axes, T.items()):
        ref = c["ref"]
        per, pc = {}, []
        for s in SEEDS:
            d = runs / f"prefill100k_soft_lqbc_{tag}_s{s}"
            rs = rows(d)
            x, y, once = curve(rs)
            st = json.loads((d / "run.json").read_text()).get("status") if (d / "run.json").exists() else (
                "completed" if len(x) and x[-1] >= STEPS else "missing")
            per[s] = dict(status=st, steps=int(x[-1]) if len(x) else 0, n_eval=len(y), auc=float(y.mean()),
                          last5=float(y[-5:].mean()), once5=float(np.nanmean(once[-5:])),
                          auc_first_0_5M=float(y[x <= 500_000].mean()),
                          first_step_ge_0_5=first_ge(x, y, 0.5))
            pc.append((x, y))
        aucs = [per[s]["auc"] for s in SEEDS]
        l5 = [per[s]["last5"] for s in SEEDS]
        summ = dict(auc_mean=float(np.mean(aucs)), auc_sd=float(np.std(aucs, ddof=1)), last5_mean=float(np.mean(l5)),
                    last5_sd=float(np.std(l5, ddof=1)), once5_mean=float(np.mean([per[s]["once5"] for s in SEEDS])), n=len(SEEDS))
        refm = {arm: dict(auc=float(np.mean([ref[arm][f"s{s}"]["auc"] for s in SEEDS])),
                          last5=float(np.mean([ref[arm][f"s{s}"]["last5"] for s in SEEDS]))) for arm in ARMS if arm in ref}
        cmp_ = {arm: dict(auc=paired(per, ref, arm), last5=paired(per, ref, arm, "last5")) for arm in refm}
        c1 = {arm: dict(**cmp_[arm]["auc"], pass_=cmp_[arm]["auc"]["mean"] >= 0.03 and cmp_[arm]["auc"]["wins"] == 3)
              for arm in ("const_bc", "soft_lqbc")}
        c2 = dict(**cmp_["jsrl"]["auc"], pass_=cmp_["jsrl"]["auc"]["mean"] >= 0.03 and cmp_["jsrl"]["auc"]["wins"] == 3)
        c3 = dict(seeds_last5_ge_0_5=int(sum(v >= 0.5 for v in l5)))
        early = {}
        # curves
        if c["curves"]:
            for arm in ("const_bc", "soft_lqbc", "jsrl"):
                cs = [curve(rows(CURVES / f"{arm}-s{s}"))[:2] for s in SEEDS if (CURVES / f"{arm}-s{s}").exists()]
                if cs:
                    mu, sd = band(cs, grid)
                    ax.plot(grid / 1e6, mu, color=COLOR[arm], lw=1.6, label=f"{NAME[arm]}  AUC {refm[arm]['auc']:.3f} (n={len(cs)})")
                    ax.fill_between(grid / 1e6, mu - sd, mu + sd, color=COLOR[arm], alpha=0.12)
                    early[arm] = float(np.mean([y[x <= 500_000].mean() for x, y in cs]))
        else:
            for arm in ("const_bc", "soft_lqbc", "jsrl"):
                ax.axhline(refm[arm]["auc"], color=COLOR[arm], ls="--", lw=1.2,
                           label=f"{NAME[arm]}  table AUC {refm[arm]['auc']:.3f} (no curve in repo)")
        mu, sd = band(pc, grid)
        ax.plot(grid / 1e6, mu, color=COLOR["prefill"], lw=2.4,
                label=f"{NAME['prefill']}  AUC {summ['auc_mean']:.3f} ± {summ['auc_sd']:.3f} (n=3)")
        ax.fill_between(grid / 1e6, mu - sd, mu + sd, color=COLOR["prefill"], alpha=0.18)
        ax.axvline(0.1, color="k", ls=":", lw=0.8)
        ax.text(0.13, 0.02, "prefill ends", fontsize=8)
        ax.axhline(c["teacher_sr"], color="k", ls=":", lw=1, label=f"Teacher alone ({c['teacher_sr']:.3f})")
        ax.set_xlim(0, STEPS / 1e6); ax.set_ylim(0, 1.0)
        ax.set_xlabel("env steps (M)"); ax.set_title(f"AntMaze-UMaze | {c['label']}")
        ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="lower right")
        res["settings"][tag] = dict(label=c["label"], teacher_sr=c["teacher_sr"], jsrl_teacher_steps=JSRL_STEPS[tag], summary=summ,
                                    reference_mean=refm, paired_vs_reference=cmp_, early_auc_first_0_5M=dict(
                                        prefill=float(np.mean([per[s]["auc_first_0_5M"] for s in SEEDS])), **early),
                                    verdicts=dict(criterion1={k: {kk.rstrip("_"): vv for kk, vv in v.items()} for k, v in c1.items()},
                                                  criterion2={k.rstrip("_"): v for k, v in c2.items()}, criterion3=c3),
                                    per_seed={str(s): per[s] for s in SEEDS})
        # markdown pieces
        md_rows.append((tag, c, refm, summ))
        for s in SEEDS:
            p = per[s]
            f5 = f"{p['first_step_ge_0_5']/1e6:.2f}M" if p["first_step_ge_0_5"] else "--"
            md_seed.append(f"| {c['label']} | {s} | {p['status']} | {p['steps']/1e6:.2f}M | {p['auc']:.3f} | {p['last5']:.3f} | "
                           f"{p['once5']:.3f} | {f5} | {ref['const_bc'][f's{s}']['auc']:.3f} | {ref['soft_lqbc'][f's{s}']['auc']:.3f} |")
        ok = lambda b: "**PASS**" if b else "**FAIL**"
        md_crit += [f"**{c['label']}**", "",
                    f"1. vs 0%-exec arms (paired by seed): ΔAUC vs const BC {c1['const_bc']['mean']:+.3f} ({c1['const_bc']['wins']}/3 seeds), "
                    f"vs Soft Q-BC {c1['soft_lqbc']['mean']:+.3f} ({c1['soft_lqbc']['wins']}/3); need ≥ +0.03 and 3/3 for both → "
                    f"{ok(c1['const_bc']['pass_'] and c1['soft_lqbc']['pass_'])} (const BC {ok(c1['const_bc']['pass_'])}, Soft Q-BC {ok(c1['soft_lqbc']['pass_'])})",
                    f"2. vs JSRL (0.10M vs {JSRL_STEPS[tag]} teacher steps): ΔAUC {c2['mean']:+.3f} ({c2['wins']}/3) → {ok(c2['pass_'])}",
                    f"3. started (last-5 ≥ 0.5): {c3['seeds_last5_ge_0_5']}/3 seeds", ""]
    axes[0].set_ylabel("eval success rate (student alone, success_at_end)")
    fig.suptitle("exp_prefill_4: 100k teacher prefill + Soft Q-BC on AntMaze-UMaze (mean ± sample SD, 3 seeds each)")
    fig.tight_layout()
    figp = OUT / "fig_prefill_antmaze.png"
    fig.savefig(figp, dpi=150); plt.close(fig)
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")

    L = ["# exp_prefill antmaze: 100k teacher prefill + Soft Q-BC (D4RL AntMaze-UMaze, 2M steps, RL 23% and BC 19% teachers)", "",
         f"![fig]({figp.name})", ""]
    for tag, c, refm, summ in md_rows:
        L += [f"## {c['label']}", "", "| Arm | teacher exec | AUC | last-5 | source |", "|---|---|---|---|---|"]
        src = "results/EXP_M1/td3_19pct (EXP_M1-c, n=3)" if tag == "td3_19pct" else "results/EXP_M1 (n=3)"
        for arm in ("const_bc", "soft_lqbc", "lqbc", "jsrl", "e1", "sac"):
            ex = JSRL_STEPS[tag] if arm == "jsrl" else ("per-step mix" if arm == "e1" else "0")
            L.append(f"| {NAME[arm]} | {ex} | {refm[arm]['auc']:.3f} | {refm[arm]['last5']:.3f} | {src} |")
        L += [f"| **{NAME['prefill']}** | 0.10M | **{summ['auc_mean']:.3f} ± {summ['auc_sd']:.3f}** | "
              f"{summ['last5_mean']:.3f} ± {summ['last5_sd']:.3f} | this experiment (n=3) |", ""]
    L += ["## Per seed", "", "| teacher | seed | status | steps | AUC | last-5 | once-5 | first eval ≥ 0.5 | const BC AUC (same seed) | Soft Q-BC AUC (same seed) |",
          "|---|---|---|---|---|---|---|---|---|---|", *md_seed, "",
          "## Early learning (mean AUC over evals ≤ 0.5M)", "",
          *[f"- {res['settings'][t]['label']}: " + ", ".join(f"{k} {v:.3f}" for k, v in res['settings'][t]['early_auc_first_0_5M'].items())
            for t in res["settings"]], "",
          "## Pre-registered criteria (roadmap/exp_prefill_4 §4)", "", *md_crit,
          f"Runs read from `{runs}`; RL-teacher reference curves from results/exp_plot/run_data/EXP_M1/td3_19pct (the table's runs)."]
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
