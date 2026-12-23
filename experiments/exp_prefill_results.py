"""exp_prefill results (roadmap/exp_prefill_*.md): 100k teacher prefill + Soft Q-BC next to the talk's table numbers.

  python experiments/exp_prefill_results.py peg_rl [--runs DIR] [--wandb]
      -> results/exp_prefill/<setting>/{fig_prefill_<setting>.png, results.md, results.json}
Curves: prefill runs (this experiment), const BC / Soft Q-BC / JSRL (results/exp_plot/run_data/exp_final_3a_ii, the table's
own runs), SAC (results/exp_002 anchors), IBRL soft (results/exp_ibrl/run_data); an arm without curves gets its table AUC
as a dashed line. AUC / last-5 as in exp_final_results.py. CPU only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2" / "exp_prefill"
RES = ROOT / "results" / "exp_prefill"
SETTINGS = {
    "peg_rl": dict(
        label="PegInsertion RL 19%", task="PegInsertionSide-v1 (sparse, pd_joint_delta_pos)", steps=4_000_000, seeds=[0, 1, 2],
        run_prefix="prefill100k_soft_lqbc_peg_rl_s", teacher_sr=0.186, teacher_label="Teacher alone (TD3, 18.6% / 22.1%)",
        prefill_steps=100_000, jsrl_teacher_steps="0.28M",
        ref={"const_bc": 0.700, "soft_lqbc": 0.651, "jsrl": 0.586, "sac": 0.000, "ibrl_soft": 0.633},
        ref_curves={
            "const_bc": ("wandb_json", "const_bc_td3_25pct_wandb.json", "const BC (w 0.33), exp_002 td3_25pct, n=4"),
            "soft_lqbc": ("jsonl_dirs", [ROOT / "results" / "exp_plot" / "run_data" / "exp_final_3a_ii" / "peg_rl22" / f"soft_lqbc-s{s}" for s in range(3)], "Soft Q-BC, exp_final_3a_ii, n=3"),
            "jsrl": ("jsonl_dirs", [ROOT / "results" / "exp_plot" / "run_data" / "exp_final_3a_ii" / "peg_rl22" / f"jsrl-s{s}" for s in range(3)], "JSRL, exp_final_3a_ii, n=3"),
            "sac": ("jsonl_dirs", [ROOT / "results" / "exp_002" / "sac" / "run_data" / f"sac_s{s}" for s in range(4)], "SAC (no teacher), n=4"),
            "ibrl_soft": ("jsonl_dirs", [ROOT / "results" / "exp_ibrl" / "run_data" / "peg_rl22" / f"ibrl_soft-s{s}" for s in range(3)], "IBRL soft (exp_ibrl), n=3"),
        },
    ),
}
NAME = {"const_bc": "RL + const BC (0% exec)", "soft_lqbc": "Soft Q-BC (0% exec)", "jsrl": "JSRL (teacher exec)", "sac": "SAC",
        "ibrl_soft": "IBRL soft", "prefill": "Prefill-100k + Soft Q-BC (0.1M exec)"}
COLOR = {"const_bc": "#2ca02c", "soft_lqbc": "#1f77b4", "jsrl": "#ff7f0e", "sac": "#7f7f7f", "ibrl_soft": "#9467bd", "prefill": "#d62728"}


def _rows(d: Path):
    p = d / "metrics.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _ev(rows):
    return [r for r in rows if "eval/success_rate" in r and "train_env_steps" in r]


def auc_last5(sr):
    return (float(np.mean(sr)), float(np.mean(sr[-5:]))) if sr else (None, None)


def curve(rows):
    ev = _ev(rows)
    return np.array([r["train_env_steps"] for r in ev], float), np.array([r["eval/success_rate"] for r in ev], float)


def load_ref_curves(c, rd: Path):
    out = {}
    for arm, (kind, src, note) in c["ref_curves"].items():
        curves = []
        if kind == "wandb_json":
            p = rd / "ref" / src
            if p.exists():
                for s, v in json.loads(p.read_text()).items():
                    curves.append((np.array(v["steps"], float), np.array(v["sr"], float)))
        else:
            for d in src:
                rows = _rows(d)
                if rows:
                    curves.append(curve(rows))
        if curves:
            out[arm] = (curves, note)
    return out


def mean_band(curves, steps):
    """mean and sample SD on the common step grid (every 50k)."""
    ys = []
    for x, y in curves:
        ys.append(np.interp(steps, x, y, left=np.nan, right=np.nan))
    ys = np.array(ys)
    return np.nanmean(ys, 0), (np.nanstd(ys, 0, ddof=1) if len(ys) > 1 else np.zeros(len(steps)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("setting", choices=list(SETTINGS))
    ap.add_argument("--runs", default=None, help="run dir (default runs/tmp2/exp_prefill/<setting>, else results/.../run_data)")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args(argv)
    c = SETTINGS[a.setting]
    out = RES / a.setting
    rd = out / "run_data"
    runs = Path(a.runs) if a.runs else (RUNS / a.setting if (RUNS / a.setting).exists() else rd)
    out.mkdir(parents=True, exist_ok=True)

    per = {}
    for s in c["seeds"]:
        d = runs / f"{c['run_prefix']}{s}"
        rows = _rows(d)
        st = json.loads((d / "run.json").read_text()).get("status") if (d / "run.json").exists() else "missing"
        x, y = curve(rows)
        auc, l5 = auc_last5(list(y))
        last = _ev(rows)[-1] if _ev(rows) else {}
        first80 = float(x[np.argmax(y >= 0.8)]) if (y >= 0.8).any() else None
        per[s] = dict(status=st, auc=auc, last5=l5, steps=int(x[-1]) if len(x) else 0, curve=(x, y), n_eval=len(y),
                      soft_w_late=float(np.mean([r["bc/soft_weight_mean"] for r in _ev(rows) if r["train_env_steps"] >= 2_000_000 and "bc/soft_weight_mean" in r])) if rows else None,
                      first_step_ge_0_8=first80, q_end=last.get("train/q_mean"))
    done = [s for s in c["seeds"] if per[s]["status"] == "completed"]
    aucs = [per[s]["auc"] for s in done]; l5s = [per[s]["last5"] for s in done]
    m = dict(auc_mean=float(np.mean(aucs)), auc_sd=float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
             last5_mean=float(np.mean(l5s)), last5_sd=float(np.std(l5s, ddof=1)) if len(l5s) > 1 else 0.0, n=len(done))

    # pre-registered verdicts (roadmap/exp_prefill_2 §4)
    ref = c["ref"]
    v1 = dict(vs_const_bc=m["auc_mean"] - ref["const_bc"], vs_soft_lqbc=m["auc_mean"] - ref["soft_lqbc"],
              seeds_above_const_bc=sum(a_ > ref["const_bc"] for a_ in aucs), seeds_above_soft_lqbc=sum(a_ > ref["soft_lqbc"] for a_ in aucs))
    v1["pass"] = v1["vs_const_bc"] >= 0.03 and v1["vs_soft_lqbc"] >= 0.03 and v1["seeds_above_const_bc"] == 3 and v1["seeds_above_soft_lqbc"] == 3
    v2 = dict(vs_jsrl=m["auc_mean"] - ref["jsrl"], seeds_above_jsrl=sum(a_ > ref["jsrl"] for a_ in aucs))
    v2["pass"] = v2["vs_jsrl"] >= 0.03 and v2["seeds_above_jsrl"] == 3
    v3 = dict(seeds_last5_ge_0_90=sum(l >= 0.90 for l in l5s), last5_sd=m["last5_sd"])

    res = dict(setting=a.setting, label=c["label"], prefill_steps=c["prefill_steps"], teacher_exec_steps_M=c["prefill_steps"] / 1e6,
               reference_auc=ref, summary=m, verdicts=dict(criterion1=v1, criterion2=v2, criterion3=v3),
               per_seed={str(s): {k: v for k, v in per[s].items() if k != "curve"} for s in c["seeds"]}, runs=str(runs))
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = np.arange(50_000, c["steps"] + 1, 50_000)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    refc = load_ref_curves(c, rd)
    for arm, (curves, note) in refc.items():
        mu, sd = mean_band(curves, grid)
        ax.plot(grid / 1e6, mu, color=COLOR[arm], lw=1.6, label=f"{NAME[arm]}  AUC {np.nanmean(mu):.3f} ({note.split(',')[-1].strip()})")
        ax.fill_between(grid / 1e6, mu - sd, mu + sd, color=COLOR[arm], alpha=0.12)
    for arm in ("const_bc", "soft_lqbc", "jsrl"):
        if arm not in refc:   # no curve available: the table's AUC as a dashed line
            ax.axhline(ref[arm], color=COLOR[arm], ls="--", lw=1.2, label=f"{NAME[arm]}  table AUC {ref[arm]:.3f} (no curve in repo)")
    pc = [per[s]["curve"] for s in done]
    mu, sd = mean_band(pc, grid)
    ax.plot(grid / 1e6, mu, color=COLOR["prefill"], lw=2.4, label=f"{NAME['prefill']}  AUC {m['auc_mean']:.3f} ± {m['auc_sd']:.3f} (n={m['n']})")
    ax.fill_between(grid / 1e6, mu - sd, mu + sd, color=COLOR["prefill"], alpha=0.18)
    ax.axvline(c["prefill_steps"] / 1e6, color="k", ls=":", lw=0.8)
    ax.text(c["prefill_steps"] / 1e6 + 0.03, 0.02, "prefill ends", fontsize=8)
    ax.axhline(c["teacher_sr"], color="k", ls=":", lw=1, label=c["teacher_label"])
    ax.set_xlim(0, c["steps"] / 1e6); ax.set_ylim(0, 1.0)
    ax.set_xlabel("env steps (M)"); ax.set_ylabel("eval success rate (student alone)")
    ax.set_title(f"{c['label']}: 100k teacher prefill + Soft Q-BC vs the table's arms (mean ± sample SD)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    figp = out / f"fig_prefill_{a.setting}.png"
    fig.savefig(figp, dpi=150); plt.close(fig)

    # results.md
    L = [f"# exp_prefill {a.setting}: 100k teacher prefill + Soft Q-BC ({c['label']}, {c['task']}, {c['steps']//1_000_000}M steps)", "",
         f"![fig]({figp.name})", "",
         "| Arm | teacher exec | AUC | last-5 | source |", "|---|---|---|---|---|",
         f"| RL + const BC | 0 | {ref['const_bc']:.3f} | | table (exp_final_3a_ii, n=3) |",
         f"| Soft Q-BC | 0 | {ref['soft_lqbc']:.3f} | | table (exp_final_3a_ii, n=3) |",
         f"| JSRL | {c['jsrl_teacher_steps']} | {ref['jsrl']:.3f} | | table (exp_final_3a_ii, n=3) |",
         f"| SAC | 0 | {ref['sac']:.3f} | | table (exp_002 anchors, n=4) |",
         f"| IBRL soft | per-step | {ref['ibrl_soft']:.3f} | | results/exp_ibrl (n=3) |",
         f"| **Prefill-100k + Soft Q-BC** | 0.10M | **{m['auc_mean']:.3f} ± {m['auc_sd']:.3f}** | {m['last5_mean']:.3f} ± {m['last5_sd']:.3f} | this experiment (n={m['n']}) |", "",
         "## Per seed", "", "| seed | status | steps | AUC | last-5 | first eval ≥ 0.8 | soft weight (2M+) | Q end |", "|---|---|---|---|---|---|---|---|"]
    for s in c["seeds"]:
        p = per[s]
        f80 = f"{p['first_step_ge_0_8']/1e6:.2f}M" if p["first_step_ge_0_8"] else "--"
        L.append(f"| {s} | {p['status']} | {p['steps']/1e6:.2f}M | {p['auc']:.3f} | {p['last5']:.3f} | {f80} | {p['soft_w_late']:.3f} | {p['q_end']:.1f} |")
    L += ["", "## Pre-registered criteria (roadmap/exp_prefill_2 §4)", "",
          f"1. vs 0%-exec arms: ΔAUC vs const BC {v1['vs_const_bc']:+.3f} ({v1['seeds_above_const_bc']}/3 seeds above), vs Soft Q-BC {v1['vs_soft_lqbc']:+.3f} ({v1['seeds_above_soft_lqbc']}/3 above); need ≥ +0.03 and 3/3 for both → **{'PASS' if v1['pass'] else 'FAIL'}**",
          f"2. vs JSRL (0.10M vs {c['jsrl_teacher_steps']} teacher steps): ΔAUC {v2['vs_jsrl']:+.3f} ({v2['seeds_above_jsrl']}/3 above); need ≥ +0.03 and 3/3 → **{'PASS' if v2['pass'] else 'FAIL'}**",
          f"3. last-5 ≥ 0.90: {v3['seeds_last5_ge_0_90']}/3 seeds; last-5 SD {v3['last5_sd']:.3f}", "",
          f"Runs read from `{runs}`; Soft Q-BC / JSRL curves from results/exp_plot/run_data/exp_final_3a_ii/peg_rl22 (the table's runs), const BC curves from the shared W&B project exp_002 td3_25pct (run_data/ref/, n=4)."]
    (out / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if a.wandb:
        import wandb
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "exp_prefill"), entity=os.environ.get("WANDB_ENTITY") or None,
                         group=f"exp_prefill-{a.setting.replace('_', '-')}", job_type="figure", name=f"exp_prefill_{a.setting}_results", resume="allow",
                         config=dict(setting=a.setting, reference=ref))
        run.log({"exp_prefill/fig": wandb.Image(str(figp)), "exp_prefill/auc_mean": m["auc_mean"], "exp_prefill/last5_mean": m["last5_mean"],
                 **{f"exp_prefill/auc_s{s}": per[s]["auc"] for s in done}})
        print("wandb:", run.url); run.finish()


if __name__ == "__main__":
    main()
