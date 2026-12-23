"""exp_ibrl results: IBRL soft (SAC backbone) next to the "Results" table of the talk (slide 19, AUC of the eval
success rate over training, mean of 3 seeds).

  python experiments/exp_ibrl_results.py [--runs DIR] [--out DIR] [--wandb]
      -> results/exp_ibrl/results.md, results.json, fig_exp_ibrl_table.png, fig_exp_ibrl_curves.png
  --wandb: also log the table and the two figures to one W&B run (project $WANDB_PROJECT / $MANISKILL_WANDB_PROJECT,
           default RL-finalproject; entity $WANDB_ENTITY; group exp_ibrl, job_type figure), as the workers do for runs.
CPU only. AUC / last-5 are computed as in experiments/exp_final_results.py (mean of every eval/success_rate; mean of
the last five). The reference numbers are the table's cells; their sources are listed in SOURCES.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2" / "exp_ibrl"
OUT = ROOT / "results" / "exp_ibrl"
SEEDS = [0, 1, 2]
ARM = "ibrl_soft"
REF_ARMS = ["const_bc", "soft_lqbc", "jsrl", "sac"]
REF_NAME = {"const_bc": "RL + const BC", "soft_lqbc": "Soft Q-filter", "jsrl": "JSRL", "sac": "SAC",
            ARM: "IBRL soft"}
COLOR = {"const_bc": "#2ca02c", "soft_lqbc": "#1f77b4", "jsrl": "#ff7f0e", "sac": "#7f7f7f", ARM: "#9467bd"}
# setting tag -> (row label of the table, task, teacher success, reference AUC per arm)
SETTINGS = {
    "rl14": dict(label="StackCube RL 15%", task="StackCube", teacher_sr=0.145, steps=3_000_000,
                 ref={"const_bc": 0.755, "soft_lqbc": 0.768, "jsrl": 0.665, "sac": 0.000}),
    "n75": dict(label="StackCube BC 12%", task="StackCube", teacher_sr=0.123, steps=3_000_000,
                ref={"const_bc": 0.672, "soft_lqbc": 0.695, "jsrl": 0.756, "sac": 0.000}),
    "peg_rl22": dict(label="PegInsertion RL 19%", task="PegInsertionSide", teacher_sr=0.186, steps=4_000_000,
                     ref={"const_bc": 0.700, "soft_lqbc": 0.651, "jsrl": 0.586, "sac": 0.000}),
    "peg_bc25": dict(label="PegInsertion BC 26%", task="PegInsertionSide", teacher_sr=0.242, steps=4_000_000,
                     ref={"const_bc": 0.495, "soft_lqbc": 0.549, "jsrl": 0.664, "sac": 0.000}),
    "td3_19pct": dict(label="AntMaze RL 23%", task="AntMaze-UMaze", teacher_sr=0.225, steps=2_000_000,
                      ref={"const_bc": 0.662, "soft_lqbc": 0.629, "jsrl": 0.042, "sac": 0.000}),
    "n100": dict(label="AntMaze BC 19%", task="AntMaze-UMaze", teacher_sr=0.191, steps=2_000_000,
                 ref={"const_bc": 0.601, "soft_lqbc": 0.468, "jsrl": 0.352, "sac": 0.000}),
}
SOURCES = {
    "rl14": "results/exp_final_3a_ii/stackcube/results.json (summary rl14:*)",
    "n75": "results/exp_final_3b/stackcube/results.json (n75:*:1) + exp_final_3a_ii grid_2x2 (jsrl)",
    "peg_rl22": "results/exp_final_3a_ii/peginsertion/results.json (peg_rl22:*)",
    "peg_bc25": "results/exp_final_3b/peginsertion/results.json (peg_bc25:*:1) + results/exp_002/results.md (jsrl)",
    "td3_19pct": "results/EXP_M1/td3_19pct/results.json (runs_td3)",
    "n100": "results/EXP_M1/results.json (runs.n100)",
}


def _rows(d: Path) -> list:
    p = d / "metrics.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def _status(d: Path) -> str:
    p = d / "run.json"
    if not p.exists():
        return "missing"
    return str(json.loads(p.read_text()).get("status", "running"))


def _ev(rows: list) -> list:
    return [r for r in rows if "eval/success_rate" in r and "train_env_steps" in r]


def auc_last5(rows: list):
    sr = [r["eval/success_rate"] for r in _ev(rows)]
    return (float(np.mean(sr)), float(np.mean(sr[-5:]))) if sr else (None, None)


def load(runs: Path) -> dict:
    """{setting: {seed: {rows, status, auc, last5, steps, teacher_fraction, boot_fraction}}}"""
    out = {}
    for tag in SETTINGS:
        out[tag] = {}
        for s in SEEDS:
            d = runs / tag / f"{ARM}-s{s}"
            rows = _rows(d)
            auc, last5 = auc_last5(rows)
            ev = _ev(rows)
            out[tag][s] = dict(
                rows=rows, status=_status(d), auc=auc, last5=last5,
                steps=int(ev[-1]["train_env_steps"]) if ev else 0,
                teacher_fraction=float(ev[-1].get("exec/teacher_fraction_total", float("nan"))) if ev else None,
                boot_fraction=float(ev[-1].get("exec/boot_teacher_fraction_total", float("nan"))) if ev else None,
            )
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), float(np.std(xs)), len(xs)) if xs else (None, None, 0)


def fmt(m, sd=None, n=None):
    if m is None:
        return "--"
    return f"{m:.3f}" if sd is None or n is None or n < 2 else f"{m:.3f} ± {sd:.3f}"


def summarize(data: dict) -> dict:
    summ = {}
    for tag, c in SETTINGS.items():
        done = [s for s in SEEDS if data[tag][s]["status"] == "completed"]
        auc_m, auc_sd, n = _mean([data[tag][s]["auc"] for s in done])
        l5_m, l5_sd, _ = _mean([data[tag][s]["last5"] for s in done])
        tf, _, _ = _mean([data[tag][s]["teacher_fraction"] for s in done])
        bf, _, _ = _mean([data[tag][s]["boot_fraction"] for s in done])
        summ[tag] = dict(
            label=c["label"], task=c["task"], teacher_sr=c["teacher_sr"], ref=c["ref"], source=SOURCES[tag],
            done=done, n=n, auc_mean=auc_m, auc_std=auc_sd, last5_mean=l5_m, last5_std=l5_sd,
            exec_teacher_fraction=tf, boot_teacher_fraction=bf,
            auc={str(s): data[tag][s]["auc"] for s in SEEDS}, last5={str(s): data[tag][s]["last5"] for s in SEEDS},
            status={str(s): data[tag][s]["status"] for s in SEEDS},
            exec_teacher_fraction_seed={str(s): data[tag][s]["teacher_fraction"] for s in SEEDS},
            boot_teacher_fraction_seed={str(s): data[tag][s]["boot_fraction"] for s in SEEDS},
            steps={str(s): data[tag][s]["steps"] for s in SEEDS},
        )
    return summ


def table_md(summ: dict) -> str:
    hdr = "| Setting | teacher | " + " | ".join(REF_NAME[a] for a in REF_ARMS) + " | **IBRL soft** | last-5 | seeds done |"
    sep = "|" + "---|" * (len(REF_ARMS) + 5)
    lines = [hdr, sep]
    cols = {a: [] for a in REF_ARMS + [ARM]}
    for tag, r in summ.items():
        cells = [f"{r['ref'][a]:.3f}" for a in REF_ARMS]
        for a in REF_ARMS:
            cols[a].append(r["ref"][a])
        if r["auc_mean"] is not None:
            cols[ARM].append(r["auc_mean"])
        best = max([r["ref"][a] for a in REF_ARMS] + ([r["auc_mean"]] if r["auc_mean"] is not None else []))
        ib = fmt(r["auc_mean"], r["auc_std"], r["n"])
        if r["auc_mean"] is not None and r["auc_mean"] >= best:
            ib = f"**{ib}**"
        lines.append(f"| {r['label']} | {r['teacher_sr']:.1%} | " + " | ".join(cells) + f" | {ib} | "
                     f"{fmt(r['last5_mean'], r['last5_std'], r['n'])} | {r['n']}/{len(SEEDS)} |")
    avg = ["{:.3f}".format(np.mean(cols[a])) for a in REF_ARMS]
    ib_avg = (fmt(float(np.mean(cols[ARM]))) + f" ({len(cols[ARM])}/{len(summ)} settings)") if cols[ARM] else "--"
    lines.append("| **Average (6 settings)** | | " + " | ".join(avg) + f" | {ib_avg} | | |")
    return "\n".join(lines)


def write_md(summ: dict, out: Path, runs: Path) -> str:
    md = ["# exp_ibrl: IBRL soft vs the talk's Results table (AUC, mean of 3 seeds)", "",
          "IBRL soft = `experiments/exp_001_sac_baselines.py --arm ibrl_soft` (exp6 SAC backbone; per step the teacher "
          "acts with probability sigma(dQ/0.2); the TD target bootstraps from the teacher's action under the same soft "
          "rule; no BC term, no demos). Reference columns are the table's own numbers (sources below); the SAC column "
          "is teacher-free SAC. Settings and flags: `scripts/run_exp_ibrl.sh`.", "",
          table_md(summ), "", "## Per seed", "",
          "| Setting | seed | status | steps | AUC | last-5 | exec teacher frac | boot teacher frac |", "|---|---|---|---|---|---|---|---|"]
    for tag, r in summ.items():
        for s in SEEDS:
            ss = str(s)
            md.append(f"| {r['label']} | {s} | {r['status'][ss]} | {r['steps'][ss]/1e6:.2f}M | {fmt(r['auc'][ss])} | "
                      f"{fmt(r['last5'][ss])} | {fmt(r['exec_teacher_fraction_seed'][ss])} | "
                      f"{fmt(r['boot_teacher_fraction_seed'][ss])} |")
    md += ["", "## Sources of the reference numbers", ""] + [f"- {r['label']}: `{r['source']}`" for r in summ.values()]
    md += ["", f"Runs read from `{runs}`."]
    text = "\n".join(md) + "\n"
    (out / "results.md").write_text(text)
    return text


def fig_table(summ: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = list(summ)
    arms = REF_ARMS + [ARM]
    w = 0.16
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(tags))
    for i, a in enumerate(arms):
        if a == ARM:
            vals = [summ[t]["auc_mean"] if summ[t]["auc_mean"] is not None else 0.0 for t in tags]
            err = [summ[t]["auc_std"] if summ[t]["auc_std"] is not None else 0.0 for t in tags]
            ax.bar(x + (i - 2) * w, vals, w, yerr=err, capsize=2, label=REF_NAME[a], color=COLOR[a], edgecolor="k")
        else:
            ax.bar(x + (i - 2) * w, [summ[t]["ref"][a] for t in tags], w, label=REF_NAME[a], color=COLOR[a])
    ax.set_xticks(x)
    ax.set_xticklabels([summ[t]["label"] for t in tags], rotation=15)
    ax.set_ylabel("AUC of eval success rate")
    ax.set_ylim(0, 1)
    ax.set_title("IBRL soft (SAC backbone, new) vs the Results table (mean of 3 seeds)")
    ax.legend(ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = out / "fig_exp_ibrl_table.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_curves(data: dict, summ: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = list(summ)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for ax, tag in zip(axes.ravel(), tags):
        c = SETTINGS[tag]
        for s in SEEDS:
            ev = _ev(data[tag][s]["rows"])
            if ev:
                ax.plot([r["train_env_steps"] / 1e6 for r in ev], [r["eval/success_rate"] for r in ev],
                        color=COLOR[ARM], alpha=0.8, lw=1.2, label="IBRL soft" if s == 0 else None)
        ax.axhline(c["teacher_sr"], color="k", ls=":", lw=1, label=f"teacher {c['teacher_sr']:.0%}")
        for a in ("soft_lqbc", "const_bc", "jsrl"):
            ax.axhline(c["ref"][a], color=COLOR[a], ls="--", lw=0.8, alpha=0.7, label=f"{REF_NAME[a]} AUC {c['ref'][a]:.3f}")
        auc = summ[tag]["auc_mean"]
        ax.set_title(c["label"] + (f"  IBRL soft AUC {auc:.3f}" if auc is not None else "  (no runs)"), fontsize=10)
        ax.set_xlim(0, c["steps"] / 1e6)
        ax.set_ylim(0, 1)
        ax.set_xlabel("env steps (M)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    axes[0, 0].set_ylabel("eval success rate")
    axes[1, 0].set_ylabel("eval success rate")
    fig.suptitle("IBRL soft (SAC backbone): eval success per seed; dashed = reference AUCs of the table")
    fig.tight_layout()
    p = out / "fig_exp_ibrl_curves.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def push_wandb(summ: dict, figs: list, out: Path) -> str:
    """One figure run holding the table and the figures (same project/entity env as the training workers)."""
    import wandb

    project = os.environ.get("WANDB_PROJECT") or os.environ.get("MANISKILL_WANDB_PROJECT", "RL-finalproject")
    run = wandb.init(project=project, entity=os.environ.get("WANDB_ENTITY") or None, group="exp_ibrl",
                     job_type="figure", name="exp_ibrl_results", id=os.environ.get("EXP_IBRL_WANDB_ID") or None,
                     resume="allow", config={"settings": list(summ), "arms": REF_ARMS + [ARM]})
    cols = ["setting", "teacher_sr"] + [REF_NAME[a] for a in REF_ARMS] + ["IBRL soft AUC", "IBRL soft std", "IBRL soft last5", "seeds done"]
    t = wandb.Table(columns=cols)
    for r in summ.values():
        t.add_data(r["label"], r["teacher_sr"], *[r["ref"][a] for a in REF_ARMS], r["auc_mean"], r["auc_std"], r["last5_mean"], r["n"])
    log = {"exp_ibrl/table": t}
    for p in figs:
        log[f"exp_ibrl/{p.stem}"] = wandb.Image(str(p))
    for tag, r in summ.items():
        if r["auc_mean"] is not None:
            log[f"exp_ibrl/auc/{tag}"] = r["auc_mean"]
    run.log(log)
    url = run.url
    run.finish()
    return url


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--wandb", action="store_true", help="also log table + figures to W&B")
    args = ap.parse_args(argv)
    runs, out = Path(args.runs), Path(args.out)
    if not runs.exists() and (out / "run_data").exists():   # committed copy of the per-run metrics
        runs = out / "run_data"
    out.mkdir(parents=True, exist_ok=True)
    data = load(runs)
    summ = summarize(data)
    (out / "results.json").write_text(json.dumps({"arm": ARM, "runs": str(runs), "summary": summ}, indent=1) + "\n")
    text = write_md(summ, out, runs)
    figs = [fig_table(summ, out), fig_curves(data, summ, out)]
    print(text)
    print("figures:", *[str(p) for p in figs])
    if args.wandb:
        print("wandb:", push_wandb(summ, figs, out))


if __name__ == "__main__":
    main()
