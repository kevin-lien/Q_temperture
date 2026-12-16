"""Summarize the X1.2 smoke or complete training without pooling the two."""
from pathlib import Path
import csv
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from exp_x12_check import ARMS, validate, load_rows


def main():
    smoke = "--smoke" in sys.argv
    phase = "smoke" if smoke else "formal"
    root = Path("runs/tmp2/exp_x1-psbc/x12") / phase
    out = Path("results/exp_x1/x12")
    if smoke:
        out /= "partial"
    out.mkdir(exist_ok=True, parents=True)
    seeds = range(1 if smoke else 3)
    checks = [validate(root, s, 200000 if smoke else 1000000) for s in seeds]
    if not smoke and any(c["fails"] for batch in checks for c in batch.values()):
        raise ValueError("invalid formal run")
    fig, axes = plt.subplots(1, 2, figsize=(12,4.6), layout="constrained")
    title = "EXP_X1.2   /   StackCube sparse   /   " + ("NOT FINISHED   •   smoke seed 0" if smoke else "3 seeds   •   mean ± SD")
    fig.suptitle(title)
    report = []
    for name, arm, color in zip(["A  IBRL", "B  Random", "C  Peak", "D  Recovery", "E  Success"],
                                ARMS, ["#243955","#9470b4","#16796c","#d25a1a","#387fc7"]):
        curves, accepts = [], []
        for s in seeds:
            path = root / f"s{s}-{arm}"
            rows = load_rows(path/"metrics.jsonl")
            sr = [r["eval/success_rate"] for r in rows]
            curves.append(sr)
            last = rows[-1]
            run = json.loads((path/"run.json").read_text())
            result = checks[s][arm]
            report.append(dict(arm=arm, seed=s, auc=np.mean(sr), final=result["final_eval_sr"],
                               sps=result["avg_sps"], teacher=run["teacher_fraction_total"],
                               accept=result.get("rate"), updates=last["x1/sbc_updates"],
                               seconds=run["elapsed_seconds"], failures=", ".join(result["fails"])))
            if arm != "none":
                accepts.append([r["sbc/accept_rate"] for r in rows])
        for ax, v in zip(axes,[curves, accepts]):
            if not v:
                continue
            x = np.array([r["train_env_steps"]/1000 for r in rows])
            mu = np.mean(v,0)
            ax.plot(x,mu,label=name,color=color,lw=2)
            if not smoke:
                sd = np.std(v,0,ddof=1)
                ax.fill_between(x,mu-sd,mu+sd,color=color,alpha=.12)
    axes[1].axhline(.6,color="#333333",linestyle=":",label="D smoke ceiling (mean)")
    for ax, label in zip(axes,["Student-only success (128 episodes)", "Fraction selected for imitation"]):
        ax.set(title=label, xlabel="Training steps (k)")
        ax.legend(frameon=False,fontsize=8)
        ax.grid(alpha=.18)
        ax.set_ylim(bottom=0)
    fig.savefig(out/"fig_x12.png",dpi=170)
    with (out/"seeds.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=report[0],lineterminator="\n")
        w.writeheader()
        w.writerows(report)


if __name__ == "__main__":
    main()
