"""Rebuild the report graphs from saved evaluations, without loading a simulator."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
R, D = ROOT / "runs/tmp2", ROOT / "results"
OUT = ROOT / "final_report/figures"
TASKS = ["StackCube", "PegInsertion", "AntMaze"]
TAGS = ["n75", "rl14", "peg_bc25", "peg_rl22", "n100", "td3_19pct"]
TEACHERS = [12, 15, 26, 19, 19, 23]
ARMS = ["const_bc", "soft_lqbc", "jsrl", "ibrl_soft", "sac"]
NAMES = ["Constant BC", "Soft Q-BC", "JSRL", "Soft IBRL", "SAC"]
COL = ["#D81B45", "#2A86BF", "#74AE4B", "#6A2FA0", "#30363C"]
INK, REF = "#1A1A1A", "#6B7178"
# Look of the IBRL figures (Hu et al., 2024): serif type, centred titles, no grid, light bands,
# a dashed grey reference line and one legend under the panels. Sizes are final print sizes in
# inches (the text block is 5.5 in wide), so include the files at their natural size.
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlepad": 3,
                     "axes.labelpad": 2, "axes.linewidth": .6, "xtick.major.width": .6,
                     "ytick.major.width": .6, "xtick.major.size": 2, "ytick.major.size": 2,
                     "xtick.major.pad": 2, "ytick.major.pad": 2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "lines.linewidth": 1.2,
                     "lines.solid_capstyle": "round", "legend.frameon": False,
                     "legend.handlelength": 1.8, "legend.columnspacing": 1.4,
                     "legend.handletextpad": .5, "pdf.fonttype": 42})

def directory(tag, arm, seed):
    leaf = f"{arm}-s{seed}"
    if arm == "ibrl_soft":
        return D / "exp_ibrl/run_data" / tag / leaf
    if tag == "pen":
        return R / "EXP_M2/pen-n5" / leaf
    if tag == "n100" or (tag == "td3_19pct" and arm == "sac"):
        return R / "EXP_M1/antmaze-umaze-n100" / leaf
    if tag == "td3_19pct":
        return D / "exp_plot/run_data/EXP_M1/td3_19pct" / leaf
    if arm == "sac":
        parent = "exp_002/sac/run_data" if tag.startswith("peg") else "exp_001/exp6_anchors"
        return D / parent / f"sac_s{seed}"
    if tag in ("n75", "peg_bc25", "n200") and arm != "jsrl":
        return R / "exp_final_3b" / tag / f"{arm}-l1-s{seed}"
    if tag == "n75" and arm == "jsrl" and seed:
        return R / "EXP_J1/n75" / leaf
    return R / "exp_final_3a_ii" / tag / leaf


def series(tag, arm, key="eval/success_rate"):
    values = []
    for seed in range(3):
        folder = directory(tag, arm, seed)
        rows = [json.loads(x) for x in (folder / "metrics.jsonl").read_text().splitlines() if x.strip()]
        ev = [r for r in rows if "eval/success_rate" in r]
        budget = 1 if tag == "pen" else 4 if tag.startswith("peg") else 2 if tag in ("n100", "td3_19pct") else 3
        x = np.array([r["train_env_steps"] for r in ev])
        expected = np.arange(1, budget * 20 + 1) * 50000
        if x.shape != expected.shape or not np.allclose(x, expected, atol=256):
            raise ValueError(f"Unexpected evaluation schedule in {folder}: {x}")
        values.append([r[key] for r in ev])
    y = np.array(values)
    if not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
        raise ValueError((tag, arm, key))
    return x / 1e6, y


def stats(v):
    return v.mean(), t.ppf(.975, len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))


def report():
    scores = np.array([[series(tag, arm)[1].mean(axis=1) for arm in ARMS] for tag in TAGS])
    main = [[stats(v) for v in row] for row in scores]
    # The four-seed PegInsertion replication used in the paper differs from the
    # local three-seed series. Only summary statistics are available here for Constant BC.
    peg = json.loads((D/"exp_002/results.json").read_text())["arms"]
    main[2][0] = (.5492, t.ppf(.975, 3)*.016/2)
    for i in (1, 2):
        main[2][i] = stats(np.array(list(peg[ARMS[i]]["auc"].values())))
    for tag, row in zip(TAGS, main):
        print(tag, " ".join(f"{m:.3f} +/- {h:.3f}" for m, h in row))
    print("Macro means", np.array(main)[:, :, 0].mean(0))
    print("Local Peg BC", scores[2].mean(axis=1))
    return np.array(main)[:, :, 0]



def band(ax, x, m, s, color, label=None, ls="-", **kw):
    ax.fill_between(x, np.maximum(m-s, 0), np.minimum(m+s, 1), color=color, alpha=.13, lw=0)
    ax.plot(x, m, color=color, label=label, ls=ls, **kw)


def draw(ax, tag, i, key="eval/success_rate"):
    x, y = series(tag, ARMS[i], key)
    band(ax, x, y.mean(0), y.std(0, ddof=1), COL[i], NAMES[i], zorder=2 if i == 4 else 3)
    ax.set_xlim(0, round(x[-1]))


def unit_axis(ax):
    ax.set(ylim=(-.012, 1.01), yticks=np.linspace(0, 1, 6))


def teacher_line(ax, y):
    ax.axhline(y, color=REF, lw=1.1, ls=(0, (4, 2)), zorder=1, label="Teacher alone")


def save(fig, name):
    fig.savefig(OUT / f"fig_{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def benchmarks():
    """Six settings: teacher source by row, task by column."""
    fig, axes = plt.subplots(2, 3, figsize=(5.5, 2.75), sharey=True)
    for j, tag in enumerate(TAGS):
        ax = axes[j % 2, j // 2]
        unit_axis(ax)
        teacher_line(ax, TEACHERS[j]/100)
        for i in (4, 3, 2, 1, 0):
            draw(ax, tag, i)
        ax.set_title(f"{TASKS[j//2]} ({'RL' if j % 2 else 'BC'} teacher, {TEACHERS[j]}%)")
        ax.xaxis.set_major_locator(plt.MultipleLocator(.5 if j > 3 else 1))
        ax.xaxis.set_major_formatter("{x:g}")
        if j % 2:
            ax.set_xlabel("Environment steps (M)")
        if j < 2:
            ax.set_ylabel("Student success")
    h, labs = axes[0, 0].get_legend_handles_labels()
    order = [labs.index(n) for n in NAMES + ["Teacher alone"]]
    fig.legend([h[k] for k in order], [labs[k] for k in order], ncol=6, loc="lower center",
               bbox_to_anchor=(.52, -.01), handlelength=1.5, columnspacing=1.1)
    fig.subplots_adjust(left=.075, right=.985, top=.94, bottom=.2, wspace=.12, hspace=.42)
    save(fig, "benchmark_curves")


def filters():
    """Soft against hard filter for five teachers, then the timing of the soft weight."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(5.5, 1.62))
    data = json.loads((D/"exp6/results.json").read_text())["teachers"]
    x = [100*v["teacher_success"] for v in data.values()]
    for arm, name, color, mark in (("soft_lqbc", "Soft Q-BC", COL[1], "o"),
                                   ("lqbc", "Hard Q-filter", "#E08214", "s")):
        v = np.array([list(t[arm]["auc"].values()) for t in data.values()])
        band(a, x, v.mean(1), v.std(1, ddof=1), color, name, marker=mark, ms=3)
    unit_axis(a)
    a.set(title="(a) Soft and hard filters", xlabel="Teacher success (%)", ylabel="Student AUC",
          xlim=(4, 51), xticks=range(10, 51, 10))
    unit_axis(b)
    teacher_line(b, .488)
    draw(b, "n200", 0)
    draw(b, "n200", 1)
    b.set(title="(b) Student success", xlabel="Environment steps (M)", ylabel="Student success")
    x, y = series("n200", "soft_lqbc", "bc/soft_weight_mean")
    c.axhline(.33, color=COL[0])
    draw(c, "n200", 1, "bc/soft_weight_mean")
    k = np.argmin(abs(x-.5))
    print("n200 at 0.5M: weight", y[:, k].mean(), "success",
          [series("n200", arm)[1][:, k].mean() for arm in ("soft_lqbc", "const_bc")])
    c.set(title="(c) Mean BC weight", xlabel="Environment steps (M)", ylabel="$w$",
          ylim=(0, .6), yticks=[0, .2, .4, .6])
    for ax in (b, c):
        ax.axvline(.5, color=REF, lw=.7, ls=":", zorder=1)
        ax.set_xticks(range(4))
    h, lab = b.get_legend_handles_labels()
    h2, lab2 = a.get_legend_handles_labels()
    items = dict(zip(lab2+lab, h2+h))
    items["Soft Q-BC"] = h[lab.index("Soft Q-BC")]
    names = ["Constant BC", "Soft Q-BC", "Hard Q-filter", "Teacher alone"]
    fig.legend([items[n] for n in names], names, ncol=4, loc="lower center", bbox_to_anchor=(.52, -.025))
    fig.subplots_adjust(left=.075, right=.985, top=.89, bottom=.345, wspace=.36)
    save(fig, "filters")


def shuffled():
    """Soft weights against the same weights randomly reassigned within each batch."""
    fig, axs = plt.subplots(1, 4, figsize=(5.5, 1.5), sharey=True)
    panels = [("n75", "StackCube", 12, 3), ("n200", "StackCube", 48.8, 3),
              ("peg_bc25", "PegInsertion", 26, 4), ("peg_bc50", "PegInsertion", 43, 4)]
    for ax, (tag, task, rate, budget) in zip(axs, panels):
        unit_axis(ax)
        teacher_line(ax, rate/100)
        auc = []
        for arm, name, color in (("soft_shuffle", "Shuffled weights", "#8C510A"), ("soft_lqbc", "Soft Q-BC", COL[1])):
            y = []
            for seed in range(3):
                rows = map(json.loads, (R/"exp_final_3b"/tag/f"{arm}-l1-s{seed}"/"metrics.jsonl").read_text().splitlines())
                ev = [q for q in rows if "eval/success_rate" in q]
                assert len(ev) == 20*budget
                y.append([q["eval/success_rate"] for q in ev])
            y = np.array(y)
            auc.append(y.mean())
            band(ax, [q["train_env_steps"]/1e6 for q in ev], y.mean(0), y.std(0, ddof=1), color, name)
        print("shuffled / soft", tag, np.round(auc, 3))
        ax.text(.97, .29, f"AUC {auc[1]:.3f} / {auc[0]:.3f}", transform=ax.transAxes, ha="right", fontsize=6.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=.6))
        ax.set(xlim=(0, budget), xticks=range(budget+1), title=f"{task} ({rate}%)", xlabel="Steps (M)")
    axs[0].set_ylabel("Student success")
    h, lab = axs[0].get_legend_handles_labels()
    order = [lab.index(n) for n in ("Soft Q-BC", "Shuffled weights", "Teacher alone")]
    fig.legend([h[k] for k in order], [lab[k] for k in order], ncol=3, loc="lower center", bbox_to_anchor=(.52, -.03))
    fig.subplots_adjust(left=.075, right=.985, top=.88, bottom=.37, wspace=.1)
    save(fig, "shuffled")


def robustness():
    """Teachers acting alone with a fraction of their actions replaced by random ones (eval only)."""
    tasks = json.loads((D/"exp_teacher_robust/results.json").read_text())["tasks"].values()
    keys, x = ["alone", "step_rand05", "step_rand10", "step_rand25", "step_rand50"], [0, 5, 10, 25, 50]
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.28), sharey=True)
    for ax, task in zip(axs, tasks):
        for k, name, color, mark in (("bc", "BC teacher", "#01796F", "o"), ("rl", "RL teacher", "#C98A00", "s")):
            y = np.array([task["rows"][q]["S_"+k] for q in keys])
            band(ax, x, y, np.sqrt(y*(1-y)/task["episodes"]), color, name, marker=mark, ms=3)
        ax.set(ylim=(-.005, .4), yticks=[0, .1, .2, .3, .4], xticks=x, xlim=(-1.5, 51.5),
               title=task["label"], xlabel="Random actions (%)")
    axs[0].set_ylabel("Teacher success")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=2, loc="lower center", bbox_to_anchor=(.53, -.04))
    fig.subplots_adjust(left=.075, right=.985, top=.87, bottom=.42, wspace=.1)
    save(fig, "teacher_robust")
    for q in ["alone", "noise0.1"]+keys[1:]+["seg10_rand50"]:      # rows of the appendix table, in %
        print(q, " & ".join(f"{100*t['rows'][q]['S_'+k]:.1f}" for t in tasks for k in ("bc", "rl")))


def comparison(main):
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.45), sharey=True)
    for j, ax in enumerate(axs):
        for i in range(4):
            a, b = main[j*2:j*2+2, i]
            ax.plot([a, b], [i, i], color=COL[i], lw=1.4, alpha=.6)
            for k, x in enumerate([a, b]):
                ax.scatter(x, i, s=20, facecolor="white" if k else COL[i], edgecolor=COL[i],
                           marker="s" if k else "o", linewidth=1.1, zorder=3)
        ax.set(xlim=(-.03, 1), ylim=(3.5, -.5), yticks=range(4), yticklabels=NAMES[:4],
               xticks=np.linspace(0, 1, 6), title=TASKS[j], xlabel="Student AUC")
        ax.tick_params(axis="y", length=0)
    fig.legend([Line2D([], [], ls="", marker=m, ms=4, color=INK, mfc=c) for m, c in [("o", INK), ("s", "white")]],
               ["BC teacher", "RL teacher"], loc="lower center", ncol=2, bbox_to_anchor=(.55, -.03))
    fig.subplots_adjust(left=.125, right=.985, top=.88, bottom=.36, wspace=.12)
    save(fig, "source_auc")


def qscale_and_sweep():
    """BC share and coefficient sweeps, reusing the loaders of the Q-normalisation analysis."""
    import exp_final_qnorm_results as qn
    d = qn.load()
    kinds = [("const", COL[0], "-", "Constant BC"), ("soft", COL[1], "-", "Soft Q-BC"),
             ("qnorm", COL[0], "--", "Constant BC + Q-norm"), ("softqn", COL[1], "--", "Soft Q-BC + Q-norm")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.85))
    for k, col, ls, name in kinds:
        x, m, s, n = qn._curve(d[k][10], lambda r: qn.bc_share(r, 10, "qn" in k))
        band(a, x, m, s, col, name, ls)
        v = {lam: [r["auc"] for r in runs.values()] for lam, runs in sorted(d[k].items())}
        assert all(len(r) == 3 for r in v.values())
        y = np.array(list(v.values()))
        band(b, list(v), y.mean(1), y.std(1, ddof=1), col, name, ls, marker="o", ms=2.6)
        print(k, {lam: round(float(np.mean(r)), 3) for lam, r in v.items()})
    unit_axis(a)
    unit_axis(b)
    a.set(title=r"BC share of the actor loss ($\lambda=10$)", xlabel="Environment steps (M)",
          ylabel="Share", xlim=(0, 3), xticks=range(4))
    b.set(title="AUC against the BC coefficient", xlabel=r"$\lambda$", ylabel="Student AUC", xscale="log")
    b.set_xticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    b.minorticks_off()
    fig.legend(*b.get_legend_handles_labels(), ncol=4, loc="lower center", bbox_to_anchor=(.52, -.02),
               columnspacing=1)
    fig.subplots_adjust(left=.075, right=.985, top=.9, bottom=.31, wspace=.22)
    save(fig, "qscale_mechanism")

    fig, axs = plt.subplots(1, 2, figsize=(4.4, 1.75), sharey=True)
    lams = ["0.1", "0.3", "1", "3", "10"]
    for ax, tag, rate in zip(axs, ("n75", "n200"), ("12%", "48.8%")):
        for i in (0, 1):
            y = np.array([[np.mean([json.loads(q)["eval/success_rate"] for q in
                                    (R/"exp_final_3b"/tag/f"{ARMS[i]}-l{lam}-s{s}"/"metrics.jsonl").read_text().splitlines()
                                    if "eval/success_rate" in q]) for s in range(3)] for lam in lams])
            print(tag, ARMS[i], y.mean(1).round(3))
            band(ax, [float(v) for v in lams], y.mean(1), y.std(1, ddof=1), COL[i], NAMES[i], marker="o", ms=2.6)
        unit_axis(ax)
        ax.set(xscale="log", title=f"BC teacher, {rate}", xlabel=r"$\lambda$")
        ax.set_xticks([float(v) for v in lams], lams)
        ax.minorticks_off()
    axs[0].set_ylabel("Student AUC")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=2, loc="lower center", bbox_to_anchor=(.53, -.02))
    fig.subplots_adjust(left=.095, right=.98, top=.9, bottom=.33, wspace=.1)
    save(fig, "lambda_sweep")


def pen():
    fig, ax = plt.subplots(figsize=(3.6, 1.75))
    unit_axis(ax)
    teacher_line(ax, .273)
    for i in (4, 2, 1, 0):
        draw(ax, "pen", i)
    ax.set(xlabel="Environment steps (M)", ylabel="Student success", title="Adroit Pen (BC teacher, 27%)")
    h, labs = ax.get_legend_handles_labels()
    ax.legend(h[::-1], labs[::-1], loc="center left", bbox_to_anchor=(1.01, .5))
    fig.subplots_adjust(left=.115, right=.69, top=.89, bottom=.2)
    save(fig, "pen")


if __name__ == "__main__":
    comparison(report())
    benchmarks()
    filters()
    shuffled()
    robustness()
    qscale_and_sweep()
    pen()
