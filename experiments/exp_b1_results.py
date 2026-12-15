"""Build EXP_B1 paired statistics, tables and learning curves after validation."""
import argparse
import csv
from pathlib import Path
import statistics as stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exp_b1_check import ARMS, check


def summarize(run, rows):
    def avg(key):
        return stats.mean(row[key] for row in rows)
    return {
        "AUC": avg("eval/success_rate"),
        "Final": run["final_eval"]["eval/success_rate"],
        "Teacher": run["teacher_fraction_total"],
        "Bootstrap": avg("exec/boot_teacher_fraction"),
        "Gap": rows[-1].get("b1/gap"),
        "Alpha": rows[-1].get("b1/alpha"),
        "Seconds": run["elapsed_seconds"],
        "SPS": rows[-1]["perf/avg_sps"],
    }


def fmt(v):
    return "—" if v is None else f"{v:.4f}"


def pm(v):
    if v[0] is None or len(v) == 1:
        return fmt(v[0])
    return f"{stats.mean(v):.4f} ± {stats.stdev(v):.4f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/tmp2/EXP_B1"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    smoke = args.smoke
    phase, steps, n = ("smoke", 100000, 1) if smoke else ("formal", 1000000, 3)
    out = args.root / "smoke_report" if smoke else Path("results/EXP_B1")
    raw = {(arm, seed): check(args.root / phase, seed, arm, steps)
           for arm in ARMS for seed in range(n)}
    data = {k: summarize(*v) for k, v in raw.items()}
    out.mkdir(parents=True, exist_ok=True)
    keys = list(data["hard", 0])
    table = ["|Arm|Seed|" + "|".join(keys) + "|", "|---|---|" + "---|" * len(keys)]
    with (out / "seeds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "seed", *keys])
        for (arm, seed), row in data.items():
            writer.writerow([arm, seed, *row.values()])
            table.append(f"|{arm}|{seed}|" + "|".join(map(fmt, row.values())) + "|")
    def values(arm, key):
        return [data[arm, s][key] for s in range(n)]
    aggregate = [table[0].replace("Seed", "n"), table[1]]
    for arm in ARMS:
        aggregate.append(f"|{arm}|{n}|" + "|".join(pm(values(arm, k)) for k in keys) + "|")

    tests = []
    for name, key, ref, threshold in [("H1", "AUC", "hard", .03), ("H2", "Final", "hard", -.03),
                                      ("H3", "AUC", "shadow", .03)]:
        d = [x-y for x, y in zip(values("dual", key), values(ref, key))]
        wins = sum(x > 0 for x in d)
        passed = stats.mean(d) >= threshold and (name == "H2" or wins >= 2)
        result = "不判讀" if smoke else ("成立" if passed else "不成立")
        tests.append(f"- {name} {key} dual − {ref} 為 {pm(d)}，逐 seed 為 "
                     + "、".join(map(fmt, d)) + f"，{wins}/{n} 為正。{result}。")
    title = "NOT FINISHED / SMOKE" if smoke else "StackCube sparse"
    sections = [f"# EXP_B1 {title}", "## 各組 mean ± SD", *aggregate, "", "## 配對差", *tests,
                "", "## 各 seed", *table, "",
                "AUC 為各次評估成功率的算術平均。Final 採 512 個新回合。Teacher 為全程執行比例，"
                "Bootstrap 為各評估區間選老師比例的平均。Gap 為最後一個 actor batch 的兩組 Q1 均值差，"
                "Alpha 為最後一段實際權重。Seconds 包含終測，SPS 取末次例行評估前的累計速度。"]
    (out / "results.md").write_text("\n".join(sections) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (key, heading) in zip(axes.flat, [
            ("eval/success_rate", "Student-only success"), ("exec/teacher_fraction", "Teacher execution"),
            ("b1/gap", "Assisted Q1 minus independent Q1"), ("b1/alpha", "Independent actor weight")]):
        for arm, color, style in zip(ARMS, ["#273651", "#ce791a", "#008872"], ["-", "--", "-"]):
            if key not in raw[arm, 0][1][0]:
                continue
            y = np.array([[row[key] for row in raw[arm, seed][1]] for seed in range(n)])
            x = np.array([row["train_env_steps"] / 1000 for row in raw[arm, 0][1]])
            mu = y.mean(0)
            ax.plot(x, mu, style, lw=2, label=arm, color=color)
            if n > 1:
                sd = y.std(0, ddof=1)
                ax.fill_between(x, mu-sd, mu+sd, alpha=.12, color=color)
        ax.set(title=heading, xlabel="Training steps (k)")
        if key != "b1/gap":
            ax.set_ylim(-.03, 1.03)
        ax.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"EXP_B1   /   {title}   /   n = {n}" + ("   /   mean ± SD" if n > 1 else ""))
    fig.savefig(out / "fig_EXP_B1.png", dpi=170)
    print("\n".join(aggregate + tests))


if __name__ == "__main__":
    main()
