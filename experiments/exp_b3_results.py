"""EXP_B3 figures, per-seed metrics and the pre-registered criteria H1-H4 (roadmap/EXP_B3_q2rl_vs_ibrl.md §6). CPU only.

  python experiments/exp_b3_results.py --root runs/tmp2/EXP_B3            # -> results/EXP_B3/
  python experiments/exp_b3_results.py --root runs/tmp2/EXP_B3 --partial  # -> results/EXP_B3/partial/ (NOT FINISHED)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("ibrl", "q2rl")
NAME = {"ibrl": "A IBRL (control)", "q2rl": "B Q2RL (experiment)"}
COLOR = {"ibrl": "#257de0", "q2rl": "#f47230"}
SEEDS = (0, 1, 2)
BUDGET = 1_000_000


def load(d: Path) -> dict | None:
    if not (d / "run.json").exists():
        return None
    run = json.loads((d / "run.json").read_text())
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip()] \
        if (d / "metrics.jsonl").exists() else []
    fe = json.loads((d / "final_eval.json").read_text()) if (d / "final_eval.json").exists() else None
    return {"run": run, "rows": rows, "final": fe, "done": run.get("status") == "completed"}


def at(rows, step, key="eval_deployed/success"):
    r = [x for x in rows if x["train_env_steps"] == step]
    return r[0].get(key) if r else None


def first_reach(rows, level, key="eval_deployed/success", k=3):
    """First eval step where the trailing k-point moving average >= level; None if never (censored)."""
    v = [x.get(key) for x in rows]
    for i in range(k - 1, len(v)):
        if np.mean(v[i - k + 1:i + 1]) >= level:
            return rows[i]["train_env_steps"]
    return None


def auc(rows, upto, key="eval_deployed/success"):
    v = [x.get(key) for x in rows if x["train_env_steps"] <= upto]
    return float(np.mean(v)) if v else None


def seed_metrics(r: dict, bc: float) -> dict:
    rows = r["rows"]
    m = {"init": rows[0].get("eval_deployed/success") if rows else None,
         "init_student": rows[0].get("eval_student/success") if rows else None,
         "init_step": rows[0]["train_env_steps"] if rows else None}
    for s in (100_000, 300_000, 500_000):
        m[f"sr@{s // 1000}k"] = at(rows, s)
        m[f"student@{s // 1000}k"] = at(rows, s, "eval_student/success")
    m["sr@1M"] = r["final"]["eval_deployed/success"] if r["final"] else None
    m["student@1M"] = r["final"]["eval_student/success"] if r["final"] else None
    m["auc_0_100k"] = auc(rows, 100_000)
    m["auc_0_1M"] = auc(rows, BUDGET) if r["done"] else None
    sb = first_reach(rows, bc)
    m["s_bc"] = sb if sb is not None else (BUDGET if r["done"] else None)
    m["s_bc_censored"] = sb is None
    s90 = first_reach(rows, 0.9)
    m["s90"] = s90
    m["bc_frac_eval@0"] = rows[0].get("eval_deployed/bc_frac") if rows else None
    m["steps"] = rows[-1]["train_env_steps"] if rows else 0
    m["done"] = r["done"]
    return m


def criteria(M: dict, bc: float) -> dict:
    """H1-H4 on seeds where both arms have the numbers."""
    def paired(key):
        return [(M["ibrl"][s][key], M["q2rl"][s][key]) for s in SEEDS
                if s in M["ibrl"] and s in M["q2rl"] and M["ibrl"][s][key] is not None and M["q2rl"][s][key] is not None]
    out = {}
    init_b = [M["q2rl"][s]["init"] for s in M["q2rl"] if M["q2rl"][s]["init"] is not None]
    p = paired("auc_0_100k")
    d = [b - a for a, b in p]
    out["H1"] = {"init_q2rl_mean": float(np.mean(init_b)) if init_b else None, "need_init": 0.5 * bc,
                 "auc100k_diff_mean": float(np.mean(d)) if d else None, "auc100k_diff_positive": sum(x > 0 for x in d),
                 "n": len(d),
                 "pass": bool(init_b and d and np.mean(init_b) >= 0.5 * bc and np.mean(d) >= 0.10
                              and sum(x > 0 for x in d) >= 2)}
    p = paired("s_bc")
    out["H2"] = {"s_bc_ibrl": [a for a, _ in p], "s_bc_q2rl": [b for _, b in p],
                 "earlier": sum(b < a for a, b in p), "n": len(p),
                 "pass": bool(p and sum(b < a for a, b in p) >= 2
                              and np.mean([b for _, b in p]) <= 0.5 * np.mean([a for a, _ in p]))}
    v = [M["q2rl"][s]["sr@500k"] for s in M["q2rl"] if M["q2rl"][s]["sr@500k"] is not None]
    out["H3"] = {"sr500k_q2rl_mean": float(np.mean(v)) if v else None, "need": bc + 0.10,
                 "above_bc": sum(x > bc for x in v), "n": len(v),
                 "pass": bool(v and np.mean(v) >= bc + 0.10 and sum(x > bc for x in v) >= 2)}
    p = paired("sr@1M")
    d = [b - a for a, b in p]
    p5 = paired("sr@500k")
    out["H4"] = {"sr1M_diff_mean": float(np.mean(d)) if d else None, "n": len(d),
                 "sr500k_diff_mean": float(np.mean([b - a for a, b in p5])) if p5 else None,
                 "pass": bool(d and np.mean(d) >= -0.05)}
    out["complete"] = all(len(M[a]) == 3 and all(M[a][s]["done"] for s in M[a]) for a in ARMS)
    return out


def mean_sd(group, key):
    vals: dict = {}
    for r in group:
        for x in r["rows"]:
            if x.get(key) is not None:
                vals.setdefault(x["train_env_steps"], []).append(float(x[key]))
    st = np.array(sorted(vals))
    mu = np.array([np.mean(vals[k]) for k in st])
    sd = np.array([np.std(vals[k], ddof=1) if len(vals[k]) > 1 else np.nan for k in st])
    return st, mu, sd


def plot(R: dict, bc: float, out: Path, partial: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_done = sum(r["done"] for a in ARMS for r in R[a].values())
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (key, ttl) in zip(axes, (("eval_deployed/success", "Deployed (gated) success"),
                                     ("eval_student/success", "RL policy alone (mode)"),
                                     ("eval_deployed/bc_frac", "Share of BC actions at eval"))):
        for arm in ARMS:
            g = [r for r in R[arm].values() if r["rows"]]
            if not g:
                continue
            st, mu, sd = mean_sd(g, key)
            k = sum(not r["done"] for r in g)
            ax.plot(st / 1e6, mu, color=COLOR[arm], lw=2,
                    label=f"{NAME[arm]} (n={len(g)}" + (f", {k} running)" if k else ")"))
            if len(g) > 1:
                ax.fill_between(st / 1e6, mu - sd, mu + sd, color=COLOR[arm], alpha=0.18, lw=0)
        if key != "eval_deployed/bc_frac":
            ax.axhline(bc, color="#555555", ls=":", lw=1, label=f"BC teacher ({bc:.2f})")
        ax.set_title(ttl, fontsize=10)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Environment interactions (millions)")
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Success rate / share")
    axes[0].legend(fontsize=8, loc="lower right")
    tag = "NOT FINISHED | " if partial else ""
    fig.suptitle(f"EXP_B3 StackCube: Q2RL vs IBRL | {tag}Mean ± sample SD | {n_done} of 6 runs complete", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_success.png", dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "runs" / "tmp2" / "EXP_B3"))
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    bc = json.loads((root / "bc" / "bc_eval.json").read_text())["success"]
    R = {a: {} for a in ARMS}
    for a in ARMS:
        for s in SEEDS:
            r = load(root / "formal" / f"{a}-s{s}")
            if r is not None and r["rows"]:
                R[a][s] = r
    M = {a: {s: seed_metrics(r, bc) for s, r in R[a].items()} for a in ARMS}
    C = criteria(M, bc)
    out = ROOT / "results" / "EXP_B3" / ("partial" if args.partial else "")
    out.mkdir(parents=True, exist_ok=True)
    plot(R, bc, out, args.partial)
    (out / "metrics.json").write_text(json.dumps({"bc_success": bc, "per_seed": M, "criteria": C}, indent=2))
    f = lambda v: "—" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))  # noqa: E731
    keys = ("init", "sr@100k", "sr@300k", "sr@500k", "sr@1M", "student@1M", "auc_0_100k", "auc_0_1M", "s_bc", "s90")
    lines = (["# EXP_B3 results" + ("（尚未完成 NOT FINISHED）" if args.partial else ""), "",
              f"BC teacher success (512 episodes): {bc:.3f}", "",
              "| arm | seed | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)])
    for a in ARMS:
        for s, m in M[a].items():
            lines.append(f"| {NAME[a]} | {s} | " + " | ".join(f(m[k]) for k in keys) + " |")
    lines += ["", "| criterion | pass | details |", "|---|---|---|"]
    for h in ("H1", "H2", "H3", "H4"):
        det = {k: v for k, v in C[h].items() if k != "pass"}
        lines.append(f"| {h} | {'✅' if C[h]['pass'] else '❌'} | `{json.dumps(det)}` |")
    lines += ["", f"All 6 runs complete: {C['complete']}", "", "![success](fig_success.png)", ""]
    (out / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
