"""Generate clean EXP_M1 (BC teachers) and EXP_M1-c (TD3 RL teacher) figures:
  - Adds const_bc, renames soft_lqbc / lqbc -> Soft Q-filter / Hard Q-filter
  - Drops unneeded arms (e1, tgrl)
  - Uses the same unified Okabe-Ito color code as results/exp_plot/
  - Dashed black line (--) for teacher success rate

Outputs (original fig_EXP_M1.png and fig_EXP_M1c.png left untouched):
  - results/EXP_M1/fig_EXP_M1_clean.png
  - results/EXP_M1/td3_19pct/fig_EXP_M1c_clean.png

Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
      /tmp2/ronaldou/Q_temperture/environments/maniskill3-b21/bin/python experiments/plot_exp_m1_clean.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2"
CACHE_DIR = RUNS / "exp_plot_wandb_cache"

# Unified Okabe-Ito color code matching results/exp_plot/ (plus amber for Hard Q-filter)
ARM_STYLE = {
    "const_bc":  ("RL + const BC (w=0.33)", "#D55E00", 2.5, "-",  6),
    "soft_lqbc": ("Soft Q-filter (T=0.3)",  "#0072B2", 2.0, "-",  5),
    "lqbc":      ("Hard Q-filter",          "#E69F00", 2.0, "-",  4),
    "jsrl":      ("JSRL",                   "#009E73", 2.0, "-",  3),
    "sac":       ("SAC (no teacher)",       "#7F7F7F", 1.8, "-.", 2),
}
ARM_ORDER = ("const_bc", "soft_lqbc", "lqbc", "jsrl", "sac")
SEEDS = (0, 1, 2)


def _load_local(run_dir: Path) -> Optional[Dict[str, np.ndarray]]:
    mj = run_dir / "metrics.jsonl"
    if not mj.exists():
        return None
    rows = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
    ev = [r for r in rows if r.get("eval/success_rate") is not None and r.get("train_env_steps") is not None]
    if not ev:
        return None
    return {
        "steps": np.asarray([float(r["train_env_steps"]) for r in ev], dtype=float),
        "sr": np.asarray([float(r["eval/success_rate"]) for r in ev], dtype=float),
        "tfrac": np.asarray([float(r.get("exec/teacher_fraction", 0.0) or 0.0) for r in ev], dtype=float),
    }


def _load_wandb(group: str, arm: str, seeds: Sequence[int]) -> List[Dict[str, np.ndarray]]:
    cache_file = CACHE_DIR / f"{group}__{arm}_full.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text())
        out = []
        for s in seeds:
            item = cached.get(str(s))
            if item:
                out.append({
                    "steps": np.asarray(item["steps"], dtype=float),
                    "sr": np.asarray(item["sr"], dtype=float),
                    "tfrac": np.asarray(item["tfrac"], dtype=float),
                })
        return out

    try:
        import wandb  # type: ignore
    except Exception:
        return []

    try:
        api = wandb.Api()
        runs = api.runs("Brasil_volleyball/RL-finalproject", filters={"group": group, "state": "finished"})
        by_seed: Dict[str, Dict[str, List[float]]] = {}
        for r in runs:
            if r.config.get("arm") != arm:
                continue
            s = r.config.get("seed")
            if s is None:
                continue
            hist = r.history(keys=["train_env_steps", "eval/success_rate", "exec/teacher_fraction"], pandas=False)
            ev = [row for row in hist if row.get("eval/success_rate") is not None and row.get("train_env_steps") is not None]
            if not ev:
                continue
            ev.sort(key=lambda row: float(row["train_env_steps"]))
            by_seed[str(int(s))] = {
                "steps": [float(row["train_env_steps"]) for row in ev],
                "sr": [float(row["eval/success_rate"]) for row in ev],
                "tfrac": [float(row.get("exec/teacher_fraction", 0.0) or 0.0) for row in ev],
            }
        if by_seed:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(by_seed, indent=2) + "\n")
    except Exception as exc:
        print(f"  [warn] W&B fetch failed for {group}/{arm}: {exc}")
        return []

    return _load_wandb(group, arm, seeds)


def load_arm(local_dir: Path, wb_group: Optional[str], arm: str) -> List[Dict[str, np.ndarray]]:
    local = [r for s in SEEDS if (r := _load_local(local_dir / f"{arm}-s{s}")) is not None]
    if local:
        return local
    if wb_group:
        return _load_wandb(wb_group, arm, SEEDS)
    return []


def agg(runs: List[Dict[str, np.ndarray]], key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    min_len = min(len(r[key]) for r in runs)
    x = runs[0]["steps"][:min_len] / 1e6
    Y = np.vstack([r[key][:min_len] for r in runs])
    mu = Y.mean(axis=0)
    sd = Y.std(axis=0, ddof=1) if len(runs) >= 2 else np.zeros(min_len)
    auc = float(Y.mean())
    return x, mu, sd, auc


def plot_exp_m1_bc() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.4), sharex=True)
    configs = [
        (0, "n100", 0.191, "Teacher alone (BC n100, 19.1%)", RUNS / "EXP_M1" / "antmaze-umaze-n100", "EXP_M1-antmaze-umaze-n100"),
        (1, "n300", 0.340, "Teacher alone (BC n300, 34.0%)", RUNS / "EXP_M1" / "antmaze-umaze-n300", "EXP_M1-antmaze-umaze-n300"),
    ]
    sac_runs = load_arm(RUNS / "EXP_M1" / "antmaze-umaze-n100", "EXP_M1-antmaze-umaze-n100", "sac")

    for col, tag, t_sr, t_lbl, ldir, wb_grp in configs:
        ax_sr, ax_tf = axes[0, col], axes[1, col]
        for arm in ARM_ORDER:
            runs = sac_runs if arm == "sac" else load_arm(ldir, wb_grp, arm)
            if not runs:
                continue
            label_base, color, lw, ls, z = ARM_STYLE[arm]
            x, mu, sd, auc = agg(runs, "sr")
            ax_sr.plot(x, mu, color=color, lw=lw, ls=ls, zorder=z, label=f"{label_base} (n={len(runs)}, AUC={auc:.3f})")
            if len(runs) >= 2:
                ax_sr.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.14, lw=0, zorder=z - 1)

            xt, mut, sdt, _ = agg(runs, "tfrac")
            ax_tf.plot(xt, mut, color=color, lw=lw, ls=ls, zorder=z, label=f"{label_base} (n={len(runs)})")
            if len(runs) >= 2:
                ax_tf.fill_between(xt, np.clip(mut - sdt, 0, 1), np.clip(mut + sdt, 0, 1), color=color, alpha=0.12, lw=0, zorder=z - 1)

        ax_sr.axhline(t_sr, color="#222222", ls="--", lw=1.5, zorder=1, label=t_lbl)
        ax_sr.set(
            title=f"AntMaze-UMaze, BC teacher {tag}: eval success at end",
            ylabel="Success rate (mean ± SD)" if col == 0 else "",
            xlim=(0.0, 2.0),
            ylim=(-0.02, 1.04),
        )
        ax_tf.set(
            title=f"BC teacher {tag}: fraction of env steps executed by teacher",
            xlabel="Train env steps (M)",
            ylabel="Teacher execution fraction" if col == 0 else "",
            xlim=(0.0, 2.0),
            ylim=(-0.02, 1.04),
        )
        for ax in (ax_sr, ax_tf):
            ax.grid(alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        ax_sr.legend(fontsize=9.0, loc="upper left", frameon=True, framealpha=0.88, edgecolor="none")
        ax_tf.legend(fontsize=9.0, loc="upper right", frameon=True, framealpha=0.88, edgecolor="none")

    fig.suptitle("EXP_M1: D4RL AntMaze-UMaze (Sparse, BC Teachers, zero-demo, SAC) | Mean ± sample SD", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = ROOT / "results" / "EXP_M1" / "fig_EXP_M1_clean.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {out_path.relative_to(ROOT)}")


def plot_exp_m1c_rl() -> None:
    td3_dir = RUNS / "EXP_M1" / "antmaze-umaze-td3_19pct"
    sac_runs = load_arm(RUNS / "EXP_M1" / "antmaze-umaze-n100", "EXP_M1-antmaze-umaze-n100", "sac")
    td3_curves = {arm: (sac_runs if arm == "sac" else load_arm(td3_dir, None, arm)) for arm in ARM_ORDER}
    has_td3_curves = any(bool(td3_curves[a]) for a in ("const_bc", "soft_lqbc", "lqbc", "jsrl"))

    bc_json = json.loads((ROOT / "results" / "EXP_M1" / "results.json").read_text())["runs"]["n100"]
    td3_json = json.loads((ROOT / "results" / "EXP_M1" / "td3_19pct" / "results.json").read_text())["runs_td3"]

    if has_td3_curves:
        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
        ax_sr, ax_bar, ax_tf = axes
        for arm in ARM_ORDER:
            runs = td3_curves[arm]
            if not runs:
                continue
            label_base, color, lw, ls, z = ARM_STYLE[arm]
            x, mu, sd, auc = agg(runs, "sr")
            ax_sr.plot(x, mu, color=color, lw=lw, ls=ls, zorder=z, label=f"{label_base} (n={len(runs)}, AUC={auc:.3f})")
            if len(runs) >= 2:
                ax_sr.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.14, lw=0, zorder=z - 1)
            xt, mut, sdt, _ = agg(runs, "tfrac")
            ax_tf.plot(xt, mut, color=color, lw=lw, ls=ls, zorder=z, label=f"{label_base} (n={len(runs)})")
            if len(runs) >= 2:
                ax_tf.fill_between(xt, np.clip(mut - sdt, 0, 1), np.clip(mut + sdt, 0, 1), color=color, alpha=0.12, lw=0, zorder=z - 1)
        ax_sr.axhline(0.225, color="#222222", ls="--", lw=1.5, zorder=1, label="Teacher alone (TD3, 22.5%)")
        ax_sr.set(title="TD3 teacher (22.5%): eval success at end", xlabel="Train env steps (M)", ylabel="Success rate (mean ± SD)", xlim=(0, 2), ylim=(-0.02, 1.04))
        ax_tf.set(title="TD3 teacher: teacher execution fraction", xlabel="Train env steps (M)", ylabel="Teacher execution fraction", xlim=(0, 2), ylim=(-0.02, 1.04))
        ax_sr.legend(fontsize=8.5, loc="upper left", frameon=True, framealpha=0.88, edgecolor="none")
        ax_tf.legend(fontsize=8.5, loc="upper right", frameon=True, framealpha=0.88, edgecolor="none")
        for ax in (ax_sr, ax_tf):
            ax.grid(alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        title_suffix = ""
    else:
        fig, ax_bar = plt.subplots(figsize=(8.4, 5.2))
        title_suffix = "\n[AUC summary from results.json — TD3 step curves on 3080 Ti server]"

    # AUC comparison bar chart (left hatched = BC n100 19.1%, right solid = TD3 22.5%)
    xs = np.arange(len(ARM_ORDER))
    w = 0.36
    short_labels = ["RL + const BC\n(w=0.33)", "Soft Q-filter\n(T=0.3)", "Hard Q-filter", "JSRL", "SAC\n(no teacher)"]
    for i, arm in enumerate(ARM_ORDER):
        color = ARM_STYLE[arm][1]
        bc_vals = [float(bc_json[arm][f"s{s}"]["auc"]) for s in SEEDS]
        td3_vals = [float((bc_json if arm == "sac" else td3_json)[arm][f"s{s}"]["auc"]) for s in SEEDS]
        ax_bar.bar(i - w / 2, np.mean(bc_vals), width=w, color=color, alpha=0.45, hatch="//", edgecolor="white",
                   label="BC teacher n100 (19.1%)" if i == 0 else None)
        ax_bar.bar(i + w / 2, np.mean(td3_vals), width=w, color=color, alpha=0.92, edgecolor="white",
                   label="RL teacher TD3 (22.5%)" if i == 0 else None)
        ax_bar.scatter([i - w / 2] * len(bc_vals), bc_vals, color="#111111", s=22, zorder=5)
        ax_bar.scatter([i + w / 2] * len(td3_vals), td3_vals, color="#111111", s=22, zorder=5)

    ax_bar.axhline(0.225, color="#222222", ls="--", lw=1.5, label="Teacher alone (TD3 22.5%)")
    ax_bar.axhline(0.191, color="#555555", ls=":", lw=1.3, label="Teacher alone (BC n100 19.1%)")
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels(short_labels, fontsize=9.5)
    ax_bar.set(title="AUC per method (hatched: BC 19.1%, solid: TD3 22.5%)", ylabel="Mean eval success (AUC)", ylim=(-0.02, 0.85))
    ax_bar.grid(axis="y", alpha=0.25)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(fontsize=8.8, loc="upper right", frameon=True, framealpha=0.9, edgecolor="none")

    fig.suptitle(f"EXP_M1-c: AntMaze-UMaze — RL (TD3 22.5%) vs BC (n100 19.1%) Teacher{title_suffix}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = ROOT / "results" / "EXP_M1" / "td3_19pct" / "fig_EXP_M1c_clean.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Wrote {out_path.relative_to(ROOT)} (has_td3_curves={has_td3_curves})")


def main() -> None:
    plot_exp_m1_bc()
    plot_exp_m1c_rl()


if __name__ == "__main__":
    main()
