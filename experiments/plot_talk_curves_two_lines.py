"""Generate 2-line (RL + const BC vs Soft Q-filter) versions of fig_curves_other.png:
  - results/talk/fig_curves_other_two_lines.png
      Uses (peg_rl, antmaze_bc, pen_bc) when peg_rl soft_lqbc curves exist locally;
      otherwise uses (peg_bc25, antmaze_bc, pen_bc) so all 3 panels have both lines.
  - results/talk/fig_curves_antmaze_pen_two_lines.png
      2-panel (antmaze_bc, pen_bc) exact subset of fig_curves_other.png.

Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
      /tmp2/ronaldou/Q_temperture/environments/maniskill3-b21/bin/python experiments/plot_talk_curves_two_lines.py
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
CACHE = RUNS / "exp_plot_wandb_cache"
OUT = ROOT / "results" / "talk"

CONST_COLOR = "#D55E00"
SOFT_COLOR = "#0072B2"
INK = "#16212B"
MUTED = "#5F6B77"

STYLE = {
    "const_bc": ("RL + const BC (w=0.33)", CONST_COLOR, 2.5, 5),
    "soft_lqbc": ("Soft Q-BC (T=0.3)", SOFT_COLOR, 2.0, 4),
}


def load_jsonl(d: Path, max_steps: Optional[int] = None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    mj = d / "metrics.jsonl"
    if not mj.exists():
        return None
    st, sr = [], []
    for line in mj.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("eval/success_rate") is None or r.get("train_env_steps") is None:
            continue
        t = float(r["train_env_steps"])
        if max_steps is not None and t > max_steps + 25_000:
            continue
        st.append(t)
        sr.append(float(r["eval/success_rate"]))
    if not st:
        return None
    return np.asarray(st, dtype=float), np.asarray(sr, dtype=float)


def load_cache(group: str, arm: str, seeds: Sequence[int]) -> List[Tuple[np.ndarray, np.ndarray]]:
    for suffix in ("_full.json", ".json"):
        p = CACHE / f"{group}__{arm}{suffix}"
        if p.exists():
            d = json.loads(p.read_text())
            out = []
            for s in seeds:
                it = d.get(str(s))
                if it:
                    out.append((np.asarray(it["steps"], dtype=float), np.asarray(it["sr"], dtype=float)))
            if out:
                return out
    return []


def load_curves(dirs: Sequence[Path], max_steps: int, wb: Optional[Tuple[str, str, Sequence[int]]] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    local = [c for d in dirs if (c := load_jsonl(d, max_steps=max_steps)) is not None]
    if local:
        return local
    if wb is not None:
        return load_cache(*wb)
    return []


def agg(curves: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    min_len = min(len(sr) for _, sr in curves)
    x = curves[0][0][:min_len] / 1e6
    Y = np.vstack([sr[:min_len] for _, sr in curves])
    mu = Y.mean(axis=0)
    sd = Y.std(axis=0, ddof=1) if len(curves) >= 2 else np.zeros(min_len)
    return x, mu, sd, float(Y.mean())


def draw_panels(panels: List[Dict], out_path: Path, figsize: Tuple[float, float]) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, sharey=True)
    if len(panels) == 1:
        axes = [axes]

    for i, (ax, p) in enumerate(zip(axes, panels)):
        for arm in ("const_bc", "soft_lqbc"):
            curves = p["curves"][arm]
            if not curves:
                continue
            label, color, lw, z = STYLE[arm]
            x, mu, sd, auc = agg(curves)
            ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=color, alpha=0.13, lw=0, zorder=z - 1)
            ax.plot(x, mu, color=color, lw=lw, label=label, zorder=z)
        ax.axhline(p["teacher"], color=INK, lw=1.2, ls="--", label="Teacher alone", zorder=1)
        ax.set_title(p["title"], fontsize=12, loc="left", color=INK)
        ax.set_xlim(0, p["steps"])
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("environment steps (millions)", fontsize=10, color=MUTED)
        if i == 0:
            ax.set_ylabel("eval success rate", fontsize=10, color=MUTED)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#9AA3AC")
        ax.tick_params(colors=MUTED, labelsize=9)

    handles, labels = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = ["RL + const BC (w=0.33)", "Soft Q-BC (T=0.3)", "Teacher alone"]
    labs = [l for l in order if l in handles]
    fig.legend([handles[l] for l in labs], labs, loc="lower center", ncol=len(labs), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Wrote {out_path.relative_to(ROOT)}")


def main() -> None:
    s3, s4 = (0, 1, 2), (0, 1, 2, 3)
    A3 = RUNS / "exp_final_3a_ii"
    M1 = RUNS / "EXP_M1" / "antmaze-umaze-n100"
    M2 = RUNS / "EXP_M2" / "pen-n5"

    # Prefer peg_rl if both arms are available locally; else use peg_bc25 (both arms local, n=4)
    peg_rl_soft = (
        load_curves([A3 / "peg_rl22" / f"soft_lqbc-s{s}" for s in s3], 4_000_000)
        or load_curves([RUNS / "exp_002_td3_25pct" / "main" / f"soft_lqbc_s{s}" for s in s4], 4_000_000)
    )
    if peg_rl_soft:
        peg_rl_const = (
            load_curves([A3 / "peg_rl22" / f"const_bc-s{s}" for s in s3], 4_000_000)
            or load_curves([RUNS / "exp_002_td3_25pct" / "main" / f"const_bc_s{s}" for s in s4], 4_000_000)
        )
        peg_panel = dict(
            title="PegInsertion, RL teacher (alone 19%)",
            teacher=0.19,
            steps=4,
            curves={"const_bc": peg_rl_const, "soft_lqbc": peg_rl_soft},
        )
    else:
        peg_panel = dict(
            title="PegInsertion, BC teacher (alone 26%)",
            teacher=0.264,
            steps=4,
            curves={
                "const_bc": load_curves([RUNS / "exp_002" / "main" / f"const_bc_s{s}" for s in s4], 4_000_000),
                "soft_lqbc": load_curves([RUNS / "exp_002" / "main" / f"soft_lqbc_s{s}" for s in s4], 4_000_000),
            },
        )

    antmaze_panel = dict(
        title="AntMaze, BC teacher (alone 19%)",
        teacher=0.191,
        steps=2,
        curves={
            "const_bc": load_curves([M1 / f"const_bc-s{s}" for s in s3], 2_000_000, ("EXP_M1-antmaze-umaze-n100", "const_bc", s3)),
            "soft_lqbc": load_curves([M1 / f"soft_lqbc-s{s}" for s in s3], 2_000_000, ("EXP_M1-antmaze-umaze-n100", "soft_lqbc", s3)),
        },
    )
    pen_panel = dict(
        title="Adroit Pen, BC teacher (alone 27%)",
        teacher=0.273,
        steps=1,
        curves={
            "const_bc": load_curves([M2 / f"const_bc-s{s}" for s in s3], 1_000_000, ("EXP_M2-pen-n5", "const_bc", s3)),
            "soft_lqbc": load_curves([M2 / f"soft_lqbc-s{s}" for s in s3], 1_000_000, ("EXP_M2-pen-n5", "soft_lqbc", s3)),
        },
    )

    draw_panels([peg_panel, antmaze_panel, pen_panel], OUT / "fig_curves_other_two_lines.png", (12.0, 3.9))
    draw_panels([antmaze_panel, pen_panel], OUT / "fig_curves_antmaze_pen_two_lines.png", (8.6, 3.9))


if __name__ == "__main__":
    main()
