"""Generate 7 consistent learning-curve figures in results/exp_plot/ (excluding E1).

Each figure plots mean ± sample SD of student-alone eval success rate vs. env steps
for 4 arms (const_bc, soft_lqbc, jsrl, sac) plus a dashed horizontal line for the
frozen teacher's standalone success rate, using unified colors across all 7 figures.

Data sources are resolved automatically in priority order:
  1. Local raw metrics.jsonl in runs/tmp2/ (and results/ anchors)
  2. Shared W&B project Brasil_volleyball/RL-finalproject (cached in runs/tmp2/exp_plot_wandb_cache/)

Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
      /tmp2/ronaldou/Q_temperture/environments/maniskill3-b21/bin/python experiments/plot_exp_plot.py
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "tmp2"
OUT_DIR = ROOT / "results" / "exp_plot"
CACHE_DIR = RUNS / "exp_plot_wandb_cache"

# Unified Okabe-Ito (colorblind-safe) styling across all 7 figures. E1 is excluded.
ARM_STYLE = {
    "const_bc":  ("RL + const BC (w=0.33)", "#D55E00", 2.5, "-",  5),
    "soft_lqbc": ("Soft LQBC (T=0.3)",      "#0072B2", 2.0, "-",  4),
    "jsrl":      ("JSRL",                   "#009E73", 2.0, "-",  3),
    "sac":       ("SAC (no teacher)",       "#7F7F7F", 1.8, "-.", 2),
}
ARM_ORDER = ("const_bc", "soft_lqbc", "jsrl", "sac")


def _load_jsonl_curve(run_dir: Path, max_steps: Optional[int] = None) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    mj = run_dir / "metrics.jsonl"
    if not mj.exists():
        return None
    steps, srs = [], []
    for line in mj.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("eval/success_rate") is None or row.get("train_env_steps") is None:
            continue
        st = float(row["train_env_steps"])
        if max_steps is not None and st > max_steps + 25_000:
            continue
        steps.append(st)
        srs.append(float(row["eval/success_rate"]))
    if not steps:
        return None
    return np.asarray(steps, dtype=float), np.asarray(srs, dtype=float)


def _load_local_curves(dirs: Sequence[Path], max_steps: Optional[int] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    out = []
    for d in dirs:
        c = _load_jsonl_curve(d, max_steps=max_steps)
        if c is not None:
            out.append(c)
    return out


def _load_wandb_group(group: str, arm: str, seeds: Sequence[int], max_steps: Optional[int] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    cache_file = CACHE_DIR / f"{group}__{arm}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text())
        out = []
        for s in seeds:
            item = cached.get(str(s))
            if item:
                st = np.asarray(item["steps"], dtype=float)
                sr = np.asarray(item["sr"], dtype=float)
                if max_steps is not None:
                    mask = st <= max_steps + 25_000
                    st, sr = st[mask], sr[mask]
                if len(st):
                    out.append((st, sr))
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
            hist = r.history(keys=["train_env_steps", "eval/success_rate"], pandas=False)
            ev = [row for row in hist if row.get("eval/success_rate") is not None and row.get("train_env_steps") is not None]
            if not ev:
                continue
            ev.sort(key=lambda row: float(row["train_env_steps"]))
            by_seed[str(int(s))] = {
                "steps": [float(row["train_env_steps"]) for row in ev],
                "sr": [float(row["eval/success_rate"]) for row in ev],
            }
        if by_seed:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(by_seed, indent=2) + "\n")
    except Exception as exc:
        print(f"  [warn] W&B fetch failed for {group}/{arm}: {exc}")
        return []

    return _load_wandb_group(group, arm, seeds, max_steps=max_steps)


def _resolve_arm(
    candidate_dir_lists: Sequence[Sequence[Path]],
    wandb_fallback: Optional[Tuple[str, str, Sequence[int]]] = None,
    max_steps: Optional[int] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str]:
    for dirs in candidate_dir_lists:
        curves = _load_local_curves(dirs, max_steps=max_steps)
        if curves:
            return curves, "local"
    if wandb_fallback is not None:
        grp, arm, seeds = wandb_fallback
        curves = _load_wandb_group(grp, arm, seeds, max_steps=max_steps)
        if curves:
            return curves, f"wandb:{grp}"
    return [], "missing"


def _aggregate_curves(curves: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    all_steps = sorted({float(s) for st, _ in curves for s in st})
    idx = {s: i for i, s in enumerate(all_steps)}
    Y = np.full((len(curves), len(all_steps)), np.nan, dtype=float)
    for g, (st, sr) in enumerate(curves):
        for s, y in zip(st, sr):
            Y[g, idx[float(s)]] = float(y)
    # Keep steps present in all seeds (fallback: >=1 seed if step grids differ slightly)
    counts = np.sum(~np.isnan(Y), axis=0)
    keep = counts == len(curves)
    if np.sum(keep) < max(5, len(all_steps) // 2):
        # Align by nearest evaluation index if exact step counts differ by ±64
        min_len = min(len(sr) for _, sr in curves)
        x = curves[0][0][:min_len] / 1e6
        Y_idx = np.vstack([sr[:min_len] for _, sr in curves])
        mu = np.mean(Y_idx, axis=0)
        sd = np.std(Y_idx, axis=0, ddof=1) if len(curves) >= 2 else np.zeros(min_len)
        auc = float(np.mean(Y_idx))
        return x, mu, sd, auc
    Y = Y[:, keep]
    x = np.asarray(all_steps, dtype=float)[keep] / 1e6
    mu = np.mean(Y, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sd = np.std(Y, axis=0, ddof=1) if len(curves) >= 2 else np.zeros(Y.shape[1])
    auc = float(np.mean(np.mean(Y, axis=1)))
    return x, mu, sd, auc


def build_specs() -> List[Dict]:
    A3 = RUNS / "exp_final_3a_ii"
    B3 = RUNS / "exp_final_3b"
    J1 = RUNS / "EXP_J1"
    M1_BC = RUNS / "EXP_M1" / "antmaze-umaze-n100"
    M1_RL = RUNS / "EXP_M1" / "antmaze-umaze-td3_19pct"
    M2 = RUNS / "EXP_M2" / "pen-n5"
    SAC_STACK = ROOT / "results" / "exp_001" / "exp6_anchors"
    SAC_PEG = ROOT / "results" / "exp_002" / "sac" / "run_data"

    s3 = (0, 1, 2)
    s4 = (0, 1, 2, 3)

    return [
        dict(
            filename="fig_01_stackcube_rl.png",
            title="StackCube-v1 (Sparse) — RL Teacher (14%)",
            teacher_sr=0.145,
            teacher_label="Teacher alone (RL, 14.5%)",
            max_steps=3_000_000,
            arms={
                "const_bc": ([
                    [A3 / "rl14" / f"const_bc-s{s}" for s in s3],
                    [RUNS / "exp_001_18pctRL" / "main" / f"const_bc_18pctRL_s{s}" for s in s4],
                ], None),
                "soft_lqbc": ([
                    [A3 / "rl14" / f"soft_lqbc-s{s}" for s in s3],
                    [RUNS / "exp_001_18pctRL" / "main" / f"soft_lqbc_18pctRL_s{s}" for s in s4],
                ], None),
                "jsrl": ([
                    [A3 / "rl14" / f"jsrl-s{s}" for s in s3],
                    [RUNS / "exp_001_18pctRL" / "main" / f"jsrl_18pctRL_s{s}" for s in s4],
                ], None),
                "sac": ([
                    [SAC_STACK / f"sac_s{s}" for s in s4],
                ], None),
            },
        ),
        dict(
            filename="fig_02_stackcube_bc.png",
            title="StackCube-v1 (Sparse) — BC Teacher (15%)",
            teacher_sr=0.150,
            teacher_label="Teacher alone (BC n75, 15.0%)",
            max_steps=3_000_000,
            arms={
                "const_bc": ([
                    [B3 / "n75" / f"const_bc-l1-s{s}" for s in s3],
                    [RUNS / "exp_001" / "main" / f"const_bc_n75_s{s}" for s in s4],
                ], None),
                "soft_lqbc": ([
                    [B3 / "n75" / f"soft_lqbc-l1-s{s}" for s in s3],
                    [SAC_STACK / f"soft_lqbc_n75_s{s}" for s in s4],
                ], None),
                "jsrl": ([
                    [A3 / "n75" / f"jsrl-s{s}" if (A3 / "n75" / f"jsrl-s{s}" / "metrics.jsonl").exists() else J1 / "n75" / f"jsrl-s{s}" for s in s3],
                    [RUNS / "exp_001" / "main" / f"jsrl_n75_s{s}" for s in s4],
                ], None),
                "sac": ([
                    [SAC_STACK / f"sac_s{s}" for s in s4],
                ], None),
            },
        ),
        dict(
            filename="fig_03_peginsertion_rl.png",
            title="PegInsertionSide-v1 (Sparse) — RL Teacher (22%)",
            teacher_sr=0.221,
            teacher_label="Teacher alone (TD3, 22.1%)",
            max_steps=4_000_000,
            arms={
                "const_bc": ([
                    [A3 / "peg_rl22" / f"const_bc-s{s}" for s in s3],
                    [RUNS / "exp_002_td3_25pct" / "main" / f"const_bc_s{s}" for s in s4],
                ], None),
                "soft_lqbc": ([
                    [A3 / "peg_rl22" / f"soft_lqbc-s{s}" for s in s3],
                    [RUNS / "exp_002_td3_25pct" / "main" / f"soft_lqbc_s{s}" for s in s4],
                ], None),
                "jsrl": ([
                    [A3 / "peg_rl22" / f"jsrl-s{s}" for s in s3],
                    [RUNS / "exp_002_td3_25pct" / "main" / f"jsrl_s{s}" for s in s4],
                ], None),
                "sac": ([
                    [SAC_PEG / f"sac_s{s}" for s in s4],
                ], None),
            },
        ),
        dict(
            filename="fig_04_peginsertion_bc.png",
            title="PegInsertionSide-v1 (Sparse) — BC Teacher (26%)",
            teacher_sr=0.264,
            teacher_label="Teacher alone (BC, 26.4%)",
            max_steps=4_000_000,
            arms={
                "const_bc": ([
                    [RUNS / "exp_002" / "main" / f"const_bc_s{s}" for s in s4],
                    [B3 / "peg_bc25" / f"const_bc-l1-s{s}" for s in s3],
                ], None),
                "soft_lqbc": ([
                    [RUNS / "exp_002" / "main" / f"soft_lqbc_s{s}" for s in s4],
                    [B3 / "peg_bc25" / f"soft_lqbc-l1-s{s}" for s in s3],
                ], None),
                "jsrl": ([
                    [RUNS / "exp_002" / "main" / f"jsrl_s{s}" for s in s4],
                ], None),
                "sac": ([
                    [SAC_PEG / f"sac_s{s}" for s in s4],
                ], None),
            },
        ),
        dict(
            filename="fig_05_antmaze_rl.png",
            title="AntMaze-UMaze (Sparse) — RL Teacher (23%)",
            teacher_sr=0.225,
            teacher_label="Teacher alone (TD3, 22.5%)",
            max_steps=2_000_000,
            arms={
                "const_bc": ([[M1_RL / f"const_bc-s{s}" for s in s3]], None),
                "soft_lqbc": ([[M1_RL / f"soft_lqbc-s{s}" for s in s3]], None),
                "jsrl": ([[M1_RL / f"jsrl-s{s}" for s in s3]], None),
                "sac": ([[M1_BC / f"sac-s{s}" for s in s3]], ("EXP_M1-antmaze-umaze-n100", "sac", s3)),
            },
        ),
        dict(
            filename="fig_06_antmaze_bc.png",
            title="AntMaze-UMaze (Sparse) — BC Teacher (19%)",
            teacher_sr=0.191,
            teacher_label="Teacher alone (BC n100, 19.1%)",
            max_steps=2_000_000,
            arms={
                "const_bc": ([[M1_BC / f"const_bc-s{s}" for s in s3]], ("EXP_M1-antmaze-umaze-n100", "const_bc", s3)),
                "soft_lqbc": ([[M1_BC / f"soft_lqbc-s{s}" for s in s3]], ("EXP_M1-antmaze-umaze-n100", "soft_lqbc", s3)),
                "jsrl": ([[M1_BC / f"jsrl-s{s}" for s in s3]], ("EXP_M1-antmaze-umaze-n100", "jsrl", s3)),
                "sac": ([[M1_BC / f"sac-s{s}" for s in s3]], ("EXP_M1-antmaze-umaze-n100", "sac", s3)),
            },
        ),
        dict(
            filename="fig_07_adroit_pen_bc.png",
            title="Adroit Pen (Sparse) — BC Teacher (27%)",
            teacher_sr=0.273,
            teacher_label="Teacher alone (BC n5, 27.3%)",
            max_steps=1_000_000,
            arms={
                "const_bc": ([[M2 / f"const_bc-s{s}" for s in s3]], ("EXP_M2-pen-n5", "const_bc", s3)),
                "soft_lqbc": ([[M2 / f"soft_lqbc-s{s}" for s in s3]], ("EXP_M2-pen-n5", "soft_lqbc", s3)),
                "jsrl": ([[M2 / f"jsrl-s{s}" for s in s3]], ("EXP_M2-pen-n5", "jsrl", s3)),
                "sac": ([[M2 / f"sac-s{s}" for s in s3]], ("EXP_M2-pen-n5", "sac", s3)),
            },
        ),
    ]


def plot_one(spec: Dict, out_dir: Path) -> Dict:
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    missing_arms = []
    report_arms = {}

    for arm in ARM_ORDER:
        cand_lists, wb_fb = spec["arms"][arm]
        curves, src = _resolve_arm(cand_lists, wb_fb, max_steps=spec["max_steps"])
        if not curves:
            missing_arms.append(arm)
            report_arms[arm] = {"n": 0, "source": "missing", "auc": None}
            continue
        x, mu, sd, auc = _aggregate_curves(curves)
        label_base, color, lw, ls, z = ARM_STYLE[arm]
        ax.plot(x, mu, color=color, lw=lw, ls=ls, zorder=z, label=f"{label_base} (n={len(curves)}, AUC={auc:.3f})")
        if len(curves) >= 2:
            ax.fill_between(x, np.clip(mu - sd, 0.0, 1.0), np.clip(mu + sd, 0.0, 1.0), color=color, alpha=0.14, lw=0, zorder=z - 1)
        report_arms[arm] = {"n": len(curves), "source": src, "auc": round(auc, 4)}

    ax.axhline(
        spec["teacher_sr"],
        color="#222222",
        lw=1.5,
        ls="--",
        zorder=1,
        label=spec["teacher_label"],
    )

    title = spec["title"]
    if missing_arms:
        title += f"\n[MISSING ON THIS SERVER: {', '.join(missing_arms)}]"
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Environment steps (M)", fontsize=11)
    ax.set_ylabel("Eval success rate (mean ± SD)", fontsize=11)
    ax.set_xlim(0.0, spec["max_steps"] / 1e6)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9.2, loc="upper left", frameon=True, framealpha=0.88, edgecolor="none")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / spec["filename"]
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "file": str(out_path.relative_to(ROOT)),
        "complete": len(missing_arms) == 0,
        "missing": missing_arms,
        "arms": report_arms,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    results = []
    for spec in build_specs():
        res = plot_one(spec, out_dir)
        results.append(res)
        status = "COMPLETE" if res["complete"] else f"PARTIAL (missing: {', '.join(res['missing'])})"
        print(f"{status:42s} -> {res['file']}")
        for arm in ARM_ORDER:
            info = res["arms"][arm]
            print(f"    {arm:10s}: n={info['n']}  auc={info['auc']}  src={info['source']}")

    (out_dir / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
