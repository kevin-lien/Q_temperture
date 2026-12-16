"""EXP_B2 step B2-1: fit TIGER's controller-aware mapping (Appendix B) on the 200 StackCube demos. CPU only.

Gate: held-out rollout RMSE below the Stage-1-only identity map, and the position block of the
selected model's steady-state position gain close to positive diagonal (R_fix = I is right).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.tiger import dc_gain, demo_episodes, fit_mapping, mapping_episodes, save_mapping  # noqa: E402


def gate(model, report) -> dict:
    W = dc_gain(model)[:3, :3]  # steady-state position gain per unit command (frame check for R_fix = I)
    diag = np.diag(W)
    off = np.abs(W - np.diag(diag)).max()
    out = {
        "rmse_below_identity": report["chosen_val_rollout_rmse"] < report["identity_val_rollout_rmse"],
        "pos_dc_gain_diag": diag.tolist(),
        "pos_dc_gain_max_offdiag": float(off),
        "pos_dc_gain_positive_diagonal": bool((diag > 0).all() and off < 0.5 * diag.min()),
    }
    out["pass"] = bool(out["rmse_below_identity"] and out["pos_dc_gain_positive_diagonal"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True)
    ap.add_argument("--out", required=True, help="mapping .json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    demos = torch.load(args.demos, map_location="cpu", weights_only=False)
    eps = mapping_episodes(demo_episodes(demos))
    model, report = fit_mapping(eps, seed=args.seed)
    report["gate"] = gate(model, report)
    save_mapping(args.out, model, report)
    brief = {k: v for k, v in report.items() if k != "sweep"}
    print(json.dumps(brief, indent=1))
    if not report["gate"]["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
