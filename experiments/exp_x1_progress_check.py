"""exp_x1 step X3: is the demo-trained progress model P usable on states outside the demos?
(roadmap/exp_x1_progress_self_bc.md section 7). CPU only; run with the GPU hidden.

Inputs: the progress model, and teacher rollouts from experiments/maniskill_teacher_rollout.py (time-major:
rows [(r*T + t)*N : (r*T + t + 1)*N] are step t of round r). The first rollout file is the deterministic
teacher (G2, G4); every file is pooled for G3 (drop events are rare without action noise).

  G1  held-out demos: median within-episode Spearman(P, label) >= 0.9 (from the model's .json)
  G2  AUROC of P(s_T) between successful and failed teacher episodes >= 0.85
  G3  failed episodes where cube A was lifted >= 2 cm and fell back to the table: P drops >= 0.2 within
      5 steps after the fall in >= 70% of the events
  G4  mean progress weight w of successful episodes > that of failed episodes
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.progress_model import load_progress_model  # noqa: E402
from experiments.self_bc import progress_weights  # noqa: E402

CUBE_A_Z = 27  # StackCube-v1 state obs: qpos 9, qvel 9, tcp_pose 7, cubeA_pose 7 (z = 18 + 7 + 2)
LIFT, ON_TABLE, DROP_WINDOW, DROP_MIN = 0.02, 0.005, 5, 0.2
SUCCESS_C, FAILURE_C = "#257de0", "#f47230"  # categorical slots 1, 2 (dataviz reference palette)


def episodes_from_rollout(path: str) -> Dict[str, np.ndarray]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    meta = d["meta"]
    N, T = int(meta["num_envs"]), int(meta["horizon"])
    rows = d["obs"].shape[0]
    if rows % (N * T):
        raise ValueError(f"{path}: {rows} rows is not a whole number of rounds of {N} x {T}")
    R = rows // (N * T)
    D = d["obs"].shape[1]
    obs = d["obs"].float().numpy().reshape(R, T, N, D)
    nxt = d["next_obs"].float().numpy().reshape(R, T, N, D)
    rew = d["rew"].float().numpy().reshape(R, T, N)
    states = np.concatenate([obs, nxt[:, -1:]], axis=1)  # [R, T+1, N, D]
    states = states.transpose(0, 2, 1, 3).reshape(R * N, T + 1, D)
    rew = rew.transpose(0, 2, 1).reshape(R * N, T)
    return {"states": states, "rew": rew, "success": rew[:, -1] > 0, "T": T, "meta": meta}


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie) (Mann-Whitney)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def drop_events(states: np.ndarray, prog: np.ndarray, success: np.ndarray) -> List[Dict]:
    """Failed episodes: first lift of cube A (z >= z0 + 2 cm) followed by a return to the table."""
    out = []
    for e in np.flatnonzero(~success):
        z = states[e, :, CUBE_A_Z]
        z0 = z[0]
        lifted = np.flatnonzero(z >= z0 + LIFT)
        if lifted.size == 0:
            continue
        t1 = int(lifted[0])
        back = np.flatnonzero((np.arange(len(z)) > t1) & (z <= z0 + ON_TABLE))
        if back.size == 0:
            continue
        t2 = int(back[0])
        p_before = float(prog[e, t1:t2].max())
        p_after = float(prog[e, t2:min(t2 + DROP_WINDOW, len(z) - 1) + 1].min())
        out.append({"episode": int(e), "t_lift": t1, "t_fall": t2, "p_before": p_before, "p_after": p_after,
                    "drop": p_before - p_after})
    return out


def g3_pass(count, fraction):
    return count >= 20 and fraction >= 0.7


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--progress-model", required=True)
    ap.add_argument("--rollouts", nargs="+", required=True, help="first = deterministic teacher")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "exp_x1"))
    args = ap.parse_args()

    net, meta = load_progress_model(args.progress_model, torch.device("cpu"))
    k, g = int(meta["k"]), float(meta["g"])
    sets = []
    for path in args.rollouts:
        ep = episodes_from_rollout(path)
        with torch.no_grad():
            st = torch.as_tensor(ep["states"])
            ep["prog"] = net(st.reshape(-1, st.shape[-1])).reshape(st.shape[0], st.shape[1]).numpy()
            w, valid = progress_weights(torch.as_tensor(ep["prog"]).T.contiguous(), k, g)  # [T, E]
        ep["w"], ep["valid"] = w.T.numpy(), valid.T.numpy()
        ep["path"] = path
        sets.append(ep)

    det = sets[0]
    succ = det["success"]
    p_end = det["prog"][:, -1]
    g2 = auroc(p_end[succ], p_end[~succ])
    w_ep = (det["w"] * det["valid"]).sum(1) / det["valid"].sum(1)
    events = [dict(ev, source=Path(s["path"]).name) for s in sets for ev in drop_events(s["states"], s["prog"], s["success"])]
    g3_frac = float(np.mean([ev["drop"] >= DROP_MIN for ev in events])) if events else float("nan")
    acc = det["w"] > 0
    acc_fail = float((acc & ~succ[:, None]).sum() / max(acc.sum(), 1))

    res = {
        "progress_model": str(Path(args.progress_model).resolve()), "k": k, "g": g,
        "rollouts": [{"path": str(Path(s["path"]).resolve()), "episodes": int(len(s["success"])),
                      "success_rate": float(s["success"].mean()),
                      "action_noise": s["meta"].get("action_noise", 0.0)} for s in sets],
        "G1": {"val_spearman_median": meta["val"]["spearman_median"], "val_spearman_min": meta["val"]["spearman_min"],
               "pass": bool(meta["val"]["spearman_median"] >= 0.9)},
        "G2": {"auroc_p_end": g2, "p_end_success_mean": float(p_end[succ].mean()) if succ.any() else None,
               "p_end_failure_mean": float(p_end[~succ].mean()) if (~succ).any() else None,
               "pass": bool(g2 >= 0.85)},
        "G3": {"events": len(events), "fraction_drop_ge_0.2": g3_frac,
               "median_drop": float(np.median([ev["drop"] for ev in events])) if events else None,
               "pass": g3_pass(len(events), g3_frac), "enough_events": len(events) >= 20},
        "G4": {"mean_w_success": float(w_ep[succ].mean()) if succ.any() else None,
               "mean_w_failure": float(w_ep[~succ].mean()) if (~succ).any() else None,
               "pass": bool(succ.any() and (~succ).any() and w_ep[succ].mean() > w_ep[~succ].mean())},
        "preview": {"accept_rate_deterministic": float(acc[det["valid"]].mean()),
                    "accepted_rows_from_failed_episodes": acc_fail},
    }
    res["all_pass"] = all(res[g_]["pass"] for g_ in ("G1", "G2", "G3", "G4"))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "progress_check.json").write_text(json.dumps({**res, "drop_events": events}, indent=2) + "\n")
    plot(det, events, sets, out / "fig_progress_check.png", res)
    write_md(res, out / "progress_check.md")
    print(json.dumps(res, indent=2))
    if not res["all_pass"]:
        raise SystemExit(1)


def plot(det: Dict, events: List[Dict], sets: List[Dict], path: Path, res: Dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, linewidth=0.6)
    T = det["T"]
    t = np.arange(T + 1)
    succ = det["success"]
    rng = np.random.default_rng(0)
    for mask, color, name in ((succ, SUCCESS_C, "success"), (~succ, FAILURE_C, "failure")):
        ids = np.flatnonzero(mask)
        for i, e in enumerate(rng.choice(ids, size=min(12, len(ids)), replace=False) if len(ids) else []):
            axes[0].plot(t, det["prog"][e], color=color, linewidth=1.2, alpha=0.7, label=name if i == 0 else None)
    axes[0].set(title="P(s_t) on deterministic teacher episodes", xlabel="step t", ylabel="P", ylim=(-0.03, 1.03))
    axes[0].legend(frameon=False)

    bins = np.linspace(0, 1, 21)
    axes[1].hist(det["prog"][succ, -1], bins=bins, color=SUCCESS_C, alpha=0.75, label=f"success (n={succ.sum()})",
                 edgecolor="white", linewidth=1)
    axes[1].hist(det["prog"][~succ, -1], bins=bins, color=FAILURE_C, alpha=0.75,
                 label=f"failure (n={(~succ).sum()})", edgecolor="white", linewidth=1)
    axes[1].set(title=f"P(s_T) by outcome (G2 AUROC {res['G2']['auroc_p_end']:.3f})", xlabel="P(s_T)",
                ylabel="episodes")
    axes[1].legend(frameon=False)

    if events:
        drops = np.array([ev["drop"] for ev in events])
        axes[2].hist(drops, bins=np.linspace(-0.2, 1.0, 25), color=SUCCESS_C, edgecolor="white", linewidth=1)
        axes[2].axvline(DROP_MIN, color="#666666", linestyle="--", linewidth=1)
        axes[2].text(DROP_MIN + 0.02, axes[2].get_ylim()[1] * 0.9, "G3 threshold 0.2", color="#666666", fontsize=9)
    axes[2].set(title=f"P drop after cube A falls ({len(events)} events, "
                      f"{res['G3']['fraction_drop_ge_0.2']:.0%} >= 0.2)" if events else "no drop events",
                xlabel="max P while lifted - min P within 5 steps after the fall", ylabel="events")
    fig.tight_layout()
    if path.parent.name == "partial":
        fig.suptitle("NOT FINISHED / EXP_X1", y=1.04)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_md(res: Dict, path: Path) -> None:
    ok = lambda b: "✅ 通過" if b else "❌ 沒通過"  # noqa: E731
    lines = [
        "# 尚未完成／NOT FINISHED — exp_x1 X3：進度模型 P 的檢查（G1–G4）", "",
        f"> 進度模型：`{res['progress_model']}`（k = {res['k']}，g = {res['g']:.3f}）。產生：`experiments/exp_x1_progress_check.py`。", "",
        "![progress check](fig_progress_check.png)", "",
        "| 老師 rollout | episodes | 成功率 | 動作雜訊 |", "|---|---:|---:|---:|",
        *[f"| `{Path(r['path']).name}` | {r['episodes']} | {r['success_rate']:.3f} | {r['action_noise']} |" for r in res["rollouts"]],
        "", "| 檢查 | 規則（事先定好） | 結果 | 判定 |", "|---|---|---|---|",
        f"| G1 | 驗證 demo，episode 內 Spearman 中位數 ≥ 0.9 | 中位數 {res['G1']['val_spearman_median']:.3f}（最小 {res['G1']['val_spearman_min']:.3f}） | {ok(res['G1']['pass'])} |",
        f"| G2 | P(s_T) 分辨成功／失敗，AUROC ≥ 0.85 | {res['G2']['auroc_p_end']:.3f}（成功平均 {res['G2']['p_end_success_mean']}，失敗平均 {res['G2']['p_end_failure_mean']}） | {ok(res['G2']['pass'])} |",
        f"| G3 | 方塊 A 舉起後掉回桌面，5 步內 P 降 ≥ 0.2 的比例 ≥ 70% | {res['G3']['events']} 個事件，{res['G3']['fraction_drop_ge_0.2']:.1%} | {ok(res['G3']['pass'])}{'' if res['G3']['enough_events'] else '（事件少於 20 個，證據不足）'} |",
        f"| G4 | 成功 episode 的平均 w > 失敗 episode | 成功 {res['G4']['mean_w_success']}，失敗 {res['G4']['mean_w_failure']} | {ok(res['G4']['pass'])} |",
        "", f"預覽（確定性老師）：w > 0 的列佔可用列 {res['preview']['accept_rate_deterministic']:.1%}；被選中的列裡來自失敗 episode 的比例 {res['preview']['accepted_rows_from_failed_episodes']:.1%}。",
        "", f"**全部通過：{'是 → 可以進 X4 smoke' if res['all_pass'] else '否 → 停下來跟使用者報告（roadmap X3’）'}**", "",
    ]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
