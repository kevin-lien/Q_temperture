"""exp_MC_oracle: Twin-branch Monte Carlo Oracle test of Q-filter action discrimination.

For saved {actor, critic} checkpoints of Soft Q-BC on StackCube-v1 (n200 teacher):
  1. Collect N=512 on-policy probe states stratified over 16 timesteps t in [0, 44].
  2. From the exact same physical state_dict, branch into:
       - Teacher branch: execute teacher action a^T for k steps, then student policy to horizon H=50.
       - Student branch: execute student action mu_pi for k steps, then student policy to horizon H=50.
  3. Run 3 oracle protocols:
       - k1_crn: k=1, stochastic student rollout with Common Random Numbers (M=16 paired seeds)
       - k5_crn: k=5, stochastic student rollout with Common Random Numbers (M=16 paired seeds)
       - k1_det: k=1, deterministic student rollout (M=1)
  4. Compare critic delta_q = min Q(s, a^T) - min Q(s, mu_pi) against true MC return diff
     delta_mc = G_teacher - G_student (gamma=0.99):
       - Bias / calibration & hard-gate Precision / Recall / Accuracy
       - Bias-free AUROC & Spearman rho (all states & decisive states |delta_mc| >= 0.5)
       - Quintile lift curve (mean delta_mc per delta_q quintile)
       - OOD action-distance confound: partial Spearman rho(delta_q, delta_mc | ||a^T - mu_pi||_2)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp6_sac_lqbc import TanhGaussianActor, compute_q_gap  # noqa: E402
from experiments.maniskill_core import (  # noqa: E402
    DEFAULT_CONTROL_MODE,
    DEFAULT_ENV_ID,
    FrozenTeacher,
    TwinCritic,
    make_stackcube_env,
    seed_everything,
)

PROBE_TIMESTEPS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 44)


# ---------------------------------------------------------------------------
# Pure-NumPy statistics (CPU-testable, no scipy dependency required)
# ---------------------------------------------------------------------------
def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-tie ranks (1-based), matching scipy.stats.rankdata."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(xm * ym) / denom)


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    return pearson_corr(_rankdata(x), _rankdata(y))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman correlation between x and y controlling for z."""
    if len(x) < 4:
        return float("nan")
    rxy = spearman_corr(x, y)
    rxz = spearman_corr(x, z)
    ryz = spearman_corr(y, z)
    if not (math.isfinite(rxy) and math.isfinite(rxz) and math.isfinite(ryz)):
        return float("nan")
    denom = math.sqrt(max(1e-12, (1.0 - rxz * rxz) * (1.0 - ryz * ryz)))
    return float((rxy - rxz * ryz) / denom)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact AUROC via Mann-Whitney U / average-tie ranks."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(scores)
    u = float(ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0)
    return u / float(n_pos * n_neg)


def summarize_oracle_metrics(
    delta_q: np.ndarray,
    delta_mc: np.ndarray,
    delta_sr: np.ndarray,
    act_dist: np.ndarray,
    temperature: float = 0.3,
    decisive_thresh: float = 0.5,
    n_bins: int = 5,
) -> Dict:
    """Compute bias, hard-gate accuracy/precision/recall, AUROC, Spearman, lift, and OOD partial corr."""
    dq = np.asarray(delta_q, dtype=float)
    dm = np.asarray(delta_mc, dtype=float)
    ds = np.asarray(delta_sr, dtype=float)
    da = np.asarray(act_dist, dtype=float)
    soft_w = 1.0 / (1.0 + np.exp(-np.clip(dq / max(temperature, 1e-6), -50.0, 50.0)))

    def _subset_stats(mask: np.ndarray) -> Dict:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        q_s, m_s, s_s, a_s, w_s = dq[mask], dm[mask], ds[mask], da[mask], soft_w[mask]
        pred_pos = q_s > 0.0
        true_pos = m_s > 0.0
        tp = int(np.sum(pred_pos & true_pos))
        fp = int(np.sum(pred_pos & ~true_pos))
        fn = int(np.sum(~pred_pos & true_pos))
        tn = int(np.sum(~pred_pos & ~true_pos))
        acc = (tp + tn) / n
        prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        rec = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        # Quintile lift bins sorted by delta_q
        order = np.argsort(q_s)
        bins = np.array_split(order, min(n_bins, n))
        lift = [
            {
                "bin": i,
                "n": int(len(idx)),
                "dq_mean": float(q_s[idx].mean()),
                "soft_w_mean": float(w_s[idx].mean()),
                "mc_mean": float(m_s[idx].mean()),
                "mc_pos_rate": float((m_s[idx] > 0.0).mean()),
                "sr_diff_mean": float(s_s[idx].mean()),
            }
            for i, idx in enumerate(bins)
            if len(idx) > 0
        ]
        return {
            "n": n,
            "frac_total": float(n / len(dq)),
            "dq_mean": float(q_s.mean()),
            "dq_median": float(np.median(q_s)),
            "mc_mean": float(m_s.mean()),
            "mc_median": float(np.median(m_s)),
            "sr_diff_mean": float(s_s.mean()),
            "pred_pos_rate": float(pred_pos.mean()),
            "true_pos_rate": float(true_pos.mean()),
            "soft_w_mean": float(w_s.mean()),
            "hard_acc": float(acc),
            "hard_precision": float(prec),
            "hard_recall": float(rec),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "auroc": compute_auroc(q_s, true_pos),
            "spearman_dq_mc": spearman_corr(q_s, m_s),
            "spearman_dq_dist": spearman_corr(q_s, a_s),
            "spearman_mc_dist": spearman_corr(m_s, a_s),
            "partial_spearman_dq_mc_given_dist": partial_spearman(q_s, m_s, a_s),
            "lift_bins": lift,
        }

    all_mask = np.ones(len(dq), dtype=bool)
    dec_mask = np.abs(dm) >= decisive_thresh
    return {
        "all": _subset_stats(all_mask),
        "decisive": _subset_stats(dec_mask),
        "decisive_thresh": float(decisive_thresh),
    }


# ---------------------------------------------------------------------------
# GPU Twin-Branch Rollout Engine
# ---------------------------------------------------------------------------
def _slice_state_dict(sd: Dict, idx: torch.Tensor) -> Dict:
    return {
        group: {name: tensor[idx].clone() for name, tensor in items.items()}
        for group, items in sd.items()
    }


def _tile_state_dict(sd: Dict, repeats: int) -> Dict:
    return {
        group: {
            name: tensor.repeat_interleave(repeats, dim=0)
            for name, tensor in items.items()
        }
        for group, items in sd.items()
    }


def _concat_state_dicts(sd_a: Dict, sd_b: Dict) -> Dict:
    return {
        group: {
            name: torch.cat([sd_a[group][name], sd_b[group][name]], dim=0)
            for name in sd_a[group]
        }
        for group in sd_a
    }


def load_full_ckpt(path: Path, device: torch.device) -> Tuple[TanhGaussianActor, TwinCritic, Dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    actor = TanhGaussianActor(
        obs_dim=int(payload["obs_dim"]),
        act_dim=int(payload["act_dim"]),
        hidden_dims=tuple(payload["hidden_dims"]),
        log_std_min=float(payload.get("log_std_min", -20.0)),
        log_std_max=float(payload.get("log_std_max", -1.6)),
        log_std_init=float(payload.get("log_std_init", -2.0)),
        action_high=float(payload.get("action_high", 1.0)),
    ).to(device)
    actor.load_state_dict(payload["actor_state_dict"])
    actor.eval()
    critic = TwinCritic(
        obs_dim=int(payload["obs_dim"]),
        act_dim=int(payload["act_dim"]),
        hidden_dims=tuple(payload["hidden_dims"]),
        layer_norm=bool(payload.get("critic_layer_norm", True)),
    ).to(device)
    critic.load_state_dict(payload["critic_state_dict"])
    critic.eval()
    return actor, critic, dict(payload.get("meta", {}))


@torch.no_grad()
def _sample_with_eps(actor: TanhGaussianActor, obs: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    mean, log_std = actor._mean_log_std(obs)
    return torch.tanh(mean + log_std.exp() * eps) * actor.action_high


@torch.no_grad()
def collect_probe_states(
    env,
    actor: TanhGaussianActor,
    timesteps: Sequence[int] = PROBE_TIMESTEPS,
    states_per_t: int = 32,
    seed: int = 42000,
) -> Dict[int, Tuple[torch.Tensor, Dict]]:
    """Collect `states_per_t` on-policy states at each timestep t in `timesteps`."""
    num_envs = env.num_envs
    assert states_per_t <= num_envs
    obs, _ = env.reset(seed=seed)
    t_set = set(timesteps)
    max_t = max(timesteps)
    collected: Dict[int, Tuple[torch.Tensor, Dict]] = {}
    rng = torch.Generator(device=obs.device).manual_seed(seed + 7)
    for t in range(max_t + 1):
        if t in t_set:
            # Pick `states_per_t` distinct envs for this timestep
            perm = torch.randperm(num_envs, generator=rng, device=obs.device)[:states_per_t]
            sd = _slice_state_dict(env.unwrapped.get_state_dict(), perm)
            collected[t] = (obs[perm].clone(), sd)
        if t < max_t:
            act = actor.sample(obs)[0]
            obs, _, _, _, _ = env.step(act)
    return collected


@torch.no_grad()
def run_twin_branch_oracle(
    env,
    actor: TanhGaussianActor,
    teacher: FrozenTeacher,
    probe_by_t: Dict[int, Tuple[torch.Tensor, Dict]],
    k_steps: int,
    crn_rollouts: int,
    deterministic_tail: bool,
    gamma: float = 0.99,
    horizon: int = 50,
    seed: int = 99000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (delta_mc, delta_sr) arrays aligned with sorted timesteps & state index."""
    num_envs = env.num_envs
    assert num_envs % (2 * crn_rollouts) == 0, f"num_envs={num_envs} must be divisible by 2*M={2*crn_rollouts}"
    states_per_batch = num_envs // (2 * crn_rollouts)
    half = num_envs // 2
    act_dim = actor.act_dim
    device = next(actor.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)

    all_delta_mc: List[np.ndarray] = []
    all_delta_sr: List[np.ndarray] = []

    for t in sorted(probe_by_t.keys()):
        obs_t, sd_t = probe_by_t[t]
        n_states = int(obs_t.shape[0])
        rem_steps = horizon - t
        for start in range(0, n_states, states_per_batch):
            end = min(start + states_per_batch, n_states)
            b = end - start
            idx = torch.arange(start, end, device=device)
            if b < states_per_batch:
                # Pad to full batch size for ManiSkillVectorEnv, slice results back to b
                pad = torch.zeros(states_per_batch - b, dtype=torch.long, device=device)
                idx = torch.cat([idx, pad], dim=0)
            sd_sub = _slice_state_dict(sd_t, idx)
            sd_tiled = _tile_state_dict(sd_sub, crn_rollouts)  # shape (half, ...)
            sd_both = _concat_state_dicts(sd_tiled, sd_tiled)  # first half=teacher, second half=student

            # Reset to clear _elapsed_steps=0, then teleport to exact physical states
            env.reset(seed=seed + t * 100 + start)
            env.unwrapped.set_state_dict(sd_both)
            obs_cur = env.unwrapped.get_obs()
            if isinstance(obs_cur, dict):
                obs_cur = obs_cur["state"]
            obs_cur = obs_cur.to(device=device, dtype=torch.float32)

            ret = torch.zeros(num_envs, device=device, dtype=torch.float32)
            disc = 1.0
            last_succ = torch.zeros(num_envs, device=device, dtype=torch.float32)

            for step_i in range(rem_steps):
                if step_i < k_steps:
                    a_teach = teacher.query(obs_cur[:half])
                    a_stud = actor.mean_action(obs_cur[half:])
                    act = torch.cat([a_teach, a_stud], dim=0)
                else:
                    if deterministic_tail:
                        act = actor.mean_action(obs_cur)
                    else:
                        eps_half = torch.randn((half, act_dim), generator=rng, device=device)
                        eps_both = torch.cat([eps_half, eps_half], dim=0)
                        act = _sample_with_eps(actor, obs_cur, eps_both)
                obs_cur, rew, term, trunc, info = env.step(act)
                ret = ret + disc * rew.float()
                disc *= gamma
                if step_i == rem_steps - 1:
                    succ = info.get("success")
                    if succ is not None:
                        last_succ = succ.float()
                    else:
                        last_succ = (rew > 0.5).float()

            ret_t = ret[:half].view(states_per_batch, crn_rollouts)[:b]
            ret_s = ret[half:].view(states_per_batch, crn_rollouts)[:b]
            sr_t = last_succ[:half].view(states_per_batch, crn_rollouts)[:b]
            sr_s = last_succ[half:].view(states_per_batch, crn_rollouts)[:b]
            all_delta_mc.append((ret_t - ret_s).mean(dim=1).cpu().numpy())
            all_delta_sr.append((sr_t - sr_s).mean(dim=1).cpu().numpy())

    return np.concatenate(all_delta_mc), np.concatenate(all_delta_sr)


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: Path,
    teacher_path: Path,
    env,
    states_per_t: int = 32,
    crn_rollouts: int = 16,
    gamma: float = 0.99,
    seed: int = 42000,
) -> Dict:
    device = next(env.unwrapped.get_obs().device if hasattr(env.unwrapped.get_obs(), "device") else torch.device("cuda") for _ in range(1))
    actor, critic, meta = load_full_ckpt(ckpt_path, device)
    teacher = FrozenTeacher(teacher_path, device)
    temperature = float(meta.get("temperature", 0.3))

    t0 = time.perf_counter()
    probe_by_t = collect_probe_states(env, actor, PROBE_TIMESTEPS, states_per_t=states_per_t, seed=seed)

    # Critic predictions & action distances on all probe states
    obs_list, t_list = [], []
    for t in sorted(probe_by_t.keys()):
        obs_t, _ = probe_by_t[t]
        obs_list.append(obs_t)
        t_list.append(np.full(len(obs_t), t, dtype=int))
    obs_all = torch.cat(obs_list, dim=0)
    t_all = np.concatenate(t_list)

    t_act = teacher.query(obs_all)
    s_act = actor.mean_action(obs_all)
    dq = compute_q_gap(critic, obs_all, t_act, s_act).cpu().numpy()
    da = torch.linalg.norm(t_act - s_act, dim=-1).cpu().numpy()

    protocols = {}
    raw_arrays: Dict[str, List[float]] = {
        "t": t_all.tolist(),
        "delta_q": dq.tolist(),
        "act_dist": da.tolist(),
    }
    for pname, k, m, det in (
        ("k1_crn", 1, crn_rollouts, False),
        ("k5_crn", 5, crn_rollouts, False),
        ("k1_det", 1, 1, True),
    ):
        dmc, dsr = run_twin_branch_oracle(
            env, actor, teacher, probe_by_t,
            k_steps=k, crn_rollouts=m, deterministic_tail=det, gamma=gamma, seed=seed + 1000 * k + (500 if det else 0),
        )
        protocols[pname] = summarize_oracle_metrics(dq, dmc, dsr, da, temperature=temperature)
        raw_arrays[f"{pname}_mc"] = dmc.tolist()
        raw_arrays[f"{pname}_sr"] = dsr.tolist()

    elapsed = time.perf_counter() - t0
    return {
        "ckpt_path": str(ckpt_path),
        "meta": meta,
        "n_probe_states": int(len(dq)),
        "elapsed_seconds": float(elapsed),
        "protocols": protocols,
        "raw": raw_arrays,
    }


# ---------------------------------------------------------------------------
# Plotting & Markdown Report
# ---------------------------------------------------------------------------
def plot_and_summarize(eval_dir: Path, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(eval_dir.glob("oracle_s*_step*.json"))
    if not files:
        raise FileNotFoundError(f"No oracle_s*_step*.json found in {eval_dir}")
    records = [json.loads(f.read_text()) for f in files]

    by_step: Dict[int, List[Dict]] = {}
    for rec in records:
        st = int(rec["meta"]["target_step"])
        by_step.setdefault(st, []).append(rec)
    steps = sorted(by_step.keys())
    steps_m = np.array(steps, dtype=float) / 1e6

    def _agg(step_list, proto, subset, key):
        mus, sds = [], []
        for st in step_list:
            vals = [r["protocols"][proto][subset].get(key, float("nan")) for r in by_step[st]]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            mus.append(float(np.mean(vals)) if vals else float("nan"))
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        return np.array(mus), np.array(sds)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # Panel A: AUROC & Spearman vs steps (decisive states)
    ax = axes[0, 0]
    for proto, label, color, marker, ls in (
        ("k1_crn", "k=1 CRN (M=16) AUROC", "#1f77b4", "o", "-"),
        ("k5_crn", "k=5 CRN (M=16) AUROC", "#ff7f0e", "s", "-"),
        ("k1_det", "k=1 Det AUROC", "#2ca02c", "^", "--"),
    ):
        mu, sd = _agg(steps, proto, "decisive", "auroc")
        ax.errorbar(steps_m, mu, yerr=sd if np.any(sd > 0) else None,
                    color=color, marker=marker, ls=ls, lw=2.2, ms=7, capsize=4, label=label)
    mu_p, sd_p = _agg(steps, "k1_crn", "decisive", "partial_spearman_dq_mc_given_dist")
    ax.errorbar(steps_m, mu_p, yerr=sd_p if np.any(sd_p > 0) else None,
                color="#9467bd", marker="D", ls=":", lw=2.0, ms=6, capsize=4, label="k=1 Partial ρ (|ΔQ, ΔMC | dist)")
    ax.axhline(0.5, color="#333333", ls=":", lw=1.2, label="Random (AUROC=0.5)")
    ax.axhline(0.65, color="#1f77b4", ls="--", lw=1.0, alpha=0.5, label="Pre-reg threshold (0.65)")
    ax.set(title="(A) Discrimination vs. Training Steps (Decisive States |ΔMC| ≥ 0.5)",
           xlabel="Train env steps (M)", ylabel="AUROC / Partial Spearman ρ", ylim=(-0.1, 1.02))
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, loc="lower right", frameon=False)

    # Panel B: Bias & Hard-gate Precision / Recall (k=1 CRN)
    ax = axes[0, 1]
    for key, label, color, marker, ls in (
        ("hard_precision", "Hard-gate Precision (decisive)", "#d62728", "o", "-"),
        ("hard_recall", "Hard-gate Recall (decisive)", "#ff7f0e", "s", "-"),
        ("pred_pos_rate", "Hard-gate Accept Rate (all)", "#1f77b4", "^", "--"),
        ("true_pos_rate", "True Teacher-Better Rate (decisive)", "#2ca02c", "D", "--"),
    ):
        subset = "all" if key == "pred_pos_rate" else "decisive"
        mu, sd = _agg(steps, "k1_crn", subset, key)
        ax.errorbar(steps_m, mu, yerr=sd if np.any(sd > 0) else None,
                    color=color, marker=marker, ls=ls, lw=2.0, ms=6, capsize=4, label=label)
    ax.set(title="(B) Hard-Gate Precision, Recall & Accept Rate (k=1 CRN)",
           xlabel="Train env steps (M)", ylabel="Rate", ylim=(-0.02, 1.04))
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, loc="upper right", frameon=False)

    # Panel C: Quintile Lift Curves (mean true delta_mc per delta_q quintile, k=1 CRN, all states)
    ax = axes[1, 0]
    cmap = ["#9467bd", "#1f77b4", "#2ca02c", "#d62728"]
    for idx, st in enumerate(steps):
        bins_mc = []
        for r in by_step[st]:
            lb = r["protocols"]["k1_crn"]["all"]["lift_bins"]
            bins_mc.append([b["mc_mean"] for b in lb])
        arr = np.asarray(bins_mc, dtype=float)
        xs = np.arange(1, arr.shape[1] + 1)
        mu = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros_like(mu)
        ax.errorbar(xs, mu, yerr=sd if np.any(sd > 0) else None,
                    color=cmap[idx % len(cmap)], marker="o", lw=2.2, ms=6, capsize=4,
                    label=f"{st/1e6:.2f}M (n={len(arr)})")
    ax.axhline(0.0, color="#333333", ls=":", lw=1.2)
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(["Q1\n(lowest ΔQ)", "Q2", "Q3", "Q4", "Q5\n(highest ΔQ)"])
    ax.set(title="(C) Quintile Lift: True MC Advantage vs. Critic ΔQ Bin (k=1 CRN, all states)",
           xlabel="Critic ΔQ quintile", ylabel="Mean true ΔQ_MC (G_teacher − G_student)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, loc="upper left", frameon=False)

    # Panel D: Scatter at 0.50M (seed 0) of critic delta_q vs true delta_mc (k=1 CRN)
    ax = axes[1, 1]
    target_sc = 500_000 if 500_000 in by_step else steps[0]
    rec0 = by_step[target_sc][0]
    dq0 = np.asarray(rec0["raw"]["delta_q"])
    dm0 = np.asarray(rec0["raw"]["k1_crn_mc"])
    acc0 = dq0 > 0.0
    ax.scatter(dq0[~acc0], dm0[~acc0], s=14, alpha=0.45, color="#7f7f7f", label=f"Rejected (ΔQ ≤ 0, n={int((~acc0).sum())})")
    ax.scatter(dq0[acc0], dm0[acc0], s=22, alpha=0.80, color="#d62728", label=f"Accepted (ΔQ > 0, n={int(acc0.sum())})")
    ax.axvline(0.0, color="#333333", ls="--", lw=1.1)
    ax.axhline(0.0, color="#333333", ls="--", lw=1.1)
    ax.set(title=f"(D) Critic ΔQ vs. True ΔQ_MC at {target_sc/1e6:.2f}M (s0, k=1 CRN)",
           xlabel="Critic ΔQ = min Q(s, a^T) − min Q(s, μ_π)", ylabel="True ΔQ_MC (G_teacher − G_student)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)

    fig.suptitle("exp_MC_oracle: Can the Soft Q-BC Critic Distinguish Good vs. Bad Teacher Actions? (StackCube-v1, n200)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "fig_exp_MC_oracle_summary.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    # Markdown table & JSON summary
    lines = [
        "# exp_MC_oracle 數值彙整表（`StackCube-v1` sparse，`n200` 48.8% 老師，Soft Q-BC）\n",
        "## 主評估：`k=1` CRN（`M=16`，關鍵狀態 $|\\Delta Q_{\\text{MC}}| \\ge 0.5$）\n",
        "| Step | Eval SR | Decisive % | AUROC | Spearman ρ | Partial ρ (\\| dist) | Hard Prec | Hard Rec | Mean ΔQ_θ (all) | Mean ΔMC (all) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary_out: Dict = {"steps": {}}
    for st in steps:
        recs = by_step[st]
        def _ms(vals):
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            if not vals:
                return "—"
            if len(vals) == 1:
                return f"{vals[0]:.3f}"
            return f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}"
        srs = [r["meta"].get("eval_success_rate", float("nan")) for r in recs]
        d_frac = [r["protocols"]["k1_crn"]["decisive"].get("frac_total", 0.0) for r in recs]
        auroc = [r["protocols"]["k1_crn"]["decisive"].get("auroc", float("nan")) for r in recs]
        rho = [r["protocols"]["k1_crn"]["decisive"].get("spearman_dq_mc", float("nan")) for r in recs]
        prho = [r["protocols"]["k1_crn"]["decisive"].get("partial_spearman_dq_mc_given_dist", float("nan")) for r in recs]
        prec = [r["protocols"]["k1_crn"]["decisive"].get("hard_precision", float("nan")) for r in recs]
        rec_v = [r["protocols"]["k1_crn"]["decisive"].get("hard_recall", float("nan")) for r in recs]
        dq_m = [r["protocols"]["k1_crn"]["all"].get("dq_mean", float("nan")) for r in recs]
        mc_m = [r["protocols"]["k1_crn"]["all"].get("mc_mean", float("nan")) for r in recs]
        lines.append(
            f"| `{st/1e6:.2f}M` | {_ms(srs)} | {_ms(d_frac)} | {_ms(auroc)} | {_ms(rho)} | {_ms(prho)} "
            f"| {_ms(prec)} | {_ms(rec_v)} | {_ms(dq_m)} | {_ms(mc_m)} |"
        )
        summary_out["steps"][str(st)] = {
            "n_seeds": len(recs),
            "k1_crn_decisive_auroc": auroc,
            "k1_crn_decisive_spearman": rho,
            "k1_crn_decisive_partial_spearman": prho,
            "k1_crn_decisive_precision": prec,
            "k1_crn_decisive_recall": rec_v,
            "k5_crn_decisive_auroc": [r["protocols"]["k5_crn"]["decisive"].get("auroc", float("nan")) for r in recs],
            "k1_det_decisive_auroc": [r["protocols"]["k1_det"]["decisive"].get("auroc", float("nan")) for r in recs],
        }

    lines.append("\n## 輔助對照：`k=5` CRN 與 `k=1` Det（關鍵狀態 AUROC / Spearman ρ）\n")
    lines.append("| Step | `k=5` CRN AUROC | `k=5` CRN ρ | `k=5` Partial ρ | `k=1` Det AUROC | `k=1` Det ρ |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for st in steps:
        recs = by_step[st]
        def _ms2(proto, key):
            vals = [r["protocols"][proto]["decisive"].get(key, float("nan")) for r in recs]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            if not vals:
                return "—"
            return f"{vals[0]:.3f}" if len(vals) == 1 else f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}"
        lines.append(
            f"| `{st/1e6:.2f}M` | {_ms2('k5_crn', 'auroc')} | {_ms2('k5_crn', 'spearman_dq_mc')} "
            f"| {_ms2('k5_crn', 'partial_spearman_dq_mc_given_dist')} "
            f"| {_ms2('k1_det', 'auroc')} | {_ms2('k1_det', 'spearman_dq_mc')} |"
        )

    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    (out_dir / "results.json").write_text(json.dumps(summary_out, indent=2) + "\n")
    print(f"Wrote {fig_path}, results.md, results.json ({len(records)} checkpoint evaluations)")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-root", default="runs/tmp2/exp_MC_oracle/train")
    ap.add_argument("--eval-dir", default="runs/tmp2/exp_MC_oracle/eval")
    ap.add_argument("--out-dir", default="results/exp_MC_oracle")
    ap.add_argument("--teacher", default="teachers/exp5_demo_count/stackcube_n200.pt")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", default="250000,500000,1000000,2000000")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--states-per-t", type=int, default=32)
    ap.add_argument("--crn-rollouts", type=int, default=16)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args(argv)

    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir)

    if args.plot_only:
        plot_and_summarize(eval_dir, out_dir)
        return

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    steps = [int(x) for x in args.steps.split(",") if x.strip()]
    ckpt_root = Path(args.ckpt_root)
    teacher_path = Path(args.teacher)
    eval_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(0)
    env = make_stackcube_env(
        num_envs=args.num_envs,
        seed=0,
        env_id=DEFAULT_ENV_ID,
        control_mode=DEFAULT_CONTROL_MODE,
        reward_mode="sparse",
        ignore_terminations=True,
    )
    try:
        for s in seeds:
            for st in steps:
                out_f = eval_dir / f"oracle_s{s}_step{st}.json"
                if out_f.exists():
                    print(f"SKIP s{s} {st/1e6:.2f}M (already exists: {out_f})", flush=True)
                    continue
                ckpt = ckpt_root / f"soft_lqbc_n200_s{s}" / "full_ckpts" / f"ckpt_{st}.pt"
                assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
                res = evaluate_checkpoint(
                    ckpt,
                    teacher_path,
                    env,
                    states_per_t=args.states_per_t,
                    crn_rollouts=args.crn_rollouts,
                    seed=42000 + s * 1000 + st // 10000,
                )
                out_f.write_text(json.dumps(res, indent=2) + "\n")
                d1 = res["protocols"]["k1_crn"]["decisive"]
                d5 = res["protocols"]["k5_crn"]["decisive"]
                print(
                    f"DONE s{s} {st/1e6:.2f}M ({res['elapsed_seconds']:.1f}s): "
                    f"sr={res['meta'].get('eval_success_rate', 0):.3f} | "
                    f"k1_crn n_dec={d1.get('n', 0)} AUROC={d1.get('auroc', float('nan')):.3f} "
                    f"rho={d1.get('spearman_dq_mc', float('nan')):.3f} "
                    f"p_rho={d1.get('partial_spearman_dq_mc_given_dist', float('nan')):.3f} "
                    f"prec={d1.get('hard_precision', float('nan')):.3f} "
                    f"rec={d1.get('hard_recall', float('nan')):.3f} | "
                    f"k5_crn AUROC={d5.get('auroc', float('nan')):.3f}",
                    flush=True,
                )
    finally:
        env.close()

    plot_and_summarize(eval_dir, out_dir)


if __name__ == "__main__":
    main()
