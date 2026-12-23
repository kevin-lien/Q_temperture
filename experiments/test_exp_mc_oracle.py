"""CPU unit tests for exp_MC_oracle statistics and full checkpoint save/load."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from experiments.exp6_sac_lqbc import SACLQBCAgent
from experiments.maniskill_core import GPULabelBuffer
from experiments.exp_mc_oracle import (
    compute_auroc,
    load_full_ckpt,
    partial_spearman,
    spearman_corr,
    summarize_oracle_metrics,
)


def test_auroc_and_spearman_basic():
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    labels = np.array([False, False, False, True, True])
    assert math.isclose(compute_auroc(scores, labels), 1.0, abs_tol=1e-9)
    assert math.isclose(compute_auroc(-scores, labels), 0.0, abs_tol=1e-9)
    assert math.isclose(spearman_corr(scores, scores * 2.0 - 5.0), 1.0, abs_tol=1e-9)
    assert math.isclose(spearman_corr(scores, -scores), -1.0, abs_tol=1e-9)


def test_partial_spearman_removes_confounder():
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    x = -2.0 * z + 0.1 * rng.normal(size=500)
    y = -2.0 * z + 0.1 * rng.normal(size=500)
    # Strong raw correlation due to confounder z, near-zero partial correlation given z
    assert spearman_corr(x, y) > 0.9
    assert abs(partial_spearman(x, y, z)) < 0.15


def test_summarize_oracle_metrics_negative_bias_but_good_ranking():
    rng = np.random.default_rng(1)
    true_mc = rng.normal(loc=0.0, scale=2.0, size=200)
    # Negatively biased critic that still ranks well
    delta_q = 0.8 * true_mc - 2.0 + 0.2 * rng.normal(size=200)
    delta_sr = (true_mc > 0).astype(float) - 0.5
    act_dist = rng.uniform(0.1, 1.0, size=200)
    out = summarize_oracle_metrics(delta_q, true_mc, delta_sr, act_dist, temperature=0.3, decisive_thresh=0.5)
    assert out["decisive"]["auroc"] > 0.95
    assert out["decisive"]["spearman_dq_mc"] > 0.9
    assert out["all"]["dq_mean"] < -1.5
    assert len(out["all"]["lift_bins"]) == 5
    # Lift bins should be monotonically increasing
    means = [b["mc_mean"] for b in out["all"]["lift_bins"]]
    assert means[-1] > means[0]


def test_save_full_and_load_roundtrip(tmp_path: Path):
    dev = torch.device("cpu")
    labels = GPULabelBuffer(64, 12, 4, device=dev)
    agent = SACLQBCAgent(
        obs_dim=12, act_dim=4, device=dev, arm="soft_lqbc", temperature=0.3, live_labels=labels, compile_updates=False
    )
    ckpt = tmp_path / "ckpt_1000.pt"
    agent.save_full(ckpt, {"target_step": 1000, "eval_success_rate": 0.5})
    actor, critic, meta = load_full_ckpt(ckpt, dev)
    assert meta["target_step"] == 1000
    obs = torch.randn(5, 12)
    act = torch.tanh(torch.randn(5, 4))
    assert torch.allclose(agent.actor.mean_action(obs), actor.mean_action(obs))
    assert torch.allclose(agent.critic.min_q(obs, act), critic.min_q(obs, act))
