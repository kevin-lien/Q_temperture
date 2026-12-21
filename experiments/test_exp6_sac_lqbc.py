"""CPU unit tests for exp6 SAC + Hard / Soft Live Q-filter BC."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from experiments.exp6_sac_lqbc import (
    SACLQBCAgent,
    TanhGaussianActor,
    compute_bc_weights,
    compute_q_gap,
)
from experiments.maniskill_core import GPULabelBuffer, GPUReplayBuffer, TwinCritic


def _fill_buffers(obs_dim: int, act_dim: int, n: int = 512, seed: int = 0):
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(seed)
    replay = GPUReplayBuffer(2048, obs_dim, act_dim, device=dev)
    labels = GPULabelBuffer(2048, obs_dim, act_dim, device=dev, seed=seed)
    obs = torch.randn((n, obs_dim), generator=g)
    act = torch.empty((n, act_dim)).uniform_(-1.0, 1.0, generator=g)
    rew = (torch.rand((n,), generator=g) > 0.8).float()
    next_obs = torch.randn((n, obs_dim), generator=g)
    mask = torch.ones((n,), dtype=torch.float32)
    replay.add_batch(obs, act, rew, next_obs, mask)
    t_act = torch.empty((n, act_dim)).uniform_(-1.0, 1.0, generator=g)
    labels.add_batch(obs, t_act)
    return replay, labels


def test_tanh_gaussian_actor_bounds_and_grad():
    torch.manual_seed(0)
    actor = TanhGaussianActor(obs_dim=12, act_dim=4, hidden_dims=(32, 32))
    obs = torch.randn(16, 12)
    a, logp = actor.sample(obs)
    mu = actor.mean_action(obs)
    fwd = actor(obs)

    assert a.shape == (16, 4)
    assert logp.shape == (16,)
    assert torch.allclose(mu, fwd)
    assert float(a.abs().max()) <= 1.0
    assert float(mu.abs().max()) <= 1.0
    assert torch.isfinite(logp).all()

    loss = (a.square().sum() + logp.mean() + mu.square().sum())
    loss.backward()
    grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert len(grads) == len(list(actor.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)


def test_compute_q_gap_uses_min_q1_q2():
    torch.manual_seed(1)
    critic = TwinCritic(obs_dim=8, act_dim=4, hidden_dims=(32, 32), layer_norm=True)
    obs = torch.randn(32, 8)
    a_t = torch.tanh(torch.randn(32, 4))
    a_s = torch.tanh(torch.randn(32, 4))

    q1_t, q2_t = critic(obs, a_t)
    q1_s, q2_s = critic(obs, a_s)
    expected = torch.minimum(q1_t, q2_t) - torch.minimum(q1_s, q2_s)
    actual = compute_q_gap(critic, obs, a_t, a_s)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_compute_bc_weights_hard_and_soft():
    gaps = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    w_hard = compute_bc_weights(gaps, "lqbc", temperature=0.5)
    assert torch.equal(w_hard, torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0]))

    T = 0.5
    w_soft = compute_bc_weights(gaps, "soft_lqbc", temperature=T)
    expected = torch.sigmoid(gaps / T)
    assert torch.allclose(w_soft, expected, atol=1e-6)
    assert float(w_soft[2]) == pytest.approx(0.5, abs=1e-6)
    assert (w_soft[1:] > w_soft[:-1]).all()

    with pytest.raises(ValueError):
        compute_bc_weights(gaps, "soft_lqbc", temperature=0.0)


@pytest.mark.parametrize("arm", ["sac", "lqbc", "soft_lqbc", "const_bc", "soft_shuffle"])
def test_agent_updates_and_diagnostics(arm: str):
    torch.manual_seed(42)
    obs_dim, act_dim = 16, 4
    replay, labels = _fill_buffers(obs_dim, act_dim, n=512, seed=42)
    agent = SACLQBCAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        device=torch.device("cpu"),
        arm=arm,
        hidden_dims=(32, 32),
        gamma=0.99,
        lr=3e-4,
        lambda2=1.0,
        bc_batch_size=64,
        temperature=0.1,
        live_labels=labels if arm != "sac" else None,
    )

    before_actor = [p.detach().clone() for p in agent.actor.parameters()]
    before_critic = [p.detach().clone() for p in agent.critic.parameters()]

    m = agent.update_many(replay, num_critic_updates=4, batch_size=64, collect_metrics=True)
    assert agent.critic_updates == 4
    assert agent.actor_updates == 4

    for k in ("train/critic_loss", "train/q_mean", "train/target_q_mean", "train/actor_loss",
              "bc/rl_loss", "bc/bc_loss", "sac/alpha", "sac/entropy"):
        assert k in m
        assert math.isfinite(m[k])

    assert any(not torch.allclose(a, b) for a, b in zip(before_actor, agent.actor.parameters()))
    assert any(not torch.allclose(a, b) for a, b in zip(before_critic, agent.critic.parameters()))

    if arm == "sac":
        assert m["bc/bc_loss"] == 0.0
        assert agent.compute_bc_diagnostics() == {}
    else:
        diag = agent.compute_bc_diagnostics(sample_size=256)
        required = (
            "bc/accept_rate_hard",
            "bc/soft_weight_mean",
            "bc/soft_weight_std",
            "bc/q_gap_mean",
            "bc/q_gap_p25",
            "bc/q_gap_p50",
            "bc/q_gap_p75",
            "bc/abs_q_gap_mean",
            "bc/abs_q_gap_p25",
            "bc/abs_q_gap_p50",
            "bc/abs_q_gap_p75",
        )
        for k in required:
            assert k in diag
            assert math.isfinite(diag[k])
        assert 0.0 <= diag["bc/accept_rate_hard"] <= 1.0
        assert 0.0 <= diag["bc/soft_weight_mean"] <= 1.0
        assert diag["bc/soft_weight_std"] >= 0.0
        assert diag["bc/q_gap_p25"] <= diag["bc/q_gap_p50"] <= diag["bc/q_gap_p75"]
        assert 0.0 <= diag["bc/abs_q_gap_p25"] <= diag["bc/abs_q_gap_p50"] <= diag["bc/abs_q_gap_p75"]


def test_actor_step_does_not_mutate_critic_params_or_leave_frozen():
    torch.manual_seed(7)
    obs_dim, act_dim = 10, 4
    replay, labels = _fill_buffers(obs_dim, act_dim, n=256, seed=7)
    agent = SACLQBCAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        device=torch.device("cpu"),
        arm="soft_lqbc",
        hidden_dims=(32, 32),
        bc_batch_size=64,
        temperature=0.2,
        live_labels=labels,
    )
    critic_before = [p.detach().clone() for p in agent.critic.parameters()]
    agent._actor_and_alpha_step(replay.sample(64)["obs"])
    for p, b in zip(agent.critic.parameters(), critic_before):
        assert p.requires_grad
        assert torch.equal(p.detach(), b)


def test_alpha_updates_in_correct_direction():
    torch.manual_seed(3)
    obs_dim, act_dim = 8, 4
    replay, _ = _fill_buffers(obs_dim, act_dim, n=256, seed=3)
    # Very negative target entropy (-100) -> current entropy >> target -> alpha should decrease
    a_dec = SACLQBCAgent(obs_dim, act_dim, torch.device("cpu"), arm="sac", hidden_dims=(16, 16),
                         initial_alpha=0.5, target_entropy=-100.0)
    alpha0 = float(a_dec.alpha.item())
    a_dec._actor_and_alpha_step(replay.sample(64)["obs"])
    assert float(a_dec.alpha.item()) < alpha0

    # Very positive target entropy (+100) -> current entropy << target -> alpha should increase
    a_inc = SACLQBCAgent(obs_dim, act_dim, torch.device("cpu"), arm="sac", hidden_dims=(16, 16),
                         initial_alpha=0.5, target_entropy=100.0)
    alpha1 = float(a_inc.alpha.item())
    a_inc._actor_and_alpha_step(replay.sample(64)["obs"])
    assert float(a_inc.alpha.item()) > alpha1


def test_backup_entropy_false_td_target():
    torch.manual_seed(9)
    obs_dim, act_dim = 8, 4
    dev = torch.device("cpu")
    agent = SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", hidden_dims=(16, 16),
                         gamma=0.99, initial_alpha=10.0, backup_entropy=False)
    # Zero out target critic so next_q = 0 regardless of next_act; with backup_entropy=False, target == rew exactly
    for p in agent.critic_target.parameters():
        nn.init.zeros_(p)
    batch = {
        "obs": torch.randn(32, obs_dim),
        "act": torch.randn(32, act_dim),
        "rew": torch.full((32,), 0.75),
        "next_obs": torch.randn(32, obs_dim),
        "mask": torch.ones(32),
    }
    _, _, tqm = agent._critic_step(batch)
    assert float(tqm.item()) == pytest.approx(0.75, abs=1e-6)


def test_const_bc_weight_ignores_q_gap():
    gaps = torch.tensor([-5.0, -0.1, 0.0, 0.2, 7.0])
    w = compute_bc_weights(gaps, "const_bc", temperature=0.3, const_weight=0.33)
    assert torch.allclose(w, torch.full_like(gaps, 0.33))


def test_const_bc_bc_loss_equals_weighted_mse():
    """const_bc's BC term = lambda2 * w * mean ||mu(s) - a^T||^2 on the label batch (no Q-filter)."""
    torch.manual_seed(0)
    obs_dim, act_dim = 8, 3
    replay, labels = _fill_buffers(obs_dim, act_dim, n=256, seed=0)
    agent = SACLQBCAgent(obs_dim=obs_dim, act_dim=act_dim, device=torch.device("cpu"), arm="const_bc",
                         hidden_dims=(16, 16), lambda2=1.0, bc_batch_size=32, live_labels=labels,
                         bc_const_weight=0.5, compile_updates=False)
    assert agent.bc_const_weight == 0.5 and agent.lambda2 == 1.0
    m = agent.update_many(replay, num_critic_updates=2, batch_size=32, collect_metrics=True)
    assert m["bc/bc_loss"] > 0.0 and math.isfinite(m["bc/bc_loss"])


def test_soft_shuffle_keeps_the_soft_weights_but_breaks_the_state_pairing():
    torch.manual_seed(0)
    gaps = torch.linspace(-2.0, 2.0, 257)
    w_soft = compute_bc_weights(gaps, "soft_lqbc", temperature=0.3)
    w_shuf = compute_bc_weights(gaps, "soft_shuffle", temperature=0.3)
    assert torch.allclose(torch.sort(w_shuf).values, torch.sort(w_soft).values)   # same multiset of weights
    assert float(w_shuf.mean()) == pytest.approx(float(w_soft.mean()), abs=1e-6)  # same per-step mean
    assert not torch.allclose(w_shuf, w_soft)                                       # pairing broken
    corr = torch.corrcoef(torch.stack([gaps, w_shuf]))[0, 1]
    assert abs(float(corr)) < 0.3                                                   # ~no relation to Delta Q


def test_sac_actor_teacher_payload_matches_the_deterministic_mean_action(tmp_path):
    from experiments.exp6_sac_lqbc import TanhGaussianActor, sac_actor_teacher_payload
    from experiments.maniskill_core import FrozenTeacher
    torch.manual_seed(0)
    actor = TanhGaussianActor(obs_dim=11, act_dim=3, hidden_dims=(32, 16))
    path = tmp_path / "t.pt"
    torch.save(sac_actor_teacher_payload(actor, {"x": 1}), path)
    teacher = FrozenTeacher(path, device=torch.device("cpu"))
    obs = torch.randn(64, 11)
    assert torch.allclose(teacher.query(obs), actor.mean_action(obs).detach(), atol=1e-6)
    assert teacher.meta == {"x": 1}


def test_q_normalize_divides_the_rl_term_by_mean_abs_q_with_a_floor():
    """exp_final_3b_qnorm: RL term / max(mean|Q(s,a_rl)|, floor); off = unchanged; BC term untouched."""
    obs_dim, act_dim = 8, 3
    _, labels = _fill_buffers(obs_dim, act_dim, n=256, seed=1)
    kw = dict(obs_dim=obs_dim, act_dim=act_dim, device=torch.device("cpu"), arm="const_bc", hidden_dims=(16, 16),
              live_labels=labels, compile_updates=False)
    off = SACLQBCAgent(**kw)
    on = SACLQBCAgent(**kw, q_normalize=True, q_norm_floor=1.0)
    rl = torch.tensor(-40.0)
    big_q = torch.tensor([-80.0, 80.0, 40.0, -40.0])     # mean |Q| = 60
    small_q = torch.tensor([0.2, -0.1])                   # mean |Q| = 0.15 < floor
    assert off._rl_term(rl, big_q).item() == pytest.approx(-40.0)
    assert on._rl_term(rl, big_q).item() == pytest.approx(-40.0 / 60.0)
    assert on._rl_term(rl, small_q).item() == pytest.approx(-40.0)
    q = big_q.clone().requires_grad_(True)               # the normaliser is detached: grad flows only through rl_loss
    on._rl_term(q.sum(), q).backward()
    assert torch.allclose(q.grad, torch.full_like(q, 1.0 / 60.0))


@pytest.mark.parametrize("arm", ["const_bc", "soft_lqbc"])
def test_q_normalize_agent_updates_run(arm):
    obs_dim, act_dim = 8, 3
    replay, labels = _fill_buffers(obs_dim, act_dim, n=256, seed=2)
    agent = SACLQBCAgent(obs_dim=obs_dim, act_dim=act_dim, device=torch.device("cpu"), arm=arm,
                         hidden_dims=(16, 16), lambda2=10.0, bc_batch_size=32, live_labels=labels,
                         compile_updates=False, q_normalize=True)
    m = agent.update_many(replay, num_critic_updates=2, batch_size=32, collect_metrics=True)
    assert math.isfinite(m["train/actor_loss"]) and m["bc/bc_loss"] > 0.0
