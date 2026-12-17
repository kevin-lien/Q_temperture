"""CPU unit tests for exp_001 SAC-backbone baselines (E1, JSRL, TGRL)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from experiments.exp_001_sac_baselines import TGRLAgent
from experiments.exp6_sac_lqbc import SACLQBCAgent
from experiments.maniskill_core import ActionSelector, Actor, GPUReplayBuffer


class _DummyFrozenTeacher:
    def __init__(self, obs_dim: int, act_dim: int, dev: torch.device) -> None:
        self.path = "dummy_teacher.pt"
        self.meta = {"env_id": "StackCube-v1"}
        self.actor = Actor(obs_dim, act_dim, hidden_dims=(16, 16), action_high=1.0).to(dev)
        self.actor.eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)
        self.queries = 0

    @torch.no_grad()
    def query(self, obs: torch.Tensor) -> torch.Tensor:
        self.queries += int(obs.shape[0])
        return self.actor(obs).clamp(-1.0, 1.0)


def _fill_replay(obs_dim: int, act_dim: int, n: int = 512, seed: int = 0) -> GPUReplayBuffer:
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(seed)
    replay = GPUReplayBuffer(2048, obs_dim, act_dim, device=dev)
    obs = torch.randn((n, obs_dim), generator=g)
    act = torch.empty((n, act_dim)).uniform_(-1.0, 1.0, generator=g)
    rew = (torch.rand((n,), generator=g) > 0.85).float()
    next_obs = torch.randn((n, obs_dim), generator=g)
    mask = torch.ones((n,), dtype=torch.float32)
    replay.add_batch(obs, act, rew, next_obs, mask)
    return replay


def test_tgrl_agent_updates_and_metrics():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    obs_dim, act_dim = 16, 4
    teacher = _DummyFrozenTeacher(obs_dim, act_dim, dev)
    replay = _fill_replay(obs_dim, act_dim, n=512, seed=0)

    agent = TGRLAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        device=dev,
        teacher_actor=teacher.actor,
        hidden_dims=(32, 32),
        gamma=0.99,
        lr=3e-4,
        initial_alpha=0.05,
        log_std_max=-1.6,
        log_std_init=-2.0,
        teacher_coef_init=1.0,
        compile_updates=False,
    )

    before_actor = [p.detach().clone() for p in agent.actor.parameters()]
    before_aux = [p.detach().clone() for p in agent.actor_aux.parameters()]
    before_c = [p.detach().clone() for p in agent.critic.parameters()]
    before_cbc = [p.detach().clone() for p in agent.critic_bc.parameters()]
    before_t = [p.detach().clone() for p in teacher.actor.parameters()]

    m = agent.update_many(replay, num_critic_updates=4, batch_size=64, collect_metrics=True)
    assert agent.critic_updates == 4
    assert agent.actor_updates == 4

    for k in (
        "train/critic_loss",
        "tgrl/critic_bc_loss",
        "train/q_mean",
        "train/target_q_mean",
        "train/actor_loss",
        "bc/rl_loss",
        "tgrl/bc_mse",
        "tgrl/q_bc_mean",
        "tgrl/teacher_coef",
        "sac/alpha",
        "sac/entropy",
    ):
        assert k in m and math.isfinite(m[k]), f"bad metric {k}"

    assert any(not torch.allclose(a, b) for a, b in zip(before_actor, agent.actor.parameters()))
    assert any(not torch.allclose(a, b) for a, b in zip(before_aux, agent.actor_aux.parameters()))
    assert any(not torch.allclose(a, b) for a, b in zip(before_c, agent.critic.parameters()))
    assert any(not torch.allclose(a, b) for a, b in zip(before_cbc, agent.critic_bc.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(before_t, teacher.actor.parameters()))


def test_tgrl_critic_bc_bootstraps_from_bc_target_not_reward_target():
    """Verify CleanRL bug is fixed: reward critic target does NOT leak into critic_bc loss."""
    torch.manual_seed(1)
    dev = torch.device("cpu")
    obs_dim, act_dim = 8, 4
    teacher = _DummyFrozenTeacher(obs_dim, act_dim, dev)
    agent = TGRLAgent(obs_dim, act_dim, dev, teacher.actor, hidden_dims=(16, 16), compile_updates=False)

    # Set reward target critic to huge constant (+1000) and bc target critic to 0.
    for p in agent.critic_target.parameters():
        nn.init.zeros_(p)
    agent.critic_target.q1_net[-1].bias.data.fill_(1000.0)
    agent.critic_target.q2_net[-1].bias.data.fill_(1000.0)
    for p in agent.critic_bc_target.parameters():
        nn.init.zeros_(p)

    obs = torch.randn(32, obs_dim)
    act = torch.tanh(torch.randn(32, act_dim))
    rew = torch.zeros(32)
    next_obs = torch.randn(32, obs_dim)
    mask = torch.ones(32)
    _, cl_bc, _, tqm, *_ = agent._one_step(obs, act, rew, next_obs, mask)
    # Reward target should be ~990; bc critic loss should be O(1), NOT O(10^6)!
    assert float(tqm.item()) > 900.0
    assert float(cl_bc.item()) < 50.0


def test_tgrl_teacher_coef_sparse_reward_hold_and_bounds():
    dev = torch.device("cpu")
    teacher = _DummyFrozenTeacher(8, 4, dev)
    agent = TGRLAgent(
        8, 4, dev, teacher.actor, hidden_dims=(16, 16),
        teacher_coef_init=1.0, teacher_coef_step=0.25, teacher_coef_max=1.5, compile_updates=False,
    )
    # Sparse-reward zero-return hold: must NOT decay!
    assert agent.update_teacher_coef(0.0, 0.0) == pytest.approx(1.0)
    assert agent.update_teacher_coef(0.0, 0.0) == pytest.approx(1.0)

    # Main outperforms aux -> increases up to max cap
    assert agent.update_teacher_coef(0.5, 0.1) == pytest.approx(1.25)
    assert agent.update_teacher_coef(0.5, 0.1) == pytest.approx(1.5)
    assert agent.update_teacher_coef(0.5, 0.1) == pytest.approx(1.5)

    # Aux matches or beats main -> decreases down to 0.0
    for expected in (1.25, 1.0, 0.75, 0.5, 0.25, 0.0, 0.0):
        assert agent.update_teacher_coef(0.5, 0.5) == pytest.approx(expected)


def test_e1_and_jsrl_selectors_with_sac_agent():
    torch.manual_seed(2)
    dev = torch.device("cpu")
    obs_dim, act_dim, num_envs, horizon = 12, 4, 20, 10
    teacher = _DummyFrozenTeacher(obs_dim, act_dim, dev)
    agent = SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", hidden_dims=(16, 16), compile_updates=False)

    # E1 selector
    e1 = ActionSelector(mode="ema", teacher=teacher, seed=0, num_envs=num_envs, probe_every=5, ema_alpha=0.02, p0=0.6, device=dev)
    obs = torch.randn(num_envs, obs_dim)
    a_exec = e1.choose(agent.critic, obs, agent.act(obs))
    assert a_exec.shape == (num_envs, act_dim)
    assert e1.p == pytest.approx(0.6)
    e1.end_round(torch.ones(num_envs))
    assert e1.p < 0.6

    # JSRL-Curriculum selector
    jsrl = ActionSelector(
        mode="jsrl_curriculum", teacher=teacher, seed=0, num_envs=num_envs, device=dev,
        jsrl=dict(horizon=horizon, max_horizon=horizon, horizon_step=2, window=20, tolerance=0.1),
    )
    for _ in range(horizon):
        a_j = jsrl.choose(agent.critic, obs, agent.act(obs))
        assert a_j.shape == (num_envs, act_dim)
    jsrl.jsrl.end_episodes(np.ones(num_envs))
    assert jsrl.jsrl.current == horizon  # first window sets best
    for _ in range(horizon):
        jsrl.choose(agent.critic, obs, agent.act(obs))
    jsrl.jsrl.end_episodes(np.ones(num_envs))
    assert jsrl.jsrl.current == horizon - 2  # decrements by horizon_step
