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


# ------------------------------------------------------------------ EXP_J1 (roll_soft / qhand)
class _LinCritic(nn.Module):
    """Q_i(s, a) = c_i * sum(a): lets a test fix the sign and size of the per-critic gaps."""

    def __init__(self, c1: float, c2: float) -> None:
        super().__init__()
        self.c1, self.c2 = c1, c2

    def forward(self, obs, act):
        s = act.sum(-1)
        return self.c1 * s, self.c2 * s

    def min_q(self, obs, act):
        q1, q2 = self(obs, act)
        return torch.minimum(q1, q2)


def _qh_episode(qh, critic, n, act_dim, allow=True):
    obs = torch.zeros(n, 3)
    t_act, mu = torch.ones(n, act_dim), -torch.ones(n, act_dim)
    uses = []
    for _ in range(qh.horizon):
        a, use = qh.choose(critic, obs, mu.clone(), t_act, mu, allow=allow)
        assert torch.equal(a[use], t_act[use]) and torch.equal(a[~use], mu[~use])
        uses.append(use.clone())
    return torch.stack(uses)            # [H, n]


def test_qhand_keeps_teacher_while_critics_unsure_and_before_allow():
    from experiments.exp_001_sac_baselines import QHandover
    n, H = 64, 10
    qh = QHandover(n, H, torch.device("cpu"), seed=0, student_frac=0.25, eps=0.05, patience=2)
    so = qh.student_only.clone()
    uses = _qh_episode(qh, _LinCritic(0.0, 0.0), n, 4)          # gap 0: not sure -> no handover
    assert torch.equal(uses, (~so).unsqueeze(0).expand(H, n))
    qh.end_episodes()
    m = qh.metrics()
    assert m["qhand/handover_step_mean"] == H and m["qhand/never_handed_fraction"] == 1.0
    uses = _qh_episode(qh, _LinCritic(-1.0, -1.0), n, 4, allow=False)   # warm-up: never hands over
    assert torch.equal(uses, (~qh.student_only).unsqueeze(0).expand(H, n))


def test_qhand_hands_over_after_patience_only_when_both_critics_agree_and_never_back():
    from experiments.exp_001_sac_baselines import QHandover
    n, H = 32, 8
    qh = QHandover(n, H, torch.device("cpu"), seed=1, student_frac=0.0, eps=0.05, patience=2)
    uses = _qh_episode(qh, _LinCritic(-1.0, -1.0), n, 4)        # both gaps -8: student better
    assert uses[0].all() and not uses[1].any() and not uses[2:].any()   # step 0 teacher, hands over at step 1
    qh.end_episodes()
    assert qh.metrics()["qhand/handover_step_mean"] == 1.0
    uses = _qh_episode(qh, _LinCritic(-1.0, 1.0), n, 4)         # critics disagree (gap -8 vs +8): teacher keeps it
    assert uses.all()
    qh.end_episodes()
    # handed over lanes never return to the teacher, even if the critics flip
    qh2 = QHandover(n, H, torch.device("cpu"), seed=2, student_frac=0.0, eps=0.05, patience=1)
    obs, t_act, mu = torch.zeros(n, 3), torch.ones(n, 4), -torch.ones(n, 4)
    _, u0 = qh2.choose(_LinCritic(-1.0, -1.0), obs, mu, t_act, mu, allow=True)
    assert not u0.any()
    for _ in range(H - 1):
        _, u = qh2.choose(_LinCritic(1.0, 1.0), obs, mu, t_act, mu, allow=True)
        assert not u.any()
    qh2.end_episodes()
    assert qh2.metrics()["exec/teacher_fraction_total"] == 0.0


def test_soft_lcb_gap_is_min_of_per_critic_gaps_and_agent_trains():
    from experiments.exp6_sac_lqbc import compute_arm_q_gap, compute_bc_weights, compute_q_gap
    from experiments.maniskill_core import GPULabelBuffer, TwinCritic
    torch.manual_seed(3)
    obs_dim, act_dim = 12, 4
    critic = TwinCritic(obs_dim, act_dim, (16, 16), layer_norm=True)
    obs, at, mu = torch.randn(50, obs_dim), torch.rand(50, act_dim) * 2 - 1, torch.rand(50, act_dim) * 2 - 1
    q1t, q2t = critic(obs, at)
    q1s, q2s = critic(obs, mu)
    lcb = compute_arm_q_gap(critic, obs, at, mu, "soft_lcb")
    assert torch.allclose(lcb, torch.minimum(q1t - q1s, q2t - q2s))
    assert torch.allclose(compute_arm_q_gap(critic, obs, at, mu, "soft_lqbc"), compute_q_gap(critic, obs, at, mu))
    assert torch.allclose(compute_bc_weights(lcb, "soft_lcb", 0.3), torch.sigmoid(lcb / 0.3))
    dev = torch.device("cpu")
    labels = GPULabelBuffer(1024, obs_dim, act_dim, device=dev, seed=0)
    labels.add_batch(torch.randn(300, obs_dim), torch.rand(300, act_dim) * 2 - 1)
    agent = SACLQBCAgent(obs_dim, act_dim, dev, arm="soft_lcb", hidden_dims=(16, 16), temperature=0.3,
                         live_labels=labels, compile_updates=False)
    m = agent.update_many(_fill_replay(obs_dim, act_dim), 4, 64, collect_metrics=True)
    d = agent.compute_bc_diagnostics(256)
    assert m["bc/bc_loss"] > 0.0 and all(math.isfinite(v) for v in {**m, **d}.values())


# ------------------------------------------------------------------ exp_ibrl (ibrl_soft: soft selector + IBRL bootstrap)
def _manual_boot_target(agent: SACLQBCAgent, teacher, batch):
    """rew + gamma * mask * Q'(s', a*) where a* is the teacher's action when its target-Q beats the student's."""
    with torch.no_grad():
        no = batch["next_obs"]
        q_t = agent.critic_target.min_q(no, teacher.actor(no).clamp(-1.0, 1.0))
        return q_t


def test_ibrl_soft_selector_and_bootstrap_with_sac_agent():
    torch.manual_seed(3)
    dev = torch.device("cpu")
    obs_dim, act_dim, num_envs = 12, 4, 20
    teacher = _DummyFrozenTeacher(obs_dim, act_dim, dev)

    # hard rule: the target must equal rew + gamma * mask * max(Q'_teacher, Q'_student) for every row
    agent = SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", hidden_dims=(16, 16), compile_updates=False,
                         boot_teacher=teacher.actor, boot_rule="hard")
    replay = _fill_replay(obs_dim, act_dim)
    batch = replay.sample(64)
    torch.manual_seed(11)
    with torch.no_grad():
        next_act, _ = agent.actor.sample(batch["next_obs"])
        q_l = agent.critic_target.min_q(batch["next_obs"], next_act)
    q_t = _manual_boot_target(agent, teacher, batch)
    expected = batch["rew"] + batch["mask"] * agent.gamma * torch.maximum(q_t, q_l)
    torch.manual_seed(11)                      # same actor sample as above
    _, _, tqm = agent._critic_step(batch)
    assert tqm.item() == pytest.approx(expected.mean().item(), abs=1e-5)
    frac = agent._last_boot_frac.item()
    assert frac == pytest.approx((q_t > q_l).float().mean().item())
    m = agent.boot_metrics()
    assert m["exec/teacher_boot_queries"] == 64 and 0.0 <= m["exec/boot_teacher_fraction_total"] <= 1.0

    # soft rule: a huge teacher advantage -> always the teacher's Q; a huge deficit -> never
    soft = SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", hidden_dims=(16, 16), compile_updates=False,
                        boot_teacher=teacher.actor, boot_rule="soft", boot_temperature=0.2)
    q_l = torch.zeros(64)
    with torch.no_grad():
        q_t = soft.critic_target.min_q(batch["next_obs"], teacher.actor(batch["next_obs"]).clamp(-1.0, 1.0))
    out, frac = soft._bootstrap_q(batch["next_obs"], q_t - 100.0)
    assert frac.item() == pytest.approx(1.0) and torch.allclose(out, q_t)
    out, frac = soft._bootstrap_q(batch["next_obs"], q_t + 100.0)
    assert frac.item() == pytest.approx(0.0) and torch.allclose(out, q_t + 100.0)

    # full update loop with metrics, then the soft execution selector on top of the same critic
    soft.update_many(replay, 4, 64, collect_metrics=True)
    assert "exec/boot_teacher_fraction" in soft.last_metrics
    assert math.isfinite(soft.last_metrics["train/critic_loss"])
    sel = ActionSelector(mode="soft", teacher=teacher, seed=0, temperature=0.2, label="ibrl_soft",
                         device=dev, num_envs=num_envs)
    obs = torch.randn(num_envs, obs_dim)
    for _ in range(3):
        a_exec = sel.choose(soft.critic, obs, soft.act(obs))
        assert a_exec.shape == (num_envs, act_dim)
    sm = sel.metrics()
    assert 0.0 <= sm["exec/teacher_fraction_total"] <= 1.0 and sm["exec/teacher_queries"] == 3 * num_envs
    assert "exec/q_gap_mean" in sm

    # no bootstrap by default: plain SAC target, no boot metrics
    plain = SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", hidden_dims=(16, 16), compile_updates=False)
    plain.update_many(replay, 2, 64, collect_metrics=True)
    assert plain.boot_metrics() == {} and "exec/boot_teacher_fraction" not in plain.last_metrics
    with pytest.raises(ValueError):
        SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", hidden_dims=(16, 16), compile_updates=False, boot_rule="soft")


def test_ibrl_soft_arm_is_registered():
    from experiments.exp_001_sac_baselines import ARMS
    assert "ibrl_soft" in ARMS
