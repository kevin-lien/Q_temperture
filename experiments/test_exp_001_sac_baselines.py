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


# ------------------------------------------------------------------ Soft IBRL (ibrl_soft)
class _FakeSyncVectorEnv:
    """Minimal synchronous fixed-horizon vector env for black-box CPU tests of eval and main()."""

    def __init__(self, num_envs: int, obs_dim: int, act_dim: int, horizon: int = 4, seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self._max_episode_steps = int(horizon)
        self.single_action_space = type("Space", (), {"shape": (self.act_dim,)})()
        self.step_count = 0
        self.total_steps = 0
        self.rng = torch.Generator().manual_seed(seed)
        self.ep_return = torch.zeros(self.num_envs, dtype=torch.float32)
        self.ep_success_once = torch.zeros(self.num_envs, dtype=torch.bool)
        self.closed = False

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng.manual_seed(int(seed))
        self.step_count = 0
        self.ep_return.zero_()
        self.ep_success_once.zero_()
        obs = torch.randn((self.num_envs, self.obs_dim), generator=self.rng)
        return obs, {}

    def step(self, actions: torch.Tensor):
        self.step_count += 1
        self.total_steps += self.num_envs
        # Action dim 0 > 0 succeeds, <= 0 fails.
        succ = actions[:, 0] > 0.0
        rew = succ.float()
        self.ep_return += rew
        self.ep_success_once |= succ

        next_obs = torch.randn((self.num_envs, self.obs_dim), generator=self.rng)
        term = torch.zeros(self.num_envs, dtype=torch.bool)
        trunc = torch.full((self.num_envs,), self.step_count >= self._max_episode_steps, dtype=torch.bool)
        infos = {}
        if self.step_count >= self._max_episode_steps:
            reset_obs = torch.randn((self.num_envs, self.obs_dim), generator=self.rng)
            infos["final_observation"] = next_obs.clone()
            infos["final_info"] = {
                "episode": {
                    "success_at_end": succ.float().clone(),
                    "success_once": self.ep_success_once.float().clone(),
                    "return": self.ep_return.clone(),
                }
            }
            next_obs = reset_obs
            self.step_count = 0
            self.ep_return.zero_()
            self.ep_success_once.zero_()
        return next_obs, rew, term, trunc, infos

    def close(self) -> None:
        self.closed = True


class _BiasGapCritic(nn.Module):
    """Twin critic returning Q(s, a) = scale * a[..., 0] for deterministic gap tests."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = float(scale)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        q = self.scale * act[..., 0]
        return q, q

    def min_q(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.scale * act[..., 0]


def test_ibrl_soft_arm_registered_and_cli_roundtrip(tmp_path, monkeypatch):
    import json
    import sys
    import types
    import experiments.exp_001_sac_baselines as exp001
    from experiments.maniskill_core import Actor, save_teacher_checkpoint

    assert "ibrl_soft" in exp001.ARMS

    obs_dim, act_dim = 8, 4
    t_actor = Actor(obs_dim, act_dim, hidden_dims=(16, 16), action_high=1.0)
    with torch.no_grad():
        for p in t_actor.parameters():
            p.zero_()
        t_actor.net[-1].bias.fill_(5.0)  # tanh(5) ~ +1.0
    t_path = tmp_path / "teacher.pt"
    save_teacher_checkpoint(t_path, t_actor, {"env_id": "StackCube-v1"})

    fake_wandb = types.SimpleNamespace(
        init=lambda **kw: types.SimpleNamespace(url="local://test", id="fake_id", finish=lambda: None),
        log=lambda *a, **kw: None,
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    created_agents = []
    created_selectors = []
    learner_acts = []
    act_calls = []
    orig_agent_cls = exp001.SACLQBCAgent
    orig_sel_cls = exp001.ActionSelector

    class _SpyAgent(orig_agent_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_agents.append(self)

        def act(self, obs, deterministic=False):
            act_calls.append(deterministic)
            return super().act(obs, deterministic=deterministic)

    class _SpySelector(orig_sel_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created_selectors.append(self)

        def choose(self, critic, obs, learner_actions):
            learner_acts.append(learner_actions.detach().clone())
            return super().choose(critic, obs, learner_actions)

    monkeypatch.setattr(exp001, "SACLQBCAgent", _SpyAgent)
    monkeypatch.setattr(exp001, "ActionSelector", _SpySelector)

    for temp in (0.3, 10.0):
        out_dir = tmp_path / f"run_T{temp}"
        created_agents.clear()
        created_selectors.clear()
        learner_acts.clear()
        act_calls.clear()

        envs = [
            _FakeSyncVectorEnv(4, obs_dim, act_dim, horizon=4, seed=10),
            _FakeSyncVectorEnv(4, obs_dim, act_dim, horizon=4, seed=20),
        ]
        monkeypatch.setattr(exp001, "make_stackcube_env", lambda **kw: envs.pop(0))

        exp001.main([
            "--arm", "ibrl_soft",
            "--teacher", str(t_path),
            "--teacher-tag", "n75",
            "--temperature", str(temp),
            "--seed", "0",
            "--out-dir", str(out_dir),
            "--max-steps", "24",
            "--num-envs", "4",
            "--eval-envs", "4",
            "--eval-episodes", "4",
            "--eval-every", "12",
            "--learning-starts", "8",
            "--batch-size", "4",
            "--hidden-dim", "16",
            "--utd", "0.5",
        ])

        assert len(created_agents) == 1
        assert len(created_selectors) == 1
        assert created_agents[0].bootstrap_rule == "soft"
        assert created_agents[0].boot_temperature == pytest.approx(temp)
        assert created_selectors[0].mode == "soft"
        assert created_selectors[0].temperature == pytest.approx(temp)
        # 24 steps / 4 envs = 6 iterations; 2 warmup (<8), 4 policy (>=8) using deterministic=False
        assert len(learner_acts) == 6
        assert act_calls == [False, False, False, False]

        run_json = json.loads((out_dir / "run.json").read_text())
        assert run_json["status"] == "completed"
        assert run_json["arm"] == "ibrl_soft"
        assert run_json["temperature"] == pytest.approx(temp)
        assert run_json["train_env_steps"] == 24
        assert run_json["teacher_boot_queries"] > 0
        assert run_json["teacher_queries_total"] > 0

        rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
        assert len(rows) >= 2
        for row in rows:
            assert "eval/success_rate" in row and math.isfinite(row["eval/success_rate"])
            assert "eval_deployed/success_rate" in row and math.isfinite(row["eval_deployed/success_rate"])
            assert "eval_deployed/teacher_fraction" in row and 0.0 <= row["eval_deployed/teacher_fraction"] <= 1.0
            assert "exec/boot_teacher_fraction" in row and 0.0 <= row["exec/boot_teacher_fraction"] <= 1.0
            assert "exec/teacher_boot_queries" in row and row["exec/teacher_boot_queries"] > 0
            assert "exec/teacher_fraction" in row and 0.0 <= row["exec/teacher_fraction"] <= 1.0
            assert math.isfinite(row["train/q_mean"])
            assert math.isfinite(row["sac/alpha"])
            assert math.isfinite(row["perf/avg_sps"])
        assert (out_dir / "final_actor.pt").exists()


def test_sac_lqbc_soft_bootstrap_td_target_and_boot_metrics():
    from experiments.maniskill_core import Actor

    dev = torch.device("cpu")
    obs_dim, act_dim = 8, 4
    teacher = Actor(obs_dim, act_dim, hidden_dims=(16, 16), action_high=1.0).to(dev)
    with pytest.raises(ValueError, match="boot_teacher"):
        SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", bootstrap_rule="soft", compile_updates=False)
    with pytest.raises(ValueError, match="boot_temperature"):
        SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", bootstrap_rule="soft",
                     boot_teacher=teacher, boot_temperature=0.0, compile_updates=False)
    with pytest.raises(ValueError, match="boot_rule"):
        SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", bootstrap_rule="bogus",
                     boot_teacher=teacher, compile_updates=False)

    torch.manual_seed(11)
    agent = SACLQBCAgent(
        obs_dim, act_dim, dev, arm="sac", hidden_dims=(16, 16),
        gamma=0.99, initial_alpha=10.0, backup_entropy=False,
        bootstrap_rule="soft", boot_teacher=teacher, boot_temperature=0.05,
        compile_updates=False,
    )
    assert agent.boot_metrics(reset=True) == {
        "exec/boot_teacher_fraction": 0.0,
        "exec/boot_teacher_fraction_total": 0.0,
        "exec/teacher_boot_queries": 0.0,
    }

    # Linear target critic: Q(s, a) = 10.0 * a[..., 0].
    agent.critic_target = _BiasGapCritic(scale=10.0)
    with torch.no_grad():
        for p in teacher.parameters():
            p.zero_()
        teacher.net[-1].bias.fill_(10.0)  # a'_T ~ +1 -> Q'_T = +10.0

        for p in agent.actor.parameters():
            p.zero_()
        agent.actor.mean_head.bias.fill_(-10.0)  # a'_L ~ -1 -> Q'_L = -10.0
        agent.actor.log_std_head.bias.fill_(-5.0)

    batch = {
        "obs": torch.randn(32, obs_dim),
        "act": torch.zeros(32, act_dim),
        "rew": torch.full((32,), 0.5),
        "next_obs": torch.randn(32, obs_dim),
        "mask": torch.ones(32),
    }
    # Case 1: q'_T (+10) >> q'_L (-10) with boot_temperature=0.05 -> prob ~ 1 -> y = 0.5 + 0.99 * 10
    # (backup_entropy=False so initial_alpha=10.0 does NOT affect target).
    agent.tau = 0.0  # freeze critic_target during unit check
    _, _, tqm = agent._critic_step(batch)
    assert float(tqm.item()) == pytest.approx(0.5 + 0.99 * 10.0, abs=1e-2)
    bm = agent.boot_metrics(reset=True)
    assert bm["exec/boot_teacher_fraction"] == pytest.approx(1.0)
    assert bm["exec/teacher_boot_queries"] == pytest.approx(32.0)
    # Immediately after reset=True with no new steps, windowed fraction is 0.0 while cumulative queries persist.
    bm_after = agent.boot_metrics(reset=False)
    assert bm_after["exec/boot_teacher_fraction"] == pytest.approx(0.0)
    assert bm_after["exec/teacher_boot_queries"] == pytest.approx(32.0)

    # Case 2: Flip teacher (-1) and student (+1): q'_T (-10) << q'_L (+10) -> prob ~ 0 -> y = 0.5 + 0.99 * 10 (student)
    with torch.no_grad():
        teacher.net[-1].bias.fill_(-10.0)
        agent.actor.mean_head.bias.fill_(10.0)
    _, _, tqm2 = agent._critic_step(batch)
    assert float(tqm2.item()) == pytest.approx(0.5 + 0.99 * 10.0, abs=1e-2)
    bm2 = agent.boot_metrics(reset=True)
    assert bm2["exec/boot_teacher_fraction"] == pytest.approx(0.0)
    assert bm2["exec/teacher_boot_queries"] == pytest.approx(64.0)

    # Case 3: Verify stochastic next action a'_L is sampled (targets vary when student has high std and wins).
    with torch.no_grad():
        agent.actor.mean_head.bias.fill_(0.0)
        agent.actor.log_std_head.bias.fill_(0.0)
        agent.actor.log_std_max = 0.0
        teacher.net[-1].bias.fill_(-10.0)  # teacher Q = -10, student Q ~ 0 -> student wins
    tqm_a = float(agent._critic_step(batch)[2].item())
    tqm_b = float(agent._critic_step(batch)[2].item())
    assert tqm_a != pytest.approx(tqm_b, abs=1e-5)

    # Case 4: Verify boot_temperature modulates soft selection probability.
    for temp, expected_prob in ((0.3, math.exp(1.0 / 0.3) / (1.0 + math.exp(1.0 / 0.3))),
                                (10.0, math.exp(0.1) / (1.0 + math.exp(0.1)))):
        ag = SACLQBCAgent(obs_dim, act_dim, dev, arm="sac", hidden_dims=(16, 16),
                          bootstrap_rule="soft", boot_teacher=teacher, boot_temperature=temp,
                          compile_updates=False)
        ag.critic_target = _BiasGapCritic(scale=0.5)
        with torch.no_grad():
            teacher.net[-1].bias.fill_(10.0)       # a'_T[0] = +1 -> q'_T = +0.5
            for p in ag.actor.parameters():
                p.zero_()
            ag.actor.mean_head.bias.fill_(-10.0)   # a'_L[0] = -1 -> q'_L = -0.5, gap = +1.0
            ag.actor.log_std_head.bias.fill_(-8.0)
        big_batch = {
            "obs": torch.zeros(4096, obs_dim),
            "act": torch.zeros(4096, act_dim),
            "rew": torch.zeros(4096),
            "next_obs": torch.zeros(4096, obs_dim),
            "mask": torch.ones(4096),
        }
        ag._critic_step(big_batch)
        frac = ag.boot_metrics(reset=True)["exec/boot_teacher_fraction"]
        assert frac == pytest.approx(expected_prob, abs=0.04)


def test_sac_lqbc_bootstrap_none_nonregression():
    from experiments.maniskill_core import GPULabelBuffer

    dev = torch.device("cpu")
    obs_dim, act_dim = 10, 4
    replay = _fill_replay(obs_dim, act_dim, n=256, seed=5)
    def _make_labels():
        g = torch.Generator().manual_seed(5)
        lb = GPULabelBuffer(256, obs_dim, act_dim, device=dev, seed=5)
        lb.add_batch(torch.randn(128, obs_dim, generator=g), torch.rand(128, act_dim, generator=g) * 2 - 1)
        return lb

    for arm in ("sac", "soft_lqbc"):
        torch.manual_seed(99)
        a_default = SACLQBCAgent(
            obs_dim=obs_dim, act_dim=act_dim, device=dev, arm=arm, hidden_dims=(16, 16),
            temperature=0.3, live_labels=_make_labels() if arm == "soft_lqbc" else None, compile_updates=False,
        )
        m_default = a_default.update_many(replay, 3, 32, collect_metrics=True)

        torch.manual_seed(99)
        a_none = SACLQBCAgent(
            obs_dim=obs_dim, act_dim=act_dim, device=dev, arm=arm, hidden_dims=(16, 16),
            temperature=0.3, live_labels=_make_labels() if arm == "soft_lqbc" else None,
            compile_updates=False, bootstrap_rule="none",
        )
        m_none = a_none.update_many(replay, 3, 32, collect_metrics=True)

        assert a_default.boot_metrics() == {}
        assert a_none.boot_metrics() == {}
        assert m_default == m_none


def test_sac_lqbc_cudagraph_warmup_resets_boot_counters(monkeypatch):
    from experiments.maniskill_core import Actor

    dev = torch.device("cpu")
    obs_dim, act_dim = 8, 4
    replay = _fill_replay(obs_dim, act_dim, n=128, seed=3)
    teacher = Actor(obs_dim, act_dim, hidden_dims=(16, 16)).to(dev)
    agent = SACLQBCAgent(
        obs_dim, act_dim, dev, arm="sac", hidden_dims=(16, 16),
        bootstrap_rule="soft", boot_teacher=teacher, boot_temperature=0.3,
        compile_updates=False,
    )

    observed_before_capture = {}

    class _FakeStream:
        def wait_stream(self, other):
            pass

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeCUDAGraph:
        def __enter__(self):
            # Capture starts right after the 3 warmup calls + counter zeroing.
            observed_before_capture["use"] = float(agent._boot_use_total.item())
            observed_before_capture["rows"] = float(agent._boot_rows_total.item())
            return self

        def __exit__(self, *args):
            return False

        def replay(self):
            pass

    monkeypatch.setattr(torch.cuda, "Stream", lambda: _FakeStream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _NoopCtx())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: _FakeCUDAGraph())
    monkeypatch.setattr(torch.cuda, "graph", lambda g: g)

    agent._init_cudagraph(replay, num_critic_updates=2, batch_size=16, use_bc=False)
    assert observed_before_capture == {"use": 0.0, "rows": 0.0}


def test_ibrl_soft_execution_selector_uses_stochastic_learner_and_temperature():
    dev = torch.device("cpu")
    obs_dim, act_dim = 8, 4
    teacher = _DummyFrozenTeacher(obs_dim, act_dim, dev)
    with torch.no_grad():
        for p in teacher.actor.parameters():
            p.zero_()
        teacher.actor.net[-1].bias.fill_(10.0)  # a_T[0] = +1.0

    # Gap = Q(s, a_T) - Q(s, a_L) = 0.5*(1 - (-1)) = +1.0
    critic = _BiasGapCritic(scale=0.5)
    obs = torch.zeros(2000, obs_dim)
    learner_act = torch.full((2000, act_dim), -1.0)

    sel_sharp = ActionSelector(mode="soft", teacher=teacher, seed=0, temperature=0.3, device=dev)
    sel_sharp.choose(critic, obs, learner_act)
    frac_sharp = sel_sharp.metrics()["exec/teacher_fraction"]

    sel_flat = ActionSelector(mode="soft", teacher=teacher, seed=0, temperature=10.0, device=dev)
    sel_flat.choose(critic, obs, learner_act)
    frac_flat = sel_flat.metrics()["exec/teacher_fraction"]

    assert frac_sharp == pytest.approx(math.exp(1.0 / 0.3) / (1.0 + math.exp(1.0 / 0.3)), abs=0.03)
    assert frac_flat == pytest.approx(math.exp(0.1) / (1.0 + math.exp(0.1)), abs=0.03)
    assert frac_sharp > frac_flat


def test_evaluate_deployed_soft_ibrl_vs_student_only_eval():
    from experiments.exp_001_sac_baselines import evaluate_deployed_soft_ibrl
    from experiments.exp6_sac_lqbc import TanhGaussianActor
    from experiments.maniskill_core import Actor, evaluate_policy

    dev = torch.device("cpu")
    obs_dim, act_dim = 6, 3
    actor = TanhGaussianActor(obs_dim, act_dim, hidden_dims=(16, 16), log_std_max=1.0, log_std_init=1.0).to(dev)
    teacher = Actor(obs_dim, act_dim, hidden_dims=(16, 16)).to(dev)
    with torch.no_grad():
        for p in actor.parameters():
            p.zero_()
        actor.mean_head.bias.fill_(-10.0)       # mu_pi(s) ~ -1.0 (fails env)
        actor.log_std_head.bias.fill_(1.0)      # noisy if sampled, but eval must use deterministic mu_pi
        for p in teacher.parameters():
            p.zero_()
        teacher.net[-1].bias.fill_(10.0)        # a^T(s) ~ +1.0 (succeeds env)

    env = _FakeSyncVectorEnv(num_envs=4, obs_dim=obs_dim, act_dim=act_dim, horizon=5, seed=0)
    student_eval = evaluate_policy(actor, env, eval_episodes=8, eval_seed=123, horizon=5)
    assert student_eval["eval/success_rate"] == pytest.approx(0.0)
    assert student_eval["eval/success_once"] == pytest.approx(0.0)

    # Critic strongly prefers teacher (+1 > -1): deployed eval follows teacher -> SR = 1.0
    actor.train()
    critic_t = _BiasGapCritic(scale=5.0)
    critic_t.train()
    dep_t = evaluate_deployed_soft_ibrl(
        actor, critic_t, teacher, env, eval_episodes=8, eval_seed=123, temperature=0.1, horizon=5,
    )
    assert actor.training and critic_t.training
    assert dep_t["eval_deployed/success_rate"] == pytest.approx(1.0)
    assert dep_t["eval_deployed/teacher_fraction"] > 0.99

    # Critic strongly prefers student (-1 > +1): deployed eval follows deterministic mu_pi -> SR = 0.0
    critic_s = _BiasGapCritic(scale=-5.0)
    dep_s = evaluate_deployed_soft_ibrl(
        actor, critic_s, teacher, env, eval_episodes=8, eval_seed=123, temperature=0.1, horizon=5,
    )
    assert dep_s["eval_deployed/success_rate"] == pytest.approx(0.0)
    assert dep_s["eval_deployed/teacher_fraction"] < 0.01


def test_maniskill_core_lazy_import_without_mani_skill():
    import subprocess
    import sys

    code = (
        "import sys; "
        "sys.modules['mani_skill'] = None; "
        "sys.modules['mani_skill.envs'] = None; "
        "sys.modules['mani_skill.vector'] = None; "
        "sys.modules['mani_skill.vector.wrappers'] = None; "
        "sys.modules['mani_skill.vector.wrappers.gymnasium'] = None; "
        "sys.modules['experiments.maniskill_stack3cubes'] = None; "
        "from experiments.maniskill_core import ActionSelector, make_stackcube_env; "
        "from experiments.exp6_sac_lqbc import SACLQBCAgent; "
        "from experiments.exp_001_sac_baselines import ARMS, evaluate_deployed_soft_ibrl; "
        "assert 'ibrl_soft' in ARMS"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Import failed without mani_skill:\n{proc.stderr}"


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
