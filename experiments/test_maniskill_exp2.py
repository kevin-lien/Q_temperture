"""Unit tests for ManiSkill3 StackCube-v1 Experiment 2 core logic (CPU-safe, no GPU required)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import (
    ActionSelector,
    Actor,
    FrozenTeacher,
    GPULabelBuffer,
    GPUReplayBuffer,
    TD3Agent,
    TwinCritic,
    save_teacher_checkpoint,
)


def test_replay_and_label_buffer_wraparound() -> None:
    dev = torch.device("cpu")
    rb = GPUReplayBuffer(capacity=10, obs_dim=4, act_dim=2, device=dev)
    for i in range(4):
        v = torch.full((4, 4), float(i))
        a = torch.full((4, 2), float(i))
        r = torch.full((4,), float(i))
        m = torch.ones((4,))
        rb.add_batch(v, a, r, v + 1.0, m)
    assert rb.size == 10
    assert rb.ptr == 6
    batch = rb.sample(8)
    assert batch["obs"].shape == (8, 4)
    assert batch["act"].shape == (8, 2)
    assert torch.allclose(batch["next_obs"] - batch["obs"], torch.ones_like(batch["obs"]))

    lb = GPULabelBuffer(capacity=10, obs_dim=4, act_dim=2, device=dev, seed=0)
    for i in range(4):
        lb.add_batch(torch.full((4, 4), float(i)), torch.full((4, 2), float(i)))
    assert lb.size == 10
    s, a = lb.sample(5)
    assert s.shape == (5, 4) and a.shape == (5, 2)


def test_selector_modes_and_isolated_rng() -> None:
    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        tpath = Path(tmp) / "teacher.pt"
        t_actor = Actor(obs_dim=6, act_dim=4, hidden_dims=(16, 16))
        with torch.no_grad():
            for p in t_actor.parameters():
                p.zero_()
            t_actor.net[-1].bias.fill_(10.0)  # tanh(10) ~ +1.0
        save_teacher_checkpoint(tpath, t_actor, {"control_mode": "pd_ee_delta_pos"})
        teacher = FrozenTeacher(tpath, device=dev)

        critic = TwinCritic(obs_dim=6, act_dim=4, hidden_dims=(16, 16), layer_norm=False)
        # Make critic score actions near +1 much higher than actions near -1.
        with torch.no_grad():
            for net in (critic.q1_net, critic.q2_net):
                for p in net.parameters():
                    p.zero_()
                net[0].weight[:, 6:] = 1.0  # sum of action components -> positive for +1, 0 after ReLU for -1
                net[2].weight.fill_(1.0)
                net[4].weight.fill_(0.01)

        obs = torch.zeros((200, 6))
        learner_act = torch.full((200, 4), -1.0)

        # Hard: teacher (+1) has strictly higher min_q than learner (-1) -> 100% teacher
        sel_hard = ActionSelector("hard", teacher=teacher, seed=0, device=dev)
        chosen = sel_hard.choose(critic, obs, learner_act)
        assert torch.allclose(chosen, torch.ones_like(chosen), atol=1e-3)
        assert sel_hard.metrics()["exec/teacher_fraction"] == 1.0

        # Random 0.3: ~30% teacher
        sel_r30 = ActionSelector("random", teacher=teacher, seed=0, probability=0.3, device=dev)
        big_obs = torch.zeros((4000, 6))
        big_l = torch.full((4000, 4), -1.0)
        sel_r30.choose(critic, big_obs, big_l)
        frac = sel_r30.metrics()["exec/teacher_fraction"]
        assert 0.26 <= frac <= 0.34, f"Expected ~0.30, got {frac}"

        # Soft T=0.2 with huge positive gap -> near 100% teacher
        sel_soft = ActionSelector("soft", teacher=teacher, seed=0, temperature=0.2, device=dev)
        sel_soft.choose(critic, obs, learner_act)
        assert sel_soft.metrics()["exec/teacher_fraction"] > 0.95

        # Live Q-filter BC mode: mode=learner + labels -> executes learner (0% teacher) but fills LabelBuffer!
        lb = GPULabelBuffer(capacity=500, obs_dim=6, act_dim=4, device=dev, seed=0)
        sel_bc = ActionSelector("learner", teacher=teacher, seed=0, labels=lb, device=dev)
        chosen_bc = sel_bc.choose(critic, obs, learner_act)
        assert torch.allclose(chosen_bc, learner_act)
        assert sel_bc.metrics()["exec/teacher_fraction"] == 0.0
        assert lb.size == 200


def test_td3_agent_with_and_without_live_qfilter_bc() -> None:
    dev = torch.device("cpu")
    rb = GPUReplayBuffer(capacity=200, obs_dim=6, act_dim=4, device=dev)
    rb.add_batch(
        torch.randn(100, 6),
        torch.randn(100, 4).clamp(-1, 1),
        torch.rand(100),
        torch.randn(100, 6),
        torch.ones(100),
    )

    # Pure execution arm (lambda2 = 0, no labels)
    a_exec = TD3Agent(obs_dim=6, act_dim=4, device=dev, hidden_dims=(16, 16), lambda1=1.0, lambda2=0.0)
    m = a_exec.update(rb, batch_size=32, collect_metrics=True, log_grads=True)
    m = a_exec.update(rb, batch_size=32, collect_metrics=True, log_grads=True)
    assert m["train/bc_loss"] == 0.0
    assert m["train/actor_bc_grad_norm"] == 0.0
    assert m["train/actor_rl_grad_norm"] > 0.0

    # Live Q-filter BC arm (lambda2 = 1.0, with labels)
    lb = GPULabelBuffer(capacity=200, obs_dim=6, act_dim=4, device=dev, seed=0)
    lb.add_batch(torch.randn(100, 6), torch.randn(100, 4).clamp(-1, 1))
    a_bc = TD3Agent(
        obs_dim=6,
        act_dim=4,
        device=dev,
        hidden_dims=(16, 16),
        lambda1=1.0,
        lambda2=1.0,
        bc_batch_size=32,
        live_labels=lb,
    )
    a_bc.update(rb, batch_size=32, collect_metrics=False, log_grads=False)
    m_bc = a_bc.update(rb, batch_size=32, collect_metrics=True, log_grads=True)
    assert "train/accepted_demo_fraction" in m_bc
    assert "train/actor_bc_grad_norm" in m_bc
    assert np.isfinite(m_bc["train/actor_loss"])


if __name__ == "__main__":
    test_replay_and_label_buffer_wraparound()
    test_selector_modes_and_isolated_rng()
    test_td3_agent_with_and_without_live_qfilter_bc()
    print("ALL MANISKILL EXP2 UNIT TESTS PASSED")
