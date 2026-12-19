"""CPU tests for EXP_M1's maze adapter (experiments/maze_env.py). Run with the GPU hidden:
CUDA_VISIBLE_DEVICES="" python -m pytest -q experiments/test_maze_env.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.maniskill_core import Actor, FrozenTeacher, evaluate_policy, make_stackcube_env  # noqa: E402
from experiments.maze_env import MazeVectorEnv  # noqa: E402

CPU = torch.device("cpu")


def test_shapes_and_horizon():
    env = MazeVectorEnv("antmaze-umaze", 3, CPU, horizon=5)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (3, 31) and obs.dtype == torch.float32
    assert env.single_action_space.shape == (8,)
    for t in range(1, 6):
        obs, rew, term, trunc, info = env.step(torch.zeros(3, 8))
        assert rew.shape == (3,) and not term.any()
        if t < 5:
            assert not trunc.any() and "final_info" not in info
    assert trunc.all()
    ep = info["final_info"]["episode"]
    assert set(ep) >= {"success_at_end", "success_once", "return", "episode_len"}
    assert info["final_observation"].shape == (3, 31) and int(ep["episode_len"][0]) == 5
    # after the horizon a new episode starts (the counter is reset)
    _, _, _, trunc, info = env.step(torch.zeros(3, 8))
    assert not trunc.any() and "final_info" not in info
    env.close()


def test_seeded_reset_is_deterministic_and_goal_fixed():
    env = MazeVectorEnv("pointmaze-medium", 2, CPU)
    a, _ = env.reset(seed=7)
    b, _ = env.reset(seed=7)
    assert torch.equal(a, b)
    # fixed goal cell (D4RL eval task); gymnasium-robotics jitters the goal by up to 0.25 cell inside it
    assert (a[0, -2:] - a[1, -2:]).abs().max() <= 0.5
    env.close()


def test_hook_and_evaluate_policy():
    env = make_stackcube_env(num_envs=2, seed=0, env_id="maze/pointmaze-umaze")
    assert isinstance(env, MazeVectorEnv) and env._max_episode_steps == 300
    env._max_episode_steps = 10
    actor = Actor(8, 2, (16,))
    ev = evaluate_policy(actor, env, eval_episodes=4, eval_seed=0)
    assert 0.0 <= ev["eval/success_rate"] <= 1.0 and ev["eval/episodes"] == 4
    env.close()


def test_success_reward_when_on_goal():
    env = MazeVectorEnv("pointmaze-umaze", 1, CPU, horizon=3)
    env.reset(seed=0)
    e = env.envs[0].unwrapped
    goal = e.goal.copy()
    e.point_env.set_state(np.array([goal[0], goal[1]]), np.zeros(2))   # put the ball on the goal
    _, rew, _, _, info = env.step(torch.zeros(1, 2))
    assert float(rew[0]) == 1.0 and bool(info["success"][0])
    env.close()


def test_teacher_payload_loads(tmp_path):
    actor = Actor(31, 8, (32, 32), dropout=0.5)
    p = tmp_path / "t.pt"
    torch.save(dict(obs_dim=31, act_dim=8, hidden_dims=[32, 32], action_high=1.0, dropout=0.5,
                    actor_state_dict=actor.state_dict(), meta={}), p)
    t = FrozenTeacher(p, CPU)
    out = t.query(torch.zeros(4, 31))
    assert out.shape == (4, 8) and out.abs().max() <= 1.0


def test_antmaze_umaze_task_matches_dataset():
    # every D4RL/antmaze/umaze-v1 episode starts in cell (3,1) ~ (-4,-4) with its goal in cell (1,1) ~ (-4,+4)
    env = MazeVectorEnv("antmaze-umaze", 3, CPU, horizon=2)
    obs, _ = env.reset(seed=0)
    assert torch.allclose(obs[:, 27:29], torch.tensor([-4.0, -4.0]).expand(3, 2), atol=1.1)
    assert torch.allclose(obs[:, 29:31], torch.tensor([-4.0, 4.0]).expand(3, 2), atol=1.1)
    env.close()


def test_adroit_pen_interface():
    env = make_stackcube_env(num_envs=2, seed=0, env_id="adroit/pen")
    assert isinstance(env, MazeVectorEnv) and env._max_episode_steps == 200
    obs, _ = env.reset(seed=1)
    assert obs.shape == (2, 45) and env.single_action_space.shape == (24,)
    env._max_episode_steps = 3
    for _ in range(3):
        obs, rew, term, trunc, info = env.step(torch.zeros(2, 24))
    assert trunc.all() and not term.any() and "final_info" in info
    assert set(torch.unique(rew).tolist()) <= {0.0, 1.0}   # env 10 / -0.1 mapped to 1 / 0 (the maze scale)
    assert torch.equal(rew.bool(), info["success"].bool())
    env.close()
