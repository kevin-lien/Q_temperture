"""CPU tests for EXP_M1's maze adapter (experiments/maze_env.py). Run with the GPU hidden:
CUDA_VISIBLE_DEVICES="" python -m pytest -q experiments/test_maze_env.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.maniskill_core import Actor, FrozenTeacher, evaluate_policy, make_stackcube_env  # noqa: E402
from experiments.maze_env import GeodesicField, MazeVectorEnv  # noqa: E402
import pytest  # noqa: E402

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


# ---- geodesic_dense (RL-teacher training only; roadmap/EXP_M1_td3_teacher.md) ----

def _umaze_field():
    env = MazeVectorEnv("antmaze-umaze", 1, CPU, horizon=2, reward_mode="geodesic_dense")
    return env, env._geo


def test_geodesic_goes_around_the_wall():
    env, geo = _umaze_field()
    goal = np.array([-4.0, 4.0])                        # cell (1,1)
    start, corner = np.array([-4.0, -4.0]), np.array([4.0, -4.0])   # cells (3,1), (3,3)
    d_start = geo.distance(start[None], goal)[0]
    d_corner = geo.distance(corner[None], goal)[0]
    assert geo.distance(goal[None], goal)[0] < 0.5
    # straight line: start 8 m, corner 11.3 m. Along the corridor: the corner is closer than the start
    assert d_start > 2 * 8.0 and d_corner < d_start
    r = geo.reward(np.stack([start, corner, goal]), goal)
    assert r[2] > 0.97 and r[2] > r[1] > r[0] >= 0.0
    env.close()


def test_geodesic_point_inside_wall_is_finite():
    env, geo = _umaze_field()
    d = geo.distance(np.array([[0.0, 0.0], [-8.5, 0.0]]), np.array([-4.0, 4.0]))   # wall cells (2,2), (2,0)
    assert np.isfinite(d).all()
    env.close()


def test_geodesic_dense_env_reward_and_same_success():
    env = MazeVectorEnv("antmaze-umaze", 2, CPU, horizon=3, reward_mode="geodesic_dense")
    env.reset(seed=0)
    for _ in range(3):
        obs, rew, term, trunc, info = env.step(torch.zeros(2, 8))
    assert ((rew > 0.0) & (rew < 0.6)).all()           # start is far from the goal along the corridor
    assert not info["success"].any() and trunc.all()
    env.close()
    sparse = MazeVectorEnv("antmaze-umaze", 2, CPU, horizon=3)
    sparse.reset(seed=0)
    _, rew, _, _, _ = sparse.step(torch.zeros(2, 8))
    assert sparse.reward_mode == "sparse" and torch.equal(rew, torch.zeros(2))
    sparse.close()


def test_reward_mode_routing():
    dense = make_stackcube_env(num_envs=1, seed=0, env_id="maze/antmaze-umaze", reward_mode="geodesic_dense")
    assert dense.reward_mode == "geodesic_dense"
    dense.close()
    # the ManiSkill default ("normalized_dense") and "sparse" keep mazes sparse, as before this change
    for mode in ("normalized_dense", "sparse"):
        e = make_stackcube_env(num_envs=1, seed=0, env_id="maze/pointmaze-umaze", reward_mode=mode)
        assert e.reward_mode == "sparse"
        e.close()
    with pytest.raises(ValueError):
        MazeVectorEnv("pen", 1, CPU, reward_mode="geodesic_dense")


def test_geodesic_progress_pays_for_motion_and_logs_final_distance():
    env = MazeVectorEnv("antmaze-umaze", 2, CPU, horizon=3, reward_mode="geodesic_progress")
    env.reset(seed=0)
    d0 = env._d_prev.copy()
    for _ in range(3):
        obs, rew, term, trunc, info = env.step(torch.zeros(2, 8))
    assert rew.abs().max() <= 1.0 and not info["success"].any()      # nearly still ant: small reward, no bonus
    fd = info["final_info"]["episode"]["final_dgeo"]
    assert fd.shape == (2,) and env.last_final_dgeo is not None
    assert np.allclose(fd.numpy(), d0, atol=1.0)                     # 3 steps barely move it
    # 0.1 m of progress towards the goal pays PROGRESS_SCALE * 0.1 = 1
    env._d_prev = env._d_prev + 0.1
    _, rew, _, _, _ = env.step(torch.zeros(2, 8))
    assert torch.all((rew > 0.8) & (rew < 1.2))
    env.close()


def test_sparse_has_no_final_dgeo():
    env = MazeVectorEnv("antmaze-umaze", 1, CPU, horizon=1)
    env.reset(seed=0)
    _, _, _, _, info = env.step(torch.zeros(1, 8))
    assert "final_dgeo" not in info["final_info"]["episode"] and env.last_final_dgeo is None
    env.close()


def test_geodesic_distance_is_continuous_and_progress_telescopes():
    env, geo = _umaze_field()
    goal = np.array([-4.0, 4.0])
    # walk along the bottom corridor in 1 cm steps: d_geo changes by about the step (the old nearest-node
    # version jumped 0.4 m at node borders; what is left is the 8-connected grid's small direction error)
    xs = np.linspace(-5.0, 5.0, 1001)
    d = geo.distance(np.stack([xs, np.full_like(xs, -4.0)], 1), goal)
    assert np.abs(np.diff(d)).max() <= 0.03
    env.close()
    env = MazeVectorEnv("antmaze-umaze", 4, CPU, horizon=200, reward_mode="geodesic_progress")
    env.reset(seed=0)
    d0, total = env._d_prev.copy(), np.zeros(4)
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        _, rew, _, _, info = env.step(torch.rand(4, 8, generator=g) * 2 - 1)
        total += rew.numpy()
    fd = info["final_info"]["episode"]["final_dgeo"].numpy()
    assert np.allclose(total, 10.0 * (d0 - fd), atol=1e-3)   # no clipping: the sum is exactly k * net progress
    env.close()
