"""CPU tests for experiments/exp_teacher_robustness.py (fake vector env, no ManiSkill needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.exp_teacher_robustness import PATTERNS, rollout  # noqa: E402


class FakeEnv:
    """Success at the horizon iff every executed action was exactly +0.5 (an 'all-or-nothing' teacher)."""

    def __init__(self, n=8, horizon=20, act_dim=3):
        self.num_envs, self._max_episode_steps, self.act_dim = n, horizon, act_dim

    def reset(self, seed=None):
        self.t, self.ok = 0, torch.ones(self.num_envs, dtype=torch.bool)
        return torch.zeros(self.num_envs, 4), {}

    def step(self, a):
        self.ok &= (a - 0.5).abs().max(dim=1).values < 1e-6
        self.t += 1
        infos = {}
        if self.t >= self._max_episode_steps:
            infos["final_info"] = {"episode": {"success_at_end": self.ok.clone(), "success_once": self.ok.clone()}}
        return torch.zeros(self.num_envs, 4), None, None, None, infos


def teacher(obs):
    return torch.full((obs.shape[0], 3), 0.5)


def test_alone_is_perfect_and_rates_are_ordered():
    env, dev = FakeEnv(), torch.device("cpu")
    r = {p: rollout(teacher, 1.0, env, p, 64, dev) for p in PATTERNS}
    assert r["alone"]["success_at_end"] == 1.0 and r["alone"]["random_step_frac"] == 0.0
    assert r["noise0.1"]["success_at_end"] == 0.0
    assert r["step_rand50"]["success_at_end"] <= r["step_rand10"]["success_at_end"] < 1.0
    for p, target in (("step_rand05", 0.05), ("step_rand10", 0.10), ("step_rand25", 0.25), ("step_rand50", 0.50), ("seg10_rand50", 0.50)):
        assert abs(r[p]["random_step_frac"] - target) < 0.1, (p, r[p]["random_step_frac"])


def test_deterministic_given_seed():
    env, dev = FakeEnv(), torch.device("cpu")
    a = rollout(teacher, 1.0, env, "step_rand10", 64, dev)
    b = rollout(teacher, 1.0, env, "step_rand10", 64, dev)
    assert a == b


if __name__ == "__main__":
    test_alone_is_perfect_and_rates_are_ordered()
    test_deterministic_given_seed()
    print("ok")
