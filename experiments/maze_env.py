"""EXP_M1 (roadmap/EXP_M1_maze.md): PointMaze / AntMaze (gymnasium-robotics 1.2.4, MuJoCo) behind the same
vector-env interface the ManiSkill workers use (experiments/maniskill_core.make_stackcube_env), so exp6_sac_lqbc.py
(sac, lqbc, soft_lqbc) and exp_001_sac_baselines.py (e1, jsrl, tgrl) run on mazes unchanged.

Env ids: "maze/pointmaze-umaze", "maze/pointmaze-medium", "maze/antmaze-umaze", "maze/antmaze-medium".
Each is the D4RL evaluation task of its Minari dataset (dataset.recover_environment(eval_env=True), except antmaze-umaze:
see MAZES): fixed goal cell
'g' (and fixed start 'r' for AntMaze), sparse reward 1 within 0.45 of the goal, continuing_task=True (the episode does
not end at the goal), reset_target=False, horizon 300 / 600 / 700 / 1000.

Interface (as ManiSkillVectorEnv with ignore_terminations=True, record_metrics=True):
  obs           torch float32 [N, D] on `device`, D = observation + achieved_goal (xy) + desired_goal (xy)
                (PointMaze 4+2+2 = 8, AntMaze 27+2+2 = 31)
  step(a)       -> obs, rew [N], terminated [N] (always False), truncated [N] (all True at the horizon), infos
  at the horizon infos["final_observation"] [N, D] and infos["final_info"]["episode"] = {success_at_end,
  success_once, return, episode_len}; every env then resets (all episodes end together)
  success       goal reached at that step (info["success"]: distance <= 0.45)
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import gymnasium as gym
import numpy as np
import torch

import gymnasium_robotics  # noqa: F401  (registers PointMaze_* / AntMaze_*)

# D4RL evaluation maps (Minari eval_env specs of D4RL/pointmaze/*-v2 and D4RL/antmaze/*-v1)
_U = [[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 1, 1, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]]
_M = [[1, 1, 1, 1, 1, 1, 1, 1], [1, 0, 0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 0, 0, 0, 1], [1, 1, 0, 0, 0, 1, 1, 1],
      [1, 0, 0, 1, 0, 0, 0, 1], [1, 0, 1, 0, 0, 1, 0, 1], [1, 0, 0, 0, 1, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1]]


def _with(m: Sequence[Sequence], cells: Dict[tuple, str]):
    out = [list(r) for r in m]
    for (i, j), v in cells.items():
        out[i][j] = v
    return out


MAZES: Dict[str, Dict] = {
    "pointmaze-umaze": dict(gym_id="PointMaze_UMaze-v3", horizon=300, dataset="D4RL/pointmaze/umaze-v2",
                            maze_map=_with(_U, {(1, 1): "g"})),
    "pointmaze-medium": dict(gym_id="PointMaze_Medium-v3", horizon=600, dataset="D4RL/pointmaze/medium-v2",
                             maze_map=_with(_M, {(6, 6): "g"})),
    # Minari's eval spec for umaze-v1 says r (1,3) -> g (3,3), a 2-cell straight path the data never travels; every
    # umaze-v1 episode starts in cell (3,1) and has its goal in cell (1,1) (around the U, the D4RL task), so we use that
    "antmaze-umaze": dict(gym_id="AntMaze_UMaze-v4", horizon=700, dataset="D4RL/antmaze/umaze-v1",
                          maze_map=_with(_U, {(3, 1): "r", (1, 1): "g"})),
    "antmaze-medium": dict(gym_id="AntMaze_Medium-v4", horizon=1000, dataset="D4RL/antmaze/medium-play-v1",
                           maze_map=_with(_M, {(1, 1): "r", (6, 6): "g"})),
}


# EXP_M2 (roadmap/EXP_M2_adroit.md): D4RL Adroit hand tasks, sparse reward (env: 10 when solved, else -0.1;
# the adapter returns 1 / 0 like the mazes), flat obs,
# no early termination; same vector interface. Env ids "adroit/pen", "adroit/door".
ADROIT: Dict[str, Dict] = {
    "pen": dict(gym_id="AdroitHandPenSparse-v1", horizon=200, dataset="D4RL/pen/human-v2"),
    "door": dict(gym_id="AdroitHandDoorSparse-v1", horizon=200, dataset="D4RL/door/human-v2"),
}
TASKS: Dict[str, Dict] = {**MAZES, **ADROIT}


def is_maze(env_id: str) -> bool:
    return env_id.startswith(("maze/", "adroit/"))


def flat_obs(o) -> np.ndarray:
    """observation + achieved_goal + desired_goal (works for one obs dict or stacked [T, .] arrays); Adroit obs are
    already flat arrays."""
    if not isinstance(o, dict):
        return np.asarray(o, dtype=np.float32)
    return np.concatenate([o["observation"], o["achieved_goal"], o["desired_goal"]], axis=-1).astype(np.float32)


class MazeVectorEnv:
    def __init__(self, name: str, num_envs: int, device: torch.device, horizon: Optional[int] = None) -> None:
        if name not in TASKS:
            raise KeyError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
        spec = TASKS[name]
        self.name, self.num_envs, self.device = name, int(num_envs), device
        self._adroit = name in ADROIT
        self._max_episode_steps = int(horizon or spec["horizon"])
        kw = (dict(maze_map=spec["maze_map"], reward_type="sparse", continuing_task=True, reset_target=False)
              if "maze_map" in spec else {})
        self.envs = [gym.make(spec["gym_id"], max_episode_steps=self._max_episode_steps + 1, disable_env_checker=True,
                              **kw) for _ in range(self.num_envs)]
        o, _ = self.envs[0].reset(seed=0)
        dim = flat_obs(o).shape[-1]
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.single_action_space = self.envs[0].action_space
        self._t = 0
        self._reset_all(None)

    def _to(self, x, dtype=torch.float32) -> torch.Tensor:
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)

    def _reset_all(self, seed: Optional[int]) -> np.ndarray:
        obs = []
        for i, e in enumerate(self.envs):
            o, _ = e.reset(seed=None if seed is None else int(seed) + i)
            obs.append(flat_obs(o))
        self._t = 0
        self._succ_once = np.zeros(self.num_envs, dtype=bool)
        self._ret = np.zeros(self.num_envs, dtype=np.float32)
        self._obs = np.stack(obs)
        return self._obs

    def reset(self, seed: Optional[int] = None, options=None):
        return self._to(self._reset_all(seed)), {}

    def step(self, action):
        a = action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else np.asarray(action)
        a = np.clip(a, self.single_action_space.low, self.single_action_space.high)
        obs, rew, succ = [], np.zeros(self.num_envs, np.float32), np.zeros(self.num_envs, bool)
        for i, e in enumerate(self.envs):
            o, r, _, _, info = e.step(a[i])
            obs.append(flat_obs(o))
            succ[i] = bool(info.get("success", r > 0))   # Adroit: success = solved this step
            # Adroit sparse pays 10 / -0.1; (r + 0.1) / 10.1 maps it exactly to 1 / 0 = the maze and StackCube scale
            # (positive affine, no termination: same optimal policy; keeps soft LQBC's T and SAC's alpha comparable)
            rew[i] = float(succ[i]) if self._adroit else r
        self._t += 1
        self._succ_once |= succ
        self._ret += rew
        nobs = np.stack(obs)
        n = self.num_envs
        term = torch.zeros(n, dtype=torch.bool, device=self.device)
        infos: Dict = {"success": self._to(succ, torch.bool)}
        if self._t >= self._max_episode_steps:
            infos["final_observation"] = self._to(nobs)
            infos["final_info"] = {"episode": {
                "success_at_end": self._to(succ, torch.bool), "success_once": self._to(self._succ_once, torch.bool),
                "return": self._to(self._ret), "episode_len": self._to(np.full(n, self._t), torch.int32)}}
            nobs = self._reset_all(None)
            trunc = torch.ones(n, dtype=torch.bool, device=self.device)
        else:
            trunc = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._obs = nobs
        return self._to(nobs), self._to(rew), term, trunc, infos

    def close(self) -> None:
        for e in self.envs:
            e.close()


def make_maze_env(num_envs: int, seed: int, env_id: str, device: Optional[torch.device] = None) -> MazeVectorEnv:
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env = MazeVectorEnv(env_id.split("/", 1)[1], num_envs, dev)
    env.reset(seed=seed)
    return env
