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

Reward modes (reward_mode, mazes only; roadmap/EXP_M1_td3_teacher.md):
  "sparse"          (default, every EXP_M1 / EXP_M2 student run) 1 at the goal, else 0
  "geodesic_dense"  only for TRAINING AN RL TEACHER: r = clip(1 - d_geo / D, 0, 1), d_geo = shortest path length
                    from the agent's xy to the goal xy through free maze cells (walls block it), D = the longest
                    such path in the maze. Straight-line distance would pull the ant into the wall of the U (the
                    start (3,1) is 8 m from the goal in a straight line but ~20 m along the corridor). Success and
                    the episode metrics are the same as in "sparse"; only the reward differs.
  "geodesic_progress" also only for an RL teacher: r_t = clip(k * (d_geo(t-1) - d_geo(t)), -3, 3) + b * success_t,
                    k = PROGRESS_SCALE (10 per metre), b = SUCCESS_BONUS (1). Pays for moving along the corridor
                    (speed), not for being somewhere, so standing still half way earns 0; at the goal it earns b
                    every step. Added after "geodesic_dense" plateaued half way (roadmap/EXP_M1_td3_teacher.md §3.1).
With either geodesic mode final_info["episode"]["final_dgeo"] (and env.last_final_dgeo) is d_geo at the last step.
"""
from __future__ import annotations

import heapq
from typing import Dict, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
import torch

import gymnasium_robotics  # noqa: F401  (registers PointMaze_* / AntMaze_*)

# D4RL evaluation maps (Minari eval_env specs of D4RL/pointmaze/*-v2 and D4RL/antmaze/*-v1)
SQRT2 = float(np.sqrt(2.0))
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
REWARD_MODES = ("sparse", "geodesic_dense", "geodesic_progress")
GEODESIC_MODES = ("geodesic_dense", "geodesic_progress")
PROGRESS_SCALE = 10.0   # reward per metre of progress along the shortest path
SUCCESS_BONUS = 1.0
PROGRESS_CLIP = 3.0     # only a guard: the ant moves < 0.2 m per step, so real progress is never clipped


class GeodesicField:
    """Shortest-path distance (metres) through the free cells of a maze map to a goal point.

    The maze is cut into a fine grid of `res` x `res` nodes per cell (res 20 = 0.2 m for AntMaze); Dijkstra runs on the free nodes with
    8-connected moves (a diagonal move only when both side nodes are free, so paths never cut a wall corner).
    Coordinates follow gymnasium-robotics Maze: x = (col + 0.5) * s - x_center, y = y_center - (row + 0.5) * s.
    The distance of a point = the distance of its nearest free node + the straight distance to that node.
    One Dijkstra per goal node, cached (the D4RL goal only jitters inside its cell).
    """

    def __init__(self, maze_map: Sequence[Sequence], scaling: float, x_center: float, y_center: float,
                 res: int = 20) -> None:
        wall = np.array([[c == 1 for c in row] for row in maze_map], dtype=bool)
        self.s, self.xc, self.yc, self.res = float(scaling), float(x_center), float(y_center), int(res)
        self.free = np.kron(~wall, np.ones((res, res), dtype=bool))
        self.R, self.C = self.free.shape
        self.step_m = self.s / self.res   # metres between neighbouring nodes
        ri, ci = np.nonzero(self.free)
        self._free_rc = np.stack([ri, ci], axis=1)
        # nearest free node of every node (walls included), in node units
        rr, cc = np.meshgrid(np.arange(self.R), np.arange(self.C), indexing="ij")
        allrc = np.stack([rr.ravel(), cc.ravel()], axis=1)
        near = np.empty(len(allrc), dtype=np.int64)
        for k in range(0, len(allrc), 512):
            d2 = ((allrc[k:k + 512, None, :] - self._free_rc[None, :, :]) ** 2).sum(-1)
            near[k:k + 512] = d2.argmin(1)
        self._nearest = self._free_rc[near].reshape(self.R, self.C, 2)
        self._cache: Dict[tuple, Tuple[np.ndarray, float]] = {}

    def _node(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """continuous node coordinates of xy [N, 2] and the index [N, 2] of the nearest free node"""
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        rf = (self.yc - xy[:, 1]) / self.s * self.res - 0.5
        cf = (xy[:, 0] + self.xc) / self.s * self.res - 0.5
        i = np.clip(np.rint(rf).astype(np.int64), 0, self.R - 1)
        j = np.clip(np.rint(cf).astype(np.int64), 0, self.C - 1)
        return np.stack([rf, cf], axis=1), self._nearest[i, j]

    def _field(self, goal_node: tuple) -> Tuple[np.ndarray, float]:
        if goal_node not in self._cache:
            dist = np.full((self.R, self.C), np.inf)
            dist[goal_node] = 0.0
            heap = [(0.0, goal_node)]
            moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                     (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2)]
            while heap:
                d, (i, j) = heapq.heappop(heap)
                if d > dist[i, j]:
                    continue
                for di, dj, w in moves:
                    a, b = i + di, j + dj
                    if not (0 <= a < self.R and 0 <= b < self.C and self.free[a, b]):
                        continue
                    if di and dj and not (self.free[i + di, j] and self.free[i, j + dj]):
                        continue   # no corner cutting
                    nd = d + w
                    if nd < dist[a, b]:
                        dist[a, b] = nd
                        heapq.heappush(heap, (nd, (a, b)))
            dist *= self.step_m
            self._cache[goal_node] = (dist, float(dist[np.isfinite(dist)].max()))
        return self._cache[goal_node]

    def _dist_and_max(self, xy: np.ndarray, goal_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """d_geo [N] and D [N] for points xy [N, 2] and goals goal_xy [2] or [N, 2].

        d_geo = min over the free nodes in the 5x5 block around xy of (node distance + straight distance to it).
        A min over nearby nodes, so d_geo changes smoothly as the agent moves (the first version used only the
        nearest node and jumped 0.4 m at node borders, which broke the progress reward); far inside a wall only
        the nearest free node is used."""
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        goal_xy = np.broadcast_to(np.atleast_2d(goal_xy), xy.shape)
        _, gn = self._node(goal_xy)
        keys, gi = np.unique(gn, axis=0, return_inverse=True)
        gi = gi.reshape(-1)
        fields = [self._field((int(k[0]), int(k[1]))) for k in keys]
        F = np.stack([f[0] for f in fields])            # [U, R, C]
        dmax = np.array([f[1] for f in fields])[gi]
        cont, nn_ = self._node(xy)
        base = np.clip(np.rint(cont).astype(np.int64), [0, 0], [self.R - 1, self.C - 1])
        best = F[gi, nn_[:, 0], nn_[:, 1]] + np.sqrt(((cont - nn_) ** 2).sum(1)) * self.step_m
        for di in range(-2, 3):
            for dj in range(-2, 3):
                i = np.clip(base[:, 0] + di, 0, self.R - 1)
                j = np.clip(base[:, 1] + dj, 0, self.C - 1)
                cand = F[gi, i, j] + np.sqrt((cont[:, 0] - i) ** 2 + (cont[:, 1] - j) ** 2) * self.step_m
                best = np.where(self.free[i, j], np.minimum(best, cand), best)
        return best, dmax

    def distance(self, xy: np.ndarray, goal_xy: np.ndarray) -> np.ndarray:
        """d_geo [N] in metres from each xy [N, 2] to goal_xy [2]"""
        return self._dist_and_max(xy, goal_xy)[0]

    def reward(self, xy: np.ndarray, goal_xy: np.ndarray) -> np.ndarray:
        """clip(1 - d_geo / D, 0, 1) [N], D = longest free path to this goal"""
        d, dmax = self._dist_and_max(xy, goal_xy)
        return np.clip(1.0 - d / dmax, 0.0, 1.0)


def is_maze(env_id: str) -> bool:
    return env_id.startswith(("maze/", "adroit/"))


def flat_obs(o) -> np.ndarray:
    """observation + achieved_goal + desired_goal (works for one obs dict or stacked [T, .] arrays); Adroit obs are
    already flat arrays."""
    if not isinstance(o, dict):
        return np.asarray(o, dtype=np.float32)
    return np.concatenate([o["observation"], o["achieved_goal"], o["desired_goal"]], axis=-1).astype(np.float32)


class MazeVectorEnv:
    def __init__(self, name: str, num_envs: int, device: torch.device, horizon: Optional[int] = None,
                 reward_mode: str = "sparse") -> None:
        if name not in TASKS:
            raise KeyError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode {reward_mode!r} not in {REWARD_MODES}")
        spec = TASKS[name]
        if reward_mode in GEODESIC_MODES and "maze_map" not in spec:
            raise ValueError(f"reward_mode {reward_mode!r} needs a maze; {name!r} has no maze map")
        self.reward_mode = reward_mode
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
        self._geo = None
        self.last_final_dgeo: Optional[np.ndarray] = None
        if reward_mode in GEODESIC_MODES:   # the gym env stays sparse (same success); we replace the reward
            m = self.envs[0].unwrapped.maze
            self._geo = GeodesicField(spec["maze_map"], m.maze_size_scaling, m.x_map_center, m.y_map_center)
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
        if getattr(self, "_geo", None) is not None:
            self._d_prev, _ = self._geo_dist(self._obs)
        return self._obs

    def _geo_dist(self, ob: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """d_geo [N] and D [N] for flat obs [N, D] (one Dijkstra per distinct goal node, cached)"""
        return self._geo._dist_and_max(ob[:, -4:-2], ob[:, -2:])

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
        d_now = None
        if self._geo is not None:
            d_now, dmax = self._geo_dist(np.stack(obs))
            if self.reward_mode == "geodesic_dense":
                rew[:] = np.clip(1.0 - d_now / dmax, 0.0, 1.0)
            else:   # geodesic_progress
                rew[:] = np.clip(PROGRESS_SCALE * (self._d_prev - d_now), -PROGRESS_CLIP, PROGRESS_CLIP) + SUCCESS_BONUS * succ
            self._d_prev = d_now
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
            if d_now is not None:
                self.last_final_dgeo = d_now.copy()
                infos["final_info"]["episode"]["final_dgeo"] = self._to(d_now)
            nobs = self._reset_all(None)
            trunc = torch.ones(n, dtype=torch.bool, device=self.device)
        else:
            trunc = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._obs = nobs
        return self._to(nobs), self._to(rew), term, trunc, infos

    def close(self) -> None:
        for e in self.envs:
            e.close()


def make_maze_env(num_envs: int, seed: int, env_id: str, device: Optional[torch.device] = None,
                  reward_mode: str = "sparse") -> MazeVectorEnv:
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env = MazeVectorEnv(env_id.split("/", 1)[1], num_envs, dev, reward_mode=reward_mode)
    env.reset(seed=seed)
    return env
