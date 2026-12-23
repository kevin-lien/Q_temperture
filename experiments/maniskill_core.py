"""Core GPU-native TD3 + Experiment 2 execution/BC primitives for ManiSkill3 StackCube-v1."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from repro.jsrl import JSRL_MODES, PrefixSchedule


DEFAULT_ENV_ID = "StackCube-v1"
DEFAULT_CONTROL_MODE = "pd_ee_delta_pos"
DEFAULT_REWARD_MODE = "normalized_dense"
SELECTOR_MODES = ("learner", "random", "hard", "soft", "ema") + JSRL_MODES
EMA_FORMS = ("linear", "square", "teacher")
STAGE_KEYS = ("is_peg_grasped", "is_peg_cube_fit", "is_cube_placed")  # PokeCube-v1 info keys, logged "once"
SEGMENT_RANDOM = ("mix", "geo2")  # random segment lengths (C4 mix, C6 geo2)
SEGMENT_MAX_RANDOM = 10
BOOTSTRAP_RULES = ("none", "hard", "soft", "bernoulli", "lazy")


def ema_factor(form: str, success: float, teacher_success: Optional[float] = None) -> float:
    """f(s) of Exp 3 section 3.2: linear 1-s, square (1-s)^2, teacher clip((s_T-s)/s_T, 0, 1)."""
    if form == "linear":
        return 1.0 - success
    if form == "square":
        return (1.0 - success) ** 2
    if form == "teacher":
        if teacher_success is None or teacher_success <= 0.0:
            raise ValueError("ema_form 'teacher' needs teacher_success > 0")
        return min(1.0, max(0.0, (teacher_success - success) / teacher_success))
    raise ValueError(f"Unknown ema_form: {form}")


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_stackcube_env(
    num_envs: int,
    seed: int,
    env_id: str = DEFAULT_ENV_ID,
    control_mode: str = DEFAULT_CONTROL_MODE,
    reward_mode: str = DEFAULT_REWARD_MODE,
    ignore_terminations: bool = True,
    reconfiguration_freq: Optional[int] = None,
    render_backend: Optional[str] = None,
    sim_backend: str = "gpu",
) -> ManiSkillVectorEnv:
    if env_id.startswith(("maze/", "adroit/")):   # EXP_M1/M2: D4RL mazes and Adroit (experiments/maze_env.py)
        from experiments.maze_env import make_maze_env
        # Only "geodesic_dense" / "geodesic_progress" (RL-teacher training, roadmap/EXP_M1_td3_teacher.md) changes the maze reward; any
        # other value, including this function's ManiSkill default "normalized_dense", keeps the sparse reward,
        # exactly as before, so no existing maze / Adroit run changes.
        maze_reward = reward_mode if reward_mode in ("geodesic_dense", "geodesic_progress") else "sparse"
        return make_maze_env(num_envs, seed, env_id, reward_mode=maze_reward)
    import mani_skill.envs  # noqa: F401
    import experiments.maniskill_stack3cubes  # noqa: F401
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
    # State observations never render. "cpu" (with VK_ICD_FILENAMES pointing at the CPU Vulkan
    # driver, set by run_maniskill_compare.sh) keeps SAPIEN's Vulkan off every GPU, so only the CUDA
    # physics touches the selected GPU. Rendering does not change state obs, rewards or physics.
    if render_backend is None:
        render_backend = os.environ.get("MANISKILL_RENDER_BACKEND", "cpu")
    kwargs = dict(
        num_envs=num_envs,
        obs_mode="state",
        control_mode=control_mode,
        reward_mode=reward_mode,
        sim_backend=sim_backend,   # "cpu" only for CPU tests (num_envs 1)
        render_backend=render_backend,
    )
    if reconfiguration_freq is not None:
        kwargs["reconfiguration_freq"] = reconfiguration_freq
    raw = gym.make(env_id, **kwargs)
    env = ManiSkillVectorEnv(
        raw,
        num_envs,
        ignore_terminations=ignore_terminations,
        record_metrics=True,
    )
    from mani_skill.utils.registration import REGISTERED_ENVS
    reg_steps = getattr(REGISTERED_ENVS.get(env_id), "max_episode_steps", None)
    env._max_episode_steps = int(reg_steps) if reg_steps is not None else 50
    env.reset(seed=seed)
    return env


def _build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    layer_norm: bool = False,
    dropout: float = 0.0,
) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(nn.ReLU())
        if dropout > 0.0:  # IBRL's BC policy (dropout 0.5); 0 keeps the Exp 2 layout unchanged
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        action_high: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.action_high = float(action_high)
        self.dropout = float(dropout)
        self.net = _build_mlp(obs_dim, hidden_dims, act_dim, layer_norm=False, dropout=self.dropout)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs)) * self.action_high


class TwinCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.q1_net = _build_mlp(obs_dim + act_dim, hidden_dims, 1, layer_norm=layer_norm)
        self.q2_net = _build_mlp(obs_dim + act_dim, hidden_dims, 1, layer_norm=layer_norm)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1_net(x).squeeze(-1), self.q2_net(x).squeeze(-1)

    def q1(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.q1_net(torch.cat([obs, act], dim=-1)).squeeze(-1)

    def min_q(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs, act)
        return torch.minimum(q1, q2)


class GPUReplayBuffer:
    """FIFO circular replay buffer resident on GPU."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device) -> None:
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.empty((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((self.capacity, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.mask = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0
        # Lazy bootstrap: a^T(s') stored for rows whose next state the teacher executed (no extra query).
        self.next_tact: Optional[torch.Tensor] = None
        self.next_tvalid: Optional[torch.Tensor] = None
        self.last_rows: Optional[torch.Tensor] = None

    def enable_next_teacher(self, act_dim: int) -> None:
        self.next_tact = torch.zeros((self.capacity, act_dim), dtype=torch.float32, device=self.device)
        self.next_tvalid = torch.zeros((self.capacity,), dtype=torch.bool, device=self.device)

    def set_next_teacher(self, rows: torch.Tensor, teacher_actions: torch.Tensor, valid: torch.Tensor) -> None:
        """Rows written by the previous add_batch: a^T(s') where the teacher executed at s'."""
        assert self.next_tact is not None and self.next_tvalid is not None
        self.next_tact[rows] = teacher_actions
        self.next_tvalid[rows] = valid

    def add_batch(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        n = obs.shape[0]
        if n >= self.capacity:
            obs = obs[-self.capacity :]
            act = act[-self.capacity :]
            rew = rew[-self.capacity :]
            next_obs = next_obs[-self.capacity :]
            mask = mask[-self.capacity :]
            n = self.capacity
        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.obs[sl] = obs
            self.act[sl] = act
            self.rew[sl] = rew
            self.next_obs[sl] = next_obs
            self.mask[sl] = mask
        else:
            first = self.capacity - self.ptr
            second = n - first
            self.obs[self.ptr :] = obs[:first]
            self.act[self.ptr :] = act[:first]
            self.rew[self.ptr :] = rew[:first]
            self.next_obs[self.ptr :] = next_obs[:first]
            self.mask[self.ptr :] = mask[:first]
            self.obs[:second] = obs[first:]
            self.act[:second] = act[first:]
            self.rew[:second] = rew[first:]
            self.next_obs[:second] = next_obs[first:]
            self.mask[:second] = mask[first:]
        rows = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        if self.next_tvalid is not None:
            self.next_tvalid[rows] = False
        self.last_rows = rows
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        batch = {
            "obs": self.obs[idx],
            "act": self.act[idx],
            "rew": self.rew[idx],
            "next_obs": self.next_obs[idx],
            "mask": self.mask[idx],
        }
        if self.next_tvalid is not None:
            assert self.next_tact is not None
            batch["next_tact"] = self.next_tact[idx]
            batch["next_tvalid"] = self.next_tvalid[idx]
        return batch


class GPULabelBuffer:
    """FIFO circular buffer of live-teacher (obs, teacher_action) labels on GPU."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        seed: int = 0,
    ) -> None:
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.empty((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((self.capacity, act_dim), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(20261209 + int(seed) * 1009)

    def add_batch(self, obs: torch.Tensor, act: torch.Tensor) -> None:
        n = obs.shape[0]
        if n >= self.capacity:
            obs = obs[-self.capacity :]
            act = act[-self.capacity :]
            n = self.capacity
        end = self.ptr + n
        if end <= self.capacity:
            self.obs[self.ptr : end] = obs
            self.act[self.ptr : end] = act
        else:
            first = self.capacity - self.ptr
            second = n - first
            self.obs[self.ptr :] = obs[:first]
            self.act[self.ptr :] = act[:first]
            self.obs[:second] = obs[first:]
            self.act[:second] = act[first:]
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), generator=self.rng, device=self.device)
        return self.obs[idx], self.act[idx]


class SelfBCBuffer(GPULabelBuffer):
    """exp_x1 self-BC rows (s_t, a_t executed, weight w_t, teacher executed?) chosen at round ends."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device, seed: int = 0) -> None:
        super().__init__(capacity, obs_dim, act_dim, device, seed=seed)
        self.rng.manual_seed(20261213 + int(seed) * 1031)  # own stream, not the live-label one
        self.w = torch.zeros((self.capacity,), dtype=torch.float32, device=device)
        self.teacher = torch.zeros((self.capacity,), dtype=torch.bool, device=device)

        # Unfilled last row supplies a zero-loss batch until the first full minibatch.
        self.obs[-1].zero_()
        self.act[-1].zero_()

    def graph_indices(self, out, batch_size):
        if self.size < batch_size:
            out.fill_(self.capacity - 1)
        else:
            torch.randint(0, self.size, out.shape, generator=self.rng, out=out)

    def add_weighted(self, obs: torch.Tensor, act: torch.Tensor, w: torch.Tensor, teacher: torch.Tensor) -> None:
        n = int(obs.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            obs, act, w, teacher = (x[-self.capacity:] for x in (obs, act, w, teacher))
            n = self.capacity
        rows = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        self.w[rows] = w.float()
        self.teacher[rows] = teacher.bool()
        self.add_batch(obs, act)

    def sample_weighted(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), generator=self.rng, device=self.device)
        return self.obs[idx], self.act[idx], self.w[idx]


def self_bc_loss(actor: nn.Module, obs: torch.Tensor, act: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """E[w * ||pi(s) - a||^2] (sum over action dims, mean over rows; rows with w = 0 count in the mean)."""
    return (w * (actor(obs) - act).square().sum(dim=-1)).mean()


class FrozenTeacher:
    """Frozen deterministic ManiSkill3 teacher policy loaded from a .pt checkpoint."""

    def __init__(self, path: str | Path, device: torch.device) -> None:
        self.path = Path(path).resolve()
        payload = torch.load(self.path, map_location=device, weights_only=False)
        self.meta: Dict = dict(payload.get("meta", {}))
        obs_dim = int(payload["obs_dim"])
        act_dim = int(payload["act_dim"])
        hidden_dims = tuple(payload["hidden_dims"])
        action_high = float(payload.get("action_high", 1.0))
        dropout = float(payload.get("dropout", 0.0))
        self.actor = Actor(obs_dim, act_dim, hidden_dims, action_high=action_high, dropout=dropout).to(device)
        self.actor.load_state_dict(payload["actor_state_dict"])
        self.actor.eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)
        self.queries = 0

    @torch.no_grad()
    def query(self, obs: torch.Tensor) -> torch.Tensor:
        self.queries += int(obs.shape[0])
        return self.actor(obs).clamp(-self.actor.action_high, self.actor.action_high)


class ActionSelector:
    """Vectorized GPU Experiment 2 execution selector (matches repro/execution.py)."""

    def __init__(
        self,
        mode: str,
        teacher: Optional[FrozenTeacher] = None,
        seed: int = 0,
        probability: float = 0.5,
        temperature: float = 0.2,
        label: Optional[str] = None,
        labels: Optional[GPULabelBuffer] = None,
        device: Optional[torch.device] = None,
        num_envs: Optional[int] = None,
        probe_every: int = 5,
        ema_alpha: float = 0.02,
        p0: float = 0.6,
        ema_form: str = "linear",
        teacher_success: Optional[float] = None,
        segment=None,
        jsrl=None,
    ) -> None:
        if mode not in SELECTOR_MODES:
            raise ValueError(f"Unknown execution mode: {mode}")
        if (mode != "learner" or labels is not None) and teacher is None:
            raise ValueError("This execution mode requires a frozen teacher")
        if not 0.0 <= probability <= 1.0 or temperature <= 0.0:
            raise ValueError("Need 0 <= probability <= 1 and temperature > 0")
        if mode == "ema":
            if labels is not None:
                raise ValueError("ema mode does not support imitation labels")
            if num_envs is None or num_envs < 1:
                raise ValueError("ema mode needs num_envs")
            if ema_form not in EMA_FORMS or probe_every < 2 or not 0.0 < ema_alpha <= 1.0 or not 0.0 <= p0 <= 1.0:
                raise ValueError("Invalid ema parameters")
            if ema_form == "teacher" and (teacher_success is None or teacher_success <= 0.0):
                raise ValueError("ema_form 'teacher' needs teacher_success > 0")
        self.num_envs = None if num_envs is None else int(num_envs)
        if mode in JSRL_MODES and (labels is not None or segment is not None or not self.num_envs):
            raise ValueError('JSRL needs num_envs and no imitation or segments')
        self.jsrl = (PrefixSchedule(mode, seed=seed, num_envs=self.num_envs, **(jsrl or {}))
                     if mode in JSRL_MODES else None)
        self.probe_every = int(probe_every)
        self.ema_alpha = float(ema_alpha)
        self.p0 = float(p0)
        self.ema_form = ema_form
        self.teacher_success = None if teacher_success is None else float(teacher_success)
        # EMA state (Exp 3 section 3, adapted to synchronous parallel episodes: one "round" = all
        # num_envs episodes that start and end together).
        self.round = 0
        self.success_ema = 0.0
        self.probes = 0
        self.p = 0.0
        self.probe_mask: Optional[torch.Tensor] = None
        self.last_use: Optional[torch.Tensor] = None  # ema: rows the teacher executed at the last choose()
        self.last_teacher_actions: Optional[torch.Tensor] = None
        # Every mode: rows the teacher executed at the last choose() (exp_x1 self-BC source; None = none).
        self.last_exec_teacher: Optional[torch.Tensor] = None
        self.mode = mode
        self.teacher = teacher
        self.label = label or mode
        self.labels = labels
        self.probability = float(probability)
        self.temperature = float(temperature)
        self.device = device or torch.device("cuda:0")
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(20261208 + int(seed) * 1009)
        self.total = 0
        self.teacher_total = 0
        self._teacher_total_gpu = torch.zeros((), dtype=torch.long, device=self.device)
        self._win_count = 0
        self._win_use_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        self._win_gap_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        self._win_gap_abs_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        self._win_gap_pos_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        self._win_nonfinite = torch.zeros((), dtype=torch.long, device=self.device)
        # ema mode asks the teacher only where it executes (z = 1); counted here on the GPU.
        self._lazy_queries_gpu = torch.zeros((), dtype=torch.long, device=self.device)
        # Segments (roadmap_ibrl_compare_harder.md C4, C6): who executes is decided once per segment of
        # K steps (int), of a uniform 1..10 length ("mix"), or of a geometric length with mean ~2
        # truncated to 1..10 ("geo2": P(L=l) proportional to 0.5^l), per env; segments end with the
        # episode. Segment 1 makes the same draws as the per-step code.
        if segment is not None and segment not in SEGMENT_RANDOM:
            segment = int(segment)
            if segment < 1:
                raise ValueError("segment must be a positive integer, 'mix' or 'geo2'")
        if segment is not None and (mode not in ("ema", "hard", "soft") or labels is not None):
            raise ValueError("segments are defined for ema, hard and soft without imitation")
        self.segment = segment
        self.seg_rng = torch.Generator(device=self.device)
        self.seg_rng.manual_seed(20261212 + int(seed) * 1013)
        self._seg_left: Optional[torch.Tensor] = None
        self._seg_use: Optional[torch.Tensor] = None
        self._seg_count_gpu = torch.zeros((), dtype=torch.long, device=self.device)
        self._seg_teacher_gpu = torch.zeros((), dtype=torch.long, device=self.device)
        max_len = int(segment) if segment not in (None, *SEGMENT_RANDOM) else SEGMENT_MAX_RANDOM
        lengths = torch.arange(1, SEGMENT_MAX_RANDOM + 1, dtype=torch.float64)
        self._geo_probs = (0.5 ** lengths / (0.5 ** lengths).sum()).to(torch.float32).to(self.device)
        self._seg_hist_gpu = torch.zeros(max_len + 1, dtype=torch.long, device=self.device)
        self._win_gap_count = torch.zeros((), dtype=torch.float64, device=self.device)
        if self.mode == "ema":
            self._start_round()

    # ------------------------------------------------------------------ segments (C4)
    def _segment_step(self, decision: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """decision: who would execute if a segment started now (per env). Returns (use, new)."""
        n = int(decision.shape[0])
        if self._seg_left is None:
            self._seg_left = torch.zeros(n, dtype=torch.long, device=self.device)
            self._seg_use = torch.zeros(n, dtype=torch.bool, device=self.device)
        new = self._seg_left == 0
        if self.segment == "mix":
            length = torch.randint(1, 11, (n,), generator=self.seg_rng, device=self.device)
        elif self.segment == "geo2":
            length = torch.multinomial(self._geo_probs, n, replacement=True, generator=self.seg_rng) + 1
        else:
            length = torch.full((n,), int(self.segment), dtype=torch.long, device=self.device)
        self._seg_use = torch.where(new, decision, self._seg_use)
        self._seg_left = torch.where(new, length, self._seg_left) - 1
        self._seg_count_gpu += new.long().sum()
        self._seg_teacher_gpu += (new & decision).long().sum()
        self._seg_hist_gpu.index_add_(0, length[new], torch.ones_like(length[new]))
        return self._seg_use.clone(), new

    def reset_segments(self, dones: torch.Tensor) -> None:
        """Episode end of the done envs: their next step starts a new segment."""
        if self.segment is not None and self._seg_left is not None:
            self._seg_left = torch.where(dones.reshape(-1).to(self.device).bool(),
                                         torch.zeros_like(self._seg_left), self._seg_left)

    # ------------------------------------------------------------------ ema schedule
    def _start_round(self) -> None:
        """Probe envs of round r: (i + r) mod M == 0. p_r = p0 * f(EMA after round r-1)."""
        idx = torch.arange(self.num_envs, device=self.device)
        self.probe_mask = (idx + self.round) % self.probe_every == 0
        self.p = self.p0 * ema_factor(self.ema_form, self.success_ema, self.teacher_success)

    def end_round(self, success_at_end: torch.Tensor) -> None:
        """Called once when all num_envs episodes end together (fixed horizon, ignore_terminations).

        Equivalent to K sequential per-probe updates s <- (1-a) s + a x with the K probe successes
        replaced by their mean: s <- (1-a)^K s + (1 - (1-a)^K) mean(x).
        """
        if self.mode != "ema":
            return
        assert self.probe_mask is not None
        success = success_at_end.reshape(-1).to(self.device).float()
        if success.shape[0] != self.num_envs:
            raise ValueError(f"end_round got {success.shape[0]} episodes, expected {self.num_envs}")
        k = int(self.probe_mask.sum().item())
        if k > 0:
            mean = float(success[self.probe_mask].mean().item())
            keep = (1.0 - self.ema_alpha) ** k
            self.success_ema = keep * self.success_ema + (1.0 - keep) * mean
            self.probes += k
        self.round += 1
        self._start_round()

    def describe(self) -> Dict:
        info = {"mode": self.mode, "label": self.label}
        if self.jsrl is not None:
            info.update(self.jsrl.describe())
        if self.mode == "random":
            info["teacher_probability"] = self.probability
        if self.mode == "ema":
            info.update(
                probe_every=self.probe_every,
                ema_alpha=self.ema_alpha,
                p0=self.p0,
                ema_form=self.ema_form,
                teacher_success=self.teacher_success,
                teacher_queries="lazy_only_when_executed",
            )
        if self.mode == "soft":
            info["temperature"] = self.temperature
        if self.segment is not None:
            info["segment"] = {"mix": "uniform_1_to_10", "geo2": "geometric_p0.5_truncated_1_to_10"}.get(
                self.segment, self.segment)
        if self.labels is not None:
            info["imitation"] = "q_filtered_bc_on_live_teacher_labels_min_twin_q"
        if self.teacher is not None and (self.mode != "learner" or self.labels is not None):
            info["teacher_path"] = str(self.teacher.path)
            info["teacher_meta"] = self.teacher.meta
        return info

    @torch.no_grad()
    def choose(
        self,
        critic: TwinCritic,
        obs: torch.Tensor,
        learner_actions: torch.Tensor,
    ) -> torch.Tensor:
        n = int(learner_actions.shape[0])
        if self.jsrl is not None:
            if n != self.num_envs:
                raise ValueError('JSRL needs one action per environment')
            use = torch.as_tensor(self.jsrl.teacher_mask(), device=obs.device)
            actions = learner_actions.clone()
            if bool(use.any()):
                actions[use] = self.teacher.query(obs[use])
            self.total += n
            self._teacher_total_gpu += use.long().sum()
            self._win_count += n
            self._win_use_sum += use.to(torch.float64).sum()
            return actions
        if self.mode == "learner" and self.labels is None:
            self.total += n
            self.last_exec_teacher = None
            return learner_actions

        assert self.teacher is not None
        if self.mode == "ema":
            assert self.probe_mask is not None
            if n != self.num_envs:
                raise ValueError(f"ema mode expects {self.num_envs} envs per step, got {n}")
            draw = torch.rand((n,), generator=self.rng, device=obs.device)
            use = (draw < self.p) & ~self.probe_mask
            if self.segment is not None:
                use, _ = self._segment_step(use)
            # Teacher forward on the whole batch is cheap; only rows it executes count as queries.
            teacher_actions = self.teacher.actor(obs).clamp(-self.teacher.actor.action_high, self.teacher.actor.action_high)
            self._lazy_queries_gpu += use.long().sum()
            self.total += n
            self._teacher_total_gpu += use.long().sum()
            self._win_count += n
            self._win_use_sum += use.to(torch.float64).sum()
            self.last_use, self.last_teacher_actions = use, teacher_actions
            self.last_exec_teacher = use
            return torch.where(use.unsqueeze(-1), teacher_actions, learner_actions)

        if self.segment is not None:
            return self._choose_segment_q(critic, obs, learner_actions)
        teacher_actions = self.teacher.query(obs)
        if self.labels is not None:
            self.labels.add_batch(obs, teacher_actions)

        gap = critic.min_q(obs, teacher_actions) - critic.min_q(obs, learner_actions)
        self._win_nonfinite += (~torch.isfinite(gap)).long().sum()

        if self.mode == "learner":
            use = torch.zeros(n, dtype=torch.bool, device=obs.device)
        elif self.mode == "hard":
            use = gap > 0.0
        elif self.mode == "random":
            draw = torch.rand((n,), generator=self.rng, device=obs.device)
            use = draw < self.probability
        else:  # soft
            draw = torch.rand((n,), generator=self.rng, device=obs.device)
            probs = torch.sigmoid(torch.clamp(gap / self.temperature, -50.0, 50.0))
            use = draw < probs

        self.total += n
        use_f = use.to(torch.float64)
        self._teacher_total_gpu += use.long().sum()
        self._win_count += n
        self._win_use_sum += use_f.sum()
        self._win_gap_sum += gap.to(torch.float64).sum()
        self._win_gap_abs_sum += gap.abs().to(torch.float64).sum()
        self._win_gap_pos_sum += (gap > 0.0).to(torch.float64).sum()
        self.last_exec_teacher = use
        return torch.where(use.unsqueeze(-1), teacher_actions, learner_actions)

    @torch.no_grad()
    def _choose_segment_q(self, critic: TwinCritic, obs: torch.Tensor, learner_actions: torch.Tensor) -> torch.Tensor:
        """hard/soft with segments: Q comparison at each env's segment start. Teacher queries are
        counted at segment starts and on teacher-segment steps (same count as eager for segment 1)."""
        n = int(learner_actions.shape[0])
        teacher_actions = self.teacher.actor(obs).clamp(-self.teacher.actor.action_high, self.teacher.actor.action_high)
        gap = critic.min_q(obs, teacher_actions) - critic.min_q(obs, learner_actions)
        self._win_nonfinite += (~torch.isfinite(gap)).long().sum()
        if self.mode == "hard":
            decision = gap > 0.0
        else:
            draw = torch.rand((n,), generator=self.rng, device=obs.device)
            decision = draw < torch.sigmoid(torch.clamp(gap / self.temperature, -50.0, 50.0))
        use, new = self._segment_step(decision)
        self._lazy_queries_gpu += (new | use).long().sum()
        self.total += n
        self._teacher_total_gpu += use.long().sum()
        self._win_count += n
        self._win_use_sum += use.to(torch.float64).sum()
        newf = new.to(torch.float64)
        self._win_gap_count += newf.sum()
        self._win_gap_sum += (gap.to(torch.float64) * newf).sum()
        self._win_gap_abs_sum += (gap.abs().to(torch.float64) * newf).sum()
        self._win_gap_pos_sum += ((gap > 0.0).to(torch.float64) * newf).sum()
        self.last_exec_teacher = use
        return torch.where(use.unsqueeze(-1), teacher_actions, learner_actions)

    def metrics(self) -> Dict[str, float]:
        if int(self._win_nonfinite.item()) > 0:
            raise FloatingPointError("Nonfinite Q gap in ActionSelector")
        self.teacher_total = int(self._teacher_total_gpu.item())
        values = {
            "exec/teacher_fraction_total": self.teacher_total / max(self.total, 1),
            "exec/teacher_steps_total": float(self.teacher_total),
            "exec/teacher_queries": float(self.teacher_queries_total()),
        }
        if self.jsrl is not None:
            values.update(self.jsrl.metrics())
        if self.mode == "ema":
            values.update(
                {
                    "exec/p": self.p,
                    "exec/student_success_ema": self.success_ema,
                    "exec/probe_episodes": float(self.probes),
                    "exec/rounds": float(self.round),
                }
            )
        if self.segment is not None:
            count = int(self._seg_count_gpu.item())
            values.update({"exec/segments": float(count),
                           "exec/segment_mean_length": self.total / max(count, 1),
                           "exec/segment_teacher_fraction": int(self._seg_teacher_gpu.item()) / max(count, 1)})
        if self._win_count > 0:
            c = float(self._win_count)
            values["exec/teacher_fraction"] = float(self._win_use_sum.item()) / c
            if self.segment is not None and self.mode != "ema":
                c = max(float(self._win_gap_count.item()), 1.0)  # gaps only at segment starts
                self._win_gap_count.zero_()
            if self.mode != "ema" and self.jsrl is None:
                values.update(
                    {
                        "exec/q_gap_mean": float(self._win_gap_sum.item()) / c,
                        "exec/q_gap_abs_mean": float(self._win_gap_abs_sum.item()) / c,
                        "exec/q_gap_positive_fraction": float(self._win_gap_pos_sum.item()) / c,
                    }
                )
            self._win_count = 0
            self._win_use_sum.zero_()
            self._win_gap_sum.zero_()
            self._win_gap_abs_sum.zero_()
            self._win_gap_pos_sum.zero_()
        return values

    def teacher_queries_total(self) -> int:
        eager = self.teacher.queries if self.teacher is not None else 0
        return int(eager + int(self._lazy_queries_gpu.item()))


class TD3Agent:
    """GPU-native TD3 with optional Live Q-filter BC (matching FetchPush Exp 2)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        hidden_dims: Sequence[int] = (256, 256),
        critic_layer_norm: bool = True,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        gamma: float = 0.9,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        action_high: float = 1.0,
        lambda1: float = 1.0,
        lambda2: float = 0.0,
        bc_batch_size: int = 128,
        bc_filter_mode: str = "qfilter",
        bc_accept_prob: float = 0.5,
        bc_q_gate_eps: float = 0.05,
        live_labels: Optional[GPULabelBuffer] = None,
        compile_updates: bool = False,
        bootstrap_rule: str = "none",
        boot_teacher: Optional[Actor] = None,
        boot_temperature: float = 0.2,
        self_bc: Optional[SelfBCBuffer] = None,
        sbc_lambda: float = 0.0,
        sbc_batch_size: int = 128,
        b1_mode: Optional[str] = None,
    ) -> None:
        """bootstrap_rule chooses the next action of the TD target between the target actor's
        a~ = pi'(s') + clip(eps) and the frozen teacher's a^T = pi_T(s'):
          none      : a~ only (plain TD3, Exp 2)
          hard      : argmax of min-twin target Q over {a~, a^T}          (IBRL, greedy)
          soft      : a^T with prob sigmoid((Q(a^T) - Q(a~)) / T)          (IBRL, soft)
          bernoulli : a^T with prob p (set_boot_p), independent of Q      (E1-B)
          lazy      : hard, but a^T only where it was already queried: the teacher executed at s'
                      (replay.next_tact / next_tvalid); no extra teacher query    (E1-LB)
        """
        if bootstrap_rule not in BOOTSTRAP_RULES:
            raise ValueError(f"Unknown bootstrap_rule: {bootstrap_rule}")
        if bootstrap_rule not in ("none", "lazy") and boot_teacher is None:
            raise ValueError("bootstrap_rule != none needs boot_teacher")
        if boot_temperature <= 0.0:
            raise ValueError("boot_temperature must be > 0")
        self.bootstrap_rule = bootstrap_rule
        self.boot_teacher = boot_teacher
        self.boot_temperature = float(boot_temperature)
        self.boot_p = torch.zeros((), dtype=torch.float32, device=device)
        # Cumulative GPU counters (updated inside the CUDAGraph as well): rows that took a^T, all rows.
        self._boot_use_total = torch.zeros((), dtype=torch.float64, device=device)
        self._boot_rows_total = torch.zeros((), dtype=torch.float64, device=device)
        self._boot_valid_total = torch.zeros((), dtype=torch.float64, device=device)
        self._boot_last = (0.0, 0.0)
        self.device = device
        self.action_high = float(action_high)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.policy_delay = int(policy_delay)
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)
        self.bc_batch_size = int(bc_batch_size)
        if bc_filter_mode not in ("qfilter", "random", "qgate"):
            raise ValueError(f"Unknown bc_filter_mode: {bc_filter_mode}")
        self.bc_filter_mode = bc_filter_mode
        self.bc_accept_prob = float(bc_accept_prob)
        self.bc_q_gate_eps = float(bc_q_gate_eps)
        self.live_labels = live_labels

        if self.lambda2 > 0.0 and self.live_labels is None:
            raise ValueError("TD3Agent with lambda2 > 0 requires live_labels")
        # exp_x1 self-BC: actor loss += sbc_lambda * E[w ||pi(s) - a||^2] over SelfBCBuffer rows.
        self.self_bc = self_bc
        self.sbc_lambda = float(sbc_lambda)
        self.sbc_batch_size = int(sbc_batch_size)
        if self.sbc_lambda > 0.0 and self.self_bc is None:
            raise ValueError("TD3Agent with sbc_lambda > 0 requires a SelfBCBuffer")

        self.actor = Actor(obs_dim, act_dim, hidden_dims, action_high=action_high).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic = TwinCritic(obs_dim, act_dim, hidden_dims, layer_norm=critic_layer_norm).to(device)
        self.critic_target = copy.deepcopy(self.critic)

        self.independent = None
        critic_params = list(self.critic.parameters())
        target_params = list(self.critic_target.parameters())
        if b1_mode is not None:
            if b1_mode not in ("shadow", "dual") or bootstrap_rule != "hard":
                raise ValueError("EXP_B1 requires hard bootstrap and shadow or dual")
            from experiments.exp_b1 import IndependentCritic
            self.independent = IndependentCritic(self.critic, mix=b1_mode == "dual")
            critic_params.extend(self.independent.online.parameters())
            target_params.extend(self.independent.target.parameters())

        use_fused = device.type == "cuda"
        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr, capturable=use_fused, fused=use_fused
        )
        self.critic_opt = torch.optim.Adam(
            critic_params, lr=critic_lr, capturable=use_fused, fused=use_fused
        )
        self._critic_params = critic_params
        self._critic_target_params = target_params
        self._actor_params = list(self.actor.parameters())
        self._actor_target_params = list(self.actor_target.parameters())
        self.critic_updates = 0
        self.actor_updates = 0
        self.last_metrics: Dict[str, float] = {}
        self.use_cudagraph = bool(compile_updates and device.type == "cuda")
        self._cg_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cg_meta: Optional[Tuple[int, int, bool, bool]] = None  # (n_pairs, batch_size, use_bc, use_sbc)
        self._cg_bufs: Dict[str, torch.Tensor] = {}
        self._last_sbc: Tuple[Optional[torch.Tensor], Optional[torch.Tensor]] = (None, None)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, expl_noise: float = 0.0, random_eps: float = 0.0) -> torch.Tensor:
        a = self.actor(obs)
        if expl_noise > 0.0:
            a = a + torch.randn_like(a) * expl_noise
        a = a.clamp(-self.action_high, self.action_high)
        if random_eps > 0.0:
            rand_mask = torch.rand((obs.shape[0], 1), device=obs.device) < random_eps
            rand_act = torch.empty_like(a).uniform_(-self.action_high, self.action_high)
            a = torch.where(rand_mask, rand_act, a)
        return a

    def _use_sbc(self) -> bool:
        return self.sbc_lambda > 0.0 and self.self_bc is not None and self.self_bc.size >= self.sbc_batch_size

    def _sbc_eager(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Eager self-BC term: (sbc_lambda * loss, batch mean weight)."""
        assert self.self_bc is not None
        s_obs, s_act, s_w = self.self_bc.sample_weighted(self.sbc_batch_size)
        return self.sbc_lambda * self_bc_loss(self.actor, s_obs, s_act, s_w), s_w.mean().detach()

    def _sbc_metrics(self, sbc_term: Optional[torch.Tensor], sbc_w: Optional[torch.Tensor]) -> Dict[str, float]:
        if self.sbc_lambda <= 0.0:
            return {}
        if sbc_term is None:
            return {"train/sbc_term": 0.0, "train/sbc_loss": 0.0, "train/sbc_batch_mean_w": 0.0}
        term = float(sbc_term.item())
        return {"train/sbc_term": term, "train/sbc_loss": term / self.sbc_lambda,
                "train/sbc_batch_mean_w": float(sbc_w.item()) if sbc_w is not None else 0.0}

    def _polyak(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(self._critic_target_params, self._critic_params, self.tau)
            torch._foreach_lerp_(self._actor_target_params, self._actor_params, self.tau)

    def set_boot_p(self, p: float) -> None:
        """In-place, so a captured CUDAGraph sees the new value without re-capture."""
        self.boot_p.fill_(float(p))

    def _td_target(
        self,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        mask: torch.Tensor,
        next_tact: Optional[torch.Tensor] = None,
        next_tvalid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """TD3 target; with a bootstrap rule the next action is chosen between a~ and a^T (no_grad)."""
        noise = (torch.randn_like(act) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
        next_act = (self.actor_target(next_obs) + noise).clamp(-self.action_high, self.action_high)
        if self.independent is not None:
            self._student_target = self.independent.bootstrap(next_obs, next_act, rew, mask * self.gamma)
        q_learner = self.critic_target.min_q(next_obs, next_act)
        if self.bootstrap_rule == "none":
            return rew + mask * self.gamma * q_learner
        if self.bootstrap_rule == "lazy":
            assert next_tact is not None and next_tvalid is not None, "lazy bootstrap needs replay.enable_next_teacher"
            q_teacher = self.critic_target.min_q(next_obs, next_tact)
            use = next_tvalid & (q_teacher > q_learner)
            self._boot_use_total.add_(use.sum())
            self._boot_rows_total.add_(float(use.shape[0]))
            self._boot_valid_total.add_(next_tvalid.sum())
            return rew + mask * self.gamma * torch.where(use, q_teacher, q_learner)
        assert self.boot_teacher is not None
        teacher_act = self.boot_teacher(next_obs).clamp(-self.action_high, self.action_high)
        q_teacher = self.critic_target.min_q(next_obs, teacher_act)
        if self.bootstrap_rule == "hard":
            use = q_teacher > q_learner
        elif self.bootstrap_rule == "soft":
            probs = torch.sigmoid(torch.clamp((q_teacher - q_learner) / self.boot_temperature, -50.0, 50.0))
            use = torch.rand_like(probs) < probs
        else:  # bernoulli
            use = torch.rand_like(q_learner) < self.boot_p
        self._boot_use_total.add_(use.sum())
        self._boot_rows_total.add_(float(use.shape[0]))
        # With two critics the min-twin Q of the chosen action is exactly one of the two values.
        return rew + mask * self.gamma * torch.where(use, q_teacher, q_learner)

    def boot_metrics(self) -> Dict[str, float]:
        """Fraction of TD targets that used a^T since the last call, and cumulative teacher queries.

        hard / soft must evaluate a^T on every row; bernoulli only needs it on the chosen rows."""
        if self.bootstrap_rule == "none":
            return {}
        use_total = float(self._boot_use_total.item())
        rows_total = float(self._boot_rows_total.item())
        d_use, d_rows = use_total - self._boot_last[0], rows_total - self._boot_last[1]
        self._boot_last = (use_total, rows_total)
        # lazy reuses executed teacher actions: no query of its own.
        queries = {"bernoulli": use_total, "lazy": 0.0}.get(self.bootstrap_rule, rows_total)
        out = {
            "exec/boot_teacher_fraction": d_use / d_rows if d_rows > 0 else 0.0,
            "exec/teacher_boot_queries": queries,
            "exec/boot_p": float(self.boot_p.item()),
        }
        if self.bootstrap_rule == "lazy":
            out["exec/boot_valid_fraction_total"] = float(self._boot_valid_total.item()) / max(rows_total, 1.0)
        return out

    def _critic_step_eager(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        mask: torch.Tensor,
        next_tact: Optional[torch.Tensor] = None,
        next_tvalid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            target = self._td_target(act, rew, next_obs, mask, next_tact, next_tvalid)
        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        if self.independent is not None:
            critic_loss = critic_loss + self.independent.loss(obs, act, self._student_target)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        return critic_loss.detach(), (0.5 * (q1.detach().mean() + q2.detach().mean())), target.detach().mean()

    def _actor_q(self, obs, act):
        assisted = self.critic.q1(obs, act)
        if self.independent is None:
            return assisted
        return self.independent.actor_q(obs, act, assisted)

    def _actor_step_eager(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_online = self.actor(obs)
        rl_term = -self.lambda1 * self._actor_q(obs, pred_online).mean()
        actor_loss = rl_term + self._add_sbc_eager()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        self._polyak()
        return actor_loss.detach(), rl_term.detach()

    def _add_sbc_eager(self):
        """Self-BC term for this actor step (0.0 when off); remembers it for the metrics."""
        if self._use_sbc():
            term, w = self._sbc_eager()
            self._last_sbc = (term.detach(), w)
            return term
        self._last_sbc = (None, None)
        return 0.0

    def _compute_bc_mask(
        self, q_teacher: torch.Tensor, q_learner: torch.Tensor, q_mean: torch.Tensor
    ) -> torch.Tensor:
        if self.bc_filter_mode == "random":
            return torch.rand_like(q_teacher) < self.bc_accept_prob
        if self.bc_filter_mode == "qgate":
            return torch.where(
                q_mean < self.bc_q_gate_eps,
                torch.ones_like(q_teacher, dtype=torch.bool),
                q_teacher > q_learner,
            )
        return q_teacher > q_learner

    def _actor_bc_step_eager(
        self,
        obs: torch.Tensor,
        bc_obs: torch.Tensor,
        bc_act: torch.Tensor,
        q_mean: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_online = self.actor(obs)
        rl_term = -self.lambda1 * self._actor_q(obs, pred_online).mean()
        pred_bc = self.actor(bc_obs)
        with torch.no_grad():
            q_teacher = self.critic.min_q(bc_obs, bc_act)
            q_learner = self.critic.min_q(bc_obs, pred_bc)
            mask_bc = self._compute_bc_mask(q_teacher, q_learner, q_mean)
            q_gap = q_teacher - q_learner
        bc_loss = ((pred_bc - bc_act).square().sum(dim=-1) * mask_bc.float()).mean()
        bc_term = self.lambda2 * bc_loss
        actor_loss = rl_term + bc_term + self._add_sbc_eager()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        self._polyak()
        return (
            actor_loss.detach(),
            rl_term.detach(),
            bc_loss.detach(),
            bc_term.detach(),
            mask_bc.float().mean().detach(),
            q_gap.mean().detach(),
        )

    def _init_cudagraph(
        self,
        replay: GPUReplayBuffer,
        n_pairs: int,
        batch_size: int,
        use_bc: bool,
        use_sbc: bool = False,
    ) -> None:
        """Capture `n_pairs` of (policy_delay critic steps + 1 actor step + Polyak) into one CUDAGraph."""
        dev = self.device
        delay = self.policy_delay
        idx_buf = torch.zeros((n_pairs, delay, batch_size), dtype=torch.long, device=dev)
        bc_idx_buf = (
            torch.zeros((n_pairs, self.bc_batch_size), dtype=torch.long, device=dev)
            if use_bc
            else None
        )
        out_cl = torch.zeros((), dtype=torch.float32, device=dev)
        out_qm = torch.zeros((), dtype=torch.float32, device=dev)
        out_tqm = torch.zeros((), dtype=torch.float32, device=dev)
        out_al = torch.zeros((), dtype=torch.float32, device=dev)
        out_rl = torch.zeros((), dtype=torch.float32, device=dev)
        out_bcl = torch.zeros((), dtype=torch.float32, device=dev)
        out_bct = torch.zeros((), dtype=torch.float32, device=dev)
        out_acc = torch.zeros((), dtype=torch.float32, device=dev)
        out_gap = torch.zeros((), dtype=torch.float32, device=dev)
        sbc_idx_buf = (
            torch.zeros((n_pairs, self.sbc_batch_size), dtype=torch.long, device=dev) if use_sbc else None
        )
        out_sbc = torch.zeros((), dtype=torch.float32, device=dev)
        out_sbc_w = torch.zeros((), dtype=torch.float32, device=dev)

        def body() -> None:
            last_cl = out_cl
            last_qm = out_qm
            last_tqm = out_tqm
            last_al = out_al
            last_rl = out_rl
            last_bcl = out_bcl
            last_bct = out_bct
            last_acc = out_acc
            last_gap = out_gap
            last_sbc = out_sbc
            last_sbc_w = out_sbc_w
            for p in range(n_pairs):
                for d in range(delay):
                    ix = idx_buf[p, d]
                    o = replay.obs[ix]
                    a = replay.act[ix]
                    r = replay.rew[ix]
                    no = replay.next_obs[ix]
                    m = replay.mask[ix]
                    lazy = self.bootstrap_rule == "lazy"
                    with torch.no_grad():
                        target = self._td_target(a, r, no, m,
                                                 replay.next_tact[ix] if lazy else None,
                                                 replay.next_tvalid[ix] if lazy else None)
                    q1, q2 = self.critic(o, a)
                    cl = F.mse_loss(q1, target) + F.mse_loss(q2, target)
                    if self.independent is not None:
                        cl = cl + self.independent.loss(o, a, self._student_target)
                    self.critic_opt.zero_grad(set_to_none=False)
                    cl.backward()
                    self.critic_opt.step()
                    last_cl = cl.detach()
                    last_qm = 0.5 * (q1.detach().mean() + q2.detach().mean())
                    last_tqm = target.detach().mean()
                    last_o = o
                pred_online = self.actor(last_o)
                rl_term = -self.lambda1 * self._actor_q(last_o, pred_online).mean()
                if use_bc:
                    assert self.live_labels is not None and bc_idx_buf is not None
                    bix = bc_idx_buf[p]
                    bc_obs = self.live_labels.obs[bix]
                    bc_act = self.live_labels.act[bix]
                    pred_bc = self.actor(bc_obs)
                    with torch.no_grad():
                        q_t = self.critic.min_q(bc_obs, bc_act)
                        q_l = self.critic.min_q(bc_obs, pred_bc)
                        mask_bc = self._compute_bc_mask(q_t, q_l, last_qm)
                        q_gap = q_t - q_l
                    bc_loss = ((pred_bc - bc_act).square().sum(dim=-1) * mask_bc.float()).mean()
                    bc_term = self.lambda2 * bc_loss
                    actor_loss = rl_term + bc_term
                    last_bcl = bc_loss.detach()
                    last_bct = bc_term.detach()
                    last_acc = mask_bc.float().mean().detach()
                    last_gap = q_gap.mean().detach()
                else:
                    actor_loss = rl_term
                if use_sbc:
                    assert self.self_bc is not None and sbc_idx_buf is not None
                    six = sbc_idx_buf[p]
                    s_w = self.self_bc.w[six]
                    sbc_term = self.sbc_lambda * self_bc_loss(
                        self.actor, self.self_bc.obs[six], self.self_bc.act[six], s_w)
                    actor_loss = actor_loss + sbc_term
                    last_sbc = sbc_term.detach()
                    last_sbc_w = s_w.mean().detach()
                self.actor_opt.zero_grad(set_to_none=False)
                actor_loss.backward()
                self.actor_opt.step()
                self._polyak()
                last_al = actor_loss.detach()
                last_rl = rl_term.detach()
            out_cl.copy_(last_cl)
            out_qm.copy_(last_qm)
            out_tqm.copy_(last_tqm)
            out_al.copy_(last_al)
            out_rl.copy_(last_rl)
            if use_bc:
                out_bcl.copy_(last_bcl)
                out_bct.copy_(last_bct)
                out_acc.copy_(last_acc)
                out_gap.copy_(last_gap)
            if use_sbc:
                out_sbc.copy_(last_sbc)
                out_sbc_w.copy_(last_sbc_w)

        # Populate valid initial indices before warmup/capture
        idx_buf.copy_(torch.randint(0, replay.size, idx_buf.shape, device=dev))
        if use_bc:
            assert self.live_labels is not None and bc_idx_buf is not None
            bc_idx_buf.copy_(
                torch.randint(0, self.live_labels.size, bc_idx_buf.shape, generator=self.live_labels.rng, device=dev)
            )
        if use_sbc:
            assert self.self_bc is not None and sbc_idx_buf is not None
            self.self_bc.graph_indices(sbc_idx_buf, self.sbc_batch_size)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()

        self._cg_graph = graph
        self._cg_meta = (n_pairs, batch_size, use_bc, use_sbc)
        self._cg_bufs = {
            "sbc": out_sbc,
            "sbc_w": out_sbc_w,
            "idx": idx_buf,
            "cl": out_cl,
            "qm": out_qm,
            "tqm": out_tqm,
            "al": out_al,
            "rl": out_rl,
            "bcl": out_bcl,
            "bct": out_bct,
            "acc": out_acc,
            "gap": out_gap,
        }
        if bc_idx_buf is not None:
            self._cg_bufs["bc_idx"] = bc_idx_buf
        if sbc_idx_buf is not None:
            self._cg_bufs["sbc_idx"] = sbc_idx_buf

    def update_many(
        self,
        replay: GPUReplayBuffer,
        num_critic_updates: int,
        batch_size: int,
        collect_metrics: bool = False,
        log_grads: bool = False,
    ) -> Dict[str, float]:
        """Run `num_critic_updates` critic steps (and paired actor steps), using CUDAGraph when enabled."""
        use_bc = self.lambda2 > 0.0 and self.live_labels is not None and self.live_labels.size >= self.bc_batch_size
        use_sbc = self.sbc_lambda > 0 and self.self_bc is not None
        can_cg = (
            self.use_cudagraph
            and not log_grads
            and num_critic_updates >= self.policy_delay
            and num_critic_updates % self.policy_delay == 0
        )
        if can_cg:
            n_pairs = num_critic_updates // self.policy_delay
            meta = (n_pairs, batch_size, use_bc, use_sbc)
            if self._cg_graph is None or self._cg_meta != meta:
                self._init_cudagraph(replay, n_pairs, batch_size, use_bc, use_sbc)
            assert self._cg_graph is not None
            idx = self._cg_bufs["idx"]
            idx.copy_(torch.randint(0, replay.size, idx.shape, device=self.device))
            if use_bc:
                assert self.live_labels is not None
                bidx = self._cg_bufs["bc_idx"]
                bidx.copy_(
                    torch.randint(
                        0, self.live_labels.size, bidx.shape, generator=self.live_labels.rng, device=self.device
                    )
                )
            if use_sbc:
                assert self.self_bc is not None
                sidx = self._cg_bufs["sbc_idx"]
                self.self_bc.graph_indices(sidx, self.sbc_batch_size)
            self._cg_graph.replay()
            self.critic_updates += num_critic_updates
            self.actor_updates += n_pairs
            if collect_metrics:
                m: Dict[str, float] = {
                    "train/critic_loss": float(self._cg_bufs["cl"].item()),
                    "train/q_mean": float(self._cg_bufs["qm"].item()),
                    "train/target_q_mean": float(self._cg_bufs["tqm"].item()),
                    "train/actor_loss": float(self._cg_bufs["al"].item()),
                    "train/actor_rl_loss": float(self._cg_bufs["rl"].item()),
                }
                if use_bc:
                    acc = float(self._cg_bufs["acc"].item())
                    m.update(
                        {
                            "train/bc_loss": float(self._cg_bufs["bcl"].item()),
                            "train/actor_bc_term": float(self._cg_bufs["bct"].item()),
                            "train/accepted_demo_fraction": acc,
                            "train/bc_q_gap_mean": float(self._cg_bufs["gap"].item()),
                            "train/effective_bc_lambda": self.lambda2 * acc,
                        }
                    )
                else:
                    m["train/bc_loss"] = 0.0
                    m["train/actor_bc_term"] = 0.0
                m.update(self._sbc_metrics(self._cg_bufs["sbc"] if use_sbc else None,
                                           self._cg_bufs["sbc_w"] if use_sbc else None))
                self.last_metrics.update(m)
            return self.last_metrics

        for u in range(num_critic_updates):
            is_last = (collect_metrics or log_grads) and (u >= num_critic_updates - self.policy_delay)
            self.update(
                replay,
                batch_size,
                collect_metrics=(collect_metrics and is_last),
                log_grads=(log_grads and is_last),
            )
        return self.last_metrics

    def update(
        self,
        replay: GPUReplayBuffer,
        batch_size: int,
        collect_metrics: bool = False,
        log_grads: bool = False,
    ) -> Dict[str, float]:
        batch = replay.sample(batch_size)
        obs = batch["obs"]
        act = batch["act"]
        rew = batch["rew"]
        next_obs = batch["next_obs"]
        mask = batch["mask"]

        critic_loss, q_mean, target_q_mean = self._critic_step_eager(
            obs, act, rew, next_obs, mask, batch.get("next_tact"), batch.get("next_tvalid"))
        self.critic_updates += 1

        metrics: Dict[str, float] = {}
        if collect_metrics:
            metrics["train/critic_loss"] = float(critic_loss.item())
            metrics["train/q_mean"] = float(q_mean.item())
            metrics["train/target_q_mean"] = float(target_q_mean.item())

        if self.critic_updates % self.policy_delay == 0:
            use_bc = self.lambda2 > 0.0 and self.live_labels is not None and self.live_labels.size >= self.bc_batch_size
            if log_grads:
                pred_online = self.actor(obs)
                rl_term = -self.lambda1 * self._actor_q(obs, pred_online).mean()
                if use_bc:
                    assert self.live_labels is not None
                    bc_obs, bc_act = self.live_labels.sample(self.bc_batch_size)
                    pred_bc = self.actor(bc_obs)
                    with torch.no_grad():
                        q_teacher = self.critic.min_q(bc_obs, bc_act)
                        q_learner = self.critic.min_q(bc_obs, pred_bc)
                        mask_bc = self._compute_bc_mask(q_teacher, q_learner, q_mean)
                        q_gap = q_teacher - q_learner
                    bc_loss = ((pred_bc - bc_act).square().sum(dim=-1) * mask_bc.float()).mean()
                    bc_term = self.lambda2 * bc_loss
                    actor_loss = rl_term + bc_term
                    rl_g = torch.autograd.grad(rl_term, self._actor_params, retain_graph=True)
                    bc_g = torch.autograd.grad(bc_term, self._actor_params, retain_graph=True)
                    accepted = float(mask_bc.float().mean().item())
                    metrics.update(
                        {
                            "train/bc_loss": float(bc_loss.item()),
                            "train/actor_bc_term": float(bc_term.item()),
                            "train/accepted_demo_fraction": accepted,
                            "train/bc_q_gap_mean": float(q_gap.mean().item()),
                            "train/effective_bc_lambda": self.lambda2 * accepted,
                            "train/actor_rl_grad_norm": float(
                                torch.stack([g.detach().norm() for g in rl_g]).norm().item()
                            ),
                            "train/actor_bc_grad_norm": float(
                                torch.stack([g.detach().norm() for g in bc_g]).norm().item()
                            ),
                        }
                    )
                else:
                    actor_loss = rl_term
                    rl_g = torch.autograd.grad(rl_term, self._actor_params, retain_graph=True)
                    metrics.update(
                        {
                            "train/bc_loss": 0.0,
                            "train/actor_bc_term": 0.0,
                            "train/actor_rl_grad_norm": float(
                                torch.stack([g.detach().norm() for g in rl_g]).norm().item()
                            ),
                            "train/actor_bc_grad_norm": 0.0,
                        }
                    )
                actor_loss = actor_loss + self._add_sbc_eager()
                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_opt.step()
                self.actor_updates += 1
                self._polyak()
                metrics["train/actor_loss"] = float(actor_loss.item())
                metrics["train/actor_rl_loss"] = float(rl_term.item())
                metrics.update(self._sbc_metrics(*self._last_sbc))
            else:
                if use_bc:
                    assert self.live_labels is not None
                    bc_obs, bc_act = self.live_labels.sample(self.bc_batch_size)
                    actor_loss, rl_term, bc_loss, bc_term, accepted_t, q_gap_t = self._actor_bc_step_eager(
                        obs, bc_obs, bc_act, q_mean
                    )
                    self.actor_updates += 1
                    if collect_metrics:
                        accepted = float(accepted_t.item())
                        metrics.update(
                            {
                                "train/actor_loss": float(actor_loss.item()),
                                "train/actor_rl_loss": float(rl_term.item()),
                                "train/bc_loss": float(bc_loss.item()),
                                "train/actor_bc_term": float(bc_term.item()),
                                "train/accepted_demo_fraction": accepted,
                                "train/bc_q_gap_mean": float(q_gap_t.item()),
                                "train/effective_bc_lambda": self.lambda2 * accepted,
                            }
                        )
                        metrics.update(self._sbc_metrics(*self._last_sbc))
                else:
                    actor_loss, rl_term = self._actor_step_eager(obs)
                    self.actor_updates += 1
                    if collect_metrics:
                        metrics.update(
                            {
                                "train/actor_loss": float(actor_loss.item()),
                                "train/actor_rl_loss": float(rl_term.item()),
                                "train/bc_loss": 0.0,
                                "train/actor_bc_term": 0.0,
                            }
                        )
                        metrics.update(self._sbc_metrics(*self._last_sbc))

        if metrics:
            self.last_metrics.update(metrics)
        return self.last_metrics


@torch.no_grad()
def evaluate_policy(
    actor: Actor,
    eval_env: ManiSkillVectorEnv,
    eval_episodes: int,
    eval_seed: int,
    horizon: Optional[int] = None,
) -> Dict[str, float]:
    """Strictly standalone deterministic learner evaluation (never uses teacher/noise)."""
    if horizon is None:
        horizon = int(getattr(eval_env, "_max_episode_steps", 50))
    was_training = actor.training
    actor.eval()
    num_envs = eval_env.num_envs
    rounds = int(math.ceil(eval_episodes / num_envs))
    success_at_end = []
    success_once = []
    returns = []
    stage1_once = []
    graspC_once = []
    # PokeCube-v1 stages (roadmap_ibrl_compare_harder.md §11): grasp peg -> peg fits cube -> cube placed.
    stage_once = {k: [] for k in STAGE_KEYS}
    for r in range(rounds):
        obs, _ = eval_env.reset(seed=int(eval_seed) + r * 1000)
        final_info = None
        s1_seen = None
        gc_seen = None
        st_seen = {}
        for _ in range(horizon):
            act = actor(obs).clamp(-actor.action_high, actor.action_high)
            obs, _, _, _, infos = eval_env.step(act)
            if "stage1_success" in infos:
                v = infos["stage1_success"].bool()
                s1_seen = v if s1_seen is None else (s1_seen | v)
            if "is_cubeC_grasped" in infos:
                v = infos["is_cubeC_grasped"].bool()
                gc_seen = v if gc_seen is None else (gc_seen | v)
            for k in STAGE_KEYS:
                if k in infos:
                    v = infos[k].bool()
                    st_seen[k] = v if k not in st_seen else (st_seen[k] | v)
            if "final_info" in infos:
                final_info = infos["final_info"]
        assert final_info is not None and "episode" in final_info, "Expected episode metrics at horizon end"
        ep = final_info["episode"]
        success_at_end.append(ep["success_at_end"].float().cpu().numpy())
        success_once.append(ep["success_once"].float().cpu().numpy())
        returns.append(ep["return"].float().cpu().numpy())
        if s1_seen is not None:
            stage1_once.append(s1_seen.float().cpu().numpy())
        if gc_seen is not None:
            graspC_once.append(gc_seen.float().cpu().numpy())
        for k, v in st_seen.items():
            stage_once[k].append(v.float().cpu().numpy())

    if was_training:
        actor.train()
    s_end = np.concatenate(success_at_end)[:eval_episodes]
    s_once = np.concatenate(success_once)[:eval_episodes]
    ret = np.concatenate(returns)[:eval_episodes]
    out = {
        "eval/success_rate": float(s_end.mean()),
        "eval/success_once": float(s_once.mean()),
        "eval/mean_return": float(ret.mean()),
        "eval/episodes": int(len(s_end)),
    }
    if stage1_once:
        out["eval/stage1_once"] = float(np.concatenate(stage1_once)[:eval_episodes].mean())
    if graspC_once:
        out["eval/graspC_once"] = float(np.concatenate(graspC_once)[:eval_episodes].mean())
    for k, v in stage_once.items():
        if v:
            out[f"eval/{k}_once"] = float(np.concatenate(v)[:eval_episodes].mean())
    return out


def save_teacher_checkpoint(
    path: str | Path,
    actor: Actor,
    meta: Dict,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "obs_dim": actor.obs_dim,
            "act_dim": actor.act_dim,
            "hidden_dims": list(actor.hidden_dims),
            "action_high": actor.action_high,
            "dropout": getattr(actor, "dropout", 0.0),
            "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
            "meta": meta,
        },
        p,
    )
    meta_path = p.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
