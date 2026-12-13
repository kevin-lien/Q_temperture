"""Core GPU-native TD3 + Experiment 2 execution/BC primitives for ManiSkill3 StackCube-v1."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import experiments.maniskill_stack3cubes  # noqa: F401
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_ENV_ID = "StackCube-v1"
DEFAULT_CONTROL_MODE = "pd_ee_delta_pos"
DEFAULT_REWARD_MODE = "normalized_dense"
SELECTOR_MODES = ("learner", "random", "hard", "soft")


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
) -> ManiSkillVectorEnv:
    kwargs = dict(
        num_envs=num_envs,
        obs_mode="state",
        control_mode=control_mode,
        reward_mode=reward_mode,
        sim_backend="gpu",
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
) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(nn.ReLU())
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
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.action_high = float(action_high)
        self.net = _build_mlp(obs_dim, hidden_dims, act_dim, layer_norm=False)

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
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {
            "obs": self.obs[idx],
            "act": self.act[idx],
            "rew": self.rew[idx],
            "next_obs": self.next_obs[idx],
            "mask": self.mask[idx],
        }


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
        self.actor = Actor(obs_dim, act_dim, hidden_dims, action_high=action_high).to(device)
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
    ) -> None:
        if mode not in SELECTOR_MODES:
            raise ValueError(f"Unknown execution mode: {mode}")
        if (mode != "learner" or labels is not None) and teacher is None:
            raise ValueError("This execution mode requires a frozen teacher")
        if not 0.0 <= probability <= 1.0 or temperature <= 0.0:
            raise ValueError("Need 0 <= probability <= 1 and temperature > 0")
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

    def describe(self) -> Dict:
        info = {"mode": self.mode, "label": self.label}
        if self.mode == "random":
            info["teacher_probability"] = self.probability
        if self.mode == "soft":
            info["temperature"] = self.temperature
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
        if self.mode == "learner" and self.labels is None:
            self.total += n
            return learner_actions

        assert self.teacher is not None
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
        return torch.where(use.unsqueeze(-1), teacher_actions, learner_actions)

    def metrics(self) -> Dict[str, float]:
        if int(self._win_nonfinite.item()) > 0:
            raise FloatingPointError("Nonfinite Q gap in ActionSelector")
        self.teacher_total = int(self._teacher_total_gpu.item())
        values = {
            "exec/teacher_fraction_total": self.teacher_total / max(self.total, 1),
            "exec/teacher_queries": float(self.teacher.queries if self.teacher else 0),
        }
        if self._win_count > 0:
            c = float(self._win_count)
            values.update(
                {
                    "exec/teacher_fraction": float(self._win_use_sum.item()) / c,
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
    ) -> None:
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

        self.actor = Actor(obs_dim, act_dim, hidden_dims, action_high=action_high).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic = TwinCritic(obs_dim, act_dim, hidden_dims, layer_norm=critic_layer_norm).to(device)
        self.critic_target = copy.deepcopy(self.critic)

        use_fused = device.type == "cuda"
        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=actor_lr, capturable=use_fused, fused=use_fused
        )
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=critic_lr, capturable=use_fused, fused=use_fused
        )
        self._critic_params = list(self.critic.parameters())
        self._critic_target_params = list(self.critic_target.parameters())
        self._actor_params = list(self.actor.parameters())
        self._actor_target_params = list(self.actor_target.parameters())
        self.critic_updates = 0
        self.actor_updates = 0
        self.last_metrics: Dict[str, float] = {}
        self.use_cudagraph = bool(compile_updates and device.type == "cuda")
        self._cg_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cg_meta: Optional[Tuple[int, int, bool]] = None  # (n_pairs, batch_size, use_bc)
        self._cg_bufs: Dict[str, torch.Tensor] = {}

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

    def _polyak(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(self._critic_target_params, self._critic_params, self.tau)
            torch._foreach_lerp_(self._actor_target_params, self._actor_params, self.tau)

    def _critic_step_eager(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            noise = (torch.randn_like(act) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_act = (self.actor_target(next_obs) + noise).clamp(-self.action_high, self.action_high)
            target_q = self.critic_target.min_q(next_obs, next_act)
            target = rew + mask * self.gamma * target_q
        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        return critic_loss.detach(), (0.5 * (q1.detach().mean() + q2.detach().mean())), target.detach().mean()

    def _actor_step_eager(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_online = self.actor(obs)
        rl_term = -self.lambda1 * self.critic.q1(obs, pred_online).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        rl_term.backward()
        self.actor_opt.step()
        self._polyak()
        return rl_term.detach(), rl_term.detach()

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
        rl_term = -self.lambda1 * self.critic.q1(obs, pred_online).mean()
        pred_bc = self.actor(bc_obs)
        with torch.no_grad():
            q_teacher = self.critic.min_q(bc_obs, bc_act)
            q_learner = self.critic.min_q(bc_obs, pred_bc)
            mask_bc = self._compute_bc_mask(q_teacher, q_learner, q_mean)
            q_gap = q_teacher - q_learner
        bc_loss = ((pred_bc - bc_act).square().sum(dim=-1) * mask_bc.float()).mean()
        bc_term = self.lambda2 * bc_loss
        actor_loss = rl_term + bc_term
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
            for p in range(n_pairs):
                for d in range(delay):
                    ix = idx_buf[p, d]
                    o = replay.obs[ix]
                    a = replay.act[ix]
                    r = replay.rew[ix]
                    no = replay.next_obs[ix]
                    m = replay.mask[ix]
                    with torch.no_grad():
                        noise = (torch.randn_like(a) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                        na = (self.actor_target(no) + noise).clamp(-self.action_high, self.action_high)
                        target = r + m * self.gamma * self.critic_target.min_q(no, na)
                    q1, q2 = self.critic(o, a)
                    cl = F.mse_loss(q1, target) + F.mse_loss(q2, target)
                    self.critic_opt.zero_grad(set_to_none=False)
                    cl.backward()
                    self.critic_opt.step()
                    last_cl = cl.detach()
                    last_qm = 0.5 * (q1.detach().mean() + q2.detach().mean())
                    last_tqm = target.detach().mean()
                    last_o = o
                pred_online = self.actor(last_o)
                rl_term = -self.lambda1 * self.critic.q1(last_o, pred_online).mean()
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

        # Populate valid initial indices before warmup/capture
        idx_buf.copy_(torch.randint(0, replay.size, idx_buf.shape, device=dev))
        if use_bc:
            assert self.live_labels is not None and bc_idx_buf is not None
            bc_idx_buf.copy_(
                torch.randint(0, self.live_labels.size, bc_idx_buf.shape, generator=self.live_labels.rng, device=dev)
            )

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
        self._cg_meta = (n_pairs, batch_size, use_bc)
        self._cg_bufs = {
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
        can_cg = (
            self.use_cudagraph
            and not log_grads
            and num_critic_updates >= self.policy_delay
            and num_critic_updates % self.policy_delay == 0
        )
        if can_cg:
            n_pairs = num_critic_updates // self.policy_delay
            meta = (n_pairs, batch_size, use_bc)
            if self._cg_graph is None or self._cg_meta != meta:
                self._init_cudagraph(replay, n_pairs, batch_size, use_bc)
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

        critic_loss, q_mean, target_q_mean = self._critic_step_eager(obs, act, rew, next_obs, mask)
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
                rl_term = -self.lambda1 * self.critic.q1(obs, pred_online).mean()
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
                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_opt.step()
                self.actor_updates += 1
                self._polyak()
                metrics["train/actor_loss"] = float(actor_loss.item())
                metrics["train/actor_rl_loss"] = float(rl_term.item())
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
    for r in range(rounds):
        obs, _ = eval_env.reset(seed=int(eval_seed) + r * 1000)
        final_info = None
        s1_seen = None
        gc_seen = None
        for _ in range(horizon):
            act = actor(obs).clamp(-actor.action_high, actor.action_high)
            obs, _, _, _, infos = eval_env.step(act)
            if "stage1_success" in infos:
                v = infos["stage1_success"].bool()
                s1_seen = v if s1_seen is None else (s1_seen | v)
            if "is_cubeC_grasped" in infos:
                v = infos["is_cubeC_grasped"].bool()
                gc_seen = v if gc_seen is None else (gc_seen | v)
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
            "actor_state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
            "meta": meta,
        },
        p,
    )
    meta_path = p.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
