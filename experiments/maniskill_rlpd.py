"""RLPD for ManiSkill3 StackCube (GPU batch), following repro/agents/reference_torch/rlpd.py.

Kept from the official RLPD learner (configs/fetchpush.yaml methods.rlpd):
  * SAC actor: tanh-Gaussian, 3x256 ReLU, state-dependent log-std clipped to [-20, 2], xavier init
  * 10 independent critics, 3x256, LayerNorm (eps 1e-6) before each ReLU, xavier init
  * TD target: a' ~ pi(s'), random 2-of-10 target subset (no replacement), min, no entropy backup
  * critic loss: MSE averaged over the ensemble and the batch; Polyak tau 0.005 after every critic step
  * actor: alpha * log pi - mean_ensemble Q on the last critic minibatch; automatic temperature
  * symmetric sampling: every minibatch = 128 online + 128 offline transitions

Changed for this experiment (roadmap/roadmap_ibrl_compare.md section 4.3):
  * UTD: same critic-update count as every other arm (Exp 2: 32 critic updates per 256 env steps)
    instead of RLPD's 20 per env step; one actor + temperature step every `actor_every` critic
    steps (2, the TD3 policy delay of the other arms).
  * offline data = deterministic rollouts of the Exp 2 teacher (no demonstrations exist).
  * gamma = 0.9 like every other arm.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _xavier_linear(n_in: int, n_out: int) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class TanhGaussianActor(nn.Module):
    """forward() = deterministic tanh(mean), so evaluate_policy() can use it like the TD3 Actor."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int] = (256, 256, 256),
                 log_std_min: float = -20.0, log_std_max: float = 2.0, action_high: float = 1.0) -> None:
        super().__init__()
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.action_high = float(action_high)
        layers, prev = [], obs_dim
        for h in self.hidden_dims:
            layers += [_xavier_linear(prev, h), nn.ReLU()]
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.mean = _xavier_linear(prev, act_dim)
        self.log_std = _xavier_linear(prev, act_dim)
        self.log_std_min, self.log_std_max = float(log_std_min), float(log_std_max)

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        h = self.backbone(obs)
        std = self.log_std(h).clamp(self.log_std_min, self.log_std_max).exp()
        return torch.distributions.Normal(self.mean(h), std)

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        dist = self.distribution(obs)
        z = dist.mean if deterministic else dist.rsample()
        action = torch.tanh(z)
        log_prob = (dist.log_prob(z) - 2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z))).sum(-1)
        return action * self.action_high, log_prob

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.sample(obs, deterministic=True)[0]


class EnsembleCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, num_critics: int = 10,
                 hidden_dims: Sequence[int] = (256, 256, 256), ln_eps: float = 1e-6) -> None:
        super().__init__()
        self.num_critics, self.ln_eps = int(num_critics), float(ln_eps)
        dims = [obs_dim + act_dim, *hidden_dims, 1]
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        self.scales, self.offsets = nn.ParameterList(), nn.ParameterList()
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            w = nn.Parameter(torch.empty(self.num_critics, a, b))
            for member in w:
                nn.init.xavier_uniform_(member)
            self.weights.append(w)
            self.biases.append(nn.Parameter(torch.zeros(self.num_critics, 1, b)))
            if i < len(dims) - 2:
                self.scales.append(nn.Parameter(torch.ones(self.num_critics, 1, b)))
                self.offsets.append(nn.Parameter(torch.zeros(self.num_critics, 1, b)))

    def forward(self, obs: torch.Tensor, act: torch.Tensor, indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Returns [members, batch]."""
        n = self.num_critics if indices is None else int(indices.shape[0])
        x = torch.cat([obs, act], -1).unsqueeze(0).expand(n, -1, -1)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            if indices is not None:
                w, b = w[indices], b[indices]
            x = torch.baddbmm(b, x, w)
            if i < last:
                s, o = self.scales[i], self.offsets[i]
                if indices is not None:
                    s, o = s[indices], o[indices]
                x = F.relu(F.layer_norm(x, (x.shape[-1],), eps=self.ln_eps) * s + o)
        return x.squeeze(-1)


class OfflineBuffer:
    """Teacher-rollout transitions on the GPU (written by maniskill_teacher_rollout.py)."""

    def __init__(self, path: str | Path, device: torch.device, max_steps: int = 0) -> None:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        n = int(payload["obs"].shape[0])
        if max_steps and max_steps > 0:
            if max_steps > n:
                raise ValueError(f"Requested {max_steps} offline steps but {path} has only {n}")
            n = int(max_steps)
        self.meta: Dict = dict(payload.get("meta", {}))
        self.obs = payload["obs"][:n].to(device)
        self.act = payload["act"][:n].to(device)
        self.rew = payload["rew"][:n].to(device)
        self.next_obs = payload["next_obs"][:n].to(device)
        self.mask = payload["mask"][:n].to(device)
        self.size = n
        self.device = device

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {"obs": self.obs[idx], "act": self.act[idx], "rew": self.rew[idx],
                "next_obs": self.next_obs[idx], "mask": self.mask[idx]}


class RLPDAgent:
    """Same interface as TD3Agent where the run loop needs it: act, update_many, actor, last_metrics."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        offline: OfflineBuffer,
        hidden_dims: Sequence[int] = (256, 256, 256),
        num_critics: int = 10,
        subset_size: int = 2,
        gamma: float = 0.9,
        tau: float = 0.005,
        lr: float = 3e-4,
        initial_temperature: float = 1.0,
        target_entropy: Optional[float] = None,
        actor_every: int = 2,
        online_batch: int = 128,
        offline_batch: int = 128,
    ) -> None:
        self.device = device
        self.offline = offline
        self.gamma, self.tau = float(gamma), float(tau)
        self.subset_size, self.num_critics = int(subset_size), int(num_critics)
        self.actor_every = int(actor_every)
        self.online_batch, self.offline_batch = int(online_batch), int(offline_batch)
        self.target_entropy = -act_dim / 2.0 if target_entropy is None else float(target_entropy)
        self.actor = TanhGaussianActor(obs_dim, act_dim, hidden_dims).to(device)
        self.critic = EnsembleCritic(obs_dim, act_dim, num_critics, hidden_dims).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(initial_temperature), device=device, requires_grad=True)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.critic_updates = 0
        self.actor_updates = 0
        self.last_metrics: Dict[str, float] = {}

    @torch.no_grad()
    def act(self, obs: torch.Tensor, expl_noise: float = 0.0, random_eps: float = 0.0) -> torch.Tensor:
        """RLPD explores by sampling its own policy (the TD3 noise arguments are ignored)."""
        return self.actor.sample(obs)[0]

    def _batch(self, replay) -> Dict[str, torch.Tensor]:
        on, off = replay.sample(self.online_batch), self.offline.sample(self.offline_batch)
        return {k: torch.cat([on[k], off[k]], 0) for k in on}

    def update_many(self, replay, num_critic_updates: int, batch_size: int,
                    collect_metrics: bool = False, log_grads: bool = False) -> Dict[str, float]:
        del batch_size, log_grads  # minibatch is always online_batch + offline_batch
        for _ in range(num_critic_updates):
            b = self._batch(replay)
            with torch.no_grad():
                next_a, _ = self.actor.sample(b["next_obs"])
                idx = torch.randperm(self.num_critics, device=self.device)[: self.subset_size]
                next_q = self.critic_target(b["next_obs"], next_a, idx).min(0).values
                target = b["rew"] + self.gamma * b["mask"] * next_q
            current = self.critic(b["obs"], b["act"])
            critic_loss = (current - target.unsqueeze(0)).square().mean()
            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            self.critic_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(self.critic_target.parameters()), list(self.critic.parameters()), self.tau)
            self.critic_updates += 1

            if self.critic_updates % self.actor_every == 0:
                for p in self.critic.parameters():
                    p.requires_grad_(False)
                try:
                    a, log_prob = self.actor.sample(b["obs"])
                    q = self.critic(b["obs"], a).mean(0)
                    actor_loss = (self.log_alpha.exp().detach() * log_prob - q).mean()
                    self.actor_opt.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    self.actor_opt.step()
                finally:
                    for p in self.critic.parameters():
                        p.requires_grad_(True)
                entropy = -log_prob.detach().mean()
                alpha_loss = self.log_alpha.exp() * (entropy - self.target_entropy)
                self.alpha_opt.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self.alpha_opt.step()
                self.actor_updates += 1
                if collect_metrics:
                    self.last_metrics.update({
                        "train/actor_loss": float(actor_loss.item()),
                        "train/entropy": float(entropy.item()),
                        "train/temperature": float(self.log_alpha.exp().item()),
                    })
            if collect_metrics:
                self.last_metrics.update({
                    "train/critic_loss": float(critic_loss.item()),
                    "train/q_mean": float(current.detach().mean().item()),
                    "train/target_q_mean": float(target.mean().item()),
                })
        return self.last_metrics

    def save(self, path: str | Path, meta: Dict) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": "rlpd_tanh_gaussian", "obs_dim": self.actor.obs_dim, "act_dim": self.actor.act_dim,
                    "hidden_dims": list(self.actor.hidden_dims),
                    "actor_state_dict": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
                    "meta": meta}, p)
