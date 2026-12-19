"""EXP_B8 learner (roadmap/EXP_B8_sac.md): SAC in place of the TD3-style learner of EXP_B4/B7.

Used by experiments/exp_b4_run.py with --algo sac. Everything that is not the learner stays as in EXP_B7: the arms
(who executes, which next action the TD target uses, LQBC labels), E1 schedule, replay with demos, teacher, eval.

SAC pieces:
  actor   tanh-Gaussian, trunk Linear-LayerNorm-ReLU x 2 (width --hidden, no dropout), heads mu and log_std
          (log_std squashed into [-5, 2], CleanRL / ManiSkill baseline); acting samples, eval uses tanh(mu)
  critic  the same twin critic as EXP_B7 (min of two), Polyak target critic; no target actor (standard SAC)
  target  y = r + disc * ( Q_t(s', a*) - alpha * log pi(a_L'|s') ),  a_L' ~ pi(.|s')
          a* = a_L' or the teacher's a_T(s') by the arm's bootstrap rule (IBRL soft: P(T) = sigmoid(b dQ / Q_max));
          the entropy bonus is the student's at s' in both cases (it is a property of the state under pi, so the
          IBRL choice stays a pure Q comparison)
  actor   alpha * log pi(a|s) - min Q(s, a), a ~ pi (reparameterized); LQBC adds the Q-filtered BC term on
          tanh(mu(s)) exactly as in EXP_B4
  alpha   learned: loss = -log_alpha * (log pi + H_target), H_target = -act_dim, alpha_0 = 1 (CleanRL / ManiSkill)
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.exp_b4_run import B4Agent, boot_use, lqbc_bc_loss

LOG2 = math.log(2.0)
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


class SACActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def params(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        ls = torch.tanh(self.log_std(h))
        return self.mu(h), LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (ls + 1.0)

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized a = tanh(mu + std eps) and log pi(a|s) (tanh change of variables)."""
        mu, ls = self.params(obs)
        x = mu + ls.exp() * torch.randn_like(mu)
        base = (-0.5 * ((x - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2.0 * math.pi)).sum(-1)
        return torch.tanh(x), base - (2.0 * (LOG2 - x - F.softplus(-2.0 * x))).sum(-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action tanh(mu): eval ("student alone, no noise") and the LQBC BC term."""
        return torch.tanh(self.params(obs)[0])


class B8SACAgent(B4Agent):
    def __init__(self, obs_dim: int, act_dim: int, device, *, alpha_init: float = 1.0,
                 target_entropy: Optional[float] = None, **kw) -> None:
        super().__init__(obs_dim, act_dim, device, **kw)
        lr, hidden = kw.get("lr", 1e-4), kw.get("hidden", 1024)
        self.actor = SACActor(obs_dim, act_dim, hidden).to(device)
        self.actor_t = None                                       # SAC: no target actor
        cuda = device.type == "cuda"
        okw = dict(lr=lr, capturable=cuda, fused=cuda) if cuda else dict(lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), **okw)
        self.log_alpha = torch.full((1,), math.log(alpha_init), device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], **okw)
        self.target_entropy = -float(act_dim) if target_entropy is None else float(target_entropy)
        self._t_params = list(self.critic_t.parameters())         # Polyak: critic only
        self._s_params = list(self.critic.parameters())
        for k in ("ent", "alpha"):
            self.m[k] = torch.zeros((), device=device)

    @torch.no_grad()
    def learner_action(self, obs: torch.Tensor, noise: bool) -> torch.Tensor:
        """noise=True: a ~ pi(.|s) (SAC exploration, no extra noise); noise=False: tanh(mu)."""
        return (self.actor.sample(obs)[0] if noise else self.actor(obs)).clamp(-1.0, 1.0)

    def _one_update(self, o, a, r, no, disc, tact) -> None:
        with torch.no_grad():
            alpha = self.log_alpha.exp()
            an, logp_n = self.actor.sample(no)
            q_l = self.critic_t.min_q(no, an)
            q_t = self.critic_t.min_q(no, tact)
            use = boot_use(self.boot, q_t, q_l, self.beta, self.q_max)
            y = r + disc * (torch.where(use, q_t, q_l) - alpha * logp_n)
        q1, q2 = self.critic(o, a)
        cl = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad(set_to_none=False)
        cl.backward()
        self.critic_opt.step()
        ap, logp = self.actor.sample(o)
        rl = (alpha * logp - self.critic.min_q(o, ap)).mean()
        if self.bc:
            bix = self.labels.sample_idx(self.bc_batch)
            bcl, bcm = lqbc_bc_loss(self.actor, self.critic, self.labels.obs[bix], self.labels.act[bix])
            alo = self.lambda1 * rl + self.lambda2 * bcl
        else:
            alo = rl
        self.actor_opt.zero_grad(set_to_none=False)
        alo.backward()
        self.actor_opt.step()
        tl = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=False)
        tl.backward()
        self.alpha_opt.step()
        self._polyak()
        with torch.no_grad():
            self.m["cl"].copy_(cl.detach())
            self.m["qm"].copy_(0.5 * (q1.mean() + q2.mean()))
            self.m["tqm"].copy_(y.mean())
            self.m["al"].copy_(alo.detach())
            self.m["boot_use"].add_(use.float().sum())
            self.m["boot_rows"].add_(float(use.numel()))
            self.m["ent"].copy_(-logp.detach().mean())
            self.m["alpha"].copy_(alpha.squeeze())
            if self.bc:
                self.m["bcl"].copy_(bcl.detach())
                self.m["bcm"].copy_(bcm)

    def train_metrics(self) -> Dict[str, float]:
        out = super().train_metrics()
        out.update({"sac/alpha": float(self.m["alpha"]), "sac/entropy": float(self.m["ent"])})
        return out

    def full_state(self) -> Dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "critic_t": self.critic_t.state_dict(), "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(), "log_alpha": self.log_alpha.detach().clone(),
                "alpha_opt": self.alpha_opt.state_dict(), "updates": self.updates}

    def load_full_state(self, s: Dict) -> None:
        for k in ("actor", "critic", "critic_t", "actor_opt", "critic_opt", "alpha_opt"):
            getattr(self, k).load_state_dict(s[k])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"].to(self.log_alpha.device))
        self.updates = int(s["updates"])
