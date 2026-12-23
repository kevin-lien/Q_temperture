"""exp6: SAC + Hard / Soft Live Q-filter BC on ManiSkill3 StackCube-v1 (roadmap/exp6_sac_lqbc.md).

Arms:
  - sac       : plain SAC (no teacher, no BC)
  - lqbc      : SAC + hard Live Q-filter BC:  1[Delta Q > 0] * ||mu_pi(s) - a^T||_2^2
  - soft_lqbc : SAC + soft Live Q-filter BC:  sigmoid(Delta Q / T) * ||mu_pi(s) - a^T||_2^2

where Delta Q(s) = min(Q1(s, a^T), Q2(s, a^T)) - min(Q1(s, mu_pi(s)), Q2(s, mu_pi(s))).
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import (  # noqa: E402
    DEFAULT_CONTROL_MODE,
    DEFAULT_ENV_ID,
    FrozenTeacher,
    GPULabelBuffer,
    GPUReplayBuffer,
    TwinCritic,
    evaluate_policy,
    make_stackcube_env,
    seed_everything,
)

TAIPEI_TZ = timezone(timedelta(hours=8))
ARMS = ("sac", "lqbc", "soft_lqbc", "const_bc", "soft_lcb", "soft_shuffle")
BC_ARMS = ("lqbc", "soft_lqbc", "const_bc", "soft_lcb", "soft_shuffle")   # arms with a live teacher label buffer and a BC term
# exp_ibrl: IBRL-style TD target. At s' the target critic also scores the frozen teacher's action; the bootstrap
# value is the teacher's Q with probability sigma((Q_T - Q_L) / T) ("soft", IBRL soft) or whenever Q_T > Q_L ("hard").
# The actor's own entropy is never in the target (backup_entropy=False), so this is a pure Q comparison.
BOOT_RULES = ("none", "soft", "hard")
LOG2 = math.log(2.0)


def taipei_now() -> str:
    return datetime.now(TAIPEI_TZ).isoformat(timespec="seconds")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(payload) + "\n")


class TanhGaussianActor(nn.Module):
    """Tanh-squashed Gaussian policy.

    forward(obs) returns deterministic tanh(mean) * action_high so evaluate_policy() works directly.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        log_std_min: float = -20.0,
        log_std_max: float = -1.6,
        log_std_init: float = -2.0,
        action_high: float = 1.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.log_std_init = float(log_std_init)
        self.action_high = float(action_high)

        layers = []
        prev = self.obs_dim
        for h in self.hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.mean_head = nn.Linear(prev, self.act_dim)
        self.log_std_head = nn.Linear(prev, self.act_dim)
        nn.init.constant_(self.log_std_head.bias, self.log_std_init)

    def _mean_log_std(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def mean_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic squashed mean mu_pi(s) = tanh(mean) * action_high (with gradient)."""
        mean, _ = self._mean_log_std(obs)
        return torch.tanh(mean) * self.action_high

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized sample and log_prob with exact tanh Jacobian correction (CUDAGraph-safe)."""
        mean, log_std = self._mean_log_std(obs)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        z = mean + std * eps
        y = torch.tanh(z)
        # Normal log_prob(z | mean, std) = -0.5 * (eps^2 + log(2*pi)) - log_std
        base_log_prob = (-0.5 * (eps.square() + math.log(2.0 * math.pi)) - log_std).sum(dim=-1)
        # log|det d(tanh(z))/dz| = sum_i 2 * (log(2) - z_i - softplus(-2*z_i))
        log_det = (2.0 * (LOG2 - z - F.softplus(-2.0 * z))).sum(dim=-1)
        log_prob = base_log_prob - log_det
        if self.action_high != 1.0:
            log_prob = log_prob - self.act_dim * math.log(self.action_high)
        return y * self.action_high, log_prob

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean_action(obs)


def compute_q_gap(
    critic: TwinCritic,
    obs: torch.Tensor,
    teacher_act: torch.Tensor,
    student_mean_act: torch.Tensor,
) -> torch.Tensor:
    """Delta Q(s) = min(Q1(s, a^T), Q2(s, a^T)) - min(Q1(s, mu_pi(s)), Q2(s, mu_pi(s)))."""
    return critic.min_q(obs, teacher_act) - critic.min_q(obs, student_mean_act)


def compute_arm_q_gap(
    critic: TwinCritic,
    obs: torch.Tensor,
    teacher_act: torch.Tensor,
    student_mean_act: torch.Tensor,
    arm: str,
) -> torch.Tensor:
    """soft_lcb (EXP_J1 method B'): the gap both critics agree on, min_i [Q_i(s, a^T) - Q_i(s, mu(s))] (a lower
    confidence bound on the teacher's advantage); every other arm: compute_q_gap."""
    if arm == "soft_lcb":
        q1t, q2t = critic(obs, teacher_act)
        q1s, q2s = critic(obs, student_mean_act)
        return torch.minimum(q1t - q1s, q2t - q2s)
    return compute_q_gap(critic, obs, teacher_act, student_mean_act)


def compute_bc_weights(q_gap: torch.Tensor, arm: str, temperature: float, const_weight: float = 0.33) -> torch.Tensor:
    """Hard indicator 1[Delta Q > 0] for lqbc, sigmoid(Delta Q / T) for soft_lqbc, or a constant weight for const_bc
    (EXP_M1-b ablation: same BC term on the same live teacher labels, no Q-filter)."""
    if arm == "const_bc":
        return torch.full_like(q_gap, float(const_weight))
    if arm == "lqbc":
        return (q_gap > 0.0).to(q_gap.dtype)
    if arm in ("soft_lqbc", "soft_lcb", "soft_shuffle"):
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        w = torch.sigmoid(torch.clamp(q_gap / temperature, -50.0, 50.0))
        if arm == "soft_shuffle":
            # exp_final_3b control: the same soft weights, randomly reassigned to the states of the batch, so the
            # per-step mean (and its schedule over training) is kept but the state-to-weight pairing is broken.
            # argsort(rand) instead of randperm: torch.rand is CUDA-graph safe.
            w = w[torch.argsort(torch.rand(w.shape[0], device=w.device))]
        return w
    raise ValueError(f"BC weights undefined for arm={arm!r}")


def sac_actor_teacher_payload(actor: "TanhGaussianActor", meta: Dict) -> Dict:
    """Frozen-teacher checkpoint (maniskill_core.FrozenTeacher / save_teacher_checkpoint format) of a SAC actor's
    deterministic mean action tanh(mean_head(backbone(s))): backbone Linear layers -> Actor.net.0 / net.2 ...,
    mean_head -> the last Linear. exp_final: good RL teachers are SAC dense-reward snapshots."""
    sd, out, i = actor.state_dict(), {}, 0
    for k in range(len(actor.hidden_dims)):
        out[f"net.{2 * k}.weight"] = sd[f"backbone.{2 * k}.weight"].detach().cpu().clone()
        out[f"net.{2 * k}.bias"] = sd[f"backbone.{2 * k}.bias"].detach().cpu().clone()
        i = 2 * k + 2
    out[f"net.{i}.weight"] = sd["mean_head.weight"].detach().cpu().clone()
    out[f"net.{i}.bias"] = sd["mean_head.bias"].detach().cpu().clone()
    return {"obs_dim": actor.obs_dim, "act_dim": actor.act_dim, "hidden_dims": list(actor.hidden_dims),
            "action_high": actor.action_high, "dropout": 0.0, "actor_state_dict": out, "meta": meta}


class SACLQBCAgent:
    """SAC with twin LayerNorm critic, auto-alpha, backup_entropy=False, and optional Hard/Soft LQBC."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        arm: str = "sac",
        hidden_dims: Sequence[int] = (256, 256),
        critic_layer_norm: bool = True,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        initial_alpha: float = 0.05,
        target_entropy: Optional[float] = None,
        backup_entropy: bool = False,
        policy_delay: int = 1,
        action_high: float = 1.0,
        log_std_max: float = -1.6,
        log_std_init: float = -2.0,
        lambda2: float = 1.0,
        bc_batch_size: int = 128,
        temperature: float = 0.1,
        live_labels: Optional[GPULabelBuffer] = None,
        bc_const_weight: float = 0.33,
        compile_updates: bool = True,
        q_normalize: bool = False,
        q_norm_floor: float = 1.0,
        boot_teacher: Optional[nn.Module] = None,
        boot_rule: str = "none",
        boot_temperature: float = 0.2,
        bootstrap_rule: Optional[str] = None,
    ) -> None:
        if bootstrap_rule is not None and boot_rule == "none":
            boot_rule = bootstrap_rule
        if arm not in ARMS:
            raise ValueError(f"Unknown arm: {arm!r}; expected one of {ARMS}")
        if arm in BC_ARMS and live_labels is None:
            raise ValueError(f"arm={arm!r} requires live_labels")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if backup_entropy:
            raise ValueError("exp6 locks backup_entropy=False")
        if boot_rule not in BOOT_RULES:
            raise ValueError(f"Unknown boot_rule: {boot_rule!r}; expected one of {BOOT_RULES}")
        if boot_rule != "none" and boot_teacher is None:
            raise ValueError(f"boot_rule={boot_rule!r} requires boot_teacher")
        if boot_temperature <= 0.0:
            raise ValueError(f"boot_temperature must be > 0, got {boot_temperature}")

        self.device = device
        self.arm = arm
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.backup_entropy = bool(backup_entropy)
        self.policy_delay = int(policy_delay)
        self.action_high = float(action_high)
        self.lambda2 = float(lambda2) if arm in BC_ARMS else 0.0
        self.bc_batch_size = int(bc_batch_size)
        self.temperature = float(temperature)
        self.bc_const_weight = float(bc_const_weight)
        # exp_final_3b_qnorm: divide the RL term of the actor loss by max(mean|Q(s, a_rl)|, floor) (TD3+BC style), so
        # the BC term's share no longer shrinks as Q grows. Only with a BC term; off = the exp6 actor loss unchanged.
        self.q_normalize = bool(q_normalize)
        self.q_norm_floor = float(q_norm_floor)
        self.live_labels = live_labels
        self.target_entropy = -float(act_dim) if target_entropy is None else float(target_entropy)
        # exp_ibrl bootstrap (see BOOT_RULES); boot_teacher is a frozen deterministic actor obs -> action.
        self.boot_teacher = boot_teacher
        self.boot_rule = boot_rule
        self.bootstrap_rule = boot_rule
        self.boot_temperature = float(boot_temperature)
        self._boot_use_total = torch.zeros((), dtype=torch.float64, device=device)   # teacher-Q picks (all updates)
        self._boot_count_total = torch.zeros((), dtype=torch.float64, device=device) # s' rows scored (= teacher queries)
        self._boot_rows_total = self._boot_count_total
        self._boot_last = (0.0, 0.0)

        self.actor = TanhGaussianActor(
            obs_dim,
            act_dim,
            hidden_dims,
            log_std_max=log_std_max,
            log_std_init=log_std_init,
            action_high=action_high,
        ).to(device)
        self.critic = TwinCritic(obs_dim, act_dim, hidden_dims, layer_norm=critic_layer_norm).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.log_alpha = torch.tensor([math.log(float(initial_alpha))], dtype=torch.float32, device=device, requires_grad=True)

        use_fused = device.type == "cuda"
        opt_kw = dict(lr=lr, capturable=use_fused, fused=use_fused) if use_fused else dict(lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), **opt_kw)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), **opt_kw)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], **opt_kw)

        self._critic_params = list(self.critic.parameters())
        self._critic_target_params = list(self.critic_target.parameters())
        self.critic_updates = 0
        self.actor_updates = 0
        self.last_metrics: Dict[str, float] = {}
        self.use_cudagraph = bool(compile_updates and device.type == "cuda")
        self._cg_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cg_meta: Optional[Tuple[int, int, bool]] = None
        self._cg_bufs: Dict[str, torch.Tensor] = {}
        self._last_boot_frac = torch.zeros((), dtype=torch.float32, device=device)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().squeeze(0)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return self.actor.mean_action(obs)
        return self.actor.sample(obs)[0]

    def _polyak(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(self._critic_target_params, self._critic_params, self.tau)

    def _bootstrap_q(self, next_obs: torch.Tensor, next_q_learner: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """IBRL target value at s' and the fraction of rows that took the teacher's Q (no grad; graph-safe)."""
        if self.boot_rule == "none":
            return next_q_learner, torch.zeros((), dtype=torch.float32, device=next_q_learner.device)
        assert self.boot_teacher is not None
        teacher_act = self.boot_teacher(next_obs).clamp(-self.action_high, self.action_high)
        q_teacher = self.critic_target.min_q(next_obs, teacher_act)
        gap = q_teacher - next_q_learner
        if self.boot_rule == "hard":
            use = gap > 0.0
        else:
            probs = torch.sigmoid(torch.clamp(gap / self.boot_temperature, -50.0, 50.0))
            use = torch.rand_like(probs) < probs
        use_f = use.float()
        self._boot_use_total += use_f.sum().to(torch.float64)
        self._boot_count_total += float(use_f.numel())
        return torch.where(use, q_teacher, next_q_learner), use_f.mean()

    def _critic_step(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs, act, rew, next_obs, mask = (
            batch["obs"],
            batch["act"],
            batch["rew"],
            batch["next_obs"],
            batch["mask"],
        )
        with torch.no_grad():
            next_act, _ = self.actor.sample(next_obs)
            next_q = self.critic_target.min_q(next_obs, next_act)
            next_q, boot_frac = self._bootstrap_q(next_obs, next_q)
            target = rew + mask * self.gamma * next_q
        self._last_boot_frac = boot_frac

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self._polyak()
        self.critic_updates += 1

        q_mean = 0.5 * (q1.detach().mean() + q2.detach().mean())
        return critic_loss.detach(), q_mean, target.detach().mean()

    def _rl_term(self, rl_loss: torch.Tensor, q_rl: torch.Tensor) -> torch.Tensor:
        """RL part of the actor loss next to a BC term; divided by max(mean|Q|, floor) when q_normalize is on."""
        if not self.q_normalize:
            return rl_loss
        return rl_loss / torch.clamp(q_rl.detach().abs().mean(), min=self.q_norm_floor)

    def _actor_and_alpha_step(self, obs: torch.Tensor) -> Dict[str, float]:
        use_bc = (
            self.arm in BC_ARMS
            and self.lambda2 > 0.0
            and self.live_labels is not None
            and self.live_labels.size >= self.bc_batch_size
        )

        # Freeze critic params so actor backward does not compute/store critic grads.
        for p in self._critic_params:
            p.requires_grad_(False)
        try:
            a_rl, log_prob = self.actor.sample(obs)
            q_rl = self.critic.min_q(obs, a_rl)
            alpha_val = self.alpha.detach()
            rl_loss = (alpha_val * log_prob - q_rl).mean()

            bc_loss_val = 0.0
            batch_accept_hard = 0.0
            batch_soft_w_mean = 0.0
            if use_bc:
                assert self.live_labels is not None
                bc_obs, bc_act = self.live_labels.sample(self.bc_batch_size)
                mu_bc = self.actor.mean_action(bc_obs)
                with torch.no_grad():
                    q_gap = compute_arm_q_gap(self.critic, bc_obs, bc_act, mu_bc.detach(), self.arm)
                    w_bc = compute_bc_weights(q_gap, self.arm, self.temperature, self.bc_const_weight)
                    batch_accept_hard = float((q_gap > 0.0).float().mean().item())
                    batch_soft_w_mean = float(
                        torch.sigmoid(torch.clamp(q_gap / self.temperature, -50.0, 50.0)).mean().item()
                    )
                sq_err = (mu_bc - bc_act).square().sum(dim=-1)
                bc_loss = (w_bc * sq_err).mean()
                actor_loss = self._rl_term(rl_loss, q_rl) + self.lambda2 * bc_loss
                bc_loss_val = float(bc_loss.detach().item())
            else:
                actor_loss = rl_loss

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()
        finally:
            for p in self._critic_params:
                p.requires_grad_(True)

        # Auto-tune entropy temperature alpha
        entropy = -log_prob.detach().mean()
        alpha_loss = self.alpha * (entropy - self.target_entropy)
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        self.actor_updates += 1

        out = {
            "train/actor_loss": float(actor_loss.detach().item()),
            "bc/rl_loss": float(rl_loss.detach().item()),
            "bc/bc_loss": bc_loss_val,
            "sac/alpha": float(self.alpha.detach().item()),
            "sac/entropy": float(entropy.item()),
        }
        if use_bc:
            out["bc/batch_accept_rate_hard"] = batch_accept_hard
            out["bc/batch_soft_weight_mean"] = batch_soft_w_mean
        return out

    def _init_cudagraph(
        self,
        replay: GPUReplayBuffer,
        num_critic_updates: int,
        batch_size: int,
        use_bc: bool,
    ) -> None:
        """Capture `num_critic_updates` critic+actor+alpha steps into a single CUDAGraph."""
        dev = self.device
        delay = self.policy_delay
        n_actor = num_critic_updates // delay
        idx_buf = torch.zeros((num_critic_updates, batch_size), dtype=torch.long, device=dev)
        bc_idx_buf = (
            torch.zeros((n_actor, self.bc_batch_size), dtype=torch.long, device=dev)
            if use_bc
            else None
        )
        out_cl = torch.zeros((), dtype=torch.float32, device=dev)
        out_qm = torch.zeros((), dtype=torch.float32, device=dev)
        out_tqm = torch.zeros((), dtype=torch.float32, device=dev)
        out_al = torch.zeros((), dtype=torch.float32, device=dev)
        out_rl = torch.zeros((), dtype=torch.float32, device=dev)
        out_bcl = torch.zeros((), dtype=torch.float32, device=dev)
        out_alpha = torch.zeros((), dtype=torch.float32, device=dev)
        out_ent = torch.zeros((), dtype=torch.float32, device=dev)
        out_acc = torch.zeros((), dtype=torch.float32, device=dev)
        out_sw = torch.zeros((), dtype=torch.float32, device=dev)
        out_boot = torch.zeros((), dtype=torch.float32, device=dev)

        def body() -> None:
            last_cl = out_cl
            last_qm = out_qm
            last_tqm = out_tqm
            last_al = out_al
            last_rl = out_rl
            last_bcl = out_bcl
            last_alpha = out_alpha
            last_ent = out_ent
            last_acc = out_acc
            last_sw = out_sw
            last_boot = out_boot
            a_step = 0
            for u in range(num_critic_updates):
                ix = idx_buf[u]
                o = replay.obs[ix]
                a = replay.act[ix]
                r = replay.rew[ix]
                no = replay.next_obs[ix]
                m = replay.mask[ix]

                with torch.no_grad():
                    next_a, _ = self.actor.sample(no)
                    next_q = self.critic_target.min_q(no, next_a)
                    next_q, last_boot = self._bootstrap_q(no, next_q)
                    target = r + m * self.gamma * next_q
                q1, q2 = self.critic(o, a)
                cl = F.mse_loss(q1, target) + F.mse_loss(q2, target)
                self.critic_opt.zero_grad(set_to_none=False)
                cl.backward()
                self.critic_opt.step()
                self._polyak()
                last_cl = cl.detach()
                last_qm = 0.5 * (q1.detach().mean() + q2.detach().mean())
                last_tqm = target.detach().mean()

                if (u + 1) % delay == 0:
                    a_rl, log_prob = self.actor.sample(o)
                    q_rl = self.critic.min_q(o, a_rl)
                    alpha_val = self.alpha.detach()
                    rl_loss = (alpha_val * log_prob - q_rl).mean()
                    if use_bc:
                        assert self.live_labels is not None and bc_idx_buf is not None
                        bix = bc_idx_buf[a_step]
                        bc_obs = self.live_labels.obs[bix]
                        bc_act = self.live_labels.act[bix]
                        mu_bc = self.actor.mean_action(bc_obs)
                        with torch.no_grad():
                            q_gap = compute_arm_q_gap(self.critic, bc_obs, bc_act, mu_bc.detach(), self.arm)
                            w_bc = compute_bc_weights(q_gap, self.arm, self.temperature, self.bc_const_weight)
                            last_acc = (q_gap > 0.0).float().mean()
                            last_sw = torch.sigmoid(torch.clamp(q_gap / self.temperature, -50.0, 50.0)).mean()
                        sq_err = (mu_bc - bc_act).square().sum(dim=-1)
                        bc_loss = (w_bc * sq_err).mean()
                        actor_loss = self._rl_term(rl_loss, q_rl) + self.lambda2 * bc_loss
                        last_bcl = bc_loss.detach()
                    else:
                        actor_loss = rl_loss
                    self.actor_opt.zero_grad(set_to_none=False)
                    actor_loss.backward()
                    self.actor_opt.step()

                    entropy = -log_prob.detach().mean()
                    alpha_loss = self.alpha * (entropy - self.target_entropy)
                    self.alpha_opt.zero_grad(set_to_none=False)
                    alpha_loss.backward()
                    self.alpha_opt.step()

                    last_al = actor_loss.detach()
                    last_rl = rl_loss.detach()
                    last_alpha = self.alpha.detach()
                    last_ent = entropy
                    a_step += 1

            out_cl.copy_(last_cl)
            out_qm.copy_(last_qm)
            out_tqm.copy_(last_tqm)
            out_al.copy_(last_al)
            out_rl.copy_(last_rl)
            out_alpha.copy_(last_alpha)
            out_ent.copy_(last_ent)
            out_boot.copy_(last_boot)
            if use_bc:
                out_bcl.copy_(last_bcl)
                out_acc.copy_(last_acc)
                out_sw.copy_(last_sw)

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
        self._boot_use_total.zero_()
        self._boot_rows_total.zero_()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()

        self._cg_graph = graph
        self._cg_meta = (num_critic_updates, batch_size, use_bc)
        self._cg_bufs = {
            "idx": idx_buf,
            "cl": out_cl,
            "qm": out_qm,
            "tqm": out_tqm,
            "al": out_al,
            "rl": out_rl,
            "bcl": out_bcl,
            "alpha": out_alpha,
            "ent": out_ent,
            "acc": out_acc,
            "sw": out_sw,
            "boot": out_boot,
        }
        if bc_idx_buf is not None:
            self._cg_bufs["bc_idx"] = bc_idx_buf

    def update_many(
        self,
        replay: GPUReplayBuffer,
        num_critic_updates: int,
        batch_size: int,
        collect_metrics: bool = False,
    ) -> Dict[str, float]:
        use_bc = (
            self.arm in BC_ARMS
            and self.lambda2 > 0.0
            and self.live_labels is not None
            and self.live_labels.size >= self.bc_batch_size
        )
        can_cg = (
            self.use_cudagraph
            and num_critic_updates >= self.policy_delay
            and num_critic_updates % self.policy_delay == 0
        )
        if can_cg:
            meta = (num_critic_updates, batch_size, use_bc)
            if self._cg_graph is None or self._cg_meta != meta:
                self._init_cudagraph(replay, num_critic_updates, batch_size, use_bc)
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
            self.actor_updates += num_critic_updates // self.policy_delay
            if collect_metrics:
                m: Dict[str, float] = {
                    "train/critic_loss": float(self._cg_bufs["cl"].item()),
                    "train/q_mean": float(self._cg_bufs["qm"].item()),
                    "train/target_q_mean": float(self._cg_bufs["tqm"].item()),
                    "train/actor_loss": float(self._cg_bufs["al"].item()),
                    "bc/rl_loss": float(self._cg_bufs["rl"].item()),
                    "bc/bc_loss": float(self._cg_bufs["bcl"].item()) if use_bc else 0.0,
                    "sac/alpha": float(self._cg_bufs["alpha"].item()),
                    "sac/entropy": float(self._cg_bufs["ent"].item()),
                }
                if use_bc:
                    m["bc/batch_accept_rate_hard"] = float(self._cg_bufs["acc"].item())
                    m["bc/batch_soft_weight_mean"] = float(self._cg_bufs["sw"].item())
                if self.boot_rule != "none":
                    m["exec/boot_teacher_fraction"] = float(self._cg_bufs["boot"].item())
                    m.update(self.boot_metrics())
                self.last_metrics.update(m)
            return self.last_metrics

        for u in range(num_critic_updates):
            batch = replay.sample(batch_size)
            cl, qm, tqm = self._critic_step(batch)
            is_last = collect_metrics and (u == num_critic_updates - 1)
            if self.critic_updates % self.policy_delay == 0:
                act_m = self._actor_and_alpha_step(batch["obs"])
                if is_last:
                    self.last_metrics.update(act_m)
            if is_last:
                self.last_metrics.update(
                    {
                        "train/critic_loss": float(cl.item()),
                        "train/q_mean": float(qm.item()),
                        "train/target_q_mean": float(tqm.item()),
                    }
                )
                if self.boot_rule != "none":
                    self.last_metrics["exec/boot_teacher_fraction"] = float(self._last_boot_frac.item())
                    self.last_metrics.update(self.boot_metrics(reset=False))
        return self.last_metrics

    def boot_metrics(self, reset: bool = True) -> Dict[str, float]:
        """Fraction of TD targets that used a^T since the last reset, and cumulative teacher queries."""
        if self.boot_rule == "none":
            return {}
        use_total = float(self._boot_use_total.item())
        rows_total = float(self._boot_count_total.item())
        d_use, d_rows = use_total - self._boot_last[0], rows_total - self._boot_last[1]
        if reset:
            self._boot_last = (use_total, rows_total)
        return {
            "exec/boot_teacher_fraction": d_use / d_rows if d_rows > 0 else 0.0,
            "exec/boot_teacher_fraction_total": use_total / max(rows_total, 1.0),
            "exec/teacher_boot_queries": rows_total,
        }

    @torch.no_grad()
    def compute_bc_diagnostics(self, sample_size: int = 2048) -> Dict[str, float]:
        """Low-variance snapshot of Q-gap, hard accept rate, and soft weights over live_labels."""
        if self.live_labels is None or self.live_labels.size == 0:
            return {}
        n = min(int(sample_size), self.live_labels.size)
        bc_obs, bc_act = self.live_labels.sample(n)
        mu_bc = self.actor.mean_action(bc_obs)
        q_gap = compute_arm_q_gap(self.critic, bc_obs, bc_act, mu_bc, self.arm)
        if not bool(torch.isfinite(q_gap).all()):
            raise FloatingPointError("Non-finite Delta Q in compute_bc_diagnostics")
        abs_gap = q_gap.abs()
        soft_w = torch.sigmoid(torch.clamp(q_gap / self.temperature, -50.0, 50.0))
        q_quantiles = torch.quantile(q_gap, torch.tensor([0.25, 0.50, 0.75], device=q_gap.device))
        abs_quantiles = torch.quantile(abs_gap, torch.tensor([0.25, 0.50, 0.75], device=q_gap.device))
        return {
            "bc/accept_rate_hard": float((q_gap > 0.0).float().mean().item()),
            "bc/soft_weight_mean": float(soft_w.mean().item()),
            "bc/soft_weight_std": float(soft_w.std(unbiased=False).item()),
            "bc/q_gap_mean": float(q_gap.mean().item()),
            "bc/q_gap_p25": float(q_quantiles[0].item()),
            "bc/q_gap_p50": float(q_quantiles[1].item()),
            "bc/q_gap_p75": float(q_quantiles[2].item()),
            "bc/abs_q_gap_mean": float(abs_gap.mean().item()),
            "bc/abs_q_gap_p25": float(abs_quantiles[0].item()),
            "bc/abs_q_gap_p50": float(abs_quantiles[1].item()),
            "bc/abs_q_gap_p75": float(abs_quantiles[2].item()),
        }

    def save(self, path: str | Path, meta: Dict) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": "sac_tanh_gaussian",
                "obs_dim": self.actor.obs_dim,
                "act_dim": self.actor.act_dim,
                "hidden_dims": list(self.actor.hidden_dims),
                "action_high": self.actor.action_high,
                "actor_state_dict": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
                "log_alpha": float(self.log_alpha.detach().cpu().item()),
                "meta": meta,
            },
            p,
        )
        p.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")

    def save_full(self, path: str | Path, meta: Dict) -> None:
        """Save both actor and critic weights for offline Q-filter / MC oracle analysis."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": "sac_lqbc_full",
                "obs_dim": self.actor.obs_dim,
                "act_dim": self.actor.act_dim,
                "hidden_dims": list(self.actor.hidden_dims),
                "action_high": self.actor.action_high,
                "log_std_min": self.actor.log_std_min,
                "log_std_max": self.actor.log_std_max,
                "log_std_init": self.actor.log_std_init,
                "critic_layer_norm": True,
                "actor_state_dict": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
                "critic_state_dict": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
                "critic_target_state_dict": {k: v.detach().cpu() for k, v in self.critic_target.state_dict().items()},
                "log_alpha": float(self.log_alpha.detach().cpu().item()),
                "temperature": float(self.temperature),
                "lambda2": float(self.lambda2),
                "meta": meta,
            },
            p,
        )
        p.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> None:
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--teacher", default=None, help="Path to frozen BC teacher .pt (required for lqbc/soft_lqbc)")
    parser.add_argument("--teacher-tag", default="none", help="Short teacher tag, e.g. n50, n100, none")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--wandb-group", default="exp6-sac-lqbc-3m")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-steps", type=int, default=3_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--utd", type=float, default=0.125)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bc-batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--label-buffer-size", type=int, default=1_000_000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--initial-alpha", type=float, default=0.05)
    parser.add_argument("--log-std-max", type=float, default=-1.6)
    parser.add_argument("--log-std-init", type=float, default=-2.0)
    parser.add_argument("--target-entropy", type=float, default=None)
    parser.add_argument("--policy-delay", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--bc-const-weight", type=float, default=0.33,
                        help="const_bc: fixed per-state BC weight (0.33 = soft_lqbc's mean weight in EXP_M1)")
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE)
    parser.add_argument("--reward-mode", default="sparse")
    parser.add_argument("--snapshot-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                        help="save a frozen-teacher snapshot (snapshots/step_*_sr_*.pt) at every eval with LO <= sr <= HI")
    parser.add_argument("--stop-after-success", type=float, default=None,
                        help="end the run early once an eval reaches this success and a snapshot exists")
    parser.add_argument("--save-full-ckpts", default=None,
                        help="comma-separated env steps at which to save full {actor,critic} ckpts in full_ckpts/")
    parser.add_argument("--teacher-prefill-steps", type=int, default=0,
                        help="execute frozen teacher for the first N env steps to prefill replay & label buffers")
    parser.add_argument("--q-normalize", action="store_true",
                        help="BC arms: divide the actor's RL term by max(mean|Q(s,a_rl)|, --q-norm-floor) (TD3+BC style)")
    parser.add_argument("--q-norm-floor", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.q_normalize and args.arm not in BC_ARMS:
        parser.error("--q-normalize needs a BC arm")

    if args.arm in BC_ARMS and not args.teacher:
        parser.error(f"--arm {args.arm} requires --teacher")

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    progress_path = out_dir / "terminal-progress.jsonl"
    run_json_path = out_dir / "run.json"

    train_env = make_stackcube_env(
        num_envs=args.num_envs,
        seed=args.seed,
        env_id=args.env_id,
        control_mode=args.control_mode,
        reward_mode=args.reward_mode,
        ignore_terminations=True,
    )
    eval_env = make_stackcube_env(
        num_envs=args.eval_envs,
        seed=10_000 + args.seed * 100,
        env_id=args.env_id,
        control_mode=args.control_mode,
        reward_mode=args.reward_mode,
        ignore_terminations=True,
    )

    obs, _ = train_env.reset(seed=args.seed)
    obs_dim = int(obs.shape[-1])
    act_dim = int(train_env.single_action_space.shape[0])
    hidden_dims = (args.hidden_dim, args.hidden_dim)

    teacher: Optional[FrozenTeacher] = None
    labels: Optional[GPULabelBuffer] = None
    if args.arm in BC_ARMS:
        teacher = FrozenTeacher(args.teacher, device=device)
        if teacher.actor.obs_dim != obs_dim or teacher.actor.act_dim != act_dim:
            raise ValueError(
                f"Teacher dims ({teacher.actor.obs_dim}, {teacher.actor.act_dim}) != env dims ({obs_dim}, {act_dim})"
            )
        labels = GPULabelBuffer(args.label_buffer_size, obs_dim, act_dim, device=device, seed=args.seed)

    agent = SACLQBCAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        device=device,
        arm=args.arm,
        hidden_dims=hidden_dims,
        critic_layer_norm=True,
        lr=args.lr,
        gamma=args.gamma,
        tau=args.tau,
        initial_alpha=args.initial_alpha,
        target_entropy=args.target_entropy,
        backup_entropy=False,
        policy_delay=args.policy_delay,
        log_std_max=args.log_std_max,
        log_std_init=args.log_std_init,
        lambda2=args.lambda2,
        bc_batch_size=args.bc_batch_size,
        temperature=args.temperature,
        live_labels=labels,
        bc_const_weight=args.bc_const_weight,
        q_normalize=args.q_normalize,
        q_norm_floor=args.q_norm_floor,
    )
    replay = GPUReplayBuffer(args.buffer_size, obs_dim, act_dim, device=device)

    commit = git_commit()
    started_at = taipei_now()
    run_name = args.run_name or (
        f"{args.arm}_{args.teacher_tag}_T{args.temperature:g}_s{args.seed}"
        if args.arm in ("soft_lqbc", "soft_shuffle")
        else f"{args.arm}_{args.teacher_tag}_s{args.seed}"
    )

    wandb_kwargs = dict(
        project=os.environ.get("WANDB_PROJECT", "RL-finalproject"),
        entity=os.environ.get("WANDB_ENTITY") or None,
        mode=os.environ.get("WANDB_MODE", "online"),
        dir=os.environ.get("WANDB_DIR", str(out_dir.parent / "wandb")),
        group=args.wandb_group,
        job_type="train",
        name=run_name,
        config={
            **vars(args),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "target_entropy_effective": agent.target_entropy,
            "lambda2_effective": agent.lambda2,
            "backup_entropy": False,
            "use_fixed_demos": False,
            "teacher_meta": teacher.meta if teacher is not None else None,
            "git_commit": commit,
            "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "save_full_ckpts": args.save_full_ckpts,
        "teacher_prefill_steps": int(args.teacher_prefill_steps),
        "started_at_taipei": started_at,
        },
    )
    try:
        run = wandb.init(**wandb_kwargs)
    except Exception as exc:
        if wandb_kwargs["mode"] != "offline":
            print(f"[warn] wandb.init(online) failed ({exc!r}); falling back to offline mode", file=sys.stderr, flush=True)
            wandb_kwargs["mode"] = "offline"
            run = wandb.init(**wandb_kwargs)
        else:
            raise

    run_state = {
        "status": "running",
        "arm": args.arm,
        "teacher_tag": args.teacher_tag,
        "teacher": str(Path(args.teacher).resolve()) if args.teacher else None,
        "seed": args.seed,
        "env_id": args.env_id,
        "control_mode": args.control_mode,
        "reward_mode": args.reward_mode,
        "max_env_steps": args.max_steps,
        "train_env_steps": 0,
        "gamma": args.gamma,
        "lr": args.lr,
        "utd": args.utd,
        "batch_size": args.batch_size,
        "bc_batch_size": args.bc_batch_size,
        "lambda2": agent.lambda2,
        "temperature": args.temperature,
        "bc_const_weight": args.bc_const_weight if args.arm == "const_bc" else None,
        "q_normalize": bool(args.q_normalize),
        "q_norm_floor": args.q_norm_floor if args.q_normalize else None,
        "initial_alpha": args.initial_alpha,
        "target_entropy": agent.target_entropy,
        "backup_entropy": False,
        "num_envs": args.num_envs,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "git_commit": commit,
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "wandb_url": run.url,
        "wandb_run_id": run.id,
        "save_full_ckpts": args.save_full_ckpts,
        "teacher_prefill_steps": int(args.teacher_prefill_steps),
        "started_at_taipei": started_at,
        "command": sys.argv,
    }
    write_json(run_json_path, run_state)

    updates_per_iter = max(1, int(round(args.num_envs * args.utd)))
    eval_seed = 10_000 + args.seed * 100
    env_steps = 0
    next_eval = args.eval_every
    t0 = time.perf_counter()
    last_eval_t = t0
    last_eval_steps = 0
    last_progress_t = t0
    last_eval_sr = None

    try:
        full_ckpt_steps = sorted(
            int(x.strip()) for x in (args.save_full_ckpts or "").split(",") if x.strip()
        )
        saved_full_ckpts: set[int] = set()
        n_snaps, stop_early = 0, False
        teacher_steps_total = 0
        window_teacher_steps = 0
        window_env_steps = 0
        while env_steps < args.max_steps and not stop_early:
            if args.teacher_prefill_steps > 0 and env_steps < args.teacher_prefill_steps:
                assert teacher is not None, "--teacher-prefill-steps requires --teacher"
                teacher_act = teacher.query(obs)
                exec_act = teacher_act
                if labels is not None:
                    labels.add_batch(obs, teacher_act)
                teacher_steps_total += args.num_envs
                window_teacher_steps += args.num_envs
            else:
                if env_steps < args.learning_starts:
                    exec_act = torch.empty((args.num_envs, act_dim), device=device).uniform_(-1.0, 1.0)
                else:
                    exec_act = agent.act(obs, deterministic=False)
                if teacher is not None and labels is not None:
                    teacher_act = teacher.query(obs)
                    labels.add_batch(obs, teacher_act)

            next_obs, rew, term, trunc, infos = train_env.step(exec_act)
            dones = torch.logical_or(term, trunc)
            real_next_obs = next_obs.clone()
            if "final_observation" in infos and dones.any():
                real_next_obs[dones] = infos["final_observation"][dones]
            mask = 1.0 - term.float()
            replay.add_batch(obs, exec_act, rew.float(), real_next_obs, mask)
            obs = next_obs
            env_steps += args.num_envs
            window_env_steps += args.num_envs

            need_eval = env_steps >= next_eval or env_steps >= args.max_steps
            effective_start = max(args.learning_starts, args.teacher_prefill_steps)
            if env_steps >= effective_start and replay.size >= args.batch_size:
                agent.update_many(replay, updates_per_iter, args.batch_size, collect_metrics=need_eval)

            now = time.perf_counter()
            if need_eval:
                ev = evaluate_policy(agent.actor, eval_env, args.eval_episodes, eval_seed=eval_seed)
                bc_diag = agent.compute_bc_diagnostics() if labels is not None else {}
                with torch.no_grad():
                    _, _eval_log_std = agent.actor._mean_log_std(obs)
                    policy_std = float(_eval_log_std.exp().mean().item())
                sps = (env_steps - last_eval_steps) / max(now - last_eval_t, 1e-6)
                avg_sps = env_steps / max(now - t0, 1e-6)
                last_eval_t = now
                last_eval_steps = env_steps
                last_eval_sr = ev["eval/success_rate"]

                row = {
                    "train_env_steps": env_steps,
                    "perf/sps": sps,
                    "perf/avg_sps": avg_sps,
                    "exec/teacher_fraction": float(window_teacher_steps / max(window_env_steps, 1)),
                    "exec/teacher_queries": float(teacher.queries if teacher is not None else 0),
                    "sac/policy_std": policy_std,
                    **ev,
                    **agent.last_metrics,
                    **bc_diag,
                }
                window_teacher_steps = 0
                window_env_steps = 0
                for k, v in row.items():
                    if isinstance(v, float) and not math.isfinite(v):
                        raise FloatingPointError(f"Non-finite metric {k}={v} at step {env_steps}")

                append_jsonl(metrics_path, row)
                wandb.log(row, step=env_steps)
                sr_now = ev["eval/success_rate"]
                if args.snapshot_range is not None and args.snapshot_range[0] <= sr_now <= args.snapshot_range[1]:
                    snap = out_dir / "snapshots" / f"step_{env_steps}_sr_{sr_now:.3f}.pt"
                    snap.parent.mkdir(parents=True, exist_ok=True)
                    smeta = {"source": "exp6_sac_lqbc snapshot", "arm": args.arm, "env_id": args.env_id,
                             "control_mode": args.control_mode, "reward_mode": args.reward_mode, "seed": args.seed,
                             "train_env_steps": env_steps, "eval_success_rate_128": sr_now,
                             "eval_success_once_128": ev["eval/success_once"], "saved_at_taipei": taipei_now()}
                    torch.save(sac_actor_teacher_payload(agent.actor, smeta), snap)
                    n_snaps += 1
                if args.stop_after_success is not None and sr_now >= args.stop_after_success and n_snaps > 0:
                    print(f"[{taipei_now()}] sr={sr_now:.3f} >= {args.stop_after_success} with {n_snaps} snapshot(s); "
                          "stopping early", flush=True)
                    stop_early = True
                for target_step in full_ckpt_steps:
                    if target_step not in saved_full_ckpts and env_steps >= target_step:
                        fmeta = {
                            "arm": args.arm,
                            "teacher_tag": args.teacher_tag,
                            "seed": args.seed,
                            "target_step": target_step,
                            "train_env_steps": env_steps,
                            "eval_success_rate": sr_now,
                            "eval_success_once": ev["eval/success_once"],
                            "accept_rate_hard": bc_diag.get("bc/accept_rate_hard"),
                            "soft_weight_mean": bc_diag.get("bc/soft_weight_mean"),
                            "env_id": args.env_id,
                            "control_mode": args.control_mode,
                            "reward_mode": args.reward_mode,
                            "temperature": args.temperature,
                            "lambda2": agent.lambda2,
                            "saved_at_taipei": taipei_now(),
                        }
                        agent.save_full(out_dir / "full_ckpts" / f"ckpt_{target_step}.pt", fmeta)
                        saved_full_ckpts.add(target_step)

                append_jsonl(
                    progress_path,
                    {
                        "timestamp": taipei_now(),
                        "train_env_steps": env_steps,
                        "sps": sps,
                        "average_sps": avg_sps,
                        "eval_success_rate": ev["eval/success_rate"],
                        "eval_success_once": ev["eval/success_once"],
                        "accept_rate_hard": bc_diag.get("bc/accept_rate_hard"),
                        "soft_weight_mean": bc_diag.get("bc/soft_weight_mean"),
                        "phase": "train",
                    },
                )
                last_progress_t = now
                next_eval += args.eval_every
            elif now - last_progress_t >= 15.0:
                avg_sps = env_steps / max(now - t0, 1e-6)
                append_jsonl(
                    progress_path,
                    {
                        "timestamp": taipei_now(),
                        "train_env_steps": env_steps,
                        "sps": avg_sps,
                        "average_sps": avg_sps,
                        "eval_success_rate": last_eval_sr,
                        "phase": "warmup" if env_steps < args.learning_starts else "train",
                    },
                )
                last_progress_t = now

        final_meta = {
            "arm": args.arm,
            "teacher_tag": args.teacher_tag,
            "seed": args.seed,
            "train_env_steps": env_steps,
            "final_eval_success_rate": last_eval_sr,
            "env_id": args.env_id,
            "control_mode": args.control_mode,
            "reward_mode": args.reward_mode,
            "temperature": args.temperature,
            "lambda2": agent.lambda2,
            "wandb_url": run.url,
            "saved_at_taipei": taipei_now(),
        }
        agent.save(out_dir / "final_actor.pt", final_meta)
        run_state.update(
            {
                "status": "completed",
                "train_env_steps": env_steps,
                "final_eval_success_rate": last_eval_sr,
                "teacher_queries_total": int(teacher.queries if teacher is not None else 0),
                "teacher_steps_total": int(teacher_steps_total),
                "elapsed_seconds": time.perf_counter() - t0,
                "finished_at_taipei": taipei_now(),
            }
        )
        write_json(run_json_path, run_state)
    except Exception as exc:
        run_state.update(
            {
                "status": "failed",
                "train_env_steps": env_steps,
                "error": repr(exc),
                "failed_at_taipei": taipei_now(),
            }
        )
        write_json(run_json_path, run_state)
        raise
    finally:
        train_env.close()
        eval_env.close()
        run.finish()


if __name__ == "__main__":
    main()
