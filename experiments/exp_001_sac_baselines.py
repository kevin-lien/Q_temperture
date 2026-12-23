"""exp_001: SAC-backbone baselines (E1, JSRL, TGRL) on sparse StackCube-v1 with n75 BC teacher.

Shares the exact SAC backbone & hyperparameters locked in exp6 (experiments/exp6_sac_lqbc.py):
  - Actor : TanhGaussianActor (256x256, log_std_init=-2.0, log_std_max=-1.6)
  - Critic: TwinCritic (256x256, LayerNorm=True)
  - SAC   : gamma=0.99, tau=0.005, lr=3e-4, utd=0.125, batch_size=256, policy_delay=1,
            initial_alpha=0.05, target_entropy=-act_dim, backup_entropy=False, zero-demo.

Arms implemented here (compared against exp6's sac, lqbc, soft_lqbc on n75):
  - e1   : EMA linear teacher execution schedule (p0=0.6, probe_every=5, ema_alpha=0.02) + SAC
  - jsrl : JSRL-Curriculum teacher prefix execution (max_horizon=50, step=5, window=20, tol=0.1) + SAC
  - tgrl : Teacher-Guided RL (Shenfeld et al., ICML 2023) adapted for SAC + deterministic black-box
           teacher (MSE divergence + discounted Q_bc critic + auxiliary pure-RL actor + dual beta update
           with sparse-reward zero-return hold fix).

EXP_J1 arms (roadmap/EXP_J1_rollin_lqbc.md), both "teacher executes a prefix, student learns with a Q-filtered BC
term on live teacher labels"; the teacher's executed transitions go into the SAC replay buffer (as in JSRL):
  - roll_soft : method A = JSRL-Curriculum prefix (same schedule as jsrl) + soft LQBC (sigma(dQ/T), T 0.3)
  - qhand     : method B' = Q-handover: the teacher acts from the episode start until both critics agree the
                student is better (max_i [Q_i(s,a^T) - Q_i(s,mu(s))] < -eps for `patience` steps); then the student
                acts to the end (never back to the teacher). A fraction of lanes per episode is student-only.
                BC weight sigma(min_i [Q_i(s,a^T) - Q_i(s,mu(s))] / T) (arm soft_lcb of exp6_sac_lqbc).

Soft IBRL arm:
  - ibrl_soft : Soft Q-filter teacher action selection + Soft Q-filter TD bootstrap on SACLQBCAgent.
"""
from __future__ import annotations

import argparse
from collections import deque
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp6_sac_lqbc import (  # noqa: E402
    SACLQBCAgent,
    TanhGaussianActor,
)
from repro.jsrl import PrefixSchedule  # noqa: E402
from experiments.maniskill_core import (  # noqa: E402
    ActionSelector,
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
from repro.jsrl import add_jsrl_arguments, jsrl_kwargs  # noqa: E402

TAIPEI_TZ = timezone(timedelta(hours=8))
ARMS = ("e1", "jsrl", "tgrl", "roll_soft", "qhand", "ibrl_soft")
# ibrl_soft (exp_ibrl): IBRL with the soft Q comparison, on the exp6 SAC backbone. Execution: per step, the teacher
# acts with probability sigma((Q(s,a_T) - Q(s,a_L)) / T) (ActionSelector mode "soft"); TD target: at s' the target
# critic bootstraps from the teacher's action under the same soft rule (SACLQBCAgent boot_rule "soft").
ROLL_ARMS = ("roll_soft", "qhand")   # EXP_J1: teacher prefix + Q-filtered BC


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


class TGRLAgent:
    """SAC-backbone TGRL (Shenfeld et al., ICML 2023) for deterministic black-box teachers.

    Components:
      - actor     : teacher-guided TanhGaussianActor (minimizes SAC loss + teacher_coef * (d_curr + Q_bc))
      - actor_aux : pure-RL TanhGaussianActor (minimizes SAC loss only, sharing reward critic)
      - critic    : reward TwinCritic (+ target), identical to exp6 SAC
      - critic_bc : discounted future teacher-MSE TwinCritic (+ target), bootstrapped from critic_bc_target
      - teacher_coef (beta): scalar updated from rolling train return diff (main - aux), held constant
                             when both actors have 0 return (fixes sparse-reward premature decay).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        teacher_actor: nn.Module,
        hidden_dims: Sequence[int] = (256, 256),
        critic_layer_norm: bool = True,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        initial_alpha: float = 0.05,
        target_entropy: Optional[float] = None,
        log_std_max: float = -1.6,
        log_std_init: float = -2.0,
        action_high: float = 1.0,
        teacher_coef_init: float = 1.0,
        teacher_coef_step: float = 0.01,
        teacher_coef_max: float = 2.0,
        bc_discount: float = 0.99,
        compile_updates: bool = True,
    ) -> None:
        self.device = device
        self.teacher_actor = teacher_actor
        self.gamma = float(gamma)
        self.bc_discount = float(bc_discount)
        self.tau = float(tau)
        self.action_high = float(action_high)
        self.target_entropy = -float(act_dim) if target_entropy is None else float(target_entropy)

        self.teacher_coef_step = float(teacher_coef_step)
        self.teacher_coef_max = float(teacher_coef_max)
        self.teacher_coef = torch.tensor(float(teacher_coef_init), dtype=torch.float32, device=device)

        actor_kw = dict(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dims=hidden_dims,
            log_std_max=log_std_max,
            log_std_init=log_std_init,
            action_high=action_high,
        )
        self.actor = TanhGaussianActor(**actor_kw).to(device)
        self.actor_aux = TanhGaussianActor(**actor_kw).to(device)

        self.critic = TwinCritic(obs_dim, act_dim, hidden_dims, layer_norm=critic_layer_norm).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_bc = TwinCritic(obs_dim, act_dim, hidden_dims, layer_norm=critic_layer_norm).to(device)
        self.critic_bc_target = copy.deepcopy(self.critic_bc)
        for net in (self.critic_target, self.critic_bc_target):
            for p in net.parameters():
                p.requires_grad_(False)

        self.log_alpha = torch.tensor([math.log(float(initial_alpha))], dtype=torch.float32, device=device, requires_grad=True)
        self.log_alpha_aux = torch.tensor([math.log(float(initial_alpha))], dtype=torch.float32, device=device, requires_grad=True)

        use_fused = device.type == "cuda"
        opt_kw = dict(lr=lr, capturable=use_fused, fused=use_fused) if use_fused else dict(lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), **opt_kw)
        self.actor_aux_opt = torch.optim.Adam(self.actor_aux.parameters(), **opt_kw)
        self.critic_opt = torch.optim.Adam(
            list(self.critic.parameters()) + list(self.critic_bc.parameters()), **opt_kw
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], **opt_kw)
        self.alpha_aux_opt = torch.optim.Adam([self.log_alpha_aux], **opt_kw)

        self._critic_params = list(self.critic.parameters()) + list(self.critic_bc.parameters())
        self._critic_target_params = list(self.critic_target.parameters()) + list(self.critic_bc_target.parameters())

        self.critic_updates = 0
        self.actor_updates = 0
        self.last_metrics: Dict[str, float] = {}
        self.use_cudagraph = bool(compile_updates and device.type == "cuda")
        self._cg_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cg_meta: Optional[Tuple[int, int]] = None
        self._cg_bufs: Dict[str, torch.Tensor] = {}

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().squeeze(0)

    @property
    def alpha_aux(self) -> torch.Tensor:
        return self.log_alpha_aux.exp().squeeze(0)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False, aux: bool = False) -> torch.Tensor:
        net = self.actor_aux if aux else self.actor
        if deterministic:
            return net.mean_action(obs)
        return net.sample(obs)[0]

    def update_teacher_coef(self, main_return: float, aux_return: float) -> float:
        """Update global teacher_coef from rolling training returns (holds when both are 0)."""
        if main_return == 0.0 and aux_return == 0.0:
            return float(self.teacher_coef.item())
        cur = float(self.teacher_coef.item())
        if main_return > aux_return:
            nxt = min(self.teacher_coef_max, cur + self.teacher_coef_step)
        else:
            nxt = max(0.0, cur - self.teacher_coef_step)
        self.teacher_coef.fill_(nxt)
        return nxt

    def _polyak(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(self._critic_target_params, self._critic_params, self.tau)

    @torch.no_grad()
    def _teacher_act(self, obs: torch.Tensor) -> torch.Tensor:
        return self.teacher_actor(obs).clamp(-self.action_high, self.action_high)

    def _one_step(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        next_obs: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        # 1. Critics: reward critic + discounted teacher-MSE critic (fixed Bellman target)
        with torch.no_grad():
            next_a, _ = self.actor.sample(next_obs)
            next_q = self.critic_target.min_q(next_obs, next_a)
            target_r = rew + mask * self.gamma * next_q

            t_next_a = self._teacher_act(next_obs)
            next_mu = self.actor.mean_action(next_obs)
            d_next = (next_mu - t_next_a).square().sum(dim=-1)
            q1_bc_t, q2_bc_t = self.critic_bc_target(next_obs, next_a)
            next_q_bc = 0.5 * (q1_bc_t + q2_bc_t)
            target_bc = mask * self.bc_discount * (d_next + next_q_bc)

        q1, q2 = self.critic(obs, act)
        q1_bc, q2_bc = self.critic_bc(obs, act)
        cl_r = F.mse_loss(q1, target_r) + F.mse_loss(q2, target_r)
        cl_bc = F.mse_loss(q1_bc, target_bc) + F.mse_loss(q2_bc, target_bc)
        critic_loss = cl_r + cl_bc

        self.critic_opt.zero_grad(set_to_none=False)
        critic_loss.backward()
        self.critic_opt.step()
        self._polyak()

        # 2. Main teacher-guided actor
        a_rl, log_prob = self.actor.sample(obs)
        q_rl = self.critic.min_q(obs, a_rl)
        rl_loss = (self.alpha.detach() * log_prob - q_rl).mean()

        with torch.no_grad():
            t_act = self._teacher_act(obs)
        mu_curr = self.actor.mean_action(obs)
        d_curr = (mu_curr - t_act).square().sum(dim=-1)
        q1_bc_pi, q2_bc_pi = self.critic_bc(obs, a_rl)
        q_bc_pi = 0.5 * (q1_bc_pi + q2_bc_pi)
        # Scale future Q_bc by (1 - bc_discount) or keep raw? Paper keeps discounted sum directly.
        bc_obj = (d_curr + q_bc_pi).mean()
        actor_loss = rl_loss + self.teacher_coef * bc_obj

        self.actor_opt.zero_grad(set_to_none=False)
        actor_loss.backward()
        self.actor_opt.step()

        # 3. Auxiliary pure-RL actor (shares reward critic, zero teacher term)
        a_aux, log_prob_aux = self.actor_aux.sample(obs)
        q_aux = self.critic.min_q(obs, a_aux)
        actor_aux_loss = (self.alpha_aux.detach() * log_prob_aux - q_aux).mean()

        self.actor_aux_opt.zero_grad(set_to_none=False)
        actor_aux_loss.backward()
        self.actor_aux_opt.step()

        # 4. Auto-alpha updates for both actors
        ent = -log_prob.detach().mean()
        alpha_loss = self.alpha * (ent - self.target_entropy)
        self.alpha_opt.zero_grad(set_to_none=False)
        alpha_loss.backward()
        self.alpha_opt.step()

        ent_aux = -log_prob_aux.detach().mean()
        alpha_aux_loss = self.alpha_aux * (ent_aux - self.target_entropy)
        self.alpha_aux_opt.zero_grad(set_to_none=False)
        alpha_aux_loss.backward()
        self.alpha_aux_opt.step()

        return (
            cl_r.detach(),
            cl_bc.detach(),
            0.5 * (q1.detach().mean() + q2.detach().mean()),
            target_r.detach().mean(),
            actor_loss.detach(),
            rl_loss.detach(),
            d_curr.detach().mean(),
            q_bc_pi.detach().mean(),
            self.alpha.detach(),
            ent,
        )

    def _init_cudagraph(self, replay: GPUReplayBuffer, num_updates: int, batch_size: int) -> None:
        dev = self.device
        idx_buf = torch.zeros((num_updates, batch_size), dtype=torch.long, device=dev)
        names = ("cl_r", "cl_bc", "qm", "tqm", "al", "rl", "d_mse", "q_bc", "alpha", "ent")
        outs = {k: torch.zeros((), dtype=torch.float32, device=dev) for k in names}

        def body() -> None:
            last = None
            for u in range(num_updates):
                ix = idx_buf[u]
                last = self._one_step(replay.obs[ix], replay.act[ix], replay.rew[ix], replay.next_obs[ix], replay.mask[ix])
            assert last is not None
            for k, v in zip(names, last):
                outs[k].copy_(v)

        idx_buf.copy_(torch.randint(0, replay.size, idx_buf.shape, device=dev))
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
        self._cg_meta = (num_updates, batch_size)
        self._cg_bufs = {"idx": idx_buf, **outs}

    def update_many(
        self,
        replay: GPUReplayBuffer,
        num_critic_updates: int,
        batch_size: int,
        collect_metrics: bool = False,
    ) -> Dict[str, float]:
        if self.use_cudagraph:
            meta = (num_critic_updates, batch_size)
            if self._cg_graph is None or self._cg_meta != meta:
                self._init_cudagraph(replay, num_critic_updates, batch_size)
            assert self._cg_graph is not None
            self._cg_bufs["idx"].copy_(torch.randint(0, replay.size, self._cg_bufs["idx"].shape, device=self.device))
            self._cg_graph.replay()
            self.critic_updates += num_critic_updates
            self.actor_updates += num_critic_updates
            if collect_metrics:
                b = self._cg_bufs
                self.last_metrics.update(
                    {
                        "train/critic_loss": float(b["cl_r"].item()),
                        "tgrl/critic_bc_loss": float(b["cl_bc"].item()),
                        "train/q_mean": float(b["qm"].item()),
                        "train/target_q_mean": float(b["tqm"].item()),
                        "train/actor_loss": float(b["al"].item()),
                        "bc/rl_loss": float(b["rl"].item()),
                        "tgrl/bc_mse": float(b["d_mse"].item()),
                        "tgrl/q_bc_mean": float(b["q_bc"].item()),
                        "tgrl/teacher_coef": float(self.teacher_coef.item()),
                        "sac/alpha": float(b["alpha"].item()),
                        "sac/entropy": float(b["ent"].item()),
                    }
                )
            return self.last_metrics

        last = None
        for _ in range(num_critic_updates):
            batch = replay.sample(batch_size)
            last = self._one_step(batch["obs"], batch["act"], batch["rew"], batch["next_obs"], batch["mask"])
            self.critic_updates += 1
            self.actor_updates += 1
        if collect_metrics and last is not None:
            cl_r, cl_bc, qm, tqm, al, rl, d_mse, q_bc, alpha, ent = last
            self.last_metrics.update(
                {
                    "train/critic_loss": float(cl_r.item()),
                    "tgrl/critic_bc_loss": float(cl_bc.item()),
                    "train/q_mean": float(qm.item()),
                    "train/target_q_mean": float(tqm.item()),
                    "train/actor_loss": float(al.item()),
                    "bc/rl_loss": float(rl.item()),
                    "tgrl/bc_mse": float(d_mse.item()),
                    "tgrl/q_bc_mean": float(q_bc.item()),
                    "tgrl/teacher_coef": float(self.teacher_coef.item()),
                    "sac/alpha": float(alpha.item()),
                    "sac/entropy": float(ent.item()),
                }
            )
        return self.last_metrics

    def save(self, path: str | Path, meta: Dict) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": "tgrl_sac_tanh_gaussian",
                "obs_dim": self.actor.obs_dim,
                "act_dim": self.actor.act_dim,
                "hidden_dims": list(self.actor.hidden_dims),
                "action_high": self.actor.action_high,
                "actor_state_dict": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
                "actor_aux_state_dict": {k: v.detach().cpu() for k, v in self.actor_aux.state_dict().items()},
                "teacher_coef": float(self.teacher_coef.detach().cpu().item()),
                "meta": meta,
            },
            p,
        )
        p.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


class QHandover:
    """EXP_J1 method B': per-lane, once-per-episode handover from teacher to student, decided by the critics.

    At each step of an episode, a lane that is still on the teacher hands over when both critics agree that the
    student's mean action beats the teacher's action by more than eps (max_i [Q_i(s,a^T) - Q_i(s,mu(s))] < -eps)
    for `patience` consecutive steps; from then on the student acts until the episode ends. While the critics are
    unsure (early training, Q ~ 0) the teacher keeps the whole episode, like JSRL's first stage. A fraction
    `student_frac` of lanes is drawn each episode to be student-only from the start (they keep the start states
    trained). No handover before `allow` is set (warm-up: the critic is untrained).
    """

    def __init__(self, num_envs: int, horizon: int, device: torch.device, seed: int = 0,
                 student_frac: float = 0.2, eps: float = 0.05, patience: int = 2) -> None:
        if not 0.0 <= student_frac <= 1.0 or eps < 0.0 or patience < 1:
            raise ValueError("QHandover needs student_frac in [0, 1], eps >= 0, patience >= 1")
        self.n, self.horizon, self.device = int(num_envs), int(horizon), device
        self.student_frac, self.eps, self.patience = float(student_frac), float(eps), int(patience)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(20261219 + int(seed))
        self.total = 0
        self._teacher_gpu = torch.zeros((), dtype=torch.long, device=device)
        self._win_n = 0
        self._win_teacher_gpu = torch.zeros((), dtype=torch.long, device=device)
        self.episodes = 0
        self._hand_sum = 0.0     # handover step summed over teacher-start lanes (horizon if never)
        self._hand_cnt = 0
        self._never = 0
        self._last = {}
        self._start()

    def _start(self) -> None:
        self.t = 0
        self.student_only = torch.rand(self.n, generator=self.gen, device=self.device) < self.student_frac
        self.handed = self.student_only.clone()
        self.hand_step = torch.full((self.n,), self.horizon, dtype=torch.long, device=self.device)
        self.streak = torch.zeros(self.n, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def choose(self, critic: TwinCritic, obs: torch.Tensor, learner_act: torch.Tensor, teacher_act: torch.Tensor,
               student_mean: torch.Tensor, allow: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.t >= self.horizon:
            raise RuntimeError("QHandover episode ended: call end_episodes first")
        if allow:
            q1t, q2t = critic(obs, teacher_act)
            q1s, q2s = critic(obs, student_mean)
            gap_max = torch.maximum(q1t - q1s, q2t - q2s)
            if not bool(torch.isfinite(gap_max).all()):
                raise FloatingPointError("Nonfinite Q gap in QHandover")
            sure = gap_max < -self.eps
            self.streak = torch.where(sure & ~self.handed, self.streak + 1, torch.zeros_like(self.streak))
            new = (~self.handed) & (self.streak >= self.patience)
            self.hand_step = torch.where(new, torch.full_like(self.hand_step, self.t), self.hand_step)
            self.handed = self.handed | new
        use = ~self.handed
        self.t += 1
        k = use.long().sum()
        self.total += self.n
        self._teacher_gpu += k
        self._win_n += self.n
        self._win_teacher_gpu += k
        return torch.where(use.unsqueeze(-1), teacher_act, learner_act), use

    def end_episodes(self) -> None:
        if self.t != self.horizon:
            raise ValueError("QHandover requires complete synchronous episodes of the declared horizon")
        lanes = ~self.student_only
        c = int(lanes.sum().item())
        if c:
            self._hand_sum += float(self.hand_step[lanes].float().sum().item())
            self._hand_cnt += c
            self._never += int((self.hand_step[lanes] >= self.horizon).sum().item())
        self.episodes += self.n
        self._start()

    def metrics(self) -> Dict[str, float]:
        tt = int(self._teacher_gpu.item())
        m = {
            "exec/teacher_fraction_total": tt / max(self.total, 1),
            "exec/teacher_steps_total": float(tt),
            "qhand/completed_episodes": float(self.episodes),
        }
        if self._win_n:
            m["exec/teacher_fraction"] = int(self._win_teacher_gpu.item()) / self._win_n
            self._win_n = 0
            self._win_teacher_gpu.zero_()
        if self._hand_cnt:
            m["qhand/handover_step_mean"] = self._hand_sum / self._hand_cnt      # horizon = teacher kept it all
            m["qhand/never_handed_fraction"] = self._never / self._hand_cnt
            self._hand_sum, self._hand_cnt, self._never = 0.0, 0, 0
            self._last = {k: v for k, v in m.items() if k.startswith("qhand/")}
        else:
            m.update(self._last)
        return m


@torch.no_grad()
def evaluate_deployed_soft_ibrl(
    actor: TanhGaussianActor,
    critic: TwinCritic,
    teacher_actor: nn.Module,
    eval_env,
    eval_episodes: int,
    eval_seed: int,
    temperature: float,
    horizon: Optional[int] = None,
) -> Dict[str, float]:
    """Secondary deployed IBRL eval: deterministic mu_pi(s) vs a^T(s) via soft Q-filter."""
    if horizon is None:
        horizon = int(getattr(eval_env, "_max_episode_steps", 50))
    was_actor_training = actor.training
    was_critic_training = critic.training
    actor.eval()
    critic.eval()
    num_envs = eval_env.num_envs
    rounds = int(math.ceil(eval_episodes / num_envs))
    action_high = float(getattr(actor, "action_high", 1.0))
    success_at_end = []
    success_once = []
    returns = []
    teacher_fracs = []
    rng: Optional[torch.Generator] = None
    for r in range(rounds):
        obs, _ = eval_env.reset(seed=int(eval_seed) + r * 1000)
        if rng is None:
            rng = torch.Generator(device=obs.device)
            rng.manual_seed(int(eval_seed) + 777)
        final_info = None
        t_steps = torch.zeros(num_envs, dtype=torch.float32, device=obs.device)
        for _ in range(horizon):
            mu_act = actor(obs).clamp(-action_high, action_high)
            t_act = teacher_actor(obs).clamp(-action_high, action_high)
            gap = critic.min_q(obs, t_act) - critic.min_q(obs, mu_act)
            probs = torch.sigmoid(torch.clamp(gap / temperature, -50.0, 50.0))
            use_t = torch.rand(num_envs, generator=rng, device=obs.device) < probs
            act = torch.where(use_t.unsqueeze(-1), t_act, mu_act)
            t_steps += use_t.float()
            obs, _, _, _, infos = eval_env.step(act)
            if "final_info" in infos:
                final_info = infos["final_info"]
        assert final_info is not None and "episode" in final_info, "Expected episode metrics at horizon end"
        ep = final_info["episode"]
        success_at_end.append(ep["success_at_end"].float().cpu().numpy())
        success_once.append(ep["success_once"].float().cpu().numpy())
        returns.append(ep["return"].float().cpu().numpy())
        teacher_fracs.append((t_steps / float(horizon)).cpu().numpy())
    if was_actor_training:
        actor.train()
    if was_critic_training:
        critic.train()
    s_end = np.concatenate(success_at_end)[:eval_episodes]
    s_once = np.concatenate(success_once)[:eval_episodes]
    ret = np.concatenate(returns)[:eval_episodes]
    t_frac = np.concatenate(teacher_fracs)[:eval_episodes]
    return {
        "eval_deployed/success_rate": float(s_end.mean()),
        "eval_deployed/success_once": float(s_once.mean()),
        "eval_deployed/mean_return": float(ret.mean()),
        "eval_deployed/teacher_fraction": float(t_frac.mean()),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    add_jsrl_arguments(parser)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--teacher", required=True, help="Frozen BC teacher .pt path")
    parser.add_argument("--teacher-tag", default="n75")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--wandb-group", default="exp_001-sac-baselines-n75")
    parser.add_argument("--run-name", default=None)
    # Shared SAC hyperparameters (locked to exp6)
    parser.add_argument("--max-steps", type=int, default=3_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--utd", type=float, default=0.125)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--initial-alpha", type=float, default=0.05)
    parser.add_argument("--log-std-max", type=float, default=-1.6)
    parser.add_argument("--log-std-init", type=float, default=-2.0)
    parser.add_argument("--target-entropy", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE)
    parser.add_argument("--reward-mode", default="sparse")
    # E1 hyperparameters (matching exp3/exp4/exp5)
    parser.add_argument("--p0", type=float, default=0.6)
    parser.add_argument("--probe-every", type=int, default=5)
    parser.add_argument("--ema-alpha", type=float, default=0.02)
    parser.add_argument("--ema-form", default="linear")
    # TGRL hyperparameters
    parser.add_argument("--tgrl-coef-init", type=float, default=1.0)
    parser.add_argument("--tgrl-coef-step", type=float, default=0.01)
    parser.add_argument("--tgrl-coef-max", type=float, default=2.0)
    parser.add_argument("--tgrl-window-rounds", type=int, default=4)
    # EXP_J1 (roll_soft, qhand): soft LQBC term, as exp6 / exp_001 soft_lqbc
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--bc-batch-size", type=int, default=128)
    parser.add_argument("--label-buffer-size", type=int, default=1_000_000)
    parser.add_argument("--qhand-student-frac", type=float, default=0.2)
    parser.add_argument("--qhand-eps", type=float, default=0.05)
    parser.add_argument("--qhand-patience", type=int, default=2)
    # exp_ibrl (ibrl_soft): soft Q-comparison temperature for both execution and the TD-target bootstrap
    parser.add_argument("--ibrl-temperature", type=float, default=None,
                        help="ibrl_soft temperature (defaults to --temperature if omitted)")
    parser.add_argument("--ibrl-boot", choices=("soft", "hard", "none"), default="soft",
                        help="TD-target bootstrap rule of ibrl_soft (none = execution-only IBRL)")
    args = parser.parse_args(argv)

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
    horizon = int(getattr(train_env, "_max_episode_steps", 50))
    hidden_dims = (args.hidden_dim, args.hidden_dim)

    teacher = FrozenTeacher(args.teacher, device=device)
    if teacher.actor.obs_dim != obs_dim or teacher.actor.act_dim != act_dim:
        raise ValueError(
            f"Teacher dims ({teacher.actor.obs_dim}, {teacher.actor.act_dim}) != env dims ({obs_dim}, {act_dim})"
        )

    selector: Optional[ActionSelector] = None
    labels: Optional[GPULabelBuffer] = None
    prefix: Optional[PrefixSchedule] = None
    qhand: Optional[QHandover] = None
    roll_teacher_gpu = torch.zeros((), dtype=torch.long, device=device)   # no per-step host sync
    roll_win_gpu = torch.zeros((), dtype=torch.long, device=device)
    roll_total = 0
    roll_win_n = 0
    roll_teacher_total = 0
    if args.arm in ROLL_ARMS:
        labels = GPULabelBuffer(args.label_buffer_size, obs_dim, act_dim, device=device, seed=args.seed)
        agent = SACLQBCAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            arm="soft_lqbc" if args.arm == "roll_soft" else "soft_lcb",
            hidden_dims=hidden_dims,
            critic_layer_norm=True,
            lr=args.lr,
            gamma=args.gamma,
            tau=args.tau,
            initial_alpha=args.initial_alpha,
            target_entropy=args.target_entropy,
            backup_entropy=False,
            policy_delay=1,
            log_std_max=args.log_std_max,
            log_std_init=args.log_std_init,
            lambda2=args.lambda2,
            bc_batch_size=args.bc_batch_size,
            temperature=args.temperature,
            live_labels=labels,
        )
        if args.arm == "roll_soft":
            prefix = PrefixSchedule("jsrl_curriculum", seed=args.seed, num_envs=args.num_envs, **jsrl_kwargs(args, horizon))
        else:
            qhand = QHandover(args.num_envs, horizon, device, seed=args.seed, student_frac=args.qhand_student_frac,
                              eps=args.qhand_eps, patience=args.qhand_patience)
    elif args.arm == "e1":
        selector = ActionSelector(
            mode="ema",
            teacher=teacher,
            seed=args.seed,
            label="e1",
            device=device,
            num_envs=args.num_envs,
            probe_every=args.probe_every,
            ema_alpha=args.ema_alpha,
            p0=args.p0,
            ema_form=args.ema_form,
        )
        agent = SACLQBCAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            arm="sac",
            hidden_dims=hidden_dims,
            critic_layer_norm=True,
            lr=args.lr,
            gamma=args.gamma,
            tau=args.tau,
            initial_alpha=args.initial_alpha,
            target_entropy=args.target_entropy,
            backup_entropy=False,
            policy_delay=1,
            log_std_max=args.log_std_max,
            log_std_init=args.log_std_init,
        )
    elif args.arm == "ibrl_soft":
        ibrl_temp = args.ibrl_temperature if args.ibrl_temperature is not None else args.temperature
        selector = ActionSelector(
            mode="soft",
            teacher=teacher,
            seed=args.seed,
            temperature=ibrl_temp,
            label="ibrl_soft",
            device=device,
            num_envs=args.num_envs,
        )
        agent = SACLQBCAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            arm="sac",
            hidden_dims=hidden_dims,
            critic_layer_norm=True,
            lr=args.lr,
            gamma=args.gamma,
            tau=args.tau,
            initial_alpha=args.initial_alpha,
            target_entropy=args.target_entropy,
            backup_entropy=False,
            policy_delay=1,
            log_std_max=args.log_std_max,
            log_std_init=args.log_std_init,
            boot_teacher=teacher.actor,
            boot_rule=args.ibrl_boot,
            boot_temperature=ibrl_temp,
        )
    elif args.arm == "jsrl":
        selector = ActionSelector(
            mode="jsrl_curriculum",
            teacher=teacher,
            seed=args.seed,
            label="jsrl_curriculum",
            device=device,
            num_envs=args.num_envs,
            jsrl=jsrl_kwargs(args, horizon),
        )
        agent = SACLQBCAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            arm="sac",
            hidden_dims=hidden_dims,
            critic_layer_norm=True,
            lr=args.lr,
            gamma=args.gamma,
            tau=args.tau,
            initial_alpha=args.initial_alpha,
            target_entropy=args.target_entropy,
            backup_entropy=False,
            policy_delay=1,
            log_std_max=args.log_std_max,
            log_std_init=args.log_std_init,
        )
    else:  # tgrl
        agent = TGRLAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            teacher_actor=teacher.actor,
            hidden_dims=hidden_dims,
            critic_layer_norm=True,
            lr=args.lr,
            gamma=args.gamma,
            tau=args.tau,
            initial_alpha=args.initial_alpha,
            target_entropy=args.target_entropy,
            log_std_max=args.log_std_max,
            log_std_init=args.log_std_init,
            teacher_coef_init=args.tgrl_coef_init,
            teacher_coef_step=args.tgrl_coef_step,
            teacher_coef_max=args.tgrl_coef_max,
            bc_discount=args.gamma,
        )

    replay = GPUReplayBuffer(args.buffer_size, obs_dim, act_dim, device=device)

    commit = git_commit()
    started_at = taipei_now()
    run_name = args.run_name or (
        f"{args.arm}_{args.teacher_tag}_T{args.temperature:g}_s{args.seed}"
        if args.arm == "ibrl_soft"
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
            "backup_entropy": False,
            "use_fixed_demos": False,
            "teacher_meta": teacher.meta,
            "git_commit": commit,
            "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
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
        "teacher": str(Path(args.teacher).resolve()),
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
        "initial_alpha": args.initial_alpha,
        "log_std_max": args.log_std_max,
        "log_std_init": args.log_std_init,
        "backup_entropy": False,
        "temperature": args.temperature if args.arm in ("ibrl_soft", "roll_soft", "qhand") else None,
        "num_envs": args.num_envs,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "git_commit": commit,
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "wandb_url": run.url,
        "wandb_run_id": run.id,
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

    ep_returns = torch.zeros(args.num_envs, device=device)
    half = args.num_envs // 2
    tgrl_main_hist: deque = deque(maxlen=args.tgrl_window_rounds)
    tgrl_aux_hist: deque = deque(maxlen=args.tgrl_window_rounds)
    tgrl_last_main_ret = 0.0
    tgrl_last_aux_ret = 0.0
    tgrl_teacher_queries = 0

    try:
        while env_steps < args.max_steps:
            if args.arm == "tgrl":
                assert isinstance(agent, TGRLAgent)
                if env_steps < args.learning_starts:
                    exec_act = torch.empty((args.num_envs, act_dim), device=device).uniform_(-1.0, 1.0)
                else:
                    a_main = agent.act(obs[:half], deterministic=False, aux=False)
                    a_aux = agent.act(obs[half:], deterministic=False, aux=True)
                    exec_act = torch.cat([a_main, a_aux], dim=0)
            elif args.arm in ROLL_ARMS:
                assert labels is not None and isinstance(agent, SACLQBCAgent)
                if env_steps < args.learning_starts:
                    learner_act = torch.empty((args.num_envs, act_dim), device=device).uniform_(-1.0, 1.0)
                else:
                    learner_act = agent.act(obs, deterministic=False)
                teacher_act = teacher.query(obs)            # every step: live BC labels (as soft LQBC)
                labels.add_batch(obs, teacher_act)
                if prefix is not None:
                    use = torch.as_tensor(prefix.teacher_mask(), device=device)
                    exec_act = torch.where(use.unsqueeze(-1), teacher_act, learner_act)
                else:
                    assert qhand is not None
                    with torch.no_grad():
                        mu = agent.actor.mean_action(obs)
                    exec_act, use = qhand.choose(agent.critic, obs, learner_act, teacher_act, mu,
                                                 allow=env_steps >= args.learning_starts)
                k = use.long().sum()
                roll_teacher_gpu += k
                roll_win_gpu += k
                roll_total += args.num_envs
                roll_win_n += args.num_envs
            else:
                assert selector is not None and isinstance(agent, SACLQBCAgent)
                if env_steps < args.learning_starts:
                    learner_act = torch.empty((args.num_envs, act_dim), device=device).uniform_(-1.0, 1.0)
                else:
                    learner_act = agent.act(obs, deterministic=False)
                exec_act = selector.choose(agent.critic, obs, learner_act)

            next_obs, rew, term, trunc, infos = train_env.step(exec_act)
            dones = torch.logical_or(term, trunc)
            real_next_obs = next_obs.clone()
            if "final_observation" in infos and dones.any():
                real_next_obs[dones] = infos["final_observation"][dones]
            mask = 1.0 - term.float()
            replay.add_batch(obs, exec_act, rew.float(), real_next_obs, mask)
            obs = next_obs
            env_steps += args.num_envs
            ep_returns += rew.reshape(-1).float()

            if bool(dones.any()):
                if not bool(dones.all()):
                    raise RuntimeError("exp_001 requires synchronous fixed-horizon episode ends (ignore_terminations=True)")
                if args.arm == "e1":
                    assert selector is not None
                    selector.end_round(infos["final_info"]["episode"]["success_at_end"])
                elif args.arm == "jsrl":
                    assert selector is not None and selector.jsrl is not None
                    selector.jsrl.end_episodes(ep_returns.cpu().numpy())
                elif args.arm == "roll_soft":
                    assert prefix is not None
                    prefix.end_episodes(ep_returns.cpu().numpy())
                elif args.arm == "qhand":
                    assert qhand is not None
                    qhand.end_episodes()
                elif args.arm == "ibrl_soft":
                    pass   # per-step soft Q comparison: no episode-level state
                else:  # tgrl
                    assert isinstance(agent, TGRLAgent)
                    r_main = float(ep_returns[:half].mean().item())
                    r_aux = float(ep_returns[half:].mean().item())
                    tgrl_main_hist.append(r_main)
                    tgrl_aux_hist.append(r_aux)
                    tgrl_last_main_ret = float(np.mean(tgrl_main_hist))
                    tgrl_last_aux_ret = float(np.mean(tgrl_aux_hist))
                    agent.update_teacher_coef(tgrl_last_main_ret, tgrl_last_aux_ret)
                ep_returns.zero_()

            need_eval = env_steps >= next_eval or env_steps >= args.max_steps
            if env_steps >= args.learning_starts and replay.size >= args.batch_size:
                agent.update_many(replay, updates_per_iter, args.batch_size, collect_metrics=need_eval)
                if args.arm == "tgrl":
                    # 2 teacher queries per update (obs and next_obs, batch_size each)
                    tgrl_teacher_queries += 2 * updates_per_iter * args.batch_size

            now = time.perf_counter()
            if need_eval:
                ev = evaluate_policy(agent.actor, eval_env, args.eval_episodes, eval_seed=eval_seed)
                ev_deployed = (
                    evaluate_deployed_soft_ibrl(
                        agent.actor,
                        agent.critic,
                        teacher.actor,
                        eval_env,
                        args.eval_episodes,
                        eval_seed=eval_seed,
                        temperature=args.temperature,
                        horizon=horizon,
                    )
                    if args.arm == "ibrl_soft"
                    else {}
                )
                with torch.no_grad():
                    _, _eval_log_std = agent.actor._mean_log_std(obs)
                    policy_std = float(_eval_log_std.exp().mean().item())
                sps = (env_steps - last_eval_steps) / max(now - last_eval_t, 1e-6)
                avg_sps = env_steps / max(now - t0, 1e-6)
                last_eval_t = now
                last_eval_steps = env_steps
                last_eval_sr = ev["eval/success_rate"]

                if args.arm in ROLL_ARMS:
                    roll_teacher_total = int(roll_teacher_gpu.item())
                    sel_m = {
                        "exec/teacher_fraction": int(roll_win_gpu.item()) / max(roll_win_n, 1),
                        "exec/teacher_fraction_total": roll_teacher_total / max(roll_total, 1),
                        "exec/teacher_steps_total": float(roll_teacher_total),
                        "exec/teacher_queries": float(teacher.queries),
                    }
                    roll_win_gpu.zero_()
                    roll_win_n = 0
                    if prefix is not None:
                        sel_m.update(prefix.metrics())
                    if qhand is not None:
                        sel_m.update({k: v for k, v in qhand.metrics().items() if k.startswith("qhand/")})
                    sel_m.update(agent.compute_bc_diagnostics())
                elif selector is not None:
                    sel_m = selector.metrics()
                else:
                    sel_m = {
                        "exec/teacher_fraction": 0.0,
                        "exec/teacher_fraction_total": 0.0,
                        "exec/teacher_steps_total": 0.0,
                        "exec/teacher_queries": float(tgrl_teacher_queries),
                    }
                tgrl_m = (
                    {
                        "tgrl/main_train_return": tgrl_last_main_ret,
                        "tgrl/aux_train_return": tgrl_last_aux_ret,
                        "tgrl/perf_diff": tgrl_last_main_ret - tgrl_last_aux_ret,
                    }
                    if args.arm == "tgrl"
                    else {}
                )

                boot_m = agent.boot_metrics() if hasattr(agent, "boot_metrics") else {}

                row = {
                    "train_env_steps": env_steps,
                    "perf/sps": sps,
                    "perf/avg_sps": avg_sps,
                    "sac/policy_std": policy_std,
                    **ev,
                    **ev_deployed,
                    **sel_m,
                    **boot_m,
                    **agent.last_metrics,
                    **tgrl_m,
                }
                for k, v in row.items():
                    if isinstance(v, float) and not math.isfinite(v):
                        raise FloatingPointError(f"Non-finite metric {k}={v} at step {env_steps}")

                append_jsonl(metrics_path, row)
                wandb.log(row, step=env_steps)
                append_jsonl(
                    progress_path,
                    {
                        "timestamp": taipei_now(),
                        "train_env_steps": env_steps,
                        "sps": sps,
                        "average_sps": avg_sps,
                        "eval_success_rate": ev["eval/success_rate"],
                        "eval_success_once": ev["eval/success_once"],
                        "teacher_fraction": sel_m.get("exec/teacher_fraction", 0.0),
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
            "wandb_url": run.url,
            "saved_at_taipei": taipei_now(),
        }
        agent.save(out_dir / "final_actor.pt", final_meta)
        run_state.update(
            {
                "status": "completed",
                "train_env_steps": env_steps,
                "final_eval_success_rate": last_eval_sr,
                "teacher_fraction_total": (int(roll_teacher_gpu.item()) / max(roll_total, 1)) if args.arm in ROLL_ARMS
                else (selector.teacher_total / max(selector.total, 1)) if selector is not None else 0.0,
                "teacher_steps_total": int(roll_teacher_gpu.item()) if args.arm in ROLL_ARMS
                else int(selector.teacher_total) if selector is not None else 0,
                "teacher_queries_total": int(teacher.queries) if args.arm in ROLL_ARMS
                else int(selector.teacher_queries_total()) if selector is not None else int(tgrl_teacher_queries),
                "teacher_boot_queries": (
                    agent.boot_metrics(reset=False).get("exec/teacher_boot_queries", 0.0)
                    if hasattr(agent, "boot_metrics")
                    else 0.0
                ),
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
