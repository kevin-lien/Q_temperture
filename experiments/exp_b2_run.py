"""EXP_B2 worker: IBRL (hard / soft) with or without TIGER on ManiSkill3 StackCube (state, sparse).

Plan: roadmap/EXP_B2_tiger_vs_ibrl.md. All arms share the TIGER paper's Table 4 backbone and the official
IBRL rules (github.com/hengyuan-hu/ibrl q_agent.py / train_rl.py):
  - actor 2 x 1024 (Linear, LayerNorm, Dropout 0.5, ReLU) + tanh; twin critic 2 x 1024 with LayerNorm
  - gamma 0.99, n-step 3, lr 1e-4, batch 256, one update per 2 env steps (UTD 0.5), actor:critic 1:1,
    exploration / target-smoothing std 0.1 clipped at 0.3, target tau 0.01, actor target in train mode
  - candidates a^RL (online actor + noise) and a^BC (first action of a freshly sampled flow-BC chunk) are
    compared with the target critic (min over the twin); hard = argmax, soft = P(BC) = sigmoid(beta dQ),
    beta = 10 on Q / Q_max (Q_max = lambda_env / (1 - gamma)); the same rule picks the TD-target action at
    s_{t+n}, where a^BC(s_{t+n}) is the sample drawn when the env was in that state (no re-query)
TIGER arms (--tiger) add the target pose to the observation (M1) and the reward
r' = lambda_T (m_{t+1} - m_t) + lambda_env r_env (M2); --pretrain adds GA-CQL pretraining on the demos (M3).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.tiger import (GOAL_DIM, TigerGuide, TorchMap, demo_episodes, ga_cql_term,  # noqa: E402
                               load_flow_bc, load_mapping, lookahead_m, relabel_demo_episode)

ARMS = ("ibrl_soft", "tiger_soft", "ibrl_hard", "tiger_hard", "tiger_soft_nopre")


def taipei_now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


# ----------------------------------------------------------------------------------------------
# Networks (Appendix E.1 heads, state input)
# ----------------------------------------------------------------------------------------------
class B2Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 1024, dropout: float = 0.5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.Dropout(dropout), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Dropout(dropout), nn.ReLU(),
            nn.Linear(hidden, act_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class B2Critic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 1024) -> None:
        super().__init__()

        def q():
            return nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.q1, self.q2 = q(), q()

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def min_q(self, obs, act):
        a, b = self.forward(obs, act)
        return torch.minimum(a, b)


def choose_teacher(q_teacher: torch.Tensor, q_learner: torch.Tensor, select: str, beta: float, q_max: float,
                   generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """IBRL selection between the two candidates: hard = argmax; soft = sample with P(BC) =
    softmax(beta * Q / Q_max) over {RL, BC} = sigmoid(beta * (Q_BC - Q_RL) / Q_max)."""
    if select == "hard":
        return q_teacher > q_learner
    p = torch.sigmoid((beta * (q_teacher - q_learner) / q_max).clamp(-50.0, 50.0))
    if generator is None:
        return torch.rand_like(p) < p
    return torch.rand(p.shape, device=p.device, generator=generator) < p


# ----------------------------------------------------------------------------------------------
# Replay with n-step targets
# ----------------------------------------------------------------------------------------------
class NStepReplay:
    """FIFO GPU replay of n-step rows: obs, act, R = sum_j gamma^j r_{t+j}, next = s_{t+k},
    disc = gamma^k (k = n, or fewer at the episode end), tact = a^BC sampled at s_{t+k}."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device) -> None:
        self.capacity, self.device, self.ptr, self.size = int(capacity), device, 0, 0
        z = lambda *s: torch.zeros(s, dtype=torch.float32, device=device)  # noqa: E731
        self.obs, self.next_obs = z(self.capacity, obs_dim), z(self.capacity, obs_dim)
        self.act, self.tact = z(self.capacity, act_dim), z(self.capacity, act_dim)
        self.rew, self.disc = z(self.capacity), z(self.capacity)

    def add(self, obs, act, rew, next_obs, disc, tact) -> None:
        n = obs.shape[0]
        rows = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        for buf, x in ((self.obs, obs), (self.act, act), (self.rew, rew), (self.next_obs, next_obs),
                       (self.disc, disc), (self.tact, tact)):
            buf[rows] = x.to(buf.dtype)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)


class NStepWindow:
    """Builds n-step rows from synchronous vector-env steps; flush() at the (synchronous) episode end."""

    def __init__(self, n: int, gamma: float) -> None:
        self.n, self.gamma = int(n), float(gamma)
        self.buf: List[Tuple[torch.Tensor, ...]] = []

    def _emit(self, i: int):
        recs = self.buf[i:i + self.n]
        R = torch.zeros_like(recs[0][2])
        for j, r in enumerate(recs):
            R = R + (self.gamma ** j) * r[2]
        disc = torch.full_like(R, self.gamma ** len(recs))
        return recs[0][0], recs[0][1], R, recs[-1][3], disc, recs[-1][4]

    def push(self, obs, act, rew, next_obs, next_tact) -> List[Tuple[torch.Tensor, ...]]:
        self.buf.append((obs, act, rew, next_obs, next_tact))
        if len(self.buf) < self.n:
            return []
        out = [self._emit(0)]
        self.buf.pop(0)
        return out

    def flush(self) -> List[Tuple[torch.Tensor, ...]]:
        out = [self._emit(i) for i in range(len(self.buf))]
        self.buf = []
        return out


def demo_nstep_rows(obs_aug: np.ndarray, act: np.ndarray, rew: np.ndarray, tact: np.ndarray,
                    n: int, gamma: float):
    """n-step rows of one demo episode. obs_aug [T+1, D], act/rew [T], tact [T+1, A] (a^BC at each state)."""
    T = act.shape[0]
    rows = {k: [] for k in ("obs", "act", "rew", "next_obs", "disc", "tact")}
    for t in range(T):
        k = min(n, T - t)
        rows["obs"].append(obs_aug[t])
        rows["act"].append(act[t])
        rows["rew"].append(sum(gamma ** j * rew[t + j] for j in range(k)))
        rows["next_obs"].append(obs_aug[t + k])
        rows["disc"].append(gamma ** k)
        rows["tact"].append(tact[t + k])
    return {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}


# ----------------------------------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------------------------------
class IBRLAgent:
    def __init__(self, obs_dim: int, act_dim: int, device, select: str, q_max: float, gamma: float = 0.99,
                 lr: float = 1e-4, hidden: int = 1024, dropout: float = 0.5, std: float = 0.1, clip: float = 0.3,
                 tau: float = 0.01, beta: float = 10.0, use_cudagraph: bool = True) -> None:
        self.device, self.select, self.q_max, self.gamma = device, select, float(q_max), gamma
        self.std, self.clip, self.tau, self.beta = std, clip, tau, beta
        self.actor = B2Actor(obs_dim, act_dim, hidden, dropout).to(device)
        self.critic = B2Critic(obs_dim, act_dim, hidden).to(device)
        self.actor_t = B2Actor(obs_dim, act_dim, hidden, dropout).to(device)
        self.critic_t = B2Critic(obs_dim, act_dim, hidden).to(device)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        for p in list(self.actor_t.parameters()) + list(self.critic_t.parameters()):
            p.requires_grad_(False)
        self.actor_t.train()  # IBRL: dropout stays on in the target actor ("we use actor dropout")
        cuda = device.type == "cuda"
        kw = dict(lr=lr, capturable=cuda, fused=cuda) if cuda else dict(lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), **kw)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), **kw)
        self.use_cudagraph = use_cudagraph and cuda
        self._graph = None
        self._graph_k = None
        self.updates = 0
        z = lambda: torch.zeros((), device=device)  # noqa: E731
        self.m = {k: z() for k in ("cl", "qm", "tqm", "al", "boot_use", "boot_rows")}
        self._t_params = list(self.actor_t.parameters()) + list(self.critic_t.parameters())
        self._s_params = list(self.actor.parameters()) + list(self.critic.parameters())

    # --- acting ---
    @torch.no_grad()
    def learner_action(self, obs: torch.Tensor, noise: bool) -> torch.Tensor:
        was = self.actor.training
        self.actor.eval()
        a = self.actor(obs)
        if was:
            self.actor.train()
        if noise:
            a = a + (torch.randn_like(a) * self.std).clamp(-self.clip, self.clip)
        return a.clamp(-1.0, 1.0)

    @torch.no_grad()
    def select_action(self, obs, a_learner, a_teacher, generator=None) -> Tuple[torch.Tensor, torch.Tensor]:
        q_l = self.critic_t.min_q(obs, a_learner)
        q_t = self.critic_t.min_q(obs, a_teacher)
        use = choose_teacher(q_t, q_l, self.select, self.beta, self.q_max, generator)
        return torch.where(use.unsqueeze(-1), a_teacher, a_learner), use

    # --- learning ---
    def _polyak(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(self._t_params, self._s_params, self.tau)

    def _one_update(self, o, a, r, no, disc, tact) -> None:
        with torch.no_grad():
            al = (self.actor_t(no) + (torch.randn_like(a) * self.std).clamp(-self.clip, self.clip)).clamp(-1, 1)
            q_l = self.critic_t.min_q(no, al)
            q_t = self.critic_t.min_q(no, tact)
            use = choose_teacher(q_t, q_l, self.select, self.beta, self.q_max)
            y = r + disc * torch.where(use, q_t, q_l)
        q1, q2 = self.critic(o, a)
        cl = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad(set_to_none=False)
        cl.backward()
        self.critic_opt.step()
        ap = (self.actor(o) + (torch.randn_like(a) * self.std).clamp(-self.clip, self.clip)).clamp(-1, 1)
        alo = -self.critic.min_q(o, ap).mean()
        self.actor_opt.zero_grad(set_to_none=False)
        alo.backward()
        self.actor_opt.step()
        self._polyak()
        with torch.no_grad():
            self.m["cl"].copy_(cl.detach())
            self.m["qm"].copy_(0.5 * (q1.mean() + q2.mean()))
            self.m["tqm"].copy_(y.mean())
            self.m["al"].copy_(alo.detach())
            self.m["boot_use"].add_(use.float().sum())
            self.m["boot_rows"].add_(float(use.numel()))

    def _body(self, replay: NStepReplay, idx: torch.Tensor) -> None:
        for u in range(idx.shape[0]):
            ix = idx[u]
            self._one_update(replay.obs[ix], replay.act[ix], replay.rew[ix], replay.next_obs[ix],
                             replay.disc[ix], replay.tact[ix])

    def update_many(self, replay: NStepReplay, k: int, batch: int) -> None:
        self.actor.train()
        if not self.use_cudagraph:
            idx = torch.randint(0, replay.size, (k, batch), device=self.device)
            self._body(replay, idx)
            self.updates += k
            return
        if self._graph is None or self._graph_k != (k, batch):
            self._idx = torch.randint(0, replay.size, (k, batch), device=self.device)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):  # warm-up updates before capture (counted below)
                    self._body(replay, self._idx)
            torch.cuda.current_stream().wait_stream(s)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._body(replay, self._idx)
            self._graph_k = (k, batch)
            self.warmup_updates = getattr(self, "warmup_updates", 0) + 2 * k
        self._idx.copy_(torch.randint(0, replay.size, self._idx.shape, device=self.device))
        self._graph.replay()
        self.updates += k

    def train_metrics(self) -> Dict[str, float]:
        out = {"train/critic_loss": float(self.m["cl"]), "train/q_mean": float(self.m["qm"]),
               "train/target_q_mean": float(self.m["tqm"]), "train/actor_loss": float(self.m["al"]),
               "train/q_over_qmax": float(self.m["qm"]) / self.q_max,
               "boot/teacher_frac": float(self.m["boot_use"]) / max(float(self.m["boot_rows"]), 1.0)}
        self.m["boot_use"].zero_()
        self.m["boot_rows"].zero_()
        return out

    def state(self) -> Dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}


# ----------------------------------------------------------------------------------------------
# GA-CQL pretraining (Sec. 4.3, Appendix C)
# ----------------------------------------------------------------------------------------------
def ga_cql_pretrain(agent: IBRLAgent, data: Dict[str, torch.Tensor], tmap: TorchMap, epochs: int = 90,
                    batch: int = 256, lam_cql: float = 1.0, alpha: float = 1.0, tau_cql: float = 1.0,
                    n_uniform: int = 10, n_pi: int = 10, seed: int = 0, log_every: int = 1) -> List[Dict]:
    """Critic: TD (Eq. 8, a ~ pi_RL at s'_{t+1}) + lam_cql * GA-CQL (Eq. 23, w = 1 - alpha r~, Eq. 9).
    Actor: maximise min Q(s', pi(s')). Proposals mu: n_uniform U[-1, 1], n_pi pi(s'_t) + noise, n_pi pi(s'_{t+1}) + noise."""
    dev = agent.device
    g = torch.Generator(device=dev)
    g.manual_seed(4242 + seed)
    n = data["obs"].shape[0]
    log = []
    agent.actor.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev, generator=g)
        stats = {"td": 0.0, "cql": 0.0, "actor": 0.0, "w_mean": 0.0, "q_data": 0.0, "n": 0}
        for s in range(0, n, batch):
            ix = perm[s:s + batch]
            o, a, r, no, msk = (data[k][ix] for k in ("obs", "act", "rew", "next_obs", "mask"))
            B, A = a.shape
            with torch.no_grad():
                an = (agent.actor_t(no) + (torch.randn_like(a) * agent.std).clamp(-agent.clip, agent.clip)).clamp(-1, 1)
                y = r + agent.gamma * msk * agent.critic_t.min_q(no, an)
                agent.actor.eval()
                pi_o = agent.actor(o).unsqueeze(1).expand(B, n_pi, A)
                pi_n = agent.actor(no).unsqueeze(1).expand(B, n_pi, A)
                agent.actor.train()
                props = torch.cat([
                    torch.rand((B, n_uniform, A), device=dev, generator=g) * 2 - 1,
                    (pi_o + (torch.randn((B, n_pi, A), device=dev, generator=g) * agent.std)).clamp(-1, 1),
                    (pi_n + (torch.randn((B, n_pi, A), device=dev, generator=g) * agent.std)).clamp(-1, 1)], dim=1)
                M = props.shape[1]
                o_rep = o.unsqueeze(1).expand(B, M, o.shape[1])
                w = 1.0 - alpha * lookahead_m(tmap, o_rep, props)
            q1, q2 = agent.critic(o, a)
            td = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            p1, p2 = agent.critic(o_rep.reshape(B * M, -1), props.reshape(B * M, A))
            cql = (ga_cql_term(p1.view(B, M), w, q1, tau_cql) + ga_cql_term(p2.view(B, M), w, q2, tau_cql)).mean()
            loss = td + lam_cql * cql
            agent.critic_opt.zero_grad(set_to_none=False)
            loss.backward()
            agent.critic_opt.step()
            alo = -agent.critic.min_q(o, agent.actor(o)).mean()
            agent.actor_opt.zero_grad(set_to_none=False)
            alo.backward()
            agent.actor_opt.step()
            agent._polyak()
            stats["td"] += float(td)
            stats["cql"] += float(cql)
            stats["actor"] += float(alo)
            stats["w_mean"] += float(w.mean())
            stats["q_data"] += float(0.5 * (q1.mean() + q2.mean()))
            stats["n"] += 1
        row = {"epoch": ep + 1, **{k: v / stats["n"] for k, v in stats.items() if k != "n"}, "updates": stats["n"]}
        log.append(row)
    return log


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(agent: IBRLAgent, bc, env, episodes: int, seed: int, mode: str, guide: Optional[TigerGuide],
             TH: int = 10, teacher_mode: str = "step") -> Dict[str, float]:
    """mode deployed: IBRL selection between pi_RL and BC (soft samples, as the official eval);
    mode student: pi_RL alone (TIGER arms still receive x^g from the BC every T_H steps)."""
    horizon = int(getattr(env, "_max_episode_steps", 50))
    N = env.num_envs
    gen = torch.Generator(device=agent.device)
    gen.manual_seed(int(seed))
    succ, once, tfrac = [], [], []
    for r in range(int(math.ceil(episodes / N))):
        obs, _ = env.reset(seed=int(seed) + r * 1000)
        final = None
        used = torch.zeros(N, device=agent.device)
        held = None
        for t in range(horizon):
            need_bc = mode == "deployed" or (guide is not None and t % TH == 0)
            if teacher_mode == "chunk":   # ablation: BC executes each sampled chunk open loop (0.28 teacher)
                if mode == "deployed" and (held is None or t % held.shape[1] == 0):
                    held = bc.sample(obs, generator=gen)
                chunk = held
            else:
                chunk = bc.sample(obs, generator=gen) if need_bc else None
            if guide is not None and t % TH == 0:
                guide.refresh(obs, chunk, torch.full((N,), t == 0, device=obs.device))
            x = guide.aug(obs) if guide is not None else obs
            a = agent.learner_action(x, noise=False)
            if mode == "deployed":
                a_t = chunk[:, t % chunk.shape[1]] if teacher_mode == "chunk" else chunk[:, 0]
                a, use = agent.select_action(x, a, a_t, generator=gen)
                used += use.float()
            obs, _, _, _, infos = env.step(a)
            if "final_info" in infos:
                final = infos["final_info"]["episode"]
        succ.append(final["success_at_end"].float())
        once.append(final["success_once"].float())
        tfrac.append(used / horizon)
    s = torch.cat(succ)[:episodes]
    out = {f"eval_{mode}/success": float(s.mean()), f"eval_{mode}/success_once": float(torch.cat(once)[:episodes].mean()),
           f"eval_{mode}/episodes": int(s.numel())}
    if mode == "deployed":
        out["eval_deployed/teacher_frac"] = float(torch.cat(tfrac)[:episodes].mean())
    return out


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def build_demo_data(demos, bc, tmap: Optional[TorchMap], tiger: bool, lam_tiger: float, lam_env: float,
                    n: int, gamma: float, TH: int, device, seed: int):
    """Demo rows (n-step, for the replay) and 1-step rows (for GA-CQL), in the arm's own observation/reward."""
    g = torch.Generator(device=device)
    g.manual_seed(9000 + seed)
    nstep, one = [], {k: [] for k in ("obs", "act", "rew", "next_obs", "mask")}
    stats = {"episodes": 0, "shaping_return_mean": 0.0}
    for ep in demo_episodes(demos):
        obs = torch.as_tensor(ep["obs"], dtype=torch.float32, device=device)
        chunks = bc.sample(obs, generator=g)                     # a^BC sample at every demo state
        tact = chunks[:, 0].cpu().numpy()
        if tiger:
            goals, r_t, rew = relabel_demo_episode(ep, chunks.cpu().numpy(), tmap, TH, lam_tiger, lam_env)
            obs_aug = np.concatenate([ep["obs"], goals], axis=1)
            stats["shaping_return_mean"] += float(r_t.sum())
        else:
            obs_aug, rew = ep["obs"], ep["rew"]
        nstep.append(demo_nstep_rows(obs_aug, ep["act"], rew, tact, n, gamma))
        T = ep["act"].shape[0]
        one["obs"].append(obs_aug[:-1])
        one["act"].append(ep["act"])
        one["rew"].append(rew)
        one["next_obs"].append(obs_aug[1:])
        one["mask"].append(ep["mask"])
        stats["episodes"] += 1
    stats["shaping_return_mean"] /= max(stats["episodes"], 1)
    cat = lambda rows, k: torch.as_tensor(np.concatenate([r[k] for r in rows]), dtype=torch.float32, device=device)  # noqa: E731
    nstep_t = {k: cat(nstep, k) for k in nstep[0]}
    one_t = {k: torch.as_tensor(np.concatenate(v), dtype=torch.float32, device=device) for k, v in one.items()}
    return nstep_t, one_t, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--select", required=True, choices=("hard", "soft"))
    ap.add_argument("--tiger", action="store_true")
    ap.add_argument("--pretrain", action="store_true")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--flow-bc", required=True)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--bc-eval", required=True, help="bc_eval.json from exp_b2_flow_bc.py (lambda_env)")
    ap.add_argument("--max-steps", type=int, default=3_000_000)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--eval-episodes", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--final-eval-episodes", type=int, default=512)
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--buffer-size", type=int, default=1_000_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--update-every", type=int, default=2, help="env steps per gradient update (Table 4 U)")
    ap.add_argument("--nstep", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--std", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--TH", type=int, default=10)
    ap.add_argument("--lambda-tiger", type=float, default=1.0)
    ap.add_argument("--pretrain-epochs", type=int, default=90)
    ap.add_argument("--no-cudagraph", action="store_true")
    # ablations (IBRL soft only): network width, teacher = BC chunk executed open loop (0.28), UTD via --update-every
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--teacher-mode", choices=("step", "chunk"), default="step")
    args = ap.parse_args()
    expected = {"ibrl_soft": ("soft", False, False), "tiger_soft": ("soft", True, True),
                "ibrl_hard": ("hard", False, False), "tiger_hard": ("hard", True, True),
                "tiger_soft_nopre": ("soft", True, False)}[args.arm]
    if (args.select, args.tiger, args.pretrain) != expected:
        ap.error(f"arm {args.arm} needs select/tiger/pretrain = {expected}")
    if args.tiger and args.teacher_mode != "step":
        ap.error("--teacher-mode chunk is an IBRL-only ablation (TIGER refreshes x^g from fresh chunks)")

    from experiments.maniskill_core import make_stackcube_env  # needs the simulator
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    metrics_path, run_path = out / "metrics.jsonl", out / "run.json"

    bc_eval = json.loads(Path(args.bc_eval).read_text())
    lam_env = float(bc_eval["eq5"]["lambda_env"]) if args.tiger else 1.0
    lam_t = args.lambda_tiger if args.tiger else 0.0
    q_max = lam_env / (1.0 - args.gamma)
    bc, bc_meta = load_flow_bc(args.flow_bc, dev)
    tmap = TorchMap(load_mapping(args.mapping), dev)

    train_env = make_stackcube_env(num_envs=args.num_envs, seed=args.seed, reward_mode="sparse")
    eval_env = make_stackcube_env(num_envs=args.eval_envs, seed=10_000 + 100 * args.seed, reward_mode="sparse")
    horizon = int(getattr(train_env, "_max_episode_steps", 50))
    obs, _ = train_env.reset(seed=args.seed)
    raw_dim, act_dim = int(obs.shape[-1]), int(train_env.single_action_space.shape[0])
    obs_dim = raw_dim + (GOAL_DIM if args.tiger else 0)
    guide = TigerGuide(tmap, args.num_envs, act_dim, TH=args.TH, device=dev) if args.tiger else None
    eval_guide = TigerGuide(tmap, args.eval_envs, act_dim, TH=args.TH, device=dev) if args.tiger else None

    agent = IBRLAgent(obs_dim, act_dim, dev, args.select, q_max, gamma=args.gamma, lr=args.lr, std=args.std,
                      beta=args.beta, hidden=args.hidden, use_cudagraph=not args.no_cudagraph)
    replay = NStepReplay(args.buffer_size, obs_dim, act_dim, dev)
    demos = torch.load(args.demos, map_location="cpu", weights_only=False)
    demo_n, demo_1, demo_stats = build_demo_data(demos, bc, tmap, args.tiger, lam_t, lam_env, args.nstep,
                                                 args.gamma, args.TH, dev, args.seed)
    replay.add(*(demo_n[k] for k in ("obs", "act", "rew", "next_obs", "disc", "tact")))

    run = {"status": "running", "arm": args.arm, "seed": args.seed, "select": args.select, "tiger": args.tiger,
           "pretrain": args.pretrain, "max_env_steps": args.max_steps, "train_env_steps": 0,
           "lambda_env": lam_env, "lambda_tiger": lam_t, "q_max": q_max, "obs_dim": obs_dim,
           "demo_rows": int(demo_n["obs"].shape[0]), "demo_stats": demo_stats, "bc": args.flow_bc,
           "bc_eval": {k: bc_eval[k] for k in ("chunk_mode", "step_mode", "eq5")}, "mapping": args.mapping,
           "config": vars(args), "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
           "started_at_taipei": taipei_now(), "command": sys.argv}
    write_json(run_path, run)
    eval_seed = 10_000 + 100 * args.seed
    t0 = time.perf_counter()
    env_steps = 0
    try:
        if args.pretrain:
            tp = time.perf_counter()
            run["pretrain_log"] = ga_cql_pretrain(agent, demo_1, tmap, epochs=args.pretrain_epochs, seed=args.seed)
            run["pretrain_updates"] = int(sum(r["updates"] for r in run["pretrain_log"]))
            run["pretrain_seconds"] = time.perf_counter() - tp
            write_json(run_path, run)

        def do_eval(step: int, extra: Dict) -> Dict:
            ev = {**evaluate(agent, bc, eval_env, args.eval_episodes, eval_seed, "deployed", eval_guide, args.TH,
                             args.teacher_mode),
                  **evaluate(agent, bc, eval_env, args.eval_episodes, eval_seed, "student", eval_guide, args.TH,
                             args.teacher_mode)}
            row = {"train_env_steps": step, **ev, **extra}
            append_jsonl(metrics_path, row)
            return row

        do_eval(0, {"phase": "after_pretrain" if args.pretrain else "init"})
        window = NStepWindow(args.nstep, args.gamma)
        gen = torch.Generator(device=dev)
        gen.manual_seed(1000 + args.seed)
        updates_per_step = args.num_envs // args.update_every
        next_eval = args.eval_every
        t_last, s_last = time.perf_counter(), 0
        pending = None
        m_cur = None
        win = {"exec_teacher": 0.0, "exec_rows": 0.0, "succ": [], "once": [], "shaping": [], "shaping_fail": [],
               "env_ret": [], "m_end": []}
        ep_shaping = torch.zeros(args.num_envs, device=dev)
        ep_env = torch.zeros(args.num_envs, device=dev)
        t_ep = 0
        held = None
        while env_steps < args.max_steps:
            if args.teacher_mode == "chunk":   # new chunk at the start of each T_a block, executed open loop
                if held is None or t_ep % held.shape[1] == 0:
                    held = bc.sample(obs, generator=gen)
                chunk, a_bc = held, held[:, t_ep % held.shape[1]]
            else:
                chunk = bc.sample(obs, generator=gen)
                a_bc = chunk[:, 0]
            if guide is not None and t_ep % args.TH == 0:
                guide.refresh(obs, chunk, torch.full((args.num_envs,), t_ep == 0, device=dev))
                m_cur = guide.m(obs)
            x = guide.aug(obs) if guide is not None else obs.clone()  # rows are held up to n steps
            if pending is not None:
                for row in window.push(*pending, x, a_bc):
                    replay.add(*row)
            a_rl = agent.learner_action(x, noise=True)
            a_exec, use = agent.select_action(x, a_rl, a_bc)
            win["exec_teacher"] += float(use.float().sum())
            win["exec_rows"] += use.numel()
            nobs, r_env, term, trunc, infos = train_env.step(a_exec)
            if bool(term.any()):
                raise RuntimeError("terminations must be ignored (n-step rows assume no early termination)")
            dones = trunc.bool()
            real = infos["final_observation"] if bool(dones.any()) else nobs
            r_env = r_env.float()
            r = r_env
            ep_env += r_env
            if guide is not None:
                m_next = guide.m(real)
                r_t = m_next - m_cur
                m_cur = m_next
                ep_shaping += r_t
                r = lam_t * r_t + lam_env * r_env
                if (t_ep + 1) % args.TH == 0:
                    win["m_end"].append(float(m_next.mean()))
            pending = (x, a_exec, r)
            t_ep += 1
            env_steps += args.num_envs
            if bool(dones.any()):
                if not bool(dones.all()) or t_ep != horizon:
                    raise RuntimeError("episodes must end together at the horizon")
                # teacher proposal at the final state (TD target): the cached one under the arm's teacher mode
                chunk_f = held if args.teacher_mode == "chunk" else bc.sample(real, generator=gen)
                tact_f = chunk_f[:, t_ep % chunk_f.shape[1]] if args.teacher_mode == "chunk" else chunk_f[:, 0]
                if guide is not None and t_ep % args.TH == 0:
                    guide.refresh(real, chunk_f, torch.zeros(args.num_envs, dtype=torch.bool, device=dev))
                x_f = guide.aug(real) if guide is not None else real.clone()
                for row in window.push(*pending, x_f, tact_f) + window.flush():
                    replay.add(*row)
                pending = None
                ep = infos["final_info"]["episode"]
                s = ep["success_at_end"].float()
                win["succ"].append(float(s.mean()))
                win["once"].append(float(ep["success_once"].float().mean()))
                win["env_ret"].append(float(ep_env.mean()))
                if guide is not None:
                    win["shaping"].append(float(ep_shaping.mean()))
                    if bool((s < 0.5).any()):
                        win["shaping_fail"].append(float(ep_shaping[s < 0.5].max()))
                ep_shaping.zero_()
                ep_env.zero_()
                t_ep = 0
            obs = nobs
            if env_steps >= args.learning_starts:
                agent.update_many(replay, updates_per_step, args.batch_size)
            if env_steps >= next_eval or env_steps >= args.max_steps:
                now = time.perf_counter()
                extra = {"perf/sps": (env_steps - s_last) / max(now - t_last, 1e-6),
                         "perf/avg_sps": env_steps / max(now - t0, 1e-6),
                         "perf/updates": agent.updates, "perf/replay_size": replay.size,
                         "exec/teacher_frac": win["exec_teacher"] / max(win["exec_rows"], 1.0),
                         "train/success_at_end": float(np.mean(win["succ"])) if win["succ"] else None,
                         "train/success_once": float(np.mean(win["once"])) if win["once"] else None,
                         "train/env_return": float(np.mean(win["env_ret"])) if win["env_ret"] else None,
                         **(agent.train_metrics() if agent.updates else {})}
                if guide is not None:
                    extra.update({"tiger/shaping_return": float(np.mean(win["shaping"])) if win["shaping"] else None,
                                  "tiger/shaping_fail_max": max(win["shaping_fail"]) if win["shaping_fail"] else None,
                                  "tiger/m_segment_end": float(np.mean(win["m_end"])) if win["m_end"] else None})
                row = do_eval(env_steps, extra)
                print(json.dumps({k: row[k] for k in ("train_env_steps", "eval_deployed/success", "eval_student/success",
                                                      "perf/sps")}), flush=True)
                win = {k: ([] if isinstance(v, list) else 0.0) for k, v in win.items()}
                t_last, s_last = time.perf_counter(), env_steps
                next_eval += args.eval_every
                run["train_env_steps"] = env_steps
                write_json(run_path, run)

        fe_seed = 50_000 + 1000 * args.seed
        final = {"eval_seed": fe_seed, "train_env_steps": env_steps,
                 **evaluate(agent, bc, eval_env, args.final_eval_episodes, fe_seed, "deployed", eval_guide, args.TH,
                            args.teacher_mode),
                 **evaluate(agent, bc, eval_env, args.final_eval_episodes, fe_seed, "student", eval_guide, args.TH,
                            args.teacher_mode)}
        write_json(out / "final_eval.json", final)
        torch.save(agent.state(), out / "final_agent.pt")
        run.update({"status": "completed", "train_env_steps": env_steps, "final_eval": final,
                    "updates": agent.updates, "warmup_updates": getattr(agent, "warmup_updates", 0),
                    "elapsed_seconds": time.perf_counter() - t0, "finished_at_taipei": taipei_now()})
        write_json(run_path, run)
    except Exception as exc:
        run.update({"status": "failed", "train_env_steps": env_steps, "error": repr(exc),
                    "failed_at_taipei": taipei_now()})
        write_json(run_path, run)
        raise
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
