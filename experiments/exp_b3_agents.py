"""EXP_B3 agents: one SAC-REDQ core with a Q2RL mode and an IBRL mode (roadmap/EXP_B3_q2rl_vs_ibrl.md §3, §4.2).

Ported from the official code (github.com/rai-opensource/q2rl @ d565ab0, JAX):
  backend/agents/q2rl_robosuite.py (Q2RLAgent_RS), backend/agents/ibrl_state.py (IBRLStateAgent), backend/agents/sac.py
  backend/networks/{mlp,actor_critic_nets}.py, experiments/configs/{sac,wsrl,train}_config.py

Shared core (both arms):
  - actor: MLP trunk -> Dense(mean), Dense(log_std); std = exp(log_std) clipped to [1e-5, 10]; tanh-squashed Gaussian
  - critic: 10 independent MLP trunks on concat(s, a) (flax vmap "ensemblize") followed by ONE Dense(1) head that all
    members share (Critic applies its Dense(1) outside the vmapped network)
  - MLP layer = Dense -> [Dropout] -> LayerNorm(eps 1e-6) -> activation, also after the last hidden layer;
    kernels orthogonal(sqrt 2) incl. the heads, biases 0 (init_fns[None] = orthogonal_init)
  - TD target: a' ~ pi(s') (sampled, dropout on), target critic, 2 of the 10 members drawn with replacement, min;
    y = r + gamma * mask * minQ; no entropy backup; critic loss = mean over members and rows of (Q - y)^2
  - actor: a ~ pi(s) (reparameterised), min over all 10 members of the current critic (critic not updated)
  - high UTD (update_high_utd): a 256 batch -> utd = 4 minibatches of 64, one critic step each (each followed by the
    tau = 0.005 Polyak step), then one actor step on the full 256; Adam, no clipping, no decay
  - the SAC temperature is updated by the official code but never used (backup_entropy False, no entropy term in
    either actor loss), so it is left out
Q2RL mode: value net V(s) (Q-Estimation only, then frozen); gate Q_hat_BC = V(s) + log pi_BC(a_BC|s) + H[pi_BC(.|s)]
  vs min_10 Q(s, a_RL) with the current critic, hard (Eq. 10), RL action = mode; actor loss
  (1 - w)(-min Q) + w * (-log pi(clip(a_BC, +-0.99)|s)), w = 0.3.
IBRL mode: candidates scored by the TARGET critic; training: 2 random members, min, a_BC chosen with probability
  softmax(beta [Q_RL, Q_BC])_BC, beta = 10, RL action sampled; eval: min over all 10, hard; the TD target picks
  between a' ~ pi(s') and the stored next a_BC with the same soft rule. Fix of an official-code slip: the official
  code passes the softmax probabilities as logits to jax.random.categorical (an extra softmax that flattens the
  choice to P in [0.27, 0.73]); here P(BC) = softmax(beta Q)_BC as in IBRL (roadmap §5 item 4).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LN_EPS = 1e-6
LOG2 = math.log(2.0)
ACTS = {"relu": F.relu, "tanh": torch.tanh}

ARM_CFG = {   # network/optimiser settings per method (paper App. B: each method keeps its own; train_config.py)
    "q2rl": dict(hidden=(512, 512, 512), activation="relu", actor_dropout=0.0, lr=3e-4),
    "ibrl": dict(hidden=(1024, 1024), activation="tanh", actor_dropout=0.5, lr=1e-4),
}


def _orth(w: torch.Tensor, gain: float = math.sqrt(2.0)) -> None:
    nn.init.orthogonal_(w, gain=gain)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: Sequence[int], activation: str, dropout: float = 0.0) -> None:
        super().__init__()
        self.lins = nn.ModuleList()
        self.lns = nn.ModuleList()
        d = in_dim
        for h in hidden:
            lin = nn.Linear(d, h)
            _orth(lin.weight)
            nn.init.zeros_(lin.bias)
            self.lins.append(lin)
            self.lns.append(nn.LayerNorm(h, eps=LN_EPS))
            d = h
        self.act = ACTS[activation]
        self.dropout = float(dropout)
        self.out_dim = d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lin, ln in zip(self.lins, self.lns):
            x = lin(x)
            if self.dropout > 0:
                x = F.dropout(x, self.dropout, self.training)
            x = self.act(ln(x))
        return x


class TanhGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: Sequence[int], activation: str, dropout: float = 0.0,
                 std_min: float = 1e-5, std_max: float = 10.0) -> None:
        super().__init__()
        self.trunk = MLP(obs_dim, hidden, activation, dropout)
        self.mu = nn.Linear(self.trunk.out_dim, act_dim)
        self.log_std = nn.Linear(self.trunk.out_dim, act_dim)
        for lin in (self.mu, self.log_std):
            _orth(lin.weight)
            nn.init.zeros_(lin.bias)
        self.std_min, self.std_max = std_min, std_max

    def params(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        return self.mu(h), self.log_std(h).exp().clamp(self.std_min, self.std_max)

    @staticmethod
    def _fldj(x: torch.Tensor) -> torch.Tensor:
        """log|d tanh(x)/dx| summed over action dims (distrax Tanh bijector)."""
        return (2.0 * (LOG2 - x - F.softplus(-2.0 * x))).sum(-1)

    @staticmethod
    def _base_logp(x, mu, std) -> torch.Tensor:
        return (-0.5 * ((x - mu) / std) ** 2 - std.log() - 0.5 * math.log(2 * math.pi)).sum(-1)

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, std = self.params(obs)
        x = mu + std * torch.randn_like(mu)
        return torch.tanh(x), self._base_logp(x, mu, std) - self._fldj(x)

    def mode(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.params(obs)[0])

    def log_prob(self, obs: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        mu, std = self.params(obs)
        x = torch.atanh(a)
        return self._base_logp(x, mu, std) - self._fldj(x)


class EnsembleCritic(nn.Module):
    """E vmapped MLP trunks (independent weights) + one shared Dense(1) head. forward -> [E, B]."""

    def __init__(self, in_dim: int, hidden: Sequence[int], activation: str, ensemble: int = 10) -> None:
        super().__init__()
        self.E = ensemble
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        self.g = nn.ParameterList()
        self.beta = nn.ParameterList()
        d = in_dim
        for h in hidden:
            w = torch.empty(ensemble, d, h)
            for e in range(ensemble):
                _orth(w[e])
            self.W.append(nn.Parameter(w))
            self.b.append(nn.Parameter(torch.zeros(ensemble, 1, h)))
            self.g.append(nn.Parameter(torch.ones(ensemble, 1, h)))
            self.beta.append(nn.Parameter(torch.zeros(ensemble, 1, h)))
            d = h
        self.head = nn.Linear(d, 1)
        _orth(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.act = ACTS[activation]

    def forward(self, obs: torch.Tensor, act: torch.Tensor, detach: bool = False) -> torch.Tensor:
        dt = (lambda p: p.detach()) if detach else (lambda p: p)  # noqa: E731
        x = torch.cat([obs, act], dim=-1).unsqueeze(0).expand(self.E, -1, -1)
        for W, b, g, be in zip(self.W, self.b, self.g, self.beta):
            x = torch.baddbmm(dt(b), x, dt(W))
            x = F.layer_norm(x, (x.shape[-1],), eps=LN_EPS) * dt(g) + dt(be)
            x = self.act(x)
        return F.linear(x, dt(self.head.weight), dt(self.head.bias)).squeeze(-1)


class ValueNet(nn.Module):
    def __init__(self, obs_dim: int, hidden: Sequence[int], activation: str) -> None:
        super().__init__()
        self.trunk = MLP(obs_dim, hidden, activation)
        self.out = nn.Linear(self.trunk.out_dim, 1)
        _orth(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.out(self.trunk(obs)).squeeze(-1)


def p_bc_soft(q_rl: torch.Tensor, q_bc: torch.Tensor, beta: float) -> torch.Tensor:
    """IBRL soft selection: P(BC) = softmax(beta [Q_RL, Q_BC])_BC = sigmoid(beta (Q_BC - Q_RL))."""
    return torch.sigmoid(beta * (q_bc - q_rl))


def q2rl_gate(q_rl: torch.Tensor, v: torch.Tensor, logp_bc: torch.Tensor, ent_bc: torch.Tensor) -> torch.Tensor:
    """Eq. 10 / official sample_actions: execute RL iff Q_RL - Q_hat_BC > 0, Q_hat_BC = V + log pi_BC + H."""
    return ~((q_rl - (v + logp_bc + ent_bc)) > 0)


def mc_return_to_go(rew: Sequence[float], mask: Sequence[float], gamma: float, reward_neg: float = -1.0) -> List[float]:
    """Official calc_return_to_go for sparse rewards: an all-negative trajectory gets r_neg / (1 - gamma) at every step,
    otherwise the masked discounted sum from the end."""
    rew = [float(r) for r in rew]
    if len(rew) == 0:
        return []
    if all(r == reward_neg for r in rew):
        return [reward_neg / (1.0 - gamma)] * len(rew)
    out = [0.0] * len(rew)
    prev = 0.0
    for i in range(len(rew) - 1, -1, -1):
        out[i] = rew[i] + gamma * prev * float(mask[i])
        prev = out[i]
    return out


class Replay:
    """GPU FIFO replay. Rows: obs, act, rew, next_obs, mask, bc_act (a_BC at s), next_bc_act (a_BC at s')."""

    KEYS = ("obs", "act", "rew", "next_obs", "mask", "bc_act", "next_bc_act")

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device) -> None:
        self.capacity, self.device, self.ptr, self.size = int(capacity), device, 0, 0
        z = lambda *s: torch.zeros(s, dtype=torch.float32, device=device)  # noqa: E731
        self.obs, self.next_obs = z(self.capacity, obs_dim), z(self.capacity, obs_dim)
        self.act, self.bc_act, self.next_bc_act = (z(self.capacity, act_dim) for _ in range(3))
        self.rew, self.mask = z(self.capacity), z(self.capacity)

    def add(self, **rows: torch.Tensor) -> None:
        n = rows["obs"].shape[0]
        ix = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        for k in self.KEYS:
            getattr(self, k)[ix] = rows[k].to(self.device, torch.float32)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)


class B3Agent:
    def __init__(self, method: str, obs_dim: int, act_dim: int, device, *, hidden: Sequence[int], activation: str,
                 actor_dropout: float, lr: float, ensemble: int = 10, subsample: int = 2, gamma: float = 0.99,
                 tau: float = 0.005, bc_weight: float = 0.3, beta: float = 10.0, utd: int = 4, batch: int = 256,
                 use_cudagraph: bool = True) -> None:
        assert method in ("q2rl", "ibrl")
        assert batch % utd == 0
        self.method, self.device = method, device
        self.E, self.sub, self.gamma, self.tau = ensemble, subsample, gamma, tau
        self.w, self.beta, self.utd, self.batch = bc_weight, beta, utd, batch
        self.actor = TanhGaussianActor(obs_dim, act_dim, hidden, activation, actor_dropout).to(device)
        self.critic = EnsembleCritic(obs_dim + act_dim, hidden, activation, ensemble).to(device)
        self.critic_t = EnsembleCritic(obs_dim + act_dim, hidden, activation, ensemble).to(device)
        self.critic_t.load_state_dict(self.critic.state_dict())
        for p in self.critic_t.parameters():
            p.requires_grad_(False)
        cuda = device.type == "cuda"
        kw = dict(lr=lr, capturable=True, fused=True) if cuda else dict(lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), **kw)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), **kw)
        self.value = ValueNet(obs_dim, hidden, activation).to(device) if method == "q2rl" else None
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=lr) if self.value is not None else None
        self._s_params = list(self.critic.parameters())
        self._t_params = list(self.critic_t.parameters())
        self.use_cudagraph = use_cudagraph and cuda
        self._graph, self._graph_k = None, None
        self.updates = 0          # high-UTD updates (each = utd critic steps + 1 actor step)
        self.warmup_updates = 0
        z = lambda: torch.zeros((), device=device)  # noqa: E731
        self.m = {k: z() for k in ("cl", "qm", "tqm", "al", "nll", "qa", "ent", "boot_bc", "boot_rows", "n_c", "n_a")}

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def rl_action(self, obs: torch.Tensor, mode: bool) -> torch.Tensor:
        """Acting uses the actor without dropout (official sample_actions: train=False)."""
        was = self.actor.training
        self.actor.eval()
        a = self.actor.mode(obs) if mode else self.actor.sample(obs)[0]
        self.actor.train(was)
        return a

    @torch.no_grad()
    def gate(self, obs, a_rl, a_bc, logp_bc, ent_bc, train: bool) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Returns use_bc [N] (bool) and the two scores."""
        if self.method == "q2rl":
            q_rl = self.critic(obs, a_rl).min(0).values
            v = self.value(obs)
            return q2rl_gate(q_rl, v, logp_bc, ent_bc), {"q_rl": q_rl, "q_bc": v + logp_bc + ent_bc}
        q_rl_all, q_bc_all = self.critic_t(obs, a_rl), self.critic_t(obs, a_bc)
        if train:
            ix = torch.randint(0, self.E, (self.sub,), device=obs.device)
            q_rl, q_bc = q_rl_all[ix].min(0).values, q_bc_all[ix].min(0).values
            use = torch.rand_like(q_rl) < p_bc_soft(q_rl, q_bc, self.beta)
        else:
            q_rl, q_bc = q_rl_all.min(0).values, q_bc_all.min(0).values
            use = ~((q_rl - q_bc) > 0)
        return use, {"q_rl": q_rl, "q_bc": q_bc}

    # ------------------------------------------------------------------ learning
    def _polyak(self) -> None:
        with torch.no_grad():
            torch._foreach_lerp_(self._t_params, self._s_params, self.tau)

    def _critic_step(self, o, a, r, no, m, nbc) -> None:
        with torch.no_grad():
            an, _ = self.actor.sample(no)                       # train mode: dropout on (IBRL)
            if self.method == "ibrl":                           # IBRL bootstrap: soft pick between a' and a_BC(s')
                ix = torch.randint(0, self.E, (self.sub,), device=o.device)
                q_rl = self.critic_t(no, an)[ix].min(0).values
                q_bc = self.critic_t(no, nbc)[ix].min(0).values
                use = torch.rand_like(q_rl) < p_bc_soft(q_rl, q_bc, self.beta)
                an = torch.where(use.unsqueeze(-1), nbc, an)
                self.m["boot_bc"].add_(use.float().sum())
                self.m["boot_rows"].add_(float(use.numel()))
            tq = self.critic_t(no, an)
            ix2 = torch.randint(0, self.E, (self.sub,), device=o.device)
            y = r + self.gamma * m * tq[ix2].min(0).values
        q = self.critic(o, a)
        loss = ((q - y.unsqueeze(0)) ** 2).mean()
        self.critic_opt.zero_grad(set_to_none=False)
        loss.backward()
        self.critic_opt.step()
        self._polyak()
        with torch.no_grad():
            self.m["cl"].add_(loss.detach())
            self.m["qm"].add_(q.mean())
            self.m["tqm"].add_(y.mean())
            self.m["n_c"].add_(1.0)

    def _actor_step(self, o, bca) -> None:
        a, logp = self.actor.sample(o)
        qmin = self.critic(o, a, detach=True).min(0).values
        nll = -self.actor.log_prob(o, bca.clamp(-0.99, 0.99)).mean()
        if self.method == "q2rl":
            loss = (1.0 - self.w) * (-qmin.mean()) + self.w * nll
        else:
            loss = -qmin.mean()
        self.actor_opt.zero_grad(set_to_none=False)
        loss.backward()
        self.actor_opt.step()
        with torch.no_grad():
            self.m["al"].add_(loss.detach())
            self.m["nll"].add_(nll.detach())
            self.m["qa"].add_(qmin.mean())
            self.m["ent"].add_(-logp.mean())
            self.m["n_a"].add_(1.0)

    def _high_utd(self, rp: Replay, ix: torch.Tensor) -> None:
        mb = ix.shape[0] // self.utd
        for j in range(self.utd):
            r = ix[j * mb:(j + 1) * mb]
            self._critic_step(rp.obs[r], rp.act[r], rp.rew[r], rp.next_obs[r], rp.mask[r], rp.next_bc_act[r])
        self._actor_step(rp.obs[ix], rp.bc_act[ix])

    def _body(self, rp: Replay, idx: torch.Tensor) -> None:
        for u in range(idx.shape[0]):
            self._high_utd(rp, idx[u])

    def update_many(self, rp: Replay, k: int) -> None:
        """k high-UTD updates, each on its own uniformly drawn batch of 256 rows."""
        self.actor.train()
        if not self.use_cudagraph:
            self._body(rp, torch.randint(0, rp.size, (k, self.batch), device=self.device))
            self.updates += k
            return
        if self._graph is None or self._graph_k != k:
            self._idx = torch.randint(0, rp.size, (k, self.batch), device=self.device)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):   # warm-up (creates the Adam state) before capture; counted in warmup_updates
                    self._body(rp, self._idx)
            torch.cuda.current_stream().wait_stream(s)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._body(rp, self._idx)
            self._graph_k = k
            self.warmup_updates += 2 * k
        self._idx.copy_(torch.randint(0, rp.size, self._idx.shape, device=self.device))
        self._graph.replay()
        self.updates += k

    def qest_step(self, o, a, mc, logp, ent) -> Dict[str, float]:
        """Q-Estimation (official q_est=True update of actor, critic, value on one batch):
        critic -> MC + log pi_BC + H (alpha = 1), value -> MC, actor -> BC NLL of the rollout actions."""
        y = mc + logp + ent
        q = self.critic(o, a)
        cl = ((q - y.unsqueeze(0)) ** 2).mean()
        self.critic_opt.zero_grad(set_to_none=False)
        cl.backward()
        self.critic_opt.step()
        self._polyak()
        vl = ((self.value(o) - mc) ** 2).mean()
        self.value_opt.zero_grad(set_to_none=True)
        vl.backward()
        self.value_opt.step()
        self.actor.train()
        nll = -self.actor.log_prob(o, a.clamp(-0.99, 0.99)).mean()
        self.actor_opt.zero_grad(set_to_none=False)
        nll.backward()
        self.actor_opt.step()
        return {"critic_loss": float(cl), "value_loss": float(vl), "actor_nll": float(nll),
                "q_pred": float(q.mean()), "q_target": float(y.mean())}

    def train_metrics(self) -> Dict[str, Optional[float]]:
        nc, na = max(float(self.m["n_c"]), 1.0), max(float(self.m["n_a"]), 1.0)
        out = {"train/critic_loss": float(self.m["cl"]) / nc, "train/q_mean": float(self.m["qm"]) / nc,
               "train/target_q_mean": float(self.m["tqm"]) / nc, "train/actor_loss": float(self.m["al"]) / na,
               "train/actor_nll": float(self.m["nll"]) / na, "train/actor_q": float(self.m["qa"]) / na,
               "train/actor_entropy": float(self.m["ent"]) / na,
               "boot/bc_frac": (float(self.m["boot_bc"]) / float(self.m["boot_rows"])
                                if float(self.m["boot_rows"]) > 0 else None)}
        for v in self.m.values():
            v.zero_()
        return out

    def state(self) -> Dict:
        s = {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
             "critic_t": self.critic_t.state_dict()}
        if self.value is not None:
            s["value"] = self.value.state_dict()
        return s
