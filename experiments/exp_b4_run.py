"""EXP_B4 worker (roadmap/EXP_B4_weak_teacher.md): weak flow teacher (30-50%), 100 demos (teacher + replay), StackCube state, sparse.

Learner and everything not method-specific = EXP_B2 IBRL soft (TD3-style, twin critic, n-step 3, UTD 0.5,
256 envs), with RL width 2 x 256. Arms differ only in who executes, which next action the TD target uses,
and (lqbc) the actor loss:

  arm          execute                          TD target at s'            actor loss
  ibrl_soft    Q soft  P(T)=sigmoid(b dQ/Qmax)  Q soft                     -Q
  tiger_soft   Q soft (+ TIGER M1/M2, no M3)    Q soft                     -Q
  rand_rand    teacher with prob 0.5            teacher with prob 0.5      -Q
  rand_qboot   teacher with prob 0.5            Q soft                     -Q
  q_randboot   Q soft                           teacher with prob 0.5      -Q
  e1           EMA schedule (exp4 e1_k1)        student only               -Q
  lqbc         student only                     student only               -Q + Q-filtered BC on live labels
  explore      Q soft; a teacher step executes  Q soft                     -Q        (EXP_B5, ours)
               a_T + delta, delta in a shell r_min <= |delta_xyz| <= r_max, within theta of a_T's direction
  gauss        Q soft; a teacher step executes  Q soft                     -Q        (EXP_B5, control of explore)
               a_T + N(0, sigma^2 I) on xyz, sigma matched to the shell's mean |delta|
  noteach      student only, teacher never used student only               -Q        (EXP_B5, demos only)
  ibrl_hard    teacher iff Q(s,a_T) > Q(s,a_L)  max(Q_T, Q_L) (IBRL hard)  -Q        (EXP_B6)

--no-demo-replay: the replay starts empty (the demos are not added); everything else unchanged.

E1 (exp4 C5 e1_k1): every 5th env is a pure-student probe in each episode round ((i + r) mod 5 == 0);
other envs execute the teacher each step with p = 0.6 (1 - EMA), EMA of probe success (alpha 0.02).
LQBC (exp4 C5 lqbc): the teacher is queried at every visited state and stored as a label; actor loss =
lambda1 (-Q) + lambda2 mean(mask * ||pi(s) - a_T||^2) on a 128-row label batch, mask = Q(s, a_T) > Q(s, pi(s))
(online twin-min critic), lambda1 = lambda2 = 1.

Checkpoints (--ckpt-every): at the first episode end after each mark, ckpt.pt holds networks, optimizers, replay,
labels, E1 state and counters; --resume continues from it (also to a larger --max-steps).

--algo sac (EXP_B8): the learner is SAC (experiments/exp_b8_sac.py); arms and everything else unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp_b2_run import (IBRLAgent, NStepReplay, NStepWindow, append_jsonl, build_demo_data,  # noqa: E402
                                    taipei_now, write_json)
from experiments.exp_b4_teacher import load_teacher  # noqa: E402
from experiments.tiger import GOAL_DIM, TigerGuide, TorchMap, load_mapping  # noqa: E402

ARMS: Dict[str, Dict] = {
    "ibrl_soft": dict(exec="q", boot="q", tiger=False, bc=False),
    "tiger_soft": dict(exec="q", boot="q", tiger=True, bc=False),
    "rand_rand": dict(exec="random", boot="random", tiger=False, bc=False),
    "rand_qboot": dict(exec="random", boot="q", tiger=False, bc=False),
    "q_randboot": dict(exec="q", boot="random", tiger=False, bc=False),
    "e1": dict(exec="ema", boot="student", tiger=False, bc=False),
    "lqbc": dict(exec="student", boot="student", tiger=False, bc=True),
    "explore": dict(exec="q", boot="q", tiger=False, bc=False, perturb="shell"),
    "gauss": dict(exec="q", boot="q", tiger=False, bc=False, perturb="gauss"),
    "noteach": dict(exec="student", boot="student", tiger=False, bc=False, teacher=False),
    "ibrl_hard": dict(exec="hard", boot="hard", tiger=False, bc=False),
}
P_RANDOM = 0.5


# ----------------------------------------------------------------------------------------------
# Small pieces (pure, tested in test_exp_b4.py)
# ----------------------------------------------------------------------------------------------
def soft_p(q_t: torch.Tensor, q_l: torch.Tensor, beta: float, q_max: float) -> torch.Tensor:
    """IBRL soft: P(teacher) = sigmoid(beta (Q_T - Q_L) / Q_max) (same as EXP_B2 choose_teacher)."""
    return torch.sigmoid((beta * (q_t - q_l) / q_max).clamp(-50.0, 50.0))


def boot_use(rule: str, q_t: torch.Tensor, q_l: torch.Tensor, beta: float, q_max: float) -> torch.Tensor:
    """Rows whose TD target uses the teacher's next action."""
    if rule == "q":
        return torch.rand_like(q_t) < soft_p(q_t, q_l, beta, q_max)
    if rule == "random":
        return torch.rand_like(q_t) < P_RANDOM
    if rule == "hard":
        return q_t > q_l
    return torch.zeros_like(q_t, dtype=torch.bool)   # student


def shell_perturb(a_t: torch.Tensor, gen: torch.Generator, r_min: float, r_max: float, theta_deg: float,
                  min_norm: float, tries: int = 16):
    """Explore: a_T + delta on the xyz part (the gripper stays the teacher's). |delta| ~ U[r_min, r_max] and the
    direction is uniform, kept only if the new displacement is within theta of a_T's (when |a_T,xyz| >= min_norm).
    Rows with no accepted draw after `tries` get delta = r_min along a_T's own direction (distance r_min, angle 0).
    Returns (action clipped to [-1, 1], accepted-by-sampling mask)."""
    d = a_t[:, :3]
    n = d.norm(dim=-1, keepdim=True)
    cos_min = math.cos(math.radians(theta_deg))
    free = n.squeeze(-1) < min_norm
    best = torch.zeros_like(d)
    ok = torch.zeros(d.shape[0], dtype=torch.bool, device=d.device)
    for _ in range(tries):
        u = torch.randn(d.shape, device=d.device, generator=gen)
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        r = r_min + (r_max - r_min) * torch.rand((d.shape[0], 1), device=d.device, generator=gen)
        dn = d + r * u
        cos = (dn * d).sum(-1) / (dn.norm(dim=-1) * n.squeeze(-1)).clamp_min(1e-8)
        good = (free | (cos >= cos_min)) & ~ok
        best = torch.where(good.unsqueeze(-1), r * u, best)
        ok = ok | good
    along = d / n.clamp_min(1e-8) * r_min
    delta = torch.where(ok.unsqueeze(-1), best, along)
    out = a_t.clone()
    out[:, :3] = d + delta
    return out.clamp(-1.0, 1.0), ok


def gauss_perturb(a_t: torch.Tensor, gen: torch.Generator, sigma: float) -> torch.Tensor:
    """Control of Explore: isotropic Gaussian on the xyz part of a_T (gripper kept)."""
    out = a_t.clone()
    out[:, :3] = out[:, :3] + sigma * torch.randn(a_t[:, :3].shape, device=a_t.device, generator=gen)
    return out.clamp(-1.0, 1.0)


def shell_mean_norm(r_min: float, r_max: float) -> float:
    return 0.5 * (r_min + r_max)


def gauss_sigma_for(mean_norm: float) -> float:
    """sigma with E||N(0, sigma^2 I_3)|| = mean_norm (E||.|| = 2 sigma sqrt(2/pi))."""
    return mean_norm / (2.0 * math.sqrt(2.0 / math.pi))


class E1Schedule:
    """exp4 e1_k1 (maniskill_core.TeacherSchedule, mode ema, linear, segment 1), one decision per env step."""

    def __init__(self, num_envs: int, device, probe_every: int = 5, alpha: float = 0.02, p0: float = 0.6) -> None:
        self.n, self.device, self.M, self.alpha, self.p0 = num_envs, device, probe_every, alpha, p0
        self.round, self.ema, self.probes = 0, 0.0, 0
        self._start()

    def _start(self) -> None:
        idx = torch.arange(self.n, device=self.device)
        self.probe_mask = (idx + self.round) % self.M == 0
        self.p = self.p0 * (1.0 - self.ema)

    def use(self, gen: torch.Generator) -> torch.Tensor:
        draw = torch.rand((self.n,), generator=gen, device=self.device)
        return (draw < self.p) & ~self.probe_mask

    def end_round(self, success: torch.Tensor) -> None:
        k = int(self.probe_mask.sum().item())
        if k:
            keep = (1.0 - self.alpha) ** k
            self.ema = keep * self.ema + (1.0 - keep) * float(success.float()[self.probe_mask].mean())
            self.probes += k
        self.round += 1
        self._start()

    def state(self) -> Dict:
        return {"round": self.round, "ema": self.ema, "probes": self.probes}

    def load(self, s: Dict) -> None:
        self.round, self.ema, self.probes = int(s["round"]), float(s["ema"]), int(s["probes"])
        self._start()


class LabelBuffer:
    """FIFO GPU buffer of live teacher labels (obs, a_T) for LQBC; size kept on the GPU (CUDA-graph safe)."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device) -> None:
        self.capacity, self.ptr, self.size = int(capacity), 0, 0
        self.obs = torch.zeros((self.capacity, obs_dim), device=device)
        self.act = torch.zeros((self.capacity, act_dim), device=device)
        self.size_t = torch.zeros((), device=device)

    def add(self, obs: torch.Tensor, act: torch.Tensor) -> None:
        n = obs.shape[0]
        rows = (self.ptr + torch.arange(n, device=obs.device)) % self.capacity
        self.obs[rows], self.act[rows] = obs, act
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)
        self.size_t.fill_(float(self.size))

    def sample_idx(self, n: int) -> torch.Tensor:
        return (torch.rand(n, device=self.obs.device) * self.size_t).long().clamp_max(self.capacity - 1)


def lqbc_bc_loss(actor, critic, bo: torch.Tensor, ba: torch.Tensor):
    """Q-filtered BC term of Live Q-filter BC: mean over rows of mask * ||pi(s) - a_T||^2."""
    pred = actor(bo)
    with torch.no_grad():
        mask = critic.min_q(bo, ba) > critic.min_q(bo, pred)
    return ((pred - ba).square().sum(-1) * mask.float()).mean(), mask.float().mean()


# ----------------------------------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------------------------------
class B4Agent(IBRLAgent):
    def __init__(self, *a, boot: str = "q", bc: bool = False, labels: Optional[LabelBuffer] = None,
                 lambda1: float = 1.0, lambda2: float = 1.0, bc_batch: int = 128, **kw) -> None:
        super().__init__(*a, select="soft", **kw)
        self.boot, self.bc, self.labels = boot, bc, labels
        self.lambda1, self.lambda2, self.bc_batch = lambda1, lambda2, bc_batch
        for k in ("bcl", "bcm"):
            self.m[k] = torch.zeros((), device=self.device)

    def _one_update(self, o, a, r, no, disc, tact) -> None:
        with torch.no_grad():
            al = (self.actor_t(no) + (torch.randn_like(a) * self.std).clamp(-self.clip, self.clip)).clamp(-1, 1)
            q_l = self.critic_t.min_q(no, al)
            q_t = self.critic_t.min_q(no, tact)
            use = boot_use(self.boot, q_t, q_l, self.beta, self.q_max)
            y = r + disc * torch.where(use, q_t, q_l)
        q1, q2 = self.critic(o, a)
        cl = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad(set_to_none=False)
        cl.backward()
        self.critic_opt.step()
        ap = (self.actor(o) + (torch.randn_like(a) * self.std).clamp(-self.clip, self.clip)).clamp(-1, 1)
        rl = -self.critic.min_q(o, ap).mean()
        if self.bc:
            bix = self.labels.sample_idx(self.bc_batch)
            bcl, bcm = lqbc_bc_loss(self.actor, self.critic, self.labels.obs[bix], self.labels.act[bix])
            alo = self.lambda1 * rl + self.lambda2 * bcl
        else:
            alo = rl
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
            if self.bc:
                self.m["bcl"].copy_(bcl.detach())
                self.m["bcm"].copy_(bcm)

    def train_metrics(self) -> Dict[str, float]:
        out = super().train_metrics()
        if self.bc:
            out.update({"lqbc/bc_loss": float(self.m["bcl"]), "lqbc/mask_frac": float(self.m["bcm"])})
        return out

    def full_state(self) -> Dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "actor_t": self.actor_t.state_dict(), "critic_t": self.critic_t.state_dict(),
                "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                "updates": self.updates}

    def load_full_state(self, s: Dict) -> None:
        for k in ("actor", "critic", "actor_t", "critic_t", "actor_opt", "critic_opt"):
            getattr(self, k).load_state_dict(s[k])
        self.updates = int(s["updates"])


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(agent: B4Agent, bc, env, episodes: int, seed: int, mode: str, exec_rule: str,
             guide: Optional[TigerGuide], TH: int = 10) -> Dict[str, float]:
    """student: pi_RL alone (TIGER still gets x^g from the teacher every T_H steps). deployed: the arm's
    execution rule (Q soft or random 0.5) between pi_RL and a fresh teacher action every step."""
    horizon = int(getattr(env, "_max_episode_steps", 50))
    N = env.num_envs
    gen = torch.Generator(device=agent.device)
    gen.manual_seed(int(seed))
    succ, once, tfrac = [], [], []
    for r in range(int(math.ceil(episodes / N))):
        obs, _ = env.reset(seed=int(seed) + r * 1000)
        final = None
        used = torch.zeros(N, device=agent.device)
        for t in range(horizon):
            need = mode == "deployed" or (guide is not None and t % TH == 0)
            chunk = bc.sample(obs, generator=gen) if need else None
            if guide is not None and t % TH == 0:
                guide.refresh(obs, chunk, torch.full((N,), t == 0, device=obs.device))
            x = guide.aug(obs) if guide is not None else obs
            a = agent.learner_action(x, noise=False)
            if mode == "deployed":
                a_t = chunk[:, 0]
                if exec_rule == "q":
                    p = soft_p(agent.critic_t.min_q(x, a_t), agent.critic_t.min_q(x, a), agent.beta, agent.q_max)
                elif exec_rule == "hard":
                    p = (agent.critic_t.min_q(x, a_t) > agent.critic_t.min_q(x, a)).float()
                else:
                    p = torch.full((N,), P_RANDOM, device=agent.device)
                use = torch.rand(p.shape, device=p.device, generator=gen) < p
                a = torch.where(use.unsqueeze(-1), a_t, a)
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
# Checkpoints
# ----------------------------------------------------------------------------------------------
def save_ckpt(path: Path, agent: B4Agent, replay: NStepReplay, labels: Optional[LabelBuffer],
              e1: Optional[E1Schedule], counters: Dict, gen: torch.Generator) -> None:
    n = replay.size
    payload = {"agent": agent.full_state(), "counters": counters, "gen": gen.get_state(),
               "torch_cpu": torch.get_rng_state(),
               "replay": {"ptr": replay.ptr, "size": n,
                          **{k: getattr(replay, k)[:n].cpu() for k in ("obs", "act", "rew", "next_obs", "disc", "tact")}},
               "e1": e1.state() if e1 is not None else None}
    if labels is not None:
        payload["labels"] = {"ptr": labels.ptr, "size": labels.size, "obs": labels.obs[:labels.size].cpu(),
                             "act": labels.act[:labels.size].cpu()}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_ckpt(path: Path, agent: B4Agent, replay: NStepReplay, labels: Optional[LabelBuffer],
              e1: Optional[E1Schedule], gen: torch.Generator) -> Dict:
    p = torch.load(path, map_location="cpu", weights_only=False)
    agent.load_full_state(p["agent"])
    rp = p["replay"]
    n = int(rp["size"])
    for k in ("obs", "act", "rew", "next_obs", "disc", "tact"):
        getattr(replay, k)[:n] = rp[k].to(replay.device)
    replay.ptr, replay.size = int(rp["ptr"]), n
    if labels is not None and p.get("labels"):
        lb = p["labels"]
        m = int(lb["size"])
        labels.obs[:m], labels.act[:m] = lb["obs"].to(labels.obs.device), lb["act"].to(labels.obs.device)
        labels.ptr, labels.size = int(lb["ptr"]), m
        labels.size_t.fill_(float(m))
    if e1 is not None and p.get("e1"):
        e1.load(p["e1"])
    gen.set_state(p["gen"])
    torch.set_rng_state(p["torch_cpu"])
    return p["counters"]


def wandb_start(args, run: Dict, out: Path):
    """W&B run (online unless WANDB_MODE says otherwise); the id is kept in run.json so --resume continues it."""
    if args.no_wandb:
        return None
    try:
        import wandb
        rid = run.get("wandb_id") or wandb.util.generate_id()
        w = wandb.init(project=os.environ.get("MANISKILL_WANDB_PROJECT", "maniskill-stackcube-ibrl-compare"),
                       entity=os.environ.get("WANDB_ENTITY") or None, group=args.wandb_group,
                       name=f"{args.arm} s{args.seed}", id=rid, resume="allow", job_type="train",
                       dir=os.environ.get("WANDB_DIR") or str(out), config={**vars(args), "arm_rules": ARMS[args.arm]})
        run["wandb_id"], run["wandb_url"] = rid, w.url
        return w
    except Exception as exc:  # never let logging stop a run
        run["wandb_error"] = repr(exc)
        return None


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=tuple(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--teacher", required=True, help="EXP_B4 flow teacher (.pt)")
    ap.add_argument("--bc-eval", required=True, help="bc_eval.json of the teacher (lambda_env for TIGER)")
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--max-steps", type=int, default=1_000_000)
    ap.add_argument("--resume", action="store_true", help="continue from out-dir/ckpt.pt")
    ap.add_argument("--ckpt-every", type=int, default=100_000)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--eval-episodes", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--final-eval-episodes", type=int, default=512)
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--buffer-size", type=int, default=1_000_000)
    ap.add_argument("--label-buffer-size", type=int, default=1_000_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--bc-batch-size", type=int, default=128)
    ap.add_argument("--update-every", type=int, default=2)
    ap.add_argument("--nstep", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--std", type=float, default=0.1, help="TD3 exploration / target noise (unused with --algo sac)")
    ap.add_argument("--algo", choices=("td3", "sac"), default="td3", help="learner: TD3-style (EXP_B2-B7) or SAC (EXP_B8)")
    ap.add_argument("--alpha-init", type=float, default=1.0, help="SAC: initial entropy temperature (learned)")
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--TH", type=int, default=10)
    ap.add_argument("--lambda-tiger", type=float, default=1.0)
    ap.add_argument("--no-cudagraph", action="store_true")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--wandb-group", default="EXP_B4")
    ap.add_argument("--sim-backend", default="gpu")
    ap.add_argument("--no-demo-replay", action="store_true", help="do not put the demos in the replay")
    ap.add_argument("--r-min", type=float, default=0.05, help="explore: shell inner radius (xyz action units)")
    ap.add_argument("--r-max", type=float, default=0.2, help="explore: shell outer radius")
    ap.add_argument("--theta", type=float, default=30.0, help="explore: max angle (deg) to a_T's xyz direction")
    ap.add_argument("--min-norm", type=float, default=0.1, help="explore: no angle limit when |a_T,xyz| < this")
    args = ap.parse_args()
    rules = ARMS[args.arm]

    from experiments.maniskill_core import make_stackcube_env  # needs the simulator
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    metrics_path, run_path, ckpt_path = out / "metrics.jsonl", out / "run.json", out / "ckpt.pt"
    if args.resume and not ckpt_path.exists():
        ap.error(f"--resume but no {ckpt_path}")

    bc_eval = json.loads(Path(args.bc_eval).read_text())
    lam_env = float(bc_eval["eq5"]["lambda_env"]) if rules["tiger"] else 1.0
    lam_t = args.lambda_tiger if rules["tiger"] else 0.0
    q_max = lam_env / (1.0 - args.gamma)
    bc, bc_meta = load_teacher(args.teacher, dev)
    tmap = TorchMap(load_mapping(args.mapping), dev)

    benv = {} if args.sim_backend == "gpu" else {"sim_backend": args.sim_backend}
    train_env = make_stackcube_env(num_envs=args.num_envs, seed=args.seed, reward_mode="sparse", **benv)
    eval_env = make_stackcube_env(num_envs=args.eval_envs, seed=10_000 + 100 * args.seed, reward_mode="sparse", **benv)
    horizon = int(getattr(train_env, "_max_episode_steps", 50))
    obs0, _ = train_env.reset(seed=args.seed)
    raw_dim, act_dim = int(obs0.shape[-1]), int(train_env.single_action_space.shape[0])
    obs_dim = raw_dim + (GOAL_DIM if rules["tiger"] else 0)
    guide = TigerGuide(tmap, args.num_envs, act_dim, TH=args.TH, device=dev) if rules["tiger"] else None
    eval_guide = TigerGuide(tmap, args.eval_envs, act_dim, TH=args.TH, device=dev) if rules["tiger"] else None

    labels = LabelBuffer(args.label_buffer_size, obs_dim, act_dim, dev) if rules["bc"] else None
    akw = dict(q_max=q_max, gamma=args.gamma, lr=args.lr, std=args.std, beta=args.beta, hidden=args.hidden,
               use_cudagraph=not args.no_cudagraph, boot=rules["boot"], bc=rules["bc"], labels=labels,
               bc_batch=args.bc_batch_size)
    if args.algo == "sac":                                  # EXP_B8: SAC learner (experiments/exp_b8_sac.py)
        from experiments.exp_b8_sac import B8SACAgent
        agent = B8SACAgent(obs_dim, act_dim, dev, alpha_init=args.alpha_init, **akw)
    else:
        agent = B4Agent(obs_dim, act_dim, dev, **akw)
    replay = NStepReplay(args.buffer_size, obs_dim, act_dim, dev)
    e1 = E1Schedule(args.num_envs, dev) if rules["exec"] == "ema" else None
    gen = torch.Generator(device=dev)
    gen.manual_seed(1000 + args.seed)

    if args.resume:
        run = json.loads(run_path.read_text())
        counters = load_ckpt(ckpt_path, agent, replay, labels, e1, gen)
        run.setdefault("resumes", []).append({"from_step": counters["env_steps"], "at_taipei": taipei_now(),
                                              "new_max_steps": args.max_steps})
        run.update(status="running", max_env_steps=args.max_steps, config=vars(args))
    else:
        demos = torch.load(args.demos, map_location="cpu", weights_only=False)
        demo_n, _, demo_stats = build_demo_data(demos, bc, tmap, rules["tiger"], lam_t, lam_env, args.nstep,
                                                args.gamma, args.TH, dev, args.seed)
        if args.no_demo_replay:
            demo_stats = {**demo_stats, "in_replay": False}
            demo_n = {k: v[:0] for k, v in demo_n.items()}
        else:
            replay.add(*(demo_n[k] for k in ("obs", "act", "rew", "next_obs", "disc", "tact")))
        counters = {"env_steps": 0, "next_eval": args.eval_every, "next_ckpt": args.ckpt_every,
                    "teacher_queries": 0, "teacher_exec": 0, "train_seconds": 0.0}
        run = {"status": "running", "arm": args.arm, "rules": rules, "seed": args.seed, "max_env_steps": args.max_steps,
               "train_env_steps": 0, "lambda_env": lam_env, "lambda_tiger": lam_t, "q_max": q_max, "obs_dim": obs_dim,
               "demo_rows": int(demo_n["obs"].shape[0]), "demo_in_replay": not args.no_demo_replay, "demo_stats": demo_stats, "teacher": args.teacher,
               "teacher_meta": bc_meta, "bc_eval": bc_eval, "mapping": args.mapping, "config": vars(args),
               "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "started_at_taipei": taipei_now(),
               "command": sys.argv}
    wb = wandb_start(args, run, out)
    write_json(run_path, run)
    eval_seed = 10_000 + 100 * args.seed
    env_steps = counters["env_steps"]
    t0 = time.perf_counter() - counters["train_seconds"]

    def log(row: Dict) -> None:
        append_jsonl(metrics_path, row)
        if wb is not None:
            try:
                wb.log({k: v for k, v in row.items() if isinstance(v, (int, float)) and v is not None},
                       step=int(row["train_env_steps"]))
            except Exception:
                pass

    def do_eval(step: int, extra: Dict) -> Dict:
        ev = evaluate(agent, bc, eval_env, args.eval_episodes, eval_seed, "student", rules["exec"], eval_guide, args.TH)
        if rules["exec"] in ("q", "random", "hard"):
            ev.update(evaluate(agent, bc, eval_env, args.eval_episodes, eval_seed, "deployed", rules["exec"],
                               eval_guide, args.TH))
        row = {"train_env_steps": step, **ev, **extra}
        log(row)
        return row

    try:
        if env_steps == 0:
            do_eval(0, {"phase": "init"})
        obs, _ = train_env.reset(seed=args.seed + 7919 * len(run.get("resumes", [])))
        window = NStepWindow(args.nstep, args.gamma)
        updates_per_step = args.num_envs // args.update_every
        t_last, s_last = time.perf_counter(), env_steps
        pending, m_cur = None, None
        win = {"exec_teacher": 0.0, "exec_rows": 0.0, "succ": [], "once": [], "p": [], "dq": [],
               "pert_dist": [], "pert_ok": []}
        perturb = rules.get("perturb")
        g_sigma = gauss_sigma_for(shell_mean_norm(args.r_min, args.r_max))
        uses_teacher = rules.get("teacher", True)
        t_ep = 0
        while env_steps < args.max_steps:
            chunk = bc.sample(obs, generator=gen)
            a_bc = chunk[:, 0]
            if guide is not None and t_ep % args.TH == 0:
                guide.refresh(obs, chunk, torch.full((args.num_envs,), t_ep == 0, device=dev))
                m_cur = guide.m(obs)
            x = guide.aug(obs) if guide is not None else obs.clone()
            if pending is not None:
                for row in window.push(*pending, x, a_bc):
                    replay.add(*row)
            a_rl = agent.learner_action(x, noise=True)
            with torch.no_grad():
                q_t, q_l = agent.critic_t.min_q(x, a_bc), agent.critic_t.min_q(x, a_rl)
                p = soft_p(q_t, q_l, agent.beta, q_max)
            if t_ep % 10 == 0:
                win["p"].append(p)
                win["dq"].append((q_t - q_l) / q_max)
            if rules["exec"] == "q":
                use = torch.rand(p.shape, device=dev, generator=gen) < p
            elif rules["exec"] == "random":
                use = torch.rand(p.shape, device=dev, generator=gen) < P_RANDOM
            elif rules["exec"] == "hard":
                use = q_t > q_l
            elif rules["exec"] == "ema":
                use = e1.use(gen)
            else:
                use = torch.zeros_like(p, dtype=torch.bool)
            if labels is not None:
                labels.add(x, a_bc)
            n_use = int(use.sum())
            counters["teacher_exec"] += n_use
            counters["teacher_queries"] += (n_use if rules["exec"] == "ema" else args.num_envs) if uses_teacher else 0
            a_t_exec = a_bc
            if perturb == "shell":
                a_t_exec, ok = shell_perturb(a_bc, gen, args.r_min, args.r_max, args.theta, args.min_norm)
            elif perturb == "gauss":
                a_t_exec = gauss_perturb(a_bc, gen, g_sigma)
            if perturb is not None and n_use:
                win["pert_dist"].append((a_t_exec - a_bc)[use][:, :3].norm(dim=-1))
                if perturb == "shell":
                    win["pert_ok"].append(ok[use].float())
            a_exec = torch.where(use.unsqueeze(-1), a_t_exec, a_rl)
            win["exec_teacher"] += n_use
            win["exec_rows"] += use.numel()
            nobs, r_env, term, trunc, infos = train_env.step(a_exec)
            if bool(term.any()):
                raise RuntimeError("terminations must be ignored (n-step rows assume no early termination)")
            dones = trunc.bool()
            real = infos["final_observation"] if bool(dones.any()) else nobs
            r = r_env.float()
            if guide is not None:
                m_next = guide.m(real)
                r = lam_t * (m_next - m_cur) + lam_env * r
                m_cur = m_next
            pending = (x, a_exec, r)
            t_ep += 1
            env_steps += args.num_envs
            episode_end = bool(dones.any())
            if episode_end:
                if not bool(dones.all()) or t_ep != horizon:
                    raise RuntimeError("episodes must end together at the horizon")
                chunk_f = bc.sample(real, generator=gen)
                if guide is not None and t_ep % args.TH == 0:
                    guide.refresh(real, chunk_f, torch.zeros(args.num_envs, dtype=torch.bool, device=dev))
                x_f = guide.aug(real) if guide is not None else real.clone()
                for row in window.push(*pending, x_f, chunk_f[:, 0]) + window.flush():
                    replay.add(*row)
                pending = None
                ep = infos["final_info"]["episode"]
                s = ep["success_at_end"].float()
                win["succ"].append(float(s.mean()))
                win["once"].append(float(ep["success_once"].float().mean()))
                if e1 is not None:
                    e1.end_round(s)
                t_ep = 0
            obs = nobs
            if env_steps >= args.learning_starts:
                agent.update_many(replay, updates_per_step, args.batch_size)
            if env_steps >= counters["next_eval"] or env_steps >= args.max_steps:
                now = time.perf_counter()
                pc = torch.cat(win["p"]) if win["p"] else torch.zeros(1, device=dev)
                dq = torch.cat(win["dq"]) if win["dq"] else torch.zeros(1, device=dev)
                qs = torch.quantile(pc.float(), torch.tensor([0.05, 0.5, 0.95], device=dev)).tolist()
                extra = {"perf/sps": (env_steps - s_last) / max(now - t_last, 1e-6),
                         "perf/avg_sps": env_steps / max(now - t0, 1e-6),
                         "perf/updates": agent.updates, "perf/replay_size": replay.size,
                         "perf/gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0,
                         "exec/teacher_frac": win["exec_teacher"] / max(win["exec_rows"], 1.0),
                         "exec/teacher_exec_total": counters["teacher_exec"],
                         "exec/teacher_queries_total": counters["teacher_queries"],
                         "train/success_at_end": float(np.mean(win["succ"])) if win["succ"] else None,
                         "train/success_once": float(np.mean(win["once"])) if win["once"] else None,
                         "diag/p_q05": qs[0], "diag/p_q50": qs[1], "diag/p_q95": qs[2],
                         "diag/p_mid_frac": float(((pc > 0.4) & (pc < 0.6)).float().mean()),
                         "diag/dq_over_qmax_absmed": float(dq.abs().median()),
                         "diag/hard_teacher_frac": float((dq > 0).float().mean()),
                         **(agent.train_metrics() if agent.updates else {})}
                if e1 is not None:
                    extra.update({"e1/ema": e1.ema, "e1/p": e1.p, "e1/probes": e1.probes})
                if win["pert_dist"]:
                    pd_ = torch.cat(win["pert_dist"])
                    extra.update({"explore/dist_mean": float(pd_.mean()), "explore/dist_q05": float(pd_.quantile(0.05)),
                                  "explore/dist_q95": float(pd_.quantile(0.95))})
                    if win["pert_ok"]:
                        extra["explore/sampled_frac"] = float(torch.cat(win["pert_ok"]).mean())
                row = do_eval(env_steps, extra)
                print(json.dumps({k: row.get(k) for k in ("train_env_steps", "eval_student/success",
                                                          "eval_deployed/success", "perf/sps")}), flush=True)
                win = {k: ([] if isinstance(v, list) else 0.0) for k, v in win.items()}
                t_last, s_last = time.perf_counter(), env_steps
                counters["next_eval"] += args.eval_every
                run["train_env_steps"] = env_steps
                write_json(run_path, run)
            if episode_end and (env_steps >= counters["next_ckpt"] or env_steps >= args.max_steps):
                while counters["next_ckpt"] <= env_steps:
                    counters["next_ckpt"] += args.ckpt_every
                counters.update(env_steps=env_steps, train_seconds=time.perf_counter() - t0)
                save_ckpt(ckpt_path, agent, replay, labels, e1, counters, gen)
                run["last_ckpt_step"] = env_steps
                write_json(run_path, run)

        fe_seed = 50_000 + 1000 * args.seed
        final = {"eval_seed": fe_seed, "train_env_steps": env_steps,
                 **evaluate(agent, bc, eval_env, args.final_eval_episodes, fe_seed, "student", rules["exec"],
                            eval_guide, args.TH)}
        if rules["exec"] in ("q", "random", "hard"):
            final.update(evaluate(agent, bc, eval_env, args.final_eval_episodes, fe_seed, "deployed", rules["exec"],
                                  eval_guide, args.TH))
        write_json(out / "final_eval.json", final)
        torch.save(agent.state(), out / "final_agent.pt")
        if wb is not None:
            try:
                wb.summary.update({f"final/{k}": v for k, v in final.items() if isinstance(v, (int, float))})
            except Exception:
                pass
        run.update({"status": "completed", "train_env_steps": env_steps, "final_eval": final,
                    "updates": agent.updates, "teacher_exec_total": counters["teacher_exec"],
                    "teacher_queries_total": counters["teacher_queries"],
                    "elapsed_seconds": time.perf_counter() - t0, "finished_at_taipei": taipei_now()})
        write_json(run_path, run)
    except Exception as exc:
        run.update({"status": "failed", "train_env_steps": env_steps, "error": repr(exc),
                    "failed_at_taipei": taipei_now()})
        write_json(run_path, run)
        raise
    finally:
        if wb is not None:
            try:
                wb.finish()
            except Exception:
                pass
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
