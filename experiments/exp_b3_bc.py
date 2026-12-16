"""EXP_B3 shared BC teacher: robomimic-style BC-RNN-GMM on the 200 StackCube demos (roadmap/EXP_B3_q2rl_vs_ibrl.md §4.1).

Settings come from the robomimic config inside the paper's Can-State checkpoint (HF theaiinstitute/gmm_robomimic_can_state):
  LSTM 2 x 400 -> linear GMM head (actor_layer_dims = []), 5 modes, min_std 1e-4, std = softplus(.) + min_std,
  means = tanh(.) (robomimic squashes the means when use_tanh is false), no tanh on the samples;
  seq_length 10 (sequences padded with the last frame), rnn horizon 10 (hidden state reset every 10 steps);
  Adam lr 1e-4 constant, batch 100, 1 epoch = 100 updates, up to 2000 epochs, observations not normalised.
Inference follows the official consistent_query_bc: sample from the full GMM, score the sample under that same
distribution, entropy = upper bound H(w) + sum_k w_k H_k (nats).

  python experiments/exp_b3_bc.py train  --demos DEMOS --out-dir DIR          # GPU 1 (launcher only)
  python experiments/exp_b3_bc.py select --out-dir DIR                        # GPU 1: pick checkpoint, confirm 512 eps
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import distributions as D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BC_CFG = dict(hidden=400, layers=2, modes=5, min_std=1e-4, rnn_horizon=10, seq_length=10, lr=1e-4, batch=100,
              steps_per_epoch=100, epochs=2000, save_every=50)
TARGET_SR = 0.60          # paper's robomimic state BC level (Table III 0.58-0.60)
GATE = (0.30, 0.80)       # pass range for the confirmed (512-episode) success rate
SELECT_SEED, CONFIRM_SEED = 30_000, 40_000


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def truncate_at_success(ep: Dict[str, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
    """Cut a demo episode right after the first success step (robomimic demos also end at task completion).
    ep: obs [T+1, D], act [T, A] (already clipped), rew [T] in {0, 1}. Returns obs [k+2, D], act [k+1, A],
    rew [k+1] where k = first step with reward 1; None if the episode never succeeds."""
    hit = np.nonzero(ep["rew"] >= 0.5)[0]
    if hit.size == 0:
        return None
    k = int(hit[0])
    return {"obs": ep["obs"][:k + 2], "act": ep["act"][:k + 1], "rew": ep["rew"][:k + 1]}


def load_demo_episodes(path: str) -> List[Dict[str, np.ndarray]]:
    from experiments.tiger import demo_episodes  # obs [T+1], actions clipped to [-1, 1]
    demos = torch.load(path, map_location="cpu", weights_only=False)
    eps = [truncate_at_success(e) for e in demo_episodes(demos)]
    if any(e is None for e in eps):
        raise ValueError("every demo must succeed at least once")
    return eps


def make_sequences(eps: List[Dict[str, np.ndarray]], L: int) -> Tuple[np.ndarray, np.ndarray]:
    """robomimic SequenceDataset with pad_seq_length: one window per time step, padded with the last frame.
    Returns obs [N, L, D], act [N, L, A]."""
    O, A = [], []
    for e in eps:
        T = e["act"].shape[0]
        idx = np.minimum(np.arange(T)[:, None] + np.arange(L)[None, :], T - 1)
        O.append(e["obs"][:T][idx])
        A.append(e["act"][idx])
    return np.concatenate(O).astype(np.float32), np.concatenate(A).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
class GMMRNNBC(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 400, layers: int = 2, modes: int = 5,
                 min_std: float = 1e-4) -> None:
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden, self.layers = obs_dim, act_dim, hidden, layers
        self.modes, self.min_std = modes, min_std
        self.lstm = nn.LSTM(obs_dim, hidden, layers, batch_first=True)
        self.mean = nn.Linear(hidden, modes * act_dim)
        self.scale = nn.Linear(hidden, modes * act_dim)
        self.logits = nn.Linear(hidden, modes)

    def config(self) -> Dict:
        return dict(obs_dim=self.obs_dim, act_dim=self.act_dim, hidden=self.hidden, layers=self.layers,
                    modes=self.modes, min_std=self.min_std)

    def head(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """h [..., H] -> means [..., K, A], scales [..., K, A], logits [..., K]."""
        sh = h.shape[:-1] + (self.modes, self.act_dim)
        means = torch.tanh(self.mean(h).view(sh))
        scales = F.softplus(self.scale(h).view(sh)) + self.min_std
        return means, scales, self.logits(h)

    def forward_seq(self, obs: torch.Tensor, state=None):
        out, state = self.lstm(obs, state)
        return self.head(out), state

    def zero_state(self, n: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(self.layers, n, self.hidden, device=device)
        return z, z.clone()


def gmm_dist(means: torch.Tensor, scales: torch.Tensor, logits: torch.Tensor) -> D.MixtureSameFamily:
    comp = D.Independent(D.Normal(means, scales), 1)
    return D.MixtureSameFamily(D.Categorical(logits=logits), comp)


def gmm_entropy_upper_bound(scales: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """H(w) + sum_k w_k H_k in nats (official bc_consistent_query.gmm_entropy_upper_bound)."""
    w = torch.softmax(logits, dim=-1)
    h_w = -(w * w.clamp_min(1e-20).log()).sum(-1)
    h_k = (0.5 * math.log(2 * math.pi * math.e) + scales.log()).sum(-1)    # diagonal Gaussian entropy
    return h_w + (w * h_k).sum(-1)


def gmm_sample(means, scales, logits, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """One sample per row from the full mixture (no low-noise eval)."""
    w = torch.softmax(logits, dim=-1)
    k = torch.multinomial(w.reshape(-1, w.shape[-1]), 1, generator=generator).view(w.shape[:-1])
    ix = k[..., None, None].expand(*k.shape, 1, means.shape[-1])
    mu = means.gather(-2, ix).squeeze(-2)
    sd = scales.gather(-2, ix).squeeze(-2)
    eps = torch.randn(mu.shape, device=mu.device, generator=generator)
    return mu + sd * eps


def load_bc(path: str | Path, device) -> Tuple[GMMRNNBC, Dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = GMMRNNBC(**ck["config"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


class GMMBCPolicy:
    """Per-env BC-RNN query. Each env keeps its own LSTM state, reset at its own steps 0, 10, 20, ...
    (robomimic rnn_horizon 10; t_ep is the env's step inside the current episode)."""

    def __init__(self, model: GMMRNNBC, num_envs: int, device, horizon: int = 10,
                 generator: Optional[torch.Generator] = None) -> None:
        self.m, self.n, self.horizon, self.gen = model, num_envs, horizon, generator
        self.h, self.c = model.zero_state(num_envs, device)

    @torch.no_grad()
    def _step(self, obs, t_ep, h, c):
        reset = (t_ep % self.horizon == 0).view(1, -1, 1)
        h = torch.where(reset, torch.zeros_like(h), h)
        c = torch.where(reset, torch.zeros_like(c), c)
        out, (h, c) = self.m.lstm(obs.float().unsqueeze(1), (h.contiguous(), c.contiguous()))
        means, scales, logits = self.m.head(out[:, 0])
        a = gmm_sample(means, scales, logits, self.gen)
        logp = gmm_dist(means, scales, logits).log_prob(a)
        ent = gmm_entropy_upper_bound(scales, logits)
        return a, logp, ent, h, c

    @torch.no_grad()
    def act(self, obs: torch.Tensor, t_ep: torch.Tensor):
        """Sample a_BC (raw, not clipped), log pi(a_BC|s) and the entropy bound; advances the LSTM state."""
        a, logp, ent, self.h, self.c = self._step(obs, t_ep, self.h, self.c)
        return a, logp, ent

    @torch.no_grad()
    def peek(self, obs: torch.Tensor, rows: torch.Tensor, t_ep: torch.Tensor) -> torch.Tensor:
        """a_BC at obs for the env indices `rows` from their current LSTM state, without changing the state
        (BC action at the final state of an episode, needed by IBRL's TD target)."""
        a, _, _, _, _ = self._step(obs, t_ep, self.h[:, rows], self.c[:, rows])
        return a


# ----------------------------------------------------------------------------------------------
# Evaluation (synchronous episodes, success_once = success under terminate-on-success)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_bc(model: GMMRNNBC, env, episodes: int, seed: int, device) -> Dict[str, float]:
    N = env.num_envs
    horizon = int(getattr(env, "_max_episode_steps", 50))
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    once = []
    for r in range(int(math.ceil(episodes / N))):
        obs, _ = env.reset(seed=int(seed) + r * 1000)
        pol = GMMBCPolicy(model, N, device, generator=gen)
        final = None
        for t in range(horizon):
            a, _, _ = pol.act(obs, torch.full((N,), t, device=device, dtype=torch.long))
            obs, _, _, _, infos = env.step(a.clamp(-1.0, 1.0))
            if "final_info" in infos:
                final = infos["final_info"]["episode"]
        once.append(final["success_once"].float())
    s = torch.cat(once)[:episodes]
    return {"success": float(s.mean()), "episodes": int(s.numel()), "seed": int(seed)}


# ----------------------------------------------------------------------------------------------
# Train / select
# ----------------------------------------------------------------------------------------------
def train(demos: str, out_dir: Path, device, seed: int = 0, epochs: int = BC_CFG["epochs"],
          save_every: int = BC_CFG["save_every"], steps_per_epoch: int = BC_CFG["steps_per_epoch"]) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    eps = load_demo_episodes(demos)
    O, A = make_sequences(eps, BC_CFG["seq_length"])
    O, A = torch.as_tensor(O, device=device), torch.as_tensor(A, device=device)
    model = GMMRNNBC(O.shape[-1], A.shape[-1], BC_CFG["hidden"], BC_CFG["layers"], BC_CFG["modes"],
                     BC_CFG["min_std"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=BC_CFG["lr"])
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    n, B = O.shape[0], BC_CFG["batch"]
    perm, pos = torch.randperm(n, device=device, generator=g), 0
    log = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        tot = 0.0
        for _ in range(steps_per_epoch):
            if pos + B > n:   # shuffled passes, like a DataLoader with shuffle
                perm, pos = torch.randperm(n, device=device, generator=g), 0
            ix = perm[pos:pos + B]
            pos += B
            (means, scales, logits), _ = model.forward_seq(O[ix])
            loss = -gmm_dist(means, scales, logits).log_prob(A[ix]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss)
        row = {"epoch": ep, "nll": tot / steps_per_epoch, "seconds": time.perf_counter() - t0}
        log.append(row)
        if ep % save_every == 0:
            torch.save({"state_dict": model.state_dict(), "config": model.config(), "epoch": ep, "bc_cfg": BC_CFG},
                       out_dir / f"ckpt_e{ep:04d}.pt")
            print(json.dumps(row), flush=True)
    info = {"demo_episodes": len(eps), "demo_steps": int(sum(e["act"].shape[0] for e in eps)), "sequences": n,
            "epochs": epochs, "updates": epochs * steps_per_epoch, "log": log, "bc_cfg": BC_CFG, "seed": seed}
    (out_dir / "train_log.json").write_text(json.dumps(info, indent=1))
    return info


def pick_checkpoint(scores: List[Tuple[int, float]], target: float = TARGET_SR) -> int:
    """Epoch whose success is closest to the target; ties go to the earlier epoch."""
    return min(scores, key=lambda es: (round(abs(es[1] - target), 9), es[0]))[0]


def select(out_dir: Path, device, eval_envs: int = 64, episodes: int = 128, confirm_episodes: int = 512) -> Dict:
    from experiments.maniskill_core import make_stackcube_env
    env = make_stackcube_env(num_envs=eval_envs, seed=SELECT_SEED, reward_mode="sparse", ignore_terminations=True)
    try:
        scores = []
        for p in sorted(out_dir.glob("ckpt_e*.pt")):
            m, ck = load_bc(p, device)
            r = evaluate_bc(m, env, episodes, SELECT_SEED, device)
            scores.append((int(ck["epoch"]), r["success"]))
            print(json.dumps({"epoch": ck["epoch"], "success": r["success"]}), flush=True)
        best = pick_checkpoint(scores)
        m, ck = load_bc(out_dir / f"ckpt_e{best:04d}.pt", device)
        conf = evaluate_bc(m, env, confirm_episodes, CONFIRM_SEED, device)
    finally:
        env.close()
    ok = GATE[0] <= conf["success"] <= GATE[1]
    torch.save(ck, out_dir / "gmm_bc.pt")
    res = {"selected_epoch": best, "selection": {"episodes": episodes, "seed": SELECT_SEED, "target": TARGET_SR,
                                                 "scores": [{"epoch": e, "success": s} for e, s in scores]},
           "confirm": conf, "success": conf["success"], "gate": list(GATE), "pass": bool(ok),
           "checkpoint": str(out_dir / "gmm_bc.pt")}
    (out_dir / "bc_eval.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "select"))
    ap.add_argument("--demos")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=BC_CFG["epochs"])
    args = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    if args.cmd == "train":
        info = train(args.demos, out, dev, seed=args.seed, epochs=args.epochs)
        print(json.dumps({k: info[k] for k in ("demo_episodes", "demo_steps", "sequences", "updates")}))
    else:
        res = select(out, dev)
        print(json.dumps({k: res[k] for k in ("selected_epoch", "success", "pass")}))
        sys.exit(0 if res["pass"] else 3)


if __name__ == "__main__":
    main()
