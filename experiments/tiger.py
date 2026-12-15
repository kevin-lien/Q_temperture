"""TIGER (arXiv 2610.07527) components for EXP_B2 on ManiSkill3 StackCube (state obs, pd_ee_delta_pos).

Plan: roadmap/EXP_B2_tiger_vs_ibrl.md. Paper sections in brackets.
- quaternion helpers (wxyz, ManiSkill/SAPIEN convention) and the pose alignment m (Eq. 2)
- controller-aware mapping F_map: Stage 1 rescale (B.2), Stage 2 linear residual families I/II/III
  selected on a 20 % held-out split (B.3-B.4), Stage 3 accumulator (B.5), FIR priming and the
  single-step lag-0 mode (B.6)
- flow-matching BC with a conditional 1D UNet head (Table 7, E.2), state encoder instead of ResNet
- TigerGuide: target pose every T_H steps from the BC chunk (Algorithm 1) and the reward (Eq. 3-4)
- GA-CQL regulariser (Eq. 7, 9, 23)
"""
from __future__ import annotations

import copy
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# StackCube state layout: qpos 9, qvel 9, tcp_pose 7 (p xyz, q wxyz), cubeA 7, cubeB 7, 3 x rel 3.
POS = slice(18, 21)
QUAT = slice(21, 25)
PROPRIO_DIM = 25          # qpos + qvel + tcp_pose (robot proprioception)
GOAL_DIM = 7              # target pose appended to the observation (M1)
CTRL_SCALE = (0.1, 0.1, 0.1, 1.0)  # pd_ee_delta_pos: +-0.1 m per axis; gripper stays normalised
CONTROL_DT = 0.05         # 20 Hz control


# ----------------------------------------------------------------------------------------------
# Quaternions (wxyz)
# ----------------------------------------------------------------------------------------------
def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return q * q.new_tensor((1.0, -1.0, -1.0, -1.0))


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def quat_angle(q: torch.Tensor) -> torch.Tensor:
    """Rotation angle in [0, pi] of a (not necessarily unit) quaternion; q and -q give the same angle."""
    q = quat_normalize(q)
    return 2.0 * torch.atan2(q[..., 1:].norm(dim=-1), q[..., 0].abs())


def axis_angle_to_quat(w: torch.Tensor) -> torch.Tensor:
    """Exp: axis-angle vector -> unit quaternion."""
    angle = w.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    small = angle < 1e-8
    k = torch.where(small, 0.5 - angle.square() / 48.0, torch.sin(half) / angle.clamp_min(1e-12))
    return torch.cat((torch.cos(half), w * k), dim=-1)


def quat_to_axis_angle(q: torch.Tensor) -> torch.Tensor:
    """Log: unit quaternion -> axis-angle vector (shortest rotation)."""
    q = quat_normalize(q)
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    vn = v.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(vn, q[..., :1])
    k = torch.where(vn < 1e-8, 2.0 * torch.ones_like(vn), angle / vn.clamp_min(1e-12))
    return v * k


def alignment(p: torch.Tensor, q: torch.Tensor, pg: torch.Tensor, qg: torch.Tensor,
              lam_p: float = 5.0, lam_q: float = 10.0) -> torch.Tensor:
    """Eq. 2: m = exp(-lam_p ||p - p^g||_2) * exp(-lam_q ||q (-) q^g||), in (0, 1]."""
    dp = (p - pg).norm(dim=-1)
    dq = quat_angle(quat_mul(q, quat_conj(qg)))
    return torch.exp(-lam_p * dp) * torch.exp(-lam_q * dq)


# ----------------------------------------------------------------------------------------------
# Controller-aware mapping (Appendix B)
# ----------------------------------------------------------------------------------------------
def stage1(a: torch.Tensor | np.ndarray, scale: Sequence[float] = CTRL_SCALE):
    """g_ctrl (B.2): clip the normalised action to [-1, 1] and rescale per axis (b_u = 0, R_fix = I)."""
    if isinstance(a, np.ndarray):
        return np.clip(a, -1.0, 1.0) * np.asarray(scale, dtype=a.dtype)
    return a.clamp(-1.0, 1.0) * a.new_tensor(scale)


def pose_deltas(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Delta x_t = (p_{t+1} - p_t, omega_t) with q_{t+1} = Exp(omega_t) (x) q_t, for one episode [T+1, .]."""
    dp = pos[1:] - pos[:-1]
    q0 = torch.as_tensor(quat[:-1], dtype=torch.float64)
    q1 = torch.as_tensor(quat[1:], dtype=torch.float64)
    w = quat_to_axis_angle(quat_mul(q1, quat_conj(q0))).numpy()
    return np.concatenate([dp, w], axis=-1)


@dataclass
class LinearMap:
    """Selected Stage-2 model. Input blocks are listed in `blocks`:
    ("u", k)  : W @ u_{t-k}        (k >= 0)
    ("du", 0) : W @ (u_{t+1} - u_{t-1}) / (2 dt)   (family II)
    ("y", l)  : W @ y_{t-l}        (l >= 1, autoregressive)
    W has shape [6, sum(block dims)] and b shape [6]."""
    family: str
    blocks: List[Tuple[str, int]]
    W: np.ndarray
    b: np.ndarray
    ridge: float
    du: int = 4
    dy: int = 6
    meta: Dict = field(default_factory=dict)

    @property
    def hist(self) -> int:
        """Past commands needed before the first predicted step (FIR priming length)."""
        h = [k for kind, k in self.blocks if kind == "u"]
        if any(kind == "du" for kind, _ in self.blocks):
            h.append(1)
        return max(h + [0])

    def block_slices(self) -> List[Tuple[str, int, slice]]:
        out, s = [], 0
        for kind, k in self.blocks:
            d = self.dy if kind == "y" else self.du
            out.append((kind, k, slice(s, s + d)))
            s += d
        return out

    def lag0(self) -> np.ndarray:
        """Single-step batched mode (B.6): the input block of the current command. Family I has a single
        (possibly delayed) command block, which plays that role."""
        for kind, k, sl in self.block_slices():
            if kind == "u" and (k == 0 or self.family == "I"):
                return self.W[:, sl]
        raise ValueError("no command block")

    def to_json(self) -> Dict:
        return {"family": self.family, "blocks": [list(b) for b in self.blocks], "W": self.W.tolist(),
                "b": self.b.tolist(), "ridge": self.ridge, "du": self.du, "dy": self.dy, "meta": self.meta}

    @staticmethod
    def from_json(d: Dict) -> "LinearMap":
        return LinearMap(d["family"], [tuple(b) for b in d["blocks"]], np.asarray(d["W"], dtype=np.float64),
                         np.asarray(d["b"], dtype=np.float64), float(d["ridge"]), int(d["du"]), int(d["dy"]),
                         dict(d.get("meta", {})))


def identity_map(du: int = 4) -> LinearMap:
    """Stage 1 only: Delta p = u_pos, no rotation (the reference for B2-1)."""
    W = np.zeros((6, du))
    W[0, 0] = W[1, 1] = W[2, 2] = 1.0
    return LinearMap("identity", [("u", 0)], W, np.zeros(6), 0.0, du)


def _features(blocks: Sequence[Tuple[str, int]], u: np.ndarray, y: np.ndarray, t: int) -> Optional[np.ndarray]:
    """Regressor row for step t of one episode (u [T, du], y [T, 6]); None if a needed input is missing."""
    parts = []
    T = u.shape[0]
    for kind, k in blocks:
        if kind == "u":
            if t - k < 0:
                return None
            parts.append(u[t - k])
        elif kind == "du":
            if t - 1 < 0 or t + 1 >= T:
                return None
            parts.append((u[t + 1] - u[t - 1]) / (2.0 * CONTROL_DT))
        else:
            if t - k < 0:
                return None
            parts.append(y[t - k])
    return np.concatenate(parts)


def _design(blocks, episodes) -> Tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    for u, y in episodes:
        for t in range(u.shape[0]):
            f = _features(blocks, u, y, t)
            if f is not None:
                X.append(f)
                Y.append(y[t])
    return np.asarray(X), np.asarray(Y)


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    """argmin ||Y - X W^T - b||^2 / n + lam ||W||_F^2 (Eq. 12; bias not penalised)."""
    n = X.shape[0]
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    A = Xc.T @ Xc / n + lam * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc / n).T
    return W, ym - W @ xm


def candidate_blocks() -> List[Tuple[str, Dict, List[Tuple[str, int]]]]:
    """Family sweeps of B.3-B.4."""
    out = []
    for d in range(31):
        out.append(("I", {"delay": d}, [("u", d)]))
    out.append(("II", {}, [("u", 0), ("du", 0)]))
    for K, L in itertools.product((1, 2, 3, 5, 8), (0, 1, 2)):
        out.append(("III", {"K": K, "L": L}, [("u", k) for k in range(K + 1)] + [("y", l) for l in range(1, L + 1)]))
    return out


def predict_chunk_np(model: LinearMap, u_chunk: np.ndarray, u_hist: np.ndarray) -> np.ndarray:
    """Open-loop Delta x for one chunk (B.6): FIR taps primed with u_hist (oldest first, length >= hist),
    AR taps start at zero (not primed) and feed back the model's own predictions."""
    T = u_chunk.shape[0]
    u = np.concatenate([u_hist, u_chunk], axis=0)
    h = u_hist.shape[0]
    y = np.zeros((h + T, model.dy))
    for t in range(h, h + T):
        parts = []
        for kind, k, _ in model.block_slices():
            if kind == "u":
                parts.append(u[t - k])
            elif kind == "du":
                nxt = u[t + 1] if t + 1 < h + T else u[t]
                prv = u[t - 1]
                parts.append((nxt - prv) / ((2.0 if t + 1 < h + T else 1.0) * CONTROL_DT))
            else:
                parts.append(y[t - k] if t - k >= h else np.zeros(model.dy))
        y[t] = model.W @ np.concatenate(parts) + model.b
    return y[h:]


def rollout_rmse(model: LinearMap, episodes, Ta: int = 20, stride: int = 10, hist: Optional[int] = None) -> float:
    """Per-step Delta x RMSE of open-loop chunk predictions on held-out episodes (chunk starts every
    `stride` steps, FIR primed with the true past commands, as in TIGER's online use)."""
    hist = max(model.hist, 1) if hist is None else hist
    err = []
    for u, y in episodes:
        T = u.shape[0]
        for s in range(0, T, stride):
            e = min(s + Ta, T)
            uh = u[max(0, s - hist):s]
            if uh.shape[0] < hist:
                uh = np.concatenate([np.zeros((hist - uh.shape[0], u.shape[1])), uh], axis=0)
            pred = predict_chunk_np(model, u[s:e], uh)
            err.append(pred - y[s:e])
    e = np.concatenate(err, axis=0)
    return float(np.sqrt(np.mean(np.sum(e ** 2, axis=-1))))


def fit_mapping(episodes, val_frac: float = 0.2, seed: int = 0,
                ridges: Sequence[float] = (0.0, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)) -> Tuple[LinearMap, Dict]:
    """B.4: sweep families and ridge weights on 80 % of the episodes and pick the lowest held-out RMSE,
    then refit on all demos. Every candidate is scored on the same held-out rows with the open-loop chunk
    rollout used online (one-step scores are not comparable across delays: a delay-d model only sees
    rows t >= d). AR variants are kept only if they beat the best non-AR model (B.3)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(episodes))
    n_val = max(1, int(round(val_frac * len(episodes))))
    val = [episodes[i] for i in order[:n_val]]
    tr = [episodes[i] for i in order[n_val:]]
    rows = []
    best = {False: None, True: None}
    for fam, hp, blocks in candidate_blocks():
        Xtr, Ytr = _design(blocks, tr)
        for lam in ridges:
            W, b = ridge_fit(Xtr, Ytr, lam)
            m = LinearMap(fam, list(blocks), W, b, lam, meta=dict(hp))
            rmse = rollout_rmse(m, val)
            rows.append({"family": fam, **hp, "ridge": lam, "val_rollout_rmse": rmse})
            is_ar = any(k == "y" for k, _ in blocks)
            if best[is_ar] is None or rmse < best[is_ar][0]:
                best[is_ar] = (rmse, fam, hp, blocks, lam)
    use_ar = best[True] is not None and best[True][0] < best[False][0]
    chosen = best[True] if use_ar else best[False]
    X, Y = _design(chosen[3], episodes)
    W, b = ridge_fit(X, Y, chosen[4])
    final = LinearMap(chosen[1], list(chosen[3]), W, b, chosen[4], meta=dict(chosen[2]))
    ident = identity_map(episodes[0][0].shape[1])

    def _rec(c):
        return None if c is None else {"family": c[1], **c[2], "ridge": c[4], "val_rollout_rmse": c[0]}

    report = {
        "n_train_episodes": len(tr), "n_val_episodes": len(val),
        "best_nonar": _rec(best[False]), "best_ar": _rec(best[True]),
        "chosen": _rec(chosen),
        "identity_val_rollout_rmse": rollout_rmse(ident, val),
        "chosen_val_rollout_rmse": chosen[0],
        "sweep": rows,
    }
    final.meta.update({"val_rollout_rmse": chosen[0], "identity_val_rollout_rmse": report["identity_val_rollout_rmse"]})
    return final, report


def dc_gain(model: LinearMap) -> np.ndarray:
    """Steady-state Delta x per constant command u: (I - sum A_l)^-1 sum W_k  [6, du]."""
    Wu = np.zeros((model.dy, model.du))
    A = np.zeros((model.dy, model.dy))
    for kind, _, sl in model.block_slices():
        if kind == "u":
            Wu += model.W[:, sl]
        elif kind == "y":
            A += model.W[:, sl]
    return np.linalg.solve(np.eye(model.dy) - A, Wu)


class TorchMap:
    """Batched GPU form of a LinearMap for chunk mapping (Stage 2 + 3) and the single-step look-ahead."""

    def __init__(self, model: LinearMap, device, dtype=torch.float32) -> None:
        self.model = model
        self.blocks = model.block_slices()
        self.W = torch.as_tensor(model.W, dtype=dtype, device=device)
        self.b = torch.as_tensor(model.b, dtype=dtype, device=device)
        self.W0 = torch.as_tensor(model.lag0(), dtype=dtype, device=device)
        self.hist = max(model.hist, 1)
        self.scale = torch.as_tensor(CTRL_SCALE, dtype=dtype, device=device)

    def deltas(self, u_chunk: torch.Tensor, u_hist: torch.Tensor) -> torch.Tensor:
        """u_chunk [N, T, du] (controller space), u_hist [N, hist, du] oldest first -> Delta x [N, T, 6]."""
        N, T, _ = u_chunk.shape
        h = u_hist.shape[1]
        u = torch.cat([u_hist, u_chunk], dim=1)
        ys: List[torch.Tensor] = []
        zeros_y = u.new_zeros((N, self.model.dy))
        for t in range(h, h + T):
            parts = []
            for kind, k, _ in self.blocks:
                if kind == "u":
                    parts.append(u[:, t - k])
                elif kind == "du":
                    if t + 1 < h + T:
                        parts.append((u[:, t + 1] - u[:, t - 1]) / (2.0 * CONTROL_DT))
                    else:
                        parts.append((u[:, t] - u[:, t - 1]) / CONTROL_DT)
                else:
                    j = t - k - h
                    parts.append(ys[j] if j >= 0 else zeros_y)
            ys.append(torch.cat(parts, dim=-1) @ self.W.T + self.b)
        return torch.stack(ys, dim=1)

    @staticmethod
    def accumulate(p0: torch.Tensor, q0: torch.Tensor, dx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stage 3 (Eq. 15-16): positions/quaternions [N, T+1, .] anchored at the measured pose."""
        ps = torch.cat([p0.unsqueeze(1), p0.unsqueeze(1) + torch.cumsum(dx[..., :3], dim=1)], dim=1)
        qs = [q0]
        dq = axis_angle_to_quat(dx[..., 3:])
        for t in range(dx.shape[1]):
            qs.append(quat_normalize(quat_mul(dq[:, t], qs[-1])))
        return ps, torch.stack(qs, dim=1)

    def chunk_poses(self, obs: torch.Tensor, a_chunk: torch.Tensor, a_hist: torch.Tensor):
        """F_map for a normalised IL chunk a_chunk [N, T, du]; a_hist [N, hist, du] (normalised, primes FIR)."""
        dx = self.deltas(stage1(a_chunk), stage1(a_hist))
        return self.accumulate(obs[..., POS], obs[..., QUAT], dx)

    def one_step(self, obs: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """F_map^1step (Eq. 17, B.6): lag-0 block only. obs [..., >=25], a [..., du] -> (p, q) after one step."""
        dx = stage1(a) @ self.W0.T + self.b
        p = obs[..., POS] + dx[..., :3]
        q = quat_normalize(quat_mul(axis_angle_to_quat(dx[..., 3:]), obs[..., QUAT]))
        return p, q


def save_mapping(path: str | Path, model: LinearMap, report: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"model": model.to_json(), "report": report}, indent=1) + "\n")


def load_mapping(path: str | Path) -> LinearMap:
    return LinearMap.from_json(json.loads(Path(path).read_text())["model"])


# ----------------------------------------------------------------------------------------------
# Demos as episodes
# ----------------------------------------------------------------------------------------------
def demo_episodes(demos: Dict) -> List[Dict[str, np.ndarray]]:
    """Episode-major demo file -> list of dicts with obs [T+1, D], act [T, du] (clipped), rew [T]."""
    out, s = [], 0
    for T in demos["meta"]["lengths"]:
        T = int(T)
        obs = demos["obs"][s:s + T].numpy().astype(np.float64)
        nxt = demos["next_obs"][s + T - 1:s + T].numpy().astype(np.float64)
        out.append({"obs": np.concatenate([obs, nxt], axis=0),
                    "act": np.clip(demos["act"][s:s + T].numpy().astype(np.float64), -1.0, 1.0),
                    "rew": demos["rew"][s:s + T].numpy().astype(np.float64),
                    "mask": demos["mask"][s:s + T].numpy().astype(np.float64)})
        s += T
    return out


def mapping_episodes(eps: List[Dict[str, np.ndarray]]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(u_t in controller space, Delta x_t) pairs per episode for the Stage-2 fit."""
    return [(stage1(e["act"]), pose_deltas(e["obs"][:, POS], e["obs"][:, QUAT])) for e in eps]


def chunk_targets(act: np.ndarray, Ta: int) -> np.ndarray:
    """[T, Ta, du] action chunks a_{t:t+Ta}, padded by repeating the last action of the episode."""
    T = act.shape[0]
    idx = np.minimum(np.arange(T)[:, None] + np.arange(Ta)[None, :], T - 1)
    return act[idx]


# ----------------------------------------------------------------------------------------------
# Flow-matching BC (Table 7, E.2)
# ----------------------------------------------------------------------------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        f = torch.exp(torch.arange(half, device=x.device, dtype=x.dtype) * (-math.log(10000.0) / (half - 1)))
        e = x[:, None] * f[None, :]
        return torch.cat([e.sin(), e.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 5, groups: int = 8) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(groups, cout), nn.SiLU())

    def forward(self, x):
        return self.block(x)


class CondResBlock1d(nn.Module):
    """Residual block: GroupNorm, SiLU, Conv1d, dropout, FiLM conditioning, skip connection."""

    def __init__(self, cin: int, cout: int, cond_dim: int, k: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        self.b1 = Conv1dBlock(cin, cout, k)
        self.b2 = Conv1dBlock(cout, cout, k)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * cout))
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.cout = cout

    def forward(self, x, cond):
        h = self.b1(x)
        scale, bias = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = h * (1 + scale) + bias
        h = self.b2(self.drop(h))
        return h + self.skip(x)


class FlowBCPolicy(nn.Module):
    """State encoder + conditional 1D UNet flow head over action chunks [B, Ta, du]."""

    def __init__(self, obs_dim: int = 48, act_dim: int = 4, Ta: int = 20, base: int = 128,
                 mults: Sequence[int] = (1, 2, 2), time_dim: int = 64, feat_dim: int = 256, cond_dim: int = 128,
                 dropout: float = 0.1, proprio_dim: int = PROPRIO_DIM) -> None:
        super().__init__()
        self.cfg = dict(obs_dim=obs_dim, act_dim=act_dim, Ta=Ta, base=base, mults=list(mults), time_dim=time_dim,
                        feat_dim=feat_dim, cond_dim=cond_dim, dropout=dropout, proprio_dim=proprio_dim)
        self.obs_dim, self.act_dim, self.Ta, self.proprio_dim = obs_dim, act_dim, Ta, proprio_dim
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        # State replaces the per-camera ResNet-18 feature (256-D); proprioception gets its own projection.
        self.state_proj = nn.Linear(obs_dim, feat_dim)
        self.prop_proj = nn.Linear(proprio_dim, feat_dim)
        self.fuse = nn.Sequential(nn.Linear(2 * feat_dim, feat_dim), nn.LayerNorm(feat_dim), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(feat_dim, cond_dim))
        self.time_emb = nn.Sequential(SinusoidalPosEmb(time_dim), nn.Linear(time_dim, 4 * time_dim), nn.SiLU(),
                                      nn.Linear(4 * time_dim, time_dim))
        film_dim = time_dim + cond_dim
        dims = [act_dim] + [base * m for m in mults]
        in_out = list(zip(dims[:-1], dims[1:]))
        self.down = nn.ModuleList()
        for i, (ci, co) in enumerate(in_out):
            last = i == len(in_out) - 1
            self.down.append(nn.ModuleList([CondResBlock1d(ci, co, film_dim, dropout=dropout),
                                            nn.Conv1d(co, co, 3, 2, 1) if not last else nn.Identity()]))
        mid = dims[-1]
        self.mid = CondResBlock1d(mid, mid, film_dim, dropout=dropout)
        self.up = nn.ModuleList()
        for ci, co in reversed(in_out[1:]):
            self.up.append(nn.ModuleList([CondResBlock1d(co * 2, ci, film_dim, dropout=dropout),
                                          nn.ConvTranspose1d(ci, ci, 4, 2, 1)]))
        self.final = nn.Sequential(Conv1dBlock(base, base), nn.Conv1d(base, act_dim, 1))

    def set_normalizer(self, obs: torch.Tensor) -> None:
        self.obs_mean.copy_(obs.mean(0))
        self.obs_std.copy_(obs.std(0).clamp_min(1e-2))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        z = (obs - self.obs_mean) / self.obs_std
        return self.fuse(torch.cat([self.state_proj(z), self.prop_proj(z[..., :self.proprio_dim])], dim=-1))

    def velocity(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """x [B, Ta, du], t [B] in [0, 1], cond [B, cond_dim] -> predicted v [B, Ta, du]."""
        c = torch.cat([self.time_emb(t * 1000.0), cond], dim=-1)
        h = x.transpose(1, 2)
        skips = []
        for res, down in self.down:
            h = res(h, c)
            skips.append(h)
            h = down(h)
        h = self.mid(h, c)
        for res, up in self.up:
            h = res(torch.cat([h, skips.pop()], dim=1), c)
            h = up(h)
        return self.final(h).transpose(1, 2)

    def loss(self, obs: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        """Conditional flow matching: x_t = t x_start + (1 - t) eps, target v* = x_start - eps."""
        eps = torch.randn_like(chunk)
        t = torch.rand(chunk.shape[0], device=chunk.device)
        xt = t[:, None, None] * chunk + (1.0 - t[:, None, None]) * eps
        return F.mse_loss(self.velocity(xt, t, self.encode(obs)), chunk - eps)

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, steps: int = 10, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """10 Euler steps from eps ~ N(0, I) on a linear t schedule; output clipped to [-1, 1]."""
        B = obs.shape[0]
        cond = self.encode(obs)
        x = torch.randn((B, self.Ta, self.act_dim), device=obs.device, dtype=obs.dtype, generator=generator)
        dt = 1.0 / steps
        for k in range(steps):
            t = torch.full((B,), k * dt, device=obs.device, dtype=obs.dtype)
            x = x + dt * self.velocity(x, t, cond)
        return x.clamp(-1.0, 1.0)


def save_flow_bc(path: str | Path, model: FlowBCPolicy, meta: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": model.cfg, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "meta": meta}, path)
    Path(path).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def load_flow_bc(path: str | Path, device) -> Tuple[FlowBCPolicy, Dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = FlowBCPolicy(**payload["cfg"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dict(payload.get("meta", {}))


# ----------------------------------------------------------------------------------------------
# Online guidance (Algorithm 1) and reward (Eq. 3-4)
# ----------------------------------------------------------------------------------------------
class TigerGuide:
    """Holds the per-env target pose x^g, refreshed every T_H steps from an IL chunk sampled at the
    current state, and the alignment m used by the progress reward r^TIGER_t = m_{t+1} - m_t."""

    def __init__(self, tmap: TorchMap, num_envs: int, act_dim: int, Ta: int = 20, TH: int = 10,
                 lam_p: float = 5.0, lam_q: float = 10.0, device=None) -> None:
        self.tmap, self.Ta, self.TH, self.lam_p, self.lam_q = tmap, Ta, TH, lam_p, lam_q
        dev = device if device is not None else tmap.W.device
        self.goal = torch.zeros((num_envs, GOAL_DIM), device=dev)
        self.goal[:, 3] = 1.0
        self.prev_chunk = torch.zeros((num_envs, Ta, act_dim), device=dev)
        self.has_prev = torch.zeros((num_envs,), dtype=torch.bool, device=dev)

    def history(self, fresh: torch.Tensor) -> torch.Tensor:
        """Last `hist` executed-prefix actions of the preceding chunk (B.6); zeros at episode start."""
        h = self.tmap.hist
        hist = self.prev_chunk[:, max(0, self.TH - h):self.TH]
        if hist.shape[1] < h:
            hist = torch.cat([hist.new_zeros((hist.shape[0], h - hist.shape[1], hist.shape[2])), hist], dim=1)
        keep = (self.has_prev & ~fresh).float()[:, None, None]
        return hist * keep

    def refresh(self, obs: torch.Tensor, chunk: torch.Tensor, fresh: torch.Tensor,
                rows: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Set x^g = pose after T_H mapped steps of `chunk` from the measured pose (Algorithm 1, line 3).
        `fresh` marks envs at an episode start (no preceding chunk). Returns the goals [N, 7]."""
        ps, qs = self.tmap.chunk_poses(obs, chunk, self.history(fresh))
        goal = torch.cat([ps[:, self.TH], qs[:, self.TH]], dim=-1)
        if rows is None:
            self.goal.copy_(goal)
            self.prev_chunk.copy_(chunk)
            self.has_prev.fill_(True)
        else:
            self.goal[rows] = goal
            self.prev_chunk[rows] = chunk
            self.has_prev[rows] = True
        return goal

    def m(self, obs: torch.Tensor, goal: Optional[torch.Tensor] = None) -> torch.Tensor:
        g = self.goal if goal is None else goal
        return alignment(obs[..., POS], obs[..., QUAT], g[..., :3], g[..., 3:], self.lam_p, self.lam_q)

    def aug(self, obs: torch.Tensor, goal: Optional[torch.Tensor] = None) -> torch.Tensor:
        return torch.cat([obs, self.goal if goal is None else goal], dim=-1)


def lookahead_m(tmap: TorchMap, aug_obs: torch.Tensor, act: torch.Tensor, lam_p: float = 5.0,
                lam_q: float = 10.0) -> torch.Tensor:
    """r~TIGER(s', a) = m(x^_{t+1}(a), x^g_t) (Eq. 6 / 18). aug_obs [..., D+7] (goal last), act [..., du]."""
    p, q = tmap.one_step(aug_obs, act)
    g = aug_obs[..., -GOAL_DIM:]
    return alignment(p, q, g[..., :3], g[..., 3:], lam_p, lam_q)


def ga_cql_term(q_props: torch.Tensor, w: torch.Tensor, q_data: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Eq. 23 per row: tau * log E_{a~mu} exp(w Q / tau) - Q(s, a_data). q_props, w [B, M]; q_data [B]."""
    M = q_props.shape[1]
    return tau * (torch.logsumexp(w * q_props / tau, dim=1) - math.log(M)) - q_data


def relabel_demo_episode(ep: Dict[str, np.ndarray], chunks: np.ndarray, tmap: TorchMap, TH: int,
                         lam_tiger: float, lam_env: float, lam_p: float = 5.0, lam_q: float = 10.0):
    """TIGER view of one demo episode. chunks [T+1, Ta, du] are IL samples at every state (only the ones at
    refresh points t % TH == 0 and the final state are used). Returns goals [T+1, 7] (goal seen at each state),
    r_tiger [T] (m_{t+1} - m_t under the goal of step t) and the total reward r' [T]."""
    dev = tmap.W.device
    obs = torch.as_tensor(ep["obs"], dtype=torch.float32, device=dev)
    T = ep["act"].shape[0]
    guide = TigerGuide(tmap, 1, chunks.shape[-1], Ta=chunks.shape[1], TH=TH, lam_p=lam_p, lam_q=lam_q, device=dev)
    ch = torch.as_tensor(chunks, dtype=torch.float32, device=dev)
    goals = torch.zeros((T + 1, GOAL_DIM), device=dev)
    r_t = torch.zeros(T, device=dev)
    fresh = torch.ones(1, dtype=torch.bool, device=dev)
    guide.refresh(obs[0:1], ch[0:1], fresh)
    goals[0] = guide.goal[0]
    not_fresh = torch.zeros(1, dtype=torch.bool, device=dev)
    for t in range(T):
        m_cur = guide.m(obs[t:t + 1])
        m_next = guide.m(obs[t + 1:t + 2])
        r_t[t] = (m_next - m_cur)[0]
        if (t + 1) % TH == 0:
            guide.refresh(obs[t + 1:t + 2], ch[t + 1:t + 2], not_fresh)
        goals[t + 1] = guide.goal[0]
    rew = lam_tiger * r_t.cpu().numpy() + lam_env * ep["rew"]
    return goals.cpu().numpy(), r_t.cpu().numpy(), rew
