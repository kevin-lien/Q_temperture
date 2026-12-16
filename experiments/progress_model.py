"""exp_x1 progress model P(s) learned from the demos only (roadmap/exp_x1_progress_self_bc.md section 3).

Label of demo state t: y_t = min(t / t*, 1), t* = index of the first successful state (the demo
succeeds around step 14 of 50 and stays stacked afterwards, so t / T would give the same stacked state
labels from 0.3 to 1.0). No hand-written stage reward or distance is used, only the time order.

Train (CPU is enough, ~10k states):
    CUDA_VISIBLE_DEVICES="" python experiments/progress_model.py --demos <demos.pt> --out teachers/<name>.pt
Writes <out>.pt (weights, normalisation, k, g) and <out>.json (validation metrics: G1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


class ProgressNet(nn.Module):
    """P(s) in [0, 1]: normalised state -> MLP -> sigmoid."""

    def __init__(self, obs_dim: int, hidden: int = 256, mean: Optional[torch.Tensor] = None,
                 std: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden = int(hidden)
        self.register_buffer("mean", torch.zeros(obs_dim) if mean is None else mean.clone().float())
        self.register_buffer("std", torch.ones(obs_dim) if std is None else std.clone().float())
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net((obs - self.mean) / self.std).squeeze(-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(obs))


def split_episodes(lengths: Sequence[int]) -> List[Tuple[int, int]]:
    """(start, end) row ranges of the episode-major demo file."""
    out, start = [], 0
    for T in lengths:
        out.append((start, start + int(T)))
        start += int(T)
    return out


def first_success_state(rew: np.ndarray) -> Optional[int]:
    """rew[i] is the success of the NEXT state of transition i, so the first successful state is i + 1."""
    hit = np.flatnonzero(rew > 0)
    return None if hit.size == 0 else int(hit[0]) + 1


def demo_labels(rew: np.ndarray, lengths: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per obs row: label y = min(t / t*, 1), the step t in its episode and the episode index.

    Episodes that never succeed are dropped (label = NaN): the official demos all succeed."""
    y = np.full(rew.shape[0], np.nan, dtype=np.float32)
    t_idx = np.zeros(rew.shape[0], dtype=np.int64)
    ep_idx = np.zeros(rew.shape[0], dtype=np.int64)
    for e, (a, b) in enumerate(split_episodes(lengths)):
        t = np.arange(b - a)
        t_idx[a:b] = t
        ep_idx[a:b] = e
        ts = first_success_state(rew[a:b])
        if ts is None:
            continue
        y[a:b] = np.minimum(t / ts, 1.0)
    return y, t_idx, ep_idx


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (average ranks for ties)."""
    def ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        r[order] = np.arange(len(v), dtype=np.float64)
        for val in np.unique(v):  # average ties
            m = v == val
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    rx, ry = ranks(np.asarray(x, dtype=np.float64)), ranks(np.asarray(y, dtype=np.float64))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def demo_gain(pred: np.ndarray, rew: np.ndarray, lengths: Sequence[int], episodes: Sequence[int], k: int) -> float:
    """g = median over demo rows before the first success of P(s_{t+k}) - P(s_t) (t + k inside the episode)."""
    gains = []
    for e in episodes:
        a, b = split_episodes(lengths)[e]
        ts = first_success_state(rew[a:b])
        if ts is None:
            continue
        p = pred[a:b]
        for t in range(0, min(ts, b - a - k)):
            gains.append(p[t + k] - p[t])
    if not gains:
        raise ValueError("no pre-success demo rows with t + k inside the episode")
    return float(np.median(gains))


def load_progress_model(path: str | Path, device: torch.device) -> Tuple[ProgressNet, Dict]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    net = ProgressNet(payload["obs_dim"], payload["hidden"]).to(device)
    net.load_state_dict(payload["state_dict"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, dict(payload["meta"])


def train(demos_path: str, out: str, k: int, val_demos: int, steps: int, batch: int, lr: float, hidden: int,
          seed: int) -> Dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = torch.load(demos_path, map_location="cpu", weights_only=False)
    obs = d["obs"].float().numpy()
    rew = d["rew"].float().numpy()
    lengths = list(d["meta"]["lengths"])
    y, t_idx, ep_idx = demo_labels(rew, lengths)
    n_ep = len(lengths)
    perm = rng.permutation(n_ep)
    val_ids = sorted(int(e) for e in perm[:val_demos])
    train_ids = sorted(int(e) for e in perm[val_demos:])
    tr = np.isin(ep_idx, train_ids) & np.isfinite(y)

    x_tr = torch.as_tensor(obs[tr])
    y_tr = torch.as_tensor(y[tr])
    mean = x_tr.mean(0)
    std = x_tr.std(0).clamp_min(1e-3)
    net = ProgressNet(obs.shape[1], hidden, mean, std)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        idx = torch.randint(0, x_tr.shape[0], (batch,))
        loss = ((net(x_tr[idx]) - y_tr[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            losses.append((step, float(loss.item())))
    net.eval()
    with torch.no_grad():
        pred = net(torch.as_tensor(obs)).numpy()

    def episode_metrics(ids: Sequence[int]) -> Dict:
        rhos, mse = [], []
        for e in ids:
            a, b = split_episodes(lengths)[e]
            ts = first_success_state(rew[a:b])
            if ts is None:
                continue
            upto = min(ts, b - a - 1) + 1  # states 0..t*: strictly increasing labels
            rhos.append(spearman(pred[a:a + upto], y[a:a + upto]))
            mse.append(float(np.mean((pred[a:b] - y[a:b]) ** 2)))
        return {"spearman_median": float(np.nanmedian(rhos)), "spearman_min": float(np.nanmin(rhos)),
                "mse_mean": float(np.mean(mse)), "episodes": len(rhos)}

    g = demo_gain(pred, rew, lengths, train_ids, k)
    g_label = demo_gain(y, rew, lengths, train_ids, k)
    val = episode_metrics(val_ids)
    meta = {
        "kind": "exp_x1_progress_model",
        "demos": str(Path(demos_path).resolve()),
        "label": "min(t / t_first_success_state, 1)",
        "k": int(k),
        "g": g,
        "g_from_labels": g_label,
        "train_episodes": train_ids,
        "val_episodes": val_ids,
        "train": episode_metrics(train_ids),
        "val": val,
        "G1_pass": bool(val["spearman_median"] >= 0.9),
        "G1_rule": "median within-episode Spearman(P, label) over states 0..t* of the held-out demos >= 0.9",
        "recipe": {"steps": steps, "batch": batch, "lr": lr, "hidden": hidden, "seed": seed},
        "loss_trace": losses,
        "first_success_state": {"median": float(np.median([first_success_state(rew[a:b]) or np.nan
                                                           for a, b in split_episodes(lengths)])),
                                "min": int(min(first_success_state(rew[a:b]) or 10**9 for a, b in split_episodes(lengths))),
                                "max": int(max(first_success_state(rew[a:b]) or -1 for a, b in split_episodes(lengths)))},
    }
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "obs_dim": int(obs.shape[1]), "hidden": hidden, "meta": meta}, out_p)
    out_p.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--val-demos", type=int, default=20)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    meta = train(args.demos, args.out, args.k, args.val_demos, args.steps, args.batch, args.lr, args.hidden, args.seed)
    print(json.dumps({k: meta[k] for k in ("k", "g", "g_from_labels", "train", "val", "G1_pass", "first_success_state")},
                     indent=2))


if __name__ == "__main__":
    main()
