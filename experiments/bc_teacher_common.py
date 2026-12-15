"""exp5 BC teachers: shared pieces for StackCube, FetchPush and FetchSlide (roadmap/exp5_bc_teacher_qfilter.md §4.3).

One network, one recipe, one snapshot schedule and one JSON record for every task. Only the file container
follows each codebase's existing loader:
  ManiSkill (StackCube)       .pt  -> experiments/maniskill_core.FrozenTeacher  (GPU, raw state input)
  Fetch (FetchPush, FetchSlide) .npz -> repro.teacher.Teacher                   (NumPy/CPU, demo normaliser)

Both hold the same function  mu_BC(z) = a_max * tanh(MLP_3x1024_ReLU(z))  (dropout 0.5 only while training).

This module imports neither ManiSkill nor the Fetch simulator, so both Python environments can use it.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]

# IBRL state-BC recipe (ibrl repo train_bc.py; same as experiments/maniskill_bc.py).
IBRL_RECIPE = {
    "hidden": 1024, "layers": 3, "dropout": 0.5, "lr": 1e-4, "batch_size": 256,
    "grad_clip": 100.0, "steps": 200_000, "seed": 1,
}

# Task table. demo paths: Fetch relative to SPRED_DATA_ROOT (Demonstrations/); StackCube from the demos command.
TASKS: Dict[str, Dict] = {
    "stackcube": {"codebase": "maniskill", "env_id": "StackCube-v1", "control_mode": "pd_ee_delta_pos",
                  "suffix": ".pt"},
    "liftpeg": {"codebase": "maniskill", "env_id": "LiftPegUpright-v1", "control_mode": "pd_ee_delta_pose",
                "suffix": ".pt"},
    "fetchpush": {"codebase": "fetch", "env_id": "FetchPush-v2", "config": "configs/fetchpush.yaml",
                  "demos": "DemoQuality/FetchPush-v2_expert.pkl", "suffix": ".npz"},
    "fetchslide": {"codebase": "fetch", "env_id": "FetchSlide-v2", "config": "configs/fetchslide.yaml",
                   "demos": "Main/FetchSlide-v2.pkl", "suffix": ".npz"},
}

TEACHER_KIND = "bc_ibrl"


def snapshot_steps(total: int, dense_until: int = 20_000, dense_every: int = 1_000, every: int = 10_000) -> List[int]:
    """BC steps at which a snapshot is written: every 1k up to 20k (BC passes 25% early), then every 10k, plus the end."""
    steps = set(range(dense_every, min(dense_until, total) + 1, dense_every))
    steps |= set(range(every, total + 1, every))
    steps.add(total)
    return sorted(s for s in steps if 0 < s <= total)


class BCPolicy(nn.Module):
    """Same layout and state_dict keys as maniskill_core.Actor (net.0, net.3, net.6, net.9 with dropout),
    so a .pt saved from it loads with FrozenTeacher, and its Linear layers map to l1..l4 of a Fetch .npz."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int], action_high: float = 1.0,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.action_high, self.dropout = float(action_high), float(dropout)
        layers, prev = [], self.obs_dim
        for h in self.hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if self.dropout > 0.0:
                layers.append(nn.Dropout(self.dropout))
            prev = h
        layers.append(nn.Linear(prev, self.act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs)) * self.action_high

    def linear_layers(self) -> List[nn.Linear]:
        return [m for m in self.net if isinstance(m, nn.Linear)]


def make_policy(obs_dim: int, act_dim: int, recipe: Dict, action_high: float = 1.0) -> BCPolicy:
    return BCPolicy(obs_dim, act_dim, (recipe["hidden"],) * recipe["layers"], action_high, recipe["dropout"])


def train_bc(policy: BCPolicy, inputs: torch.Tensor, actions: torch.Tensor, recipe: Dict,
             on_snapshot: Callable[[int, float], None], snapshots: Iterable[int],
             log_every: int = 1_000, log: Optional[Callable[[Dict], None]] = None) -> None:
    """IBRL BC loop: MSE summed over action dims, mean over batch; Adam; grad-norm clip. Calls
    on_snapshot(step, loss) at every snapshot step (policy left in train mode afterwards)."""
    device = inputs.device
    snap = set(snapshots)
    gen = torch.Generator(device=device).manual_seed(int(recipe["seed"]))
    opt = torch.optim.Adam(policy.parameters(), lr=recipe["lr"])
    n = inputs.shape[0]
    for step in range(1, int(recipe["steps"]) + 1):
        policy.train()
        idx = torch.randint(0, n, (int(recipe["batch_size"]),), device=device, generator=gen)
        loss = (policy(inputs[idx]) - actions[idx]).square().sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), recipe["grad_clip"])
        opt.step()
        if log is not None and step % log_every == 0:
            log({"step": step, "loss": float(loss.item())})
        if step in snap:
            policy.eval()
            on_snapshot(step, float(loss.item()))


# ----------------------------------------------------------------------------- files and records

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def machine() -> str:
    """host and device, e.g. 'server1008 / NVIDIA GeForce RTX 3080 Ti' (teachers can move between machines)."""
    import socket
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return f"{socket.gethostname()} / {dev}"


def taipei_now() -> str:
    return _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=8))).isoformat(timespec="seconds")


def snapshot_meta(task: str, step: int, loss: float, recipe: Dict, demo: Dict, obs_dim: int, act_dim: int,
                  input_normalizer: str) -> Dict:
    """Metadata stored inside every snapshot (and later copied into the teacher JSON)."""
    spec = TASKS[task]
    return {
        "kind": TEACHER_KIND, "task": task, "env_id": spec["env_id"],
        "control_mode": spec.get("control_mode"), "obs_dim": int(obs_dim), "act_dim": int(act_dim),
        "input_normalizer": input_normalizer,
        "arch": {"hidden_dims": [recipe["hidden"]] * recipe["layers"], "activation": "relu",
                 "output": "tanh", "dropout_train_only": recipe["dropout"]},
        "recipe": dict(recipe), "bc_step": int(step), "bc_loss": float(loss),
        # repro.teacher's CLI prints train_env_steps; BC uses no environment steps.
        "train_env_steps": 0,
        **demo, "train_machine": machine(), "git_commit": git_commit(), "saved_at_taipei": taipei_now(),
    }


TEACHER_JSON_KEYS = (
    "kind", "task", "env_id", "control_mode", "obs_dim", "act_dim", "input_normalizer", "arch", "recipe",
    "demo_file", "demo_sha256", "num_demos", "num_demos_in_file", "num_transitions", "bc_step", "bc_loss",
    "target_success", "success_at_end", "success_once", "eval_episodes", "eval_seed",
    "screen_success_at_end", "screen_episodes", "screen_eval_seed", "source_snapshot",
    "train_machine", "eval_machine", "git_commit", "created_at_taipei",
)


def teacher_record(meta: Dict, target: float, confirm: Dict, screen: Dict, source: str) -> Dict:
    """Unified JSON for teachers/<task>_bc25|bc50 (identical keys for every task)."""
    rec = {k: meta.get(k) for k in TEACHER_JSON_KEYS}
    rec.update({
        "target_success": float(target),
        "success_at_end": confirm["success_at_end"], "success_once": confirm["success_once"],
        "eval_episodes": confirm["episodes"], "eval_seed": confirm["seed"],
        "screen_success_at_end": screen["success_at_end"], "screen_episodes": screen["episodes"],
        "screen_eval_seed": screen["seed"], "source_snapshot": source, "eval_machine": machine(),
        "created_at_taipei": taipei_now(),
    })
    missing = [k for k in TEACHER_JSON_KEYS if k not in rec]
    assert not missing, missing
    return rec


def save_maniskill_pt(path: str | Path, policy: BCPolicy, meta: Dict) -> Path:
    """Same payload as maniskill_core.save_teacher_checkpoint (loads with FrozenTeacher), without importing
    ManiSkill. Also writes the same-name .json."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"obs_dim": policy.obs_dim, "act_dim": policy.act_dim, "hidden_dims": list(policy.hidden_dims),
               "action_high": policy.action_high, "dropout": policy.dropout,
               "actor_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()}, "meta": meta}
    tmp = target.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(target)
    target.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return target


def load_policy_pt(path: str | Path, device: str | torch.device = "cpu") -> BCPolicy:
    payload = torch.load(path, map_location=device, weights_only=False)
    pol = BCPolicy(payload["obs_dim"], payload["act_dim"], payload["hidden_dims"], payload.get("action_high", 1.0),
                   payload.get("dropout", 0.0)).to(device)
    pol.load_state_dict(payload["actor_state_dict"])
    pol.eval()
    return pol


# ----------------------------------------------------------------------------- Fetch demos and .npz

def load_fetch_episodes(path: str | Path, horizon: int) -> List[List[tuple]]:
    """SPReD demo pickle: flat rows (state, action, reward, next_state, goal, terminated), 50 per episode."""
    from repro.data import DataUnpickler  # safe unpickler (numpy only)
    with Path(path).open("rb") as stream:
        rows = DataUnpickler(stream).load()
    if len(rows) % horizon:
        raise ValueError(f"{path}: {len(rows)} rows is not a multiple of the horizon {horizon}")
    return [rows[i:i + horizon] for i in range(0, len(rows), horizon)]


def fetch_episode_success(episode: List[tuple]) -> bool:
    """Success at the final step: Fetch sparse reward is 0 when the achieved goal is within the threshold
    (reward of the last row is computed on the final next state), -1 otherwise."""
    return float(episode[-1][2]) == 0.0


def fetch_bc_data(episodes: List[List[tuple]], config: Dict):
    """Successful episodes only (IBRL BC). Returns (normaliser, raw states, goals, actions, kept episodes).
    The normaliser is a Welford fit on the (state, goal) of the kept transitions (repro.normalizer)."""
    from repro.normalizer import Normalizer
    kept = [ep for ep in episodes if fetch_episode_success(ep)]
    if not kept:
        raise ValueError("No successful demonstration episode")
    norm = Normalizer(config)
    states, goals, acts = [], [], []
    for ep in kept:
        for row in ep:
            norm.update(row[0], row[4])
            states.append(row[0]); goals.append(row[4]); acts.append(row[1])
    return norm, np.asarray(states), np.asarray(goals), np.asarray(acts, dtype=np.float32), kept


def save_fetch_npz(path: str | Path, policy: BCPolicy, normalizer, meta: Dict) -> Path:
    """Write the repro.teacher snapshot layout: l1..lN weight/bias + obs/goal count, mean, M2 + meta (JSON)."""
    arrays = {}
    for i, layer in enumerate(policy.linear_layers(), start=1):
        arrays[f"l{i}_weight"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"l{i}_bias"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    state = normalizer.state_dict()
    for group in ("obs", "goal"):
        arrays[f"{group}_count"] = np.asarray(state[group]["count"])
        arrays[f"{group}_mean"] = np.asarray(state[group]["mean"])
        arrays[f"{group}_M2"] = np.asarray(state[group]["M2"])
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, meta=np.asarray(json.dumps(meta)), **arrays)
    tmp.replace(target)
    return target


def evaluate_fetch_teacher(teacher, env, episodes: int, seed: int) -> Dict:
    """Deterministic teacher rollouts, reset seeds seed..seed+episodes-1 (as repro.teacher.evaluate_teacher).
    success_at_end = info['is_success'] at the last step; success_once = any step."""
    end, once = [], []
    for e in range(episodes):
        obs, _ = env.reset(seed=seed + e)
        done, seen = False, False
        while not done:
            action = teacher.actions(obs["observation"], obs["desired_goal"])[0]
            obs, _, terminated, truncated, info = env.step(action)
            seen = seen or bool(info["is_success"])
            done = terminated or truncated
        end.append(bool(info["is_success"]))
        once.append(seen)
    return {"success_at_end": float(np.mean(end)), "success_once": float(np.mean(once)),
            "episodes": int(episodes), "seed": int(seed)}


# ----------------------------------------------------------------------------- snapshot choice

def closest_candidates(screen: Dict[str, float], target: float, k: int) -> List[str]:
    """The k snapshots whose screening success is closest to the target (ties: earlier path order)."""
    return sorted(screen, key=lambda p: (abs(screen[p] - target), p))[:k]


def pick_confirmed(confirmed: Dict[str, float], target: float, tolerance: float):
    """(best path, accepted?) among confirmed candidates; accepted if |success - target| <= tolerance."""
    if not confirmed:
        return None, False
    best = min(confirmed, key=lambda p: (abs(confirmed[p] - target), p))
    return best, abs(confirmed[best] - target) <= tolerance + 1e-12


def target_tag(target: float) -> str:
    return f"bc{int(round(target * 100))}"
