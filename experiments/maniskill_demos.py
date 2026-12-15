"""Expert demos for the StackCube comparison: ManiSkill's official StackCube-v1 'rl' demonstrations.

Source: `python -m mani_skill.utils.download_demo StackCube-v1` -> rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5
(902 successful episodes of a PPO expert, pd_ee_delta_pos, <= 50 steps). The file has no observations, so we
set every recorded sim state in OUR env (same make_stackcube_env as training) and read the 48-dim state obs.
Transitions match the online replay format: reward = sparse success of the next state, mask = 1
(ignore_terminations=True never terminates). As a check, each action is also replayed from the recorded
state and the stepped observation is compared with the recorded next state.

Output .pt: {obs, act, rew, next_obs, mask, meta}, episode-major. Used by all three methods:
IBRL / ours = BC teacher trained on it + preloaded into replay; RLPD = offline buffer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import DEFAULT_CONTROL_MODE, DEFAULT_ENV_ID, make_stackcube_env  # noqa: E402


def load_states(group: h5py.Group) -> dict:
    return {k: (load_states(v) if isinstance(v, h5py.Group) else v[:]) for k, v in group.items()}


def state_at(states: dict, t: int, device) -> dict:
    return {k: (state_at(v, t, device) if isinstance(v, dict) else torch.as_tensor(v[t][None], device=device))
            for k, v in states.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True, help="rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-demos", type=int, default=50)
    ap.add_argument("--reward-mode", required=True)
    ap.add_argument("--env-id", default=DEFAULT_ENV_ID)
    ap.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE)
    args = ap.parse_args()

    meta_json = json.loads(Path(args.traj).with_suffix(".json").read_text())
    if meta_json["env_info"]["env_kwargs"]["control_mode"] != args.control_mode:
        sys.exit(f"demo control mode {meta_json['env_info']['env_kwargs']['control_mode']!r} != {args.control_mode!r}")
    env = make_stackcube_env(num_envs=1, seed=0, env_id=args.env_id, control_mode=args.control_mode,
                             reward_mode=args.reward_mode, ignore_terminations=True)
    env.reset(seed=0)
    base = env.unwrapped
    dev = base.device

    f = h5py.File(args.traj, "r")
    ids = sorted((int(k.split("_")[1]) for k in f.keys()))
    chunks = {k: [] for k in ("obs", "act", "rew", "next_obs", "mask")}
    lengths, used, step_err = [], [], []
    for i in ids:
        if len(used) == args.num_demos:
            break
        g = f[f"traj_{i}"]
        if not bool(g["success"][-1]):
            continue
        states = load_states(g["env_states"])
        acts = torch.as_tensor(g["actions"][:], device=dev)
        T = acts.shape[0]
        obs, succ = [], []
        for t in range(T + 1):
            base.set_state_dict(state_at(states, t, dev))
            obs.append(base.get_obs().reshape(-1).clone())
            succ.append(float(base.evaluate()["success"].float().item()))
        for t in range(T):  # replay check: one step from the recorded state
            base.set_state_dict(state_at(states, t, dev))
            o, *_ = base.step(acts[t][None])
            step_err.append(float((o.reshape(-1) - obs[t + 1]).abs().max().item()))
        obs = torch.stack(obs)
        chunks["obs"].append(obs[:-1].cpu())
        chunks["next_obs"].append(obs[1:].cpu())
        chunks["act"].append(acts.cpu())
        chunks["rew"].append(torch.tensor(succ[1:]))
        chunks["mask"].append(torch.ones(T))
        lengths.append(T)
        used.append(i)

    if len(used) < args.num_demos:
        sys.exit(f"only {len(used)} successful demos available")
    data = {k: torch.cat(v, 0).float() for k, v in chunks.items()}
    err = np.asarray(step_err)
    meta = {"source": str(Path(args.traj).resolve()), "source_desc": meta_json.get("source_desc"),
            "episodes": used, "num_demos": len(used), "lengths": lengths, "steps": int(sum(lengths)),
            "env_id": args.env_id, "reward_mode": args.reward_mode, "control_mode": args.control_mode,
            "obs_dim": int(data["obs"].shape[1]), "success_at_end_fraction": float(np.mean([c[-1].item() > 0 for c in chunks["rew"]])),
            "mean_reward": float(data["rew"].mean()),
            "replay_check_obs_abs_err": {"mean": float(err.mean()), "p99": float(np.percentile(err, 99)), "max": float(err.max())}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**data, "meta": meta}, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("episodes", "lengths")}, indent=2))
    env.close()


if __name__ == "__main__":
    main()
