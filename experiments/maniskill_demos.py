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


def rename_actors(states: dict, ours: set) -> dict:
    """Map recorded actor names (e.g. 'peg_0') onto this scene's names ('peg')."""
    out = dict(states)
    renamed = {}
    for k, v in states["actors"].items():
        if k in ours:
            renamed[k] = v
            continue
        base_name = k.rsplit("_", 1)[0] if k.rsplit("_", 1)[-1].isdigit() else k
        if base_name not in ours:
            raise KeyError(f"recorded actor {k!r} not in this scene {sorted(ours)}")
        renamed[base_name] = v
    out["actors"] = renamed
    return out


def state_at(states: dict, t: int, device) -> dict:
    return {k: (state_at(v, t, device) if isinstance(v, dict) else torch.as_tensor(v[t][None], device=device))
            for k, v in states.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", required=True, help="rl/trajectory.none.pd_ee_delta_pos.physx_cuda.h5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-demos", type=int, default=50)
    ap.add_argument("--reward-mode", required=True)
    ap.add_argument("--env-id", default=DEFAULT_ENV_ID, help="Exp 5: PickCube-v1 / StackCube-v1 / PegInsertionSide-v1")
    ap.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE,
                    help="must equal the demo file's control mode (PegInsertionSide official RL demos: pd_joint_delta_pos)")
    ap.add_argument("--keep-failed-replays", action="store_true", help="keep demos whose replay no longer succeeds")
    ap.add_argument("--sim-backend", default="gpu", choices=("gpu", "cpu"),
                    help="cpu lets the conversion run while the GPU is full (physics is identical for state replay)")
    args = ap.parse_args()

    meta_json = json.loads(Path(args.traj).with_suffix(".json").read_text())
    if meta_json["env_info"]["env_kwargs"]["control_mode"] != args.control_mode:
        sys.exit(f"demo control mode {meta_json['env_info']['env_kwargs']['control_mode']} != --control-mode {args.control_mode}")
    if meta_json["env_info"]["env_id"] != args.env_id:
        sys.exit(f"demo env_id {meta_json['env_info']['env_id']} != --env-id {args.env_id}")
    env = make_stackcube_env(num_envs=1, seed=0, env_id=args.env_id, control_mode=args.control_mode, reward_mode=args.reward_mode,
                             ignore_terminations=True, sim_backend=args.sim_backend)
    env.reset(seed=0)
    base = env.unwrapped
    dev = base.device

    episodes_meta = {int(e["episode_id"]): e for e in meta_json.get("episodes", [])}
    obs0_err: list = []
    f = h5py.File(args.traj, "r")
    ids = sorted((int(k.split("_")[1]) for k in f.keys()))
    chunks = {k: [] for k in ("obs", "act", "rew", "next_obs", "mask")}
    lengths, used, step_err, dropped = [], [], [], []
    for i in ids:
        if len(used) == args.num_demos:
            break
        g = f[f"traj_{i}"]
        if not bool(g["success"][-1]):
            continue
        states = load_states(g["env_states"])
        # The PPO experts' recorded actions are unclipped (|a| up to 4); every ManiSkill controller clips to [-1, 1]
        # before scaling (gym_utils.clip_and_scale_action), so storing clip(a) is exact and matches the tanh actors.
        acts = torch.as_tensor(g["actions"][:], device=dev).clamp(-1.0, 1.0)
        T = acts.shape[0]
        # Sequential replay from the recorded initial state under OUR physics: obs_{t+1} is the observation the
        # env returns after stepping a_t, so contact-dependent features (is_grasped) and velocities are consistent
        # with what the learner sees online. (Reading obs from set_state alone gives is_grasped = 0 everywhere,
        # because contacts are only computed by a physics step.) A demo is kept only if it still succeeds.
        # Reconfigure with the episode's recorded reset seed so per-episode geometry (PegInsertionSide's peg and
        # hole sizes) matches; the sim state then restores the poses. Recorded actor names may carry a per-env
        # suffix ("peg_0") that our single-env scene does not use ("peg").
        ep_meta = episodes_meta.get(i, {})
        reset_seed = ep_meta.get("episode_seed", (ep_meta.get("reset_kwargs") or {}).get("seed"))
        if reset_seed is not None:
            env.reset(seed=int(reset_seed), options={"reconfigure": True})
        else:
            env.reset(seed=0)
        states = rename_actors(states, set(base.get_state_dict()["actors"].keys()))
        base.set_state_dict(state_at(states, 0, dev))
        obs = [base.get_obs().reshape(-1).clone()]
        if "obs" in g and g["obs"].ndim == 2 and g["obs"].shape[1] == obs[0].numel():
            # a real recorded state observation (PegInsertionSide's RL file stores a scalar placeholder instead)
            rec0 = torch.as_tensor(g["obs"][0], device=dev).reshape(-1)
            obs0_err.append(float((obs[0] - rec0).abs().max().item()))
        succ = []
        for t in range(T):
            o, _, _, _, info = base.step(acts[t][None])
            obs.append(o.reshape(-1).clone())
            succ.append(float(info["success"].float().item()))
        if succ[-1] < 0.5 and not args.keep_failed_replays:
            dropped.append(i)
            continue
        obs = torch.stack(obs)
        # Replay check: final recorded actor positions vs ours after T steps.
        rec_final = state_at(states, T, dev)
        ours = base.get_state_dict()
        step_err.append(max(float((ours["actors"][k][..., :3] - rec_final["actors"][k][..., :3]).abs().max())
                            for k in rec_final["actors"]))
        chunks["obs"].append(obs[:-1].cpu())
        chunks["next_obs"].append(obs[1:].cpu())
        chunks["act"].append(acts.cpu())
        chunks["rew"].append(torch.tensor(succ))
        chunks["mask"].append(torch.ones(T))
        lengths.append(T)
        used.append(i)

    if len(used) < args.num_demos:
        sys.exit(f"only {len(used)} successful demos available")
    data = {k: torch.cat(v, 0).float() for k, v in chunks.items()}
    err = np.asarray(step_err)
    meta = {"source": str(Path(args.traj).resolve()), "source_desc": meta_json.get("source_desc"),
            "episodes": used, "dropped_failed_replay": dropped, "num_demos": len(used), "lengths": lengths, "steps": int(sum(lengths)),
            "reward_mode": args.reward_mode, "control_mode": args.control_mode, "env_id": args.env_id,
            "obs_dim": int(data["obs"].shape[1]), "success_at_end_fraction": float(np.mean([c[-1].item() > 0 for c in chunks["rew"]])),
            "mean_reward": float(data["rew"].mean()),
            "replay_final_actor_pos_abs_err": {"mean": float(err.mean()), "p99": float(np.percentile(err, 99)), "max": float(err.max())},
            "recorded_obs0_abs_err_max": (float(max(obs0_err)) if obs0_err else None)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**data, "meta": meta}, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("episodes", "lengths")}, indent=2))
    env.close()


if __name__ == "__main__":
    main()
