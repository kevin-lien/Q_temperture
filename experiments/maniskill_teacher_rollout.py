"""Offline data for RLPD on StackCube: deterministic rollouts of the frozen Exp 2 teacher.

Same env construction, horizon and transition format as the training loop of maniskill_exp2_run.py
(real next obs at the horizon, mask = 1 - terminated). Success and failure episodes are both kept.
Rolls whole rounds (num_envs episodes of 50 steps), so the step count is rounded up.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import DEFAULT_CONTROL_MODE, DEFAULT_ENV_ID, FrozenTeacher, make_stackcube_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=30_000, help="distinct from training (0..) and eval (10_000+) seeds")
    parser.add_argument("--reward-mode", required=True)
    parser.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--action-noise", type=float, default=0.0,
                        help="Gaussian std added to the teacher action (exp_x1 progress check: more failures/drops)")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        sys.exit(f"{out} already exists; delete it first if you want to regenerate")
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    teacher = FrozenTeacher(args.teacher, device=device)
    env = make_stackcube_env(num_envs=args.num_envs, seed=args.seed, env_id=DEFAULT_ENV_ID,
                             control_mode=args.control_mode, reward_mode=args.reward_mode,
                             ignore_terminations=True)
    obs, _ = env.reset(seed=args.seed)
    if obs.shape[-1] != teacher.actor.obs_dim:
        sys.exit(f"teacher obs_dim {teacher.actor.obs_dim} != env {obs.shape[-1]}")

    chunks = {k: [] for k in ("obs", "act", "rew", "next_obs", "mask")}
    successes, steps, rounds, t0 = [], 0, 0, time.perf_counter()
    while steps < args.steps:
        for t in range(args.horizon):
            with torch.no_grad():
                act = teacher.query(obs)
                if args.action_noise > 0.0:
                    act = (act + torch.randn_like(act) * args.action_noise).clamp(-1.0, 1.0)
            next_obs, rew, term, trunc, infos = env.step(act)
            dones = torch.logical_or(term, trunc)
            real_next = next_obs.clone()
            if "final_observation" in infos and dones.any():
                real_next[dones] = infos["final_observation"][dones]
            for k, v in (("obs", obs), ("act", act), ("rew", rew.float()), ("next_obs", real_next),
                         ("mask", 1.0 - term.float())):
                chunks[k].append(v.detach().cpu())
            obs = next_obs
            steps += args.num_envs
            if t < args.horizon - 1 and dones.any():
                sys.exit(f"episode ended at t={t}; expected a fixed horizon of {args.horizon}")
        if not dones.all():
            sys.exit(f"not all envs ended after {args.horizon} steps")
        successes.append(infos["final_info"]["episode"]["success_at_end"].float().cpu())
        rounds += 1
        print(f"round {rounds}: {steps:,} steps, success_at_end so far {torch.cat(successes).mean():.3f}", flush=True)

    data = {k: torch.cat(v, 0) for k, v in chunks.items()}
    success = torch.cat(successes)
    meta = {"teacher": str(Path(args.teacher).resolve()), "teacher_meta": teacher.meta, "steps": steps,
            "episodes": int(success.numel()), "success_at_end": float(success.mean()), "seed": args.seed,
            "action_noise": args.action_noise,
            "num_envs": args.num_envs, "horizon": args.horizon, "reward_mode": args.reward_mode,
            "control_mode": args.control_mode, "order": "time-major: rows [t*num_envs:(t+1)*num_envs] are step t",
            "seconds": time.perf_counter() - t0}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**data, "meta": meta}, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    env.close()


if __name__ == "__main__":
    main()
