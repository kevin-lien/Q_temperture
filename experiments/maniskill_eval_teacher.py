"""Evaluate a frozen teacher checkpoint at a given horizon (Exp 5: check success at horizon 100/200/300).

  python experiments/maniskill_eval_teacher.py --teacher teachers/stackcube_18pct.pt --env-id StackCube-v1 \
      --control-mode pd_ee_delta_pos --max-episode-steps 200 --episodes 512
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import FrozenTeacher, evaluate_policy, make_stackcube_env  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--env-id", required=True)
    ap.add_argument("--control-mode", required=True)
    ap.add_argument("--reward-mode", default="sparse")
    ap.add_argument("--max-episode-steps", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--eval-seed", type=int, default=90_000)
    ap.add_argument("--out", default=None, help="write the result json here")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sim-backend", default="gpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    teacher = FrozenTeacher(args.teacher, device=device)
    env = make_stackcube_env(num_envs=args.num_envs, seed=args.eval_seed, env_id=args.env_id, control_mode=args.control_mode,
                             reward_mode=args.reward_mode, ignore_terminations=True, max_episode_steps=args.max_episode_steps,
                             sim_backend=args.sim_backend)
    env.reset(seed=args.eval_seed)
    ev = evaluate_policy(teacher.actor, env, args.episodes, eval_seed=args.eval_seed)
    res = {"teacher": str(Path(args.teacher).resolve()), "env_id": args.env_id, "control_mode": args.control_mode,
           "max_episode_steps": args.max_episode_steps, "episodes": args.episodes, "eval_seed": args.eval_seed,
           **{k: float(v) for k, v in ev.items()}}
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    env.close()


if __name__ == "__main__":
    main()
