"""exp_teacher_robust (roadmap/exp_teacher_robust.md): how much success does each frozen teacher keep when its own
action sequence is interrupted?

Tests the Discussion hypothesis "a BC teacher is competent only near its demonstrations, an RL teacher more broadly":
it predicts that BC teachers lose much more success than strength-matched RL teachers under the same interruption.

Patterns (the action executed at each step; random = uniform in [-action_high, action_high]):
  alone          teacher every step (deterministic, no noise)
  noise0.1       teacher + N(0, 0.1^2) on every dimension, clipped
  step_rand05    each step: random action with prob 0.05, else the teacher
  step_rand10    each step: random action with prob 0.10, else the teacher
  step_rand25    each step: random action with prob 0.25, else the teacher
  step_rand50    each step: random action with prob 0.50, else the teacher (~ Soft IBRL before the first reward)
  seg10_rand50   each 10-step segment: random for the whole segment with prob 0.5, else the teacher

  python experiments/exp_teacher_robustness.py --setting stack:rl14=teachers/stackcube_18pct.pt \
      --setting stack:n75=teachers/exp5_demo_count/stackcube_n75.pt --out runs/exp_teacher_robust/stack.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PATTERNS = ("alone", "noise0.1", "step_rand05", "step_rand10", "step_rand25", "step_rand50", "seg10_rand50")
TASKS = {  # task -> (env_id, control_mode, default num_envs, default episodes)
    "stack": ("StackCube-v1", "pd_ee_delta_pos", 256, 1024),
    "peg": ("PegInsertionSide-v1", "pd_joint_delta_pos", 256, 1024),
    "maze": ("maze/antmaze-umaze", "pd_ee_delta_pos", 32, 256),
}
SEED = 90_000  # same eval seed as exp_final_teacher_check.py, so "alone" is comparable with the stored rates


def random_mask(pattern: str, t: int, n: int, seg_draw: torch.Tensor, gen: torch.Generator, dev) -> torch.Tensor:
    """True where this step's action is replaced by a random action."""
    probs = {"step_rand05": 0.05, "step_rand10": 0.10, "step_rand25": 0.25, "step_rand50": 0.50}
    if pattern in probs:
        return torch.rand(n, device=dev, generator=gen) < probs[pattern]
    if pattern == "seg10_rand50":
        return seg_draw[t // 10]
    return torch.zeros(n, dtype=torch.bool, device=dev)


@torch.no_grad()
def rollout(policy, high: float, env, pattern: str, episodes: int, dev, seed: int = SEED) -> dict:
    """policy: obs [N, D] -> action [N, A] in [-high, high]. Returns success rates over `episodes` episodes."""
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern {pattern}")
    horizon = int(getattr(env, "_max_episode_steps", 50))
    n = env.num_envs
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    succ, once, rand_frac = [], [], []
    for r in range(int(math.ceil(episodes / n))):
        obs, _ = env.reset(seed=seed + 1000 * r)
        seg_draw = torch.rand((horizon // 10 + 1, n), device=dev, generator=gen) < 0.5
        final, n_rand = None, torch.zeros(n, device=dev)
        for t in range(horizon):
            a = policy(obs.to(dev))
            if pattern == "noise0.1":
                a = (a + 0.1 * torch.randn(a.shape, device=dev, generator=gen)).clamp(-high, high)
            m = random_mask(pattern, t, n, seg_draw, gen, dev)
            rnd = (torch.rand(a.shape, device=dev, generator=gen) * 2 - 1) * high
            a = torch.where(m.unsqueeze(-1), rnd, a)
            n_rand += m.float()
            obs, _, _, _, infos = env.step(a)
            if "final_info" in infos:
                final = infos["final_info"]["episode"]
        assert final is not None, "expected episode metrics at the horizon"
        succ.append(final["success_at_end"].float().cpu())
        once.append(final["success_once"].float().cpu())
        rand_frac.append((n_rand / horizon).cpu())
    return {"success_at_end": float(torch.cat(succ)[:episodes].mean()),
            "success_once": float(torch.cat(once)[:episodes].mean()),
            "random_step_frac": float(torch.cat(rand_frac)[:episodes].mean()),
            "episodes": int(episodes), "eval_seed": int(seed)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", action="append", required=True, help="task:tag=path, task in stack/peg/maze")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=None, help="default: 1024 ManiSkill, 256 AntMaze")
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--patterns", nargs="+", default=list(PATTERNS))
    args = ap.parse_args()

    from experiments.maniskill_core import FrozenTeacher, make_stackcube_env
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    by_task: dict = {}
    for item in args.setting:
        tt, path = item.split("=", 1)
        task, tag = tt.split(":", 1)
        if task not in TASKS:
            raise ValueError(f"unknown task {task}")
        by_task.setdefault(task, []).append((tag, path))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {"patterns": args.patterns, "teachers": {}}
    t0 = time.time()
    for task, items in by_task.items():
        env_id, control, n_env, n_ep = TASKS[task]
        n_env = args.num_envs or n_env
        n_ep = args.episodes or n_ep
        env = make_stackcube_env(num_envs=n_env, seed=SEED, env_id=env_id, control_mode=control,
                                 reward_mode="sparse", ignore_terminations=True)
        for tag, path in items:
            teacher = FrozenTeacher(path, device=dev)
            high = float(teacher.actor.action_high)
            row = {"task": task, "env_id": env_id, "path": path, "patterns": {}}
            for p in args.patterns:
                row["patterns"][p] = rollout(teacher.query, high, env, p, n_ep, dev)
                print(f"{task}:{tag} {p}: end {row['patterns'][p]['success_at_end']:.3f} "
                      f"once {row['patterns'][p]['success_once']:.3f} ({time.time() - t0:.0f}s)", flush=True)
            res["teachers"][f"{task}:{tag}"] = row
            out.write_text(json.dumps(res, indent=2) + "\n")   # save after every teacher
        env.close()
    res["elapsed_s"] = time.time() - t0
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"done in {res['elapsed_s']:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
