"""EXP_B6 step B6-2 (roadmap/EXP_B6_no_demo.md): how fragile is a BC teacher when other actions are mixed in?

Rolls out a frozen teacher on StackCube (sparse, 50 steps) under several mixing patterns and reports, per pattern,
success_at_end, success_once and the stage rates "cube A ever grasped" and "cube A ever on cube B":

  alone          teacher every step (step mode, fresh query each step)
  noise0.1       teacher + N(0, 0.1^2) on every dimension (the RL exploration noise)
  step_rand25    each step: a uniform random action with prob 0.25, else the teacher
  step_rand50    each step: a uniform random action with prob 0.5, else the teacher (~ what a p = 0.5 mixer
                 does with an untrained student)
  seg10_rand50   each 10-step segment: random actions for the whole segment with prob 0.5, else the teacher

  python experiments/exp_b6_mix.py --teacher T.pt --out OUT.json [--episodes 256]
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
from experiments.exp_b4_teacher import load_teacher  # noqa: E402

PATTERNS = ("alone", "noise0.1", "step_rand25", "step_rand50", "seg10_rand50")
SEED = 30_000


def mix_mask(pattern: str, t: int, n: int, seg_draw: torch.Tensor, gen: torch.Generator, dev) -> torch.Tensor:
    """True where this step's action is NOT the teacher's (random instead)."""
    if pattern == "step_rand25":
        return torch.rand(n, device=dev, generator=gen) < 0.25
    if pattern == "step_rand50":
        return torch.rand(n, device=dev, generator=gen) < 0.5
    if pattern == "seg10_rand50":
        return seg_draw[t // 10]
    return torch.zeros(n, dtype=torch.bool, device=dev)


@torch.no_grad()
def run(teacher, env, pattern: str, episodes: int, dev) -> dict:
    horizon = int(getattr(env, "_max_episode_steps", 50))
    N = env.num_envs
    gen = torch.Generator(device=dev)
    gen.manual_seed(SEED)
    out = {"succ": [], "once": [], "grasp": [], "on": []}
    for r in range(int(math.ceil(episodes / N))):
        obs, _ = env.reset(seed=SEED + 1000 * r)
        seg_draw = torch.rand((horizon // 10 + 1, N), device=dev, generator=gen) < 0.5
        grasp = torch.zeros(N, dtype=torch.bool, device=dev)
        on = torch.zeros(N, dtype=torch.bool, device=dev)
        final = None
        for t in range(horizon):
            a = teacher.sample(obs, generator=gen)[:, 0]
            if pattern == "noise0.1":
                a = (a + 0.1 * torch.randn(a.shape, device=dev, generator=gen)).clamp(-1, 1)
            m = mix_mask(pattern, t, N, seg_draw, gen, dev)
            rnd = torch.rand(a.shape, device=dev, generator=gen) * 2 - 1
            a = torch.where(m.unsqueeze(-1), rnd, a)
            obs, _, _, _, infos = env.step(a)
            src = infos["final_info"] if "final_info" in infos else infos
            for key, acc in (("is_cubeA_grasped", grasp), ("is_cubeA_on_cubeB", on)):
                if key in src:
                    acc |= src[key].to(dev).bool()
            if "final_info" in infos:
                final = infos["final_info"]["episode"]
        out["succ"].append(final["success_at_end"].float().cpu())
        out["once"].append(final["success_once"].float().cpu())
        out["grasp"].append(grasp.float().cpu())
        out["on"].append(on.float().cpu())
    return {"success_at_end": float(torch.cat(out["succ"])[:episodes].mean()),
            "success_once": float(torch.cat(out["once"])[:episodes].mean()),
            "ever_grasped": float(torch.cat(out["grasp"])[:episodes].mean()),
            "ever_on_cubeB": float(torch.cat(out["on"])[:episodes].mean()),
            "episodes": episodes, "eval_seed": SEED}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--sim-backend", default="gpu")
    args = ap.parse_args()
    from experiments.maniskill_core import make_stackcube_env
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher, meta = load_teacher(args.teacher, dev)
    benv = {} if args.sim_backend == "gpu" else {"sim_backend": args.sim_backend}
    env = make_stackcube_env(num_envs=args.envs, seed=SEED, reward_mode="sparse", **benv)
    t0 = time.time()
    res = {"teacher": args.teacher, "teacher_meta": meta, "patterns": {}}
    for p in PATTERNS:
        res["patterns"][p] = run(teacher, env, p, args.episodes, dev)
        print(p, json.dumps(res["patterns"][p]), flush=True)
    env.close()
    res["elapsed_s"] = time.time() - t0
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
