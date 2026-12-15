"""Exp 5 demos from an RL teacher: deterministic rollouts of a frozen teacher, keep the first N successful episodes.

Output has the same layout as maniskill_demos.py (rows obs/act/rew/next_obs/mask + meta), so it feeds
--demo-data (IBRL), --offline-data (RLPD) and maniskill_bc.py unchanged. Episodes run the full horizon
(ignore_terminations=True, mask = 1), exactly like the online transitions of maniskill_exp2_run.py.

  python experiments/maniskill_teacher_demos.py --teacher runs/exp5/teachers_rl/pickcube_30pct.pt --env-id PickCube-v1 \
      --control-mode pd_ee_delta_pos --max-episode-steps 100 --num-demos 50 --out runs/demos/rl30_PickCube-v1_d50.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import FrozenTeacher, make_stackcube_env  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--env-id", required=True)
    ap.add_argument("--control-mode", required=True)
    ap.add_argument("--reward-mode", default="sparse")
    ap.add_argument("--max-episode-steps", type=int, required=True)
    ap.add_argument("--num-demos", type=int, required=True)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=30_000, help="distinct from training (0..) and eval (10_000+, 90_000) seeds")
    ap.add_argument("--max-rounds", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        sys.exit(f"{out} already exists; delete it first if you want to regenerate")
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    teacher = FrozenTeacher(args.teacher, device=device)
    env = make_stackcube_env(num_envs=args.num_envs, seed=args.seed, env_id=args.env_id, control_mode=args.control_mode,
                             reward_mode=args.reward_mode, ignore_terminations=True, max_episode_steps=args.max_episode_steps)
    obs, _ = env.reset(seed=args.seed)
    if obs.shape[-1] != teacher.actor.obs_dim:
        sys.exit(f"teacher obs_dim {teacher.actor.obs_dim} != env {obs.shape[-1]}")
    H = args.max_episode_steps

    kept = {k: [] for k in ("obs", "act", "rew", "next_obs", "mask")}
    n_kept, episodes_seen, successes, t0 = 0, 0, 0, time.perf_counter()
    for rnd in range(args.max_rounds):
        obs, _ = env.reset(seed=args.seed + rnd * 1000)
        ep = {k: [] for k in kept}
        final_info = None
        for t in range(H):
            with torch.no_grad():
                act = teacher.query(obs)
            next_obs, rew, term, trunc, infos = env.step(act)
            dones = torch.logical_or(term, trunc)
            real_next = next_obs.clone()
            if "final_observation" in infos and dones.any():
                real_next[dones] = infos["final_observation"][dones]
            if t < H - 1 and dones.any():
                sys.exit(f"episode ended at t={t}; expected a fixed horizon of {H}")
            for k, v in (("obs", obs), ("act", act), ("rew", rew.float()), ("next_obs", real_next), ("mask", 1.0 - term.float())):
                ep[k].append(v.detach())
            if "final_info" in infos:
                final_info = infos["final_info"]
            obs = next_obs
        assert final_info is not None and dones.all()
        succ = final_info["episode"]["success_at_end"].bool()
        episodes_seen += int(succ.numel())
        successes += int(succ.sum())
        for i in torch.nonzero(succ).flatten().tolist():
            if n_kept >= args.num_demos:
                break
            for k in kept:
                kept[k].append(torch.stack([x[i] for x in ep[k]], 0).cpu())  # (H, dim) time-ordered, one episode
            n_kept += 1
        print(f"round {rnd + 1}: kept {n_kept}/{args.num_demos}, teacher success so far {successes / episodes_seen:.3f}", flush=True)
        if n_kept >= args.num_demos:
            break
    if n_kept < args.num_demos:
        sys.exit(f"only {n_kept} successful episodes after {args.max_rounds} rounds")

    data = {k: torch.cat(v, 0) for k, v in kept.items()}
    meta = {"source": "rl_teacher_rollout", "teacher": str(Path(args.teacher).resolve()), "teacher_meta": teacher.meta,
            "env_id": args.env_id, "control_mode": args.control_mode, "reward_mode": args.reward_mode,
            "max_episode_steps": H, "num_demos": n_kept, "episode_len": H, "rows": int(data["obs"].shape[0]),
            "teacher_success_rate_during_collection": successes / episodes_seen, "episodes_rolled": episodes_seen,
            "seed": args.seed, "reward_rows_positive": int((data["rew"] > 0).sum()), "seconds": time.perf_counter() - t0,
            "order": "episode-major: rows [e*H:(e+1)*H] are episode e, time ordered"}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**data, "meta": meta}, out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "teacher_meta"}, indent=2))
    env.close()


if __name__ == "__main__":
    main()
