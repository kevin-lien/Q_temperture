"""BC teacher for the StackCube comparison, IBRL recipe (ibrl repo: train_bc.py, state policy):
MLP 3x1024, ReLU, dropout 0.5, tanh output, Adam lr 1e-4, batch 256, grad-norm clip 100, 200k steps,
eval during training and keep the best checkpoint. Trained on the same demos that RLPD and the replay
preload use (maniskill_demos.py). The saved checkpoint loads with FrozenTeacher (dropout off at inference)
and is the teacher of both IBRL and our EMA method.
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

from experiments.maniskill_core import (  # noqa: E402
    DEFAULT_CONTROL_MODE, DEFAULT_ENV_ID, Actor, evaluate_policy, make_stackcube_env, save_teacher_checkpoint, seed_everything)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reward-mode", required=True)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--grad-clip", type=float, default=100.0)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--eval-episodes", type=int, default=128)
    ap.add_argument("--final-eval-episodes", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--env-id", default=DEFAULT_ENV_ID)
    ap.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE)
    ap.add_argument("--max-episode-steps", type=int, default=None)
    args = ap.parse_args()

    seed_everything(args.seed)
    dev = torch.device("cuda:0")
    data = torch.load(args.demos, map_location="cpu", weights_only=False)
    obs, act = data["obs"].to(dev), data["act"].to(dev)
    n = obs.shape[0]
    actor = Actor(obs.shape[1], act.shape[1], (args.hidden,) * args.layers, dropout=args.dropout).to(dev)
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    eval_env = make_stackcube_env(num_envs=args.eval_envs, seed=20_000 + args.seed, env_id=args.env_id, control_mode=args.control_mode, reward_mode=args.reward_mode,
                                  ignore_terminations=True, max_episode_steps=args.max_episode_steps)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = (out.parent / f"{out.stem}_train.jsonl").open("w")
    best, best_step, t0 = -1.0, 0, time.perf_counter()
    for step in range(1, args.steps + 1):
        actor.train()
        idx = torch.randint(0, n, (args.batch_size,), device=dev)
        loss = (actor(obs[idx]) - act[idx]).square().sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_policy(actor, eval_env, args.eval_episodes, eval_seed=20_000)
            row = {"step": step, "loss": float(loss.item()), **ev, "seconds": time.perf_counter() - t0}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"step {step:>7,} loss {row['loss']:.4f} success {ev['eval/success_rate']:.3f} "
                  f"once {ev['eval/success_once']:.3f}", flush=True)
            if ev["eval/success_rate"] > best:
                best, best_step = ev["eval/success_rate"], step
                save_teacher_checkpoint(out.parent / f"{out.stem}_best_tmp.pt", actor,
                                        {"step": step, "eval_success_rate_128": best})
    # Re-evaluate the best checkpoint on more episodes with fresh seeds (as maniskill_teacher.py does).
    payload = torch.load(out.parent / f"{out.stem}_best_tmp.pt", map_location=dev, weights_only=False)
    actor.load_state_dict(payload["actor_state_dict"])
    final = evaluate_policy(actor, eval_env, args.final_eval_episodes, eval_seed=90_000)
    meta = {"kind": "bc_teacher_ibrl_recipe", "demos": str(Path(args.demos).resolve()),
            "demo_meta": {k: v for k, v in data.get("meta", {}).items() if k not in ("episodes", "lengths")},
            "control_mode": args.control_mode, "env_id": args.env_id, "max_episode_steps": args.max_episode_steps, "reward_mode": args.reward_mode, "best_step": best_step,
            "eval_success_rate_128": best, "eval_success_rate": final["eval/success_rate"],
            "eval_success_once": final["eval/success_once"], "eval_episodes_verified": args.final_eval_episodes,
            "recipe": {k: getattr(args, k) for k in ("steps", "batch_size", "lr", "hidden", "layers", "dropout", "grad_clip", "seed")}}
    save_teacher_checkpoint(out, actor, meta)
    (out.parent / f"{out.stem}_best_tmp.pt").unlink()
    print(json.dumps(meta, indent=2))
    eval_env.close()


if __name__ == "__main__":
    main()
