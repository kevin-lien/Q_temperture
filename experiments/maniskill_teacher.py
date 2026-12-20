"""Train a TD3 teacher (ManiSkill3 tasks, or the D4RL mazes with --reward-mode geodesic_dense) and select a frozen
checkpoint near --target-success standalone success."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import wandb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import (
    DEFAULT_CONTROL_MODE,
    DEFAULT_ENV_ID,
    DEFAULT_REWARD_MODE,
    GPUReplayBuffer,
    TD3Agent,
    evaluate_policy,
    make_stackcube_env,
    save_teacher_checkpoint,
    seed_everything,
)

TAIPEI_TZ = timezone(timedelta(hours=8))


def taipei_now() -> str:
    return datetime.now(TAIPEI_TZ).isoformat(timespec="seconds")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--final-eval-episodes", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=5_000_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--utd", type=float, default=0.125)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--expl-noise", type=float, default=0.15)
    parser.add_argument("--random-eps", type=float, default=0.2)
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--no-layer-norm", action="store_true")
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE)
    parser.add_argument("--reward-mode", default=DEFAULT_REWARD_MODE)
    parser.add_argument("--target-success", type=float, default=0.40)
    parser.add_argument("--stop-after-success", type=float, default=0.45)
    parser.add_argument("--min-candidate-success", type=float, default=None)
    parser.add_argument("--max-candidate-success", type=float, default=None)
    parser.add_argument(
        "--out-dir",
        default=str(Path(os.environ.get("SPRED_OUTPUT_ROOT", str(ROOT / "artifacts"))) / "maniskill-stackcube" / "teachers"),
    )
    parser.add_argument("--tag", default="teacher_40pct")
    parser.add_argument("--wandb-group", default="maniskill-stackcube-teacher")
    args = parser.parse_args()

    if args.env_id.startswith(("maze/", "adroit/")) and args.reward_mode not in ("sparse", "geodesic_dense", "geodesic_progress"):
        # maze envs ignore ManiSkill reward modes (they would silently stay sparse): make the choice explicit
        parser.error(f"--env-id {args.env_id} needs --reward-mode sparse, geodesic_dense or geodesic_progress, got {args.reward_mode!r}")

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    out_dir = Path(args.out_dir).resolve()
    snap_dir = out_dir / f"{args.tag}_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    train_env = make_stackcube_env(
        num_envs=args.num_envs,
        seed=args.seed,
        env_id=args.env_id,
        control_mode=args.control_mode,
        reward_mode=args.reward_mode,
        ignore_terminations=True,
    )
    eval_env = make_stackcube_env(
        num_envs=args.eval_envs,
        seed=args.seed + 10_000,
        env_id=args.env_id,
        control_mode=args.control_mode,
        reward_mode=args.reward_mode,
        ignore_terminations=True,
    )

    obs, _ = train_env.reset(seed=args.seed)
    obs_dim = int(obs.shape[-1])
    act_dim = int(train_env.single_action_space.shape[0])
    hidden_dims = (args.hidden_dim, args.hidden_dim)

    agent = TD3Agent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        device=device,
        hidden_dims=hidden_dims,
        critic_layer_norm=not args.no_layer_norm,
        actor_lr=args.lr,
        critic_lr=args.lr,
        gamma=args.gamma,
        compile_updates=not args.no_cudagraph,
    )
    replay = GPUReplayBuffer(args.buffer_size, obs_dim, act_dim, device)

    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "RL-finalproject"),
        entity=os.environ.get("WANDB_ENTITY", "Brasil_volleyball"),
        mode=os.environ.get("WANDB_MODE", "online"),
        dir=os.environ.get("WANDB_DIR", str(Path(os.environ.get("SPRED_OUTPUT_ROOT", str(ROOT / "artifacts"))) / "wandb")),
        group=args.wandb_group,
        job_type="teacher-training",
        name=(f"{args.env_id.split('/')[-1]}-{args.tag}-s{args.seed}" if "/" in args.env_id
              else f"stackcube-{args.tag}-s{args.seed}"),
        config={
            **vars(args),
            "env_id": args.env_id,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "git_commit": git_commit(),
            "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "started_at_taipei": taipei_now(),
        },
    )
    print(f"[{taipei_now()}] W&B run: {run.url}", flush=True)

    updates_per_iter = max(2, int(round(args.num_envs * args.utd)) // 2 * 2)
    env_steps = 0
    next_eval = args.eval_every
    t0 = time.perf_counter()
    last_log_t = t0
    last_log_steps = 0

    candidates = []  # list of (abs_diff, eval_sr, env_steps, path)
    best_sr = -1.0
    reached_stop = False

    while env_steps < args.max_steps:
        if env_steps < args.learning_starts:
            act = torch.empty((args.num_envs, act_dim), device=device).uniform_(-1.0, 1.0)
        else:
            act = agent.act(obs, expl_noise=args.expl_noise, random_eps=args.random_eps)

        next_obs, rew, term, trunc, infos = train_env.step(act)
        dones = torch.logical_or(term, trunc)
        real_next_obs = next_obs.clone()
        if "final_observation" in infos and dones.any():
            real_next_obs[dones] = infos["final_observation"][dones]
        mask = 1.0 - term.float()
        replay.add_batch(obs, act, rew.float(), real_next_obs, mask)
        obs = next_obs
        env_steps += args.num_envs

        need_eval = env_steps >= next_eval or env_steps >= args.max_steps
        if env_steps >= args.learning_starts and replay.size >= args.batch_size:
            agent.update_many(
                replay,
                updates_per_iter,
                args.batch_size,
                collect_metrics=need_eval,
                log_grads=False,
            )

        if need_eval:
            ev = evaluate_policy(agent.actor, eval_env, args.eval_episodes, eval_seed=args.seed + 50_000)
            fd = getattr(eval_env, "last_final_dgeo", None)   # maze geodesic modes: path distance left at the end
            if fd is not None:
                ev["eval/final_dgeo_mean"] = float(np.mean(fd))
                ev["eval/final_dgeo_min"] = float(np.min(fd))
            now = time.perf_counter()
            sps = (env_steps - last_log_steps) / max(now - last_log_t, 1e-6)
            avg_sps = env_steps / max(now - t0, 1e-6)
            last_log_t = now
            last_log_steps = env_steps

            row = {
                "train_env_steps": env_steps,
                "perf/sps": sps,
                "perf/avg_sps": avg_sps,
                **ev,
                **agent.last_metrics,
            }
            wandb.log(row, step=env_steps)

            sr = ev["eval/success_rate"]
            so = ev["eval/success_once"]
            ret = ev["eval/mean_return"]
            extra = ""
            if "eval/final_dgeo_mean" in ev:
                extra = f" dgeo={ev['eval/final_dgeo_mean']:.2f}(min {ev['eval/final_dgeo_min']:.2f})"
            if "eval/stage1_once" in ev:
                extra = f" s1={ev['eval/stage1_once']:.3f} gC={ev.get('eval/graspC_once', 0.0):.3f}"
            print(
                f"[{taipei_now()}] step={env_steps:>9,}/{args.max_steps:,} "
                f"sr={sr:.3f} once={so:.3f}{extra} ret={ret:.2f} "
                f"q={agent.last_metrics.get('train/q_mean', 0.0):.2f} "
                f"sps={sps:.0f} avg_sps={avg_sps:.0f}",
                flush=True,
            )

            meta = {
                "env_id": args.env_id,
                "control_mode": args.control_mode,
                "reward_mode": args.reward_mode,
                "seed": args.seed,
                "train_env_steps": env_steps,
                "eval_success_rate_128": sr,
                "eval_success_once_128": so,
                "eval_mean_return_128": ret,
                "gamma": args.gamma,
                "hidden_dims": list(hidden_dims),
                "critic_layer_norm": not args.no_layer_norm,
                "git_commit": git_commit(),
                "wandb_url": run.url,
                "saved_at_taipei": taipei_now(),
            }
            min_cand = args.min_candidate_success if args.min_candidate_success is not None else max(0.05, args.target_success - 0.10)
            max_cand = args.max_candidate_success if args.max_candidate_success is not None else min(0.95, args.target_success + 0.15)
            if min_cand <= sr <= max_cand:
                snap_path = snap_dir / f"step_{env_steps:07d}_sr_{sr:.3f}.pt"
                save_teacher_checkpoint(snap_path, agent.actor, meta)
                candidates.append((abs(sr - args.target_success), sr, env_steps, snap_path))
            if sr > best_sr:
                best_sr = sr
                save_teacher_checkpoint(out_dir / f"{args.tag}_best.pt", agent.actor, meta)

            next_eval += args.eval_every
            if sr >= args.stop_after_success and candidates:
                print(
                    f"[{taipei_now()}] Reached sr={sr:.3f} >= {args.stop_after_success:.2f} "
                    f"with {len(candidates)} candidate(s) near {args.target_success:.2f}; stopping early.",
                    flush=True,
                )
                reached_stop = True
                break

    # Pick the closest candidate to target_success and verify on 512 episodes with fresh seed.
    selected_path = None
    if candidates:
        candidates.sort(key=lambda x: x[0])
        top = candidates[:3]
        print(f"[{taipei_now()}] Re-evaluating top {len(top)} candidates on {args.final_eval_episodes} episodes:", flush=True)
        verified = []
        for _, approx_sr, step_k, cpath in top:
            payload = torch.load(cpath, map_location=device, weights_only=False)
            agent.actor.load_state_dict(payload["actor_state_dict"])
            ev512 = evaluate_policy(
                agent.actor,
                eval_env,
                args.final_eval_episodes,
                eval_seed=90_000,
            )
            sr512 = ev512["eval/success_rate"]
            print(
                f"  candidate step={step_k:,} sr128={approx_sr:.3f} -> "
                f"sr512={sr512:.4f} once512={ev512['eval/success_once']:.4f} ret512={ev512['eval/mean_return']:.2f}",
                flush=True,
            )
            verified.append((abs(sr512 - args.target_success), sr512, ev512, step_k, cpath, payload))
        verified.sort(key=lambda x: x[0])
        _, sr512, ev512, step_k, cpath, payload = verified[0]
        final_meta = dict(payload["meta"])
        final_meta.update(
            {
                "selected_from": str(cpath),
                "eval_episodes_verified": args.final_eval_episodes,
                "eval_seed_verified": 90_000,
                "eval_success_rate": sr512,
                "eval_success_once": ev512["eval/success_once"],
                "eval_mean_return": ev512["eval/mean_return"],
                "peak_training_success_rate_128": best_sr,
                "verified_at_taipei": taipei_now(),
            }
        )
        selected_path = out_dir / f"{args.tag}.pt"
        agent.actor.load_state_dict(payload["actor_state_dict"])
        save_teacher_checkpoint(selected_path, agent.actor, final_meta)
        wandb.summary["selected_teacher_path"] = str(selected_path)
        wandb.summary["selected_teacher_step"] = step_k
        wandb.summary["selected_teacher_sr512"] = sr512
        wandb.summary["selected_teacher_once512"] = ev512["eval/success_once"]
        wandb.summary["peak_training_sr128"] = best_sr
        print(
            f"[{taipei_now()}] Saved frozen teacher to {selected_path} "
            f"(512-ep standalone success_at_end={sr512:.4f}, success_once={ev512['eval/success_once']:.4f})",
            flush=True,
        )
    else:
        print(f"[{taipei_now()}] WARNING: No candidate in [0.25, 0.60] found! Peak sr={best_sr:.3f}", flush=True)

    train_env.close()
    eval_env.close()
    run.finish()


if __name__ == "__main__":
    main()
