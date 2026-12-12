"""Collect expert demos for Stack3Cubes-v1 via a GPU-vectorized scripted controller,
then train an IBRL-style neural BC Actor teacher and select a verified 20-30% checkpoint.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import (
    Actor,
    DEFAULT_CONTROL_MODE,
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


@torch.no_grad()
def collect_scripted_demos(
    num_envs: int = 128,
    target_success_eps: int = 200,
    seed: int = 100,
    max_rounds: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Run a 12-phase GPU-vectorized waypoint controller in pd_ee_delta_pos to collect
    verified successful (obs, act) trajectories for Stack3Cubes-v1 (horizon=100).
    """
    env = make_stackcube_env(
        num_envs=num_envs,
        seed=seed,
        env_id="Stack3Cubes-v1",
        control_mode=DEFAULT_CONTROL_MODE,
        reward_mode="sparse",
        ignore_terminations=True,
    )
    base_env = env.unwrapped
    device = base_env.device
    horizon = env._max_episode_steps  # 100

    all_obs_eps = []
    all_act_eps = []
    total_eps = 0
    total_succ = 0

    for rnd in range(max_rounds):
        obs, _ = env.reset(seed=seed + rnd * 1000)
        ep_obs = torch.empty((horizon, num_envs, obs.shape[-1]), dtype=torch.float32, device=device)
        ep_act = torch.empty((horizon, num_envs, 4), dtype=torch.float32, device=device)

        phase = torch.zeros(num_envs, dtype=torch.long, device=device)
        timer = torch.zeros(num_envs, dtype=torch.long, device=device)
        final_info = None

        for step in range(horizon):
            tcp = base_env.agent.tcp.pose.p
            pA = base_env.cubeA.pose.p
            pB = base_env.cubeB.pose.p
            pC = base_env.cubeC.pose.p

            # Waypoint targets per phase
            target = tcp.clone()
            grip = torch.ones(num_envs, device=device)  # +1 open, -1 closed

            # Phase 0: hover above A
            m = phase == 0
            if m.any():
                target[m] = pA[m] + torch.tensor([0.0, 0.0, 0.06], device=device)
                grip[m] = 1.0
                reached = torch.linalg.norm(target - tcp, dim=-1) < 0.015
                phase[m & reached] = 1

            # Phase 1: descend to A
            m = phase == 1
            if m.any():
                target[m] = pA[m]
                grip[m] = 1.0
                reached = torch.linalg.norm(target - tcp, dim=-1) < 0.010
                phase[m & reached] = 2
                timer[m & reached] = 0

            # Phase 2: close gripper on A (hold 5 steps)
            m = phase == 2
            if m.any():
                target[m] = pA[m]
                grip[m] = -1.0
                timer[m] += 1
                phase[m & (timer >= 5)] = 3

            # Phase 3: lift A straight up to fixed z=0.11
            m = phase == 3
            if m.any():
                target[m] = torch.stack([tcp[m, 0], tcp[m, 1], torch.full((m.sum(),), 0.11, device=device)], dim=-1)
                grip[m] = -1.0
                reached = tcp[:, 2] > 0.095
                phase[m & reached] = 4

            # Phase 4: move A above B
            m = phase == 4
            if m.any():
                target[m] = pB[m] + torch.tensor([0.0, 0.0, 0.09], device=device)
                grip[m] = -1.0
                reached = torch.linalg.norm(target - tcp, dim=-1) < 0.014
                phase[m & reached] = 5

            # Phase 5: lower A onto B
            m = phase == 5
            if m.any():
                target[m] = pB[m] + torch.tensor([0.0, 0.0, 0.041], device=device)
                grip[m] = -1.0
                reached = torch.linalg.norm(target - tcp, dim=-1) < 0.008
                phase[m & reached] = 6
                timer[m & reached] = 0

            # Phase 6: open gripper in place (hold 4 steps)
            m = phase == 6
            if m.any():
                target[m] = pB[m] + torch.tensor([0.0, 0.0, 0.041], device=device)
                grip[m] = 1.0
                timer[m] += 1
                phase[m & (timer >= 4)] = 7

            # Phase 7: lift straight up clear of A+B tower
            m = phase == 7
            if m.any():
                target[m] = pB[m] + torch.tensor([0.0, 0.0, 0.135], device=device)
                grip[m] = 1.0
                reached = tcp[:, 2] > 0.13
                phase[m & reached] = 8

            # Phase 8: hover above C
            m = phase == 8
            if m.any():
                target[m] = pC[m] + torch.tensor([0.0, 0.0, 0.07], device=device)
                grip[m] = 1.0
                reached = torch.linalg.norm(target - tcp, dim=-1) < 0.015
                phase[m & reached] = 9

            # Phase 9: descend to C
            m = phase == 9
            if m.any():
                target[m] = pC[m]
                grip[m] = 1.0
                reached = torch.linalg.norm(target - tcp, dim=-1) < 0.010
                phase[m & reached] = 10
                timer[m & reached] = 0

            # Phase 10: close gripper on C (hold 5 steps)
            m = phase == 10
            if m.any():
                target[m] = pC[m]
                grip[m] = -1.0
                timer[m] += 1
                phase[m & (timer >= 5)] = 11

            # Phase 11: lift C straight up to fixed z=0.155 (clear 2-cube tower)
            m = phase == 11
            if m.any():
                target[m] = torch.stack([tcp[m, 0], tcp[m, 1], torch.full((m.sum(),), 0.155, device=device)], dim=-1)
                grip[m] = -1.0
                reached = tcp[:, 2] > 0.140
                phase[m & reached] = 12

            # Phase 12: move C directly above A
            m = phase == 12
            if m.any():
                target[m] = pA[m] + torch.tensor([0.0, 0.0, 0.09], device=device)
                grip[m] = -1.0
                reached = torch.linalg.norm(target - tcp, dim=-1) < 0.014
                phase[m & reached] = 13

            # Phase 13: lower C onto A
            m = phase == 13
            if m.any():
                target[m] = pA[m] + torch.tensor([0.0, 0.0, 0.041], device=device)
                grip[m] = -1.0
                reached = torch.linalg.norm(target - tcp, dim=-1) < 0.007
                phase[m & reached] = 14
                timer[m & reached] = 0

            # Phase 14: open gripper in place (hold 5 steps)
            m = phase == 14
            if m.any():
                target[m] = pA[m] + torch.tensor([0.0, 0.0, 0.041], device=device)
                grip[m] = 1.0
                timer[m] += 1
                phase[m & (timer >= 5)] = 15

            # Phase 15: lift clear
            m = phase == 15
            if m.any():
                target[m] = torch.stack([tcp[m, 0], tcp[m, 1], torch.full((m.sum(),), 0.22, device=device)], dim=-1)
                grip[m] = 1.0

            delta = ((target - tcp) * 12.0).clamp(-1.0, 1.0)
            act = torch.cat([delta, grip.unsqueeze(-1)], dim=-1)

            ep_obs[step] = obs
            ep_act[step] = act
            obs, _, _, _, infos = env.step(act)
            if "final_info" in infos:
                final_info = infos["final_info"]

        succ = final_info["episode"]["success_at_end"].bool()
        n_ok = int(succ.sum().item())
        total_eps += num_envs
        total_succ += n_ok
        if n_ok > 0:
            # Store as (n_ok, horizon, dim) on CPU
            all_obs_eps.append(ep_obs[:, succ].transpose(0, 1).cpu())
            all_act_eps.append(ep_act[:, succ].transpose(0, 1).cpu())
        print(
            f"[{taipei_now()}] Demo round {rnd + 1}: {n_ok}/{num_envs} ({n_ok / num_envs:.1%}) "
            f"| total saved={total_succ}/{target_success_eps}",
            flush=True,
        )
        if total_succ >= target_success_eps:
            break

    env.close()
    if not all_obs_eps:
        raise RuntimeError("Scripted controller collected 0 successful episodes!")
    obs_cat = torch.cat(all_obs_eps, dim=0)[:target_success_eps]
    act_cat = torch.cat(all_act_eps, dim=0)[:target_success_eps]
    return obs_cat, act_cat, total_succ / max(total_eps, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-success", type=float, default=0.25)
    parser.add_argument("--min-success", type=float, default=0.20)
    parser.add_argument("--max-success", type=float, default=0.32)
    parser.add_argument("--target-demos", type=int, default=2000)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--final-eval-episodes", type=int, default=512)
    parser.add_argument(
        "--out-dir",
        default="/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stack3cubes/teachers",
    )
    parser.add_argument("--tag", default="stack3cubes_bc_teacher_25pct")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect scripted expert demos (or reuse cached)
    demo_cache = out_dir / "scripted_demos_2000.pt"
    if demo_cache.exists():
        blob = torch.load(demo_cache, map_location="cpu", weights_only=False)
        demo_obs, demo_act = blob["obs"], blob["act"]
        scripted_sr = blob.get("scripted_sr", 1.0)
        print(f"[{taipei_now()}] Loaded cached demos: {tuple(demo_obs.shape)} (scripted_sr={scripted_sr:.1%})", flush=True)
    else:
        demo_obs, demo_act, scripted_sr = collect_scripted_demos(
            num_envs=128, target_success_eps=args.target_demos, seed=100, max_rounds=25
        )
        torch.save({"obs": demo_obs, "act": demo_act, "scripted_sr": scripted_sr}, demo_cache)
        print(f"[{taipei_now()}] Saved {len(demo_obs)} demos to {demo_cache} (scripted_sr={scripted_sr:.1%})", flush=True)

    obs_dim = demo_obs.shape[-1]
    act_dim = demo_act.shape[-1]

    eval_env = make_stackcube_env(
        num_envs=64,
        seed=args.seed + 50_000,
        env_id="Stack3Cubes-v1",
        control_mode=DEFAULT_CONTROL_MODE,
        reward_mode="sparse",
        ignore_terminations=True,
    )

    # 2. Train 3-layer 512 BC Actor on cached demos with small obs noise (anti-covariate-shift)
    #    to cleanly cross the 20-30% teacher band.
    hidden_dims = (512, 512, 512)
    candidates = []
    for n_demos in (2000,):
        if n_demos > len(demo_obs):
            n_demos = len(demo_obs)
        seed_everything(args.seed + n_demos)
        X = demo_obs[:n_demos].reshape(-1, obs_dim).to(device)
        Y = demo_act[:n_demos].reshape(-1, act_dim).to(device)

        actor = Actor(obs_dim, act_dim, hidden_dims=hidden_dims, action_high=1.0).to(device)
        opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=5e-5)
        n_rows = X.shape[0]
        batch_size = 512

        for epoch in range(1, 201):
            perm = torch.randperm(n_rows, device=device)
            for start in range(0, n_rows, batch_size):
                idx = perm[start:start + batch_size]
                xb = X[idx] + 0.002 * torch.randn_like(X[idx])
                pred = actor(xb)
                loss = F.mse_loss(pred, Y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

            if epoch in (20, 40, 60, 80, 100, 120, 140, 160, 180, 200):
                ev = evaluate_policy(actor, eval_env, args.eval_episodes, eval_seed=args.seed + 50_000)
                sr = ev["eval/success_rate"]
                so = ev["eval/success_once"]
                s1 = ev.get("eval/stage1_once", 0.0)
                print(
                    f"[{taipei_now()}] BC n_demos={n_demos:>3} ep={epoch:>3} "
                    f"loss={loss.item():.5f} sr128={sr:.3f} once={so:.3f} s1={s1:.3f}",
                    flush=True,
                )
                if args.min_success <= sr <= args.max_success:
                    snap_path = out_dir / f"{args.tag}_nd{n_demos}_ep{epoch}_sr{sr:.3f}.pt"
                    meta = {
                        "env_id": "Stack3Cubes-v1",
                        "control_mode": DEFAULT_CONTROL_MODE,
                        "teacher_method": "bc_from_scripted_demos",
                        "n_demos": n_demos,
                        "bc_epochs": epoch,
                        "seed": args.seed,
                        "eval_success_rate_128": sr,
                        "eval_success_once_128": so,
                        "eval_stage1_once_128": s1,
                        "hidden_dims": list(hidden_dims),
                        "git_commit": git_commit(),
                        "saved_at_taipei": taipei_now(),
                    }
                    save_teacher_checkpoint(snap_path, actor, meta)
                    candidates.append((abs(sr - args.target_success), sr, n_demos, epoch, snap_path))
        if any(abs(c[1] - args.target_success) <= 0.03 for c in candidates):
            break

    if not candidates:
        eval_env.close()
        raise RuntimeError("No BC candidate fell inside target success band!")

    # 3. Verify top 3 candidates on 512 episodes with fresh seed
    candidates.sort(key=lambda x: x[0])
    verified = []
    for _, sr128, nd, ep, cpath in candidates[:3]:
        payload = torch.load(cpath, map_location=device, weights_only=False)
        actor = Actor(obs_dim, act_dim, hidden_dims=hidden_dims, action_high=1.0).to(device)
        actor.load_state_dict(payload["actor_state_dict"])
        ev512 = evaluate_policy(actor, eval_env, args.final_eval_episodes, eval_seed=90_000)
        sr512 = ev512["eval/success_rate"]
        print(
            f"  VERIFY nd={nd} ep={ep} sr128={sr128:.3f} -> "
            f"sr512={sr512:.4f} once512={ev512['eval/success_once']:.4f} s1={ev512.get('eval/stage1_once', 0.0):.4f}",
            flush=True,
        )
        verified.append((abs(sr512 - args.target_success), sr512, ev512, cpath, payload))

    verified.sort(key=lambda x: x[0])
    _, sr512, ev512, cpath, payload = verified[0]
    final_meta = dict(payload["meta"])
    final_meta.update(
        {
            "selected_from": str(cpath),
            "eval_episodes_verified": args.final_eval_episodes,
            "eval_seed_verified": 90_000,
            "eval_success_rate": sr512,
            "eval_success_once": ev512["eval/success_once"],
            "eval_stage1_once": ev512.get("eval/stage1_once", 0.0),
            "verified_at_taipei": taipei_now(),
        }
    )
    selected_path = out_dir / f"{args.tag}.pt"
    actor = Actor(obs_dim, act_dim, hidden_dims=hidden_dims, action_high=1.0).to(device)
    actor.load_state_dict(payload["actor_state_dict"])
    save_teacher_checkpoint(selected_path, actor, final_meta)
    eval_env.close()
    print(
        f"[{taipei_now()}] READY! Saved verified BC teacher -> {selected_path} "
        f"(sr512={sr512:.4f}, once512={ev512['eval/success_once']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
