"""Render N evaluation episodes of a frozen Stack3Cubes-v1 Actor checkpoint as MP4 videos
(10 individual episode MP4s + 1 combined 2x5 mosaic MP4 for easy viewing).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mani_skill.envs  # noqa: F401
import experiments.maniskill_stack3cubes  # noqa: F401
from experiments.maniskill_core import Actor, DEFAULT_CONTROL_MODE


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--env-id", default="Stack3Cubes-v1")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    meta = payload.get("meta", {})
    hidden_dims = tuple(meta.get("hidden_dims", (256, 256)))

    env = gym.make(
        args.env_id,
        num_envs=1,
        obs_mode="state",
        control_mode=DEFAULT_CONTROL_MODE,
        reward_mode="sparse",
        render_mode="rgb_array",
        sim_backend="cpu",
    )
    obs, _ = env.reset(seed=args.seed)
    obs_dim = obs.shape[-1]
    act_dim = env.action_space.shape[-1]
    actor = Actor(obs_dim, act_dim, hidden_dims=hidden_dims, action_high=1.0).to(device)
    actor.load_state_dict(payload["actor_state_dict"])
    actor.eval()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_ep_frames = []
    horizon = 100
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        frames = []
        s1_any = False
        gc_any = False
        succ_any = False
        succ_end = False
        for step in range(horizon):
            frame = env.render()
            if isinstance(frame, torch.Tensor):
                frame = frame.cpu().numpy()
            if frame.ndim == 4:
                frame = frame[0]
            frames.append(frame.astype(np.uint8))

            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            if obs_t.ndim == 1:
                obs_t = obs_t.unsqueeze(0)
            act = actor(obs_t).clamp(-1.0, 1.0).cpu().numpy()
            obs, rew, term, trunc, info = env.step(act)
            s1_any = s1_any or bool(torch.as_tensor(info.get("stage1_success", False)).any())
            gc_any = gc_any or bool(torch.as_tensor(info.get("is_cubeC_grasped", False)).any())
            s_now = bool(torch.as_tensor(info.get("success", False)).any())
            succ_any = succ_any or s_now
            succ_end = s_now

        # Append final frame
        frame = env.render()
        if isinstance(frame, torch.Tensor):
            frame = frame.cpu().numpy()
        if frame.ndim == 4:
            frame = frame[0]
        frames.append(frame.astype(np.uint8))

        ep_path = out_dir / f"ep_{ep:02d}_s1{int(s1_any)}_gC{int(gc_any)}_succ{int(succ_end)}.mp4"
        imageio.mimsave(ep_path, frames, fps=args.fps, macro_block_size=1)
        all_ep_frames.append(frames)
        print(
            f"ep={ep:02d} | s1_once={int(s1_any)} gC_once={int(gc_any)} "
            f"succ_once={int(succ_any)} succ_end={int(succ_end)} -> {ep_path.name}",
            flush=True,
        )

    # Also stitch a 2x5 mosaic video (downscaled 2x so file is crisp & compact)
    if args.episodes == 10:
        h, w, _ = all_ep_frames[0][0].shape
        hs, ws = h // 2, w // 2
        mosaic_frames = []
        n_steps = len(all_ep_frames[0])
        for t in range(n_steps):
            grid = np.zeros((2 * hs, 5 * ws, 3), dtype=np.uint8)
            for idx in range(10):
                r, c = divmod(idx, 5)
                f = all_ep_frames[idx][t][::2, ::2]
                grid[r * hs:(r + 1) * hs, c * ws:(c + 1) * ws] = f[:hs, :ws]
            mosaic_frames.append(grid)
        mosaic_path = out_dir / "mosaic_10eps.mp4"
        imageio.mimsave(mosaic_path, mosaic_frames, fps=args.fps, macro_block_size=1)
        print(f"Saved 2x5 mosaic -> {mosaic_path}", flush=True)

    env.close()


if __name__ == "__main__":
    main()
