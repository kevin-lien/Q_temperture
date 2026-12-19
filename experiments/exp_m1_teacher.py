"""EXP_M1 (roadmap/EXP_M1_maze.md): weak BC teachers for PointMaze / AntMaze from D4RL Minari data.

BC on N randomly chosen dataset episodes (exp5 / IBRL recipe: MLP 1024x3, dropout 0.5, lr 1e-4, batch 256, MSE on
tanh output), checkpoints every --ckpt-every steps, each checkpoint evaluated on the D4RL evaluation task
(experiments/maze_env.py, same evaluate_policy as the RL workers). Teachers are saved in the FrozenTeacher payload
format of experiments/maniskill_core.py, so exp6_sac_lqbc.py and exp_001_sac_baselines.py load them unchanged.

  python experiments/exp_m1_teacher.py --maze antmaze-umaze --episodes 10 30 100 --out-dir runs/tmp2/EXP_M1/teachers
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MINARI_DATASETS_PATH", "/tmp2/kevinlien/Q_temperture/artifacts/minari")

from experiments.maniskill_core import Actor, evaluate_policy, seed_everything  # noqa: E402
from experiments.maze_env import ADROIT, MAZES, TASKS, flat_obs, make_maze_env  # noqa: E402


def load_data(maze: str, n_eps: int, seed: int):
    import minari

    ds = minari.load_dataset(TASKS[maze]["dataset"])
    rng = np.random.default_rng(seed)
    ids = sorted(rng.choice(ds.total_episodes, size=n_eps, replace=False).tolist())
    obs, act, reached = [], [], 0
    for ep in ds.iterate_episodes(episode_indices=ids):
        o = flat_obs(ep.observations)[:-1]
        obs.append(o)
        act.append(ep.actions.astype(np.float32))
        reached += int(ep.rewards.sum() > 0)
    return np.concatenate(obs), np.concatenate(act), ids, reached


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--maze", choices=sorted(TASKS), required=True, help="maze name or Adroit task (pen, door)")
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--ckpt-every", type=int, default=20_000)
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 1024, 1024])
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--eval-envs", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(a.out_dir) / a.maze
    out.mkdir(parents=True, exist_ok=True)
    env = make_maze_env(a.eval_envs, 0, f"{'adroit' if a.maze in ADROIT else 'maze'}/{a.maze}", device=dev)
    res_path = out / "results.jsonl"
    for n in a.episodes:
        seed_everything(a.seed)
        obs, act, ids, reached = load_data(a.maze, n, a.seed)
        X = torch.as_tensor(obs, device=dev)
        Y = torch.as_tensor(np.clip(act, -1.0, 1.0), device=dev)
        actor = Actor(X.shape[1], Y.shape[1], tuple(a.hidden), action_high=1.0, dropout=a.dropout).to(dev)
        opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
        t0 = time.time()
        print(f"[{a.maze} N={n}] {len(X)} transitions, {reached}/{n} episodes reach a goal", flush=True)
        for step in range(1, a.steps + 1):
            actor.train()
            idx = torch.randint(0, len(X), (a.batch,), device=dev)
            loss = F.mse_loss(actor(X[idx]), Y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % a.ckpt_every == 0:
                ev = evaluate_policy(actor, env, a.eval_episodes, eval_seed=777)
                path = out / f"bc_n{n}_s{step // 1000}k.pt"
                meta = dict(maze=a.maze, dataset=TASKS[a.maze]["dataset"], episodes=n, episode_ids=ids,
                            transitions=len(X), step=step, loss=float(loss), eval=ev, recipe=vars(a))
                torch.save(dict(obs_dim=X.shape[1], act_dim=Y.shape[1], hidden_dims=list(a.hidden), action_high=1.0,
                                dropout=a.dropout, actor_state_dict=actor.state_dict(), meta=meta), path)
                row = dict(maze=a.maze, n=n, step=step, loss=round(float(loss), 4),
                           end=ev["eval/success_rate"], once=ev["eval/success_once"], path=str(path),
                           sec=round(time.time() - t0))
                with res_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
    env.close()


if __name__ == "__main__":
    main()
