"""PPO without a teacher on ManiSkill3 (GPU sim): the no-teacher on-policy control of
roadmap_ibrl_compare_harder.md §11 (C6-b, PokeCube-v1).

Same environment, reward and evaluation as the TD3 arms (maniskill_exp2_run.py): state obs, sparse reward,
fixed horizon (ignore_terminations, episodes end together at the registered max_episode_steps), 128-episode
deterministic evaluation every 50k env steps with the shared evaluate_policy (mean action, no teacher).
Hyperparameters follow ManiSkill's state-based PPO baseline (Tanh MLP 256x3, orthogonal init, gamma 0.8,
GAE 0.9, clip 0.2, target KL 0.1, normalised advantages). A rollout of num_steps = horizon steps is one
whole episode per env; the time-limit truncation at its end bootstraps with V(final observation).

Writes the same files as maniskill_exp2_run.py (run.json, metrics.jsonl, terminal-progress.jsonl,
final_actor.pt), so maniskill_compare.py launches it as mode "ppo" and the plot scripts read it unchanged.
Runs only where CUDA_VISIBLE_DEVICES points (the launcher sets GPU 1).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import (  # noqa: E402
    DEFAULT_CONTROL_MODE,
    DEFAULT_ENV_ID,
    evaluate_policy,
    make_stackcube_env,
    seed_everything,
)
from experiments.maniskill_exp2 import taipei_now  # noqa: E402


def layer_init(layer: nn.Linear, std: float = float(np.sqrt(2)), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class PPOAgent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1)),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01 * float(np.sqrt(2))),
        )
        self.actor_logstd = nn.Parameter(torch.ones(1, act_dim) * -0.5)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def act_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = self.actor_mean(obs)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.value(obs)


class DeterministicActor(nn.Module):
    """evaluate_policy interface: actor(obs) -> action, .action_high."""

    def __init__(self, agent: PPOAgent, action_high: float) -> None:
        super().__init__()
        self.agent = agent
        self.action_high = float(action_high)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.agent.actor_mean(obs)


def gae(rewards, values, next_values, gamma: float, lam: float) -> torch.Tensor:
    """rewards, values, next_values: (T, N). No terminations inside the rollout (ignore_terminations);
    next_values[-1] = V(final observation) bootstraps the time-limit truncation."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(payload) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # launcher interface (maniskill_compare.py passes these to every worker)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--mode", choices=("ppo",), required=True)
    parser.add_argument("--teacher", default=None, help="ignored: PPO uses no teacher")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--wandb-group", default="maniskill-ppo")
    parser.add_argument("--max-steps", type=int, default=6_000_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--reward-mode", default="sparse")
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE)
    # PPO (ManiSkill state baseline)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--gae-lambda", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--update-epochs", type=int, default=8)
    parser.add_argument("--num-minibatches", type=int, default=32)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.1)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path, progress_path, run_json_path = (out_dir / "metrics.jsonl", out_dir / "terminal-progress.jsonl",
                                                  out_dir / "run.json")

    train_env = make_stackcube_env(num_envs=args.num_envs, seed=args.seed, env_id=args.env_id,
                                   control_mode=args.control_mode, reward_mode=args.reward_mode,
                                   ignore_terminations=True)
    eval_env = make_stackcube_env(num_envs=args.eval_envs, seed=10_000 + args.seed * 100, env_id=args.env_id,
                                  control_mode=args.control_mode, reward_mode=args.reward_mode,
                                  ignore_terminations=True)
    eval_seed = 10_000 + args.seed * 100  # same evaluation resets as maniskill_exp2_run.py
    horizon = int(train_env._max_episode_steps)
    obs, _ = train_env.reset(seed=args.seed)
    obs_dim = int(obs.shape[-1])
    act_dim = int(train_env.single_action_space.shape[0])
    low = torch.as_tensor(train_env.single_action_space.low, device=device, dtype=torch.float32)
    high = torch.as_tensor(train_env.single_action_space.high, device=device, dtype=torch.float32)

    agent = PPOAgent(obs_dim, act_dim).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    eval_actor = DeterministicActor(agent, float(high.max().item()))
    T, N = horizon, args.num_envs
    batch = T * N
    minibatch = batch // args.num_minibatches

    import wandb

    run = wandb.init(project=os.environ.get("WANDB_PROJECT", "RL-finalproject"),
                     entity=os.environ.get("WANDB_ENTITY", "Brasil_volleyball"),
                     mode=os.environ.get("WANDB_MODE", "offline"),
                     dir=os.environ.get("WANDB_DIR", str(out_dir)), group=args.wandb_group,
                     job_type="ppo", name=f"{args.label} s{args.seed}",
                     config={**vars(args), "obs_dim": obs_dim, "act_dim": act_dim, "horizon": horizon})
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    run_state = {"status": "running", "arm": args.arm, "label": args.label, "seed": args.seed,
                 "env_id": args.env_id, "control_mode": args.control_mode, "reward_mode": args.reward_mode,
                 "learner": "ppo", "teacher": None, "use_fixed_demos": False, "demo_rows": 0,
                 "max_env_steps": args.max_steps, "train_env_steps": 0, "num_envs": N, "horizon": horizon,
                 "eval_every": args.eval_every, "eval_episodes": args.eval_episodes, "ppo": vars(args),
                 "teacher_steps_total": 0, "teacher_queries_total": 0, "git_commit": commit,
                 "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "wandb_url": run.url,
                 "started_at_taipei": taipei_now(), "command": sys.argv}
    write_json(run_json_path, run_state)

    obs_buf = torch.zeros((T, N, obs_dim), device=device)
    act_buf = torch.zeros((T, N, act_dim), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)
    nextval_buf = torch.zeros((T, N), device=device)

    env_steps, next_eval, last_sr = 0, args.eval_every, None
    t0 = time.perf_counter()
    last_t, last_steps = t0, 0
    train_m: dict = {}
    try:
        while env_steps < args.max_steps:
            # ---- rollout: one whole episode per env (num_steps = horizon)
            with torch.no_grad():
                for t in range(T):
                    action, logp, _, value = agent.act_and_value(obs)
                    next_obs, rew, term, trunc, infos = train_env.step(torch.clamp(action, low, high))
                    obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, action, logp, value
                    rew_buf[t] = rew.float()
                    done = torch.logical_or(term, trunc)
                    if done.any():
                        if "final_observation" in infos:
                            final = next_obs.clone()
                            final[done] = infos["final_observation"][done]
                        else:
                            final = next_obs
                        nextval_buf[t] = agent.value(final)
                    else:
                        nextval_buf[t] = agent.value(next_obs)
                    obs = next_obs
                    env_steps += N
                adv = gae(rew_buf, val_buf, nextval_buf, args.gamma, args.gae_lambda)
                ret = adv + val_buf
            # ---- update
            b_obs, b_act = obs_buf.reshape(batch, obs_dim), act_buf.reshape(batch, act_dim)
            b_logp, b_adv, b_ret, b_val = (logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1), val_buf.reshape(-1))
            clipfracs, approx_kl, stop = [], torch.zeros((), device=device), False
            for _ in range(args.update_epochs):
                perm = torch.randperm(batch, device=device)
                for start in range(0, batch, minibatch):
                    mb = perm[start:start + minibatch]
                    _, newlogp, entropy, newv = agent.act_and_value(b_obs[mb], b_act[mb])
                    logratio = newlogp - b_logp[mb]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean())
                    if args.target_kl is not None and approx_kl > args.target_kl:
                        stop = True
                        break
                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(-mb_adv * ratio,
                                        -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)).mean()
                    v_loss = 0.5 * (newv - b_ret[mb]).square().mean()
                    ent = entropy.mean()
                    loss = pg_loss - args.ent_coef * ent + args.vf_coef * v_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()
                if stop:
                    break
            train_m = {"train/policy_loss": float(pg_loss.item()), "train/value_loss": float(v_loss.item()),
                       "train/entropy": float(ent.item()), "train/approx_kl": float(approx_kl.item()),
                       "train/clipfrac": float(torch.stack(clipfracs).mean().item()) if clipfracs else 0.0,
                       "train/value_mean": float(b_val.mean().item()),
                       "train/rollout_reward_mean": float(rew_buf.mean().item()),
                       "train/kl_early_stop": float(stop)}

            now = time.perf_counter()
            if env_steps >= next_eval or env_steps >= args.max_steps:
                ev = evaluate_policy(eval_actor, eval_env, args.eval_episodes, eval_seed=eval_seed)
                sps = (env_steps - last_steps) / max(now - last_t, 1e-6)
                avg_sps = env_steps / max(now - t0, 1e-6)
                last_t, last_steps, last_sr = now, env_steps, ev["eval/success_rate"]
                row = {"train_env_steps": env_steps, "perf/sps": sps, "perf/avg_sps": avg_sps, **ev,
                       "exec/teacher_fraction": 0.0, "exec/teacher_fraction_total": 0.0,
                       "exec/teacher_steps_total": 0.0, "exec/teacher_queries": 0.0, **train_m}
                append_jsonl(metrics_path, row)
                wandb.log(row, step=env_steps)
                append_jsonl(progress_path, {"timestamp": taipei_now(), "train_env_steps": env_steps, "sps": sps,
                                             "average_sps": avg_sps, "eval_success_rate": ev["eval/success_rate"],
                                             "eval_success_once": ev["eval/success_once"], "teacher_fraction": 0.0,
                                             "phase": "train"})
                while next_eval <= env_steps:
                    next_eval += args.eval_every
                run_state["train_env_steps"] = env_steps
                write_json(run_json_path, run_state)

        torch.save({"agent_state_dict": agent.state_dict(),
                    "meta": {"arm": args.arm, "seed": args.seed, "env_id": args.env_id,
                             "control_mode": args.control_mode, "reward_mode": args.reward_mode,
                             "train_env_steps": env_steps, "final_eval_success_rate": last_sr,
                             "obs_dim": obs_dim, "act_dim": act_dim, "saved_at_taipei": taipei_now()}},
                   out_dir / "final_actor.pt")
        run_state.update({"status": "completed", "train_env_steps": env_steps, "final_eval_success_rate": last_sr,
                          "teacher_fraction_total": 0.0, "elapsed_seconds": time.perf_counter() - t0,
                          "finished_at_taipei": taipei_now()})
        write_json(run_json_path, run_state)
    except Exception as exc:
        run_state.update({"status": "failed", "train_env_steps": env_steps, "error": repr(exc),
                          "failed_at_taipei": taipei_now()})
        write_json(run_json_path, run_state)
        raise
    finally:
        train_env.close()
        eval_env.close()
        run.finish()


if __name__ == "__main__":
    main()
