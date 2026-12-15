"""EXP_B3 worker: Q2RL (experiment) vs IBRL (control) on ManiSkill3 StackCube, state, sparse (roadmap/EXP_B3_q2rl_vs_ibrl.md).

Both arms: shared BC-RNN-GMM teacher (exp_b3_bc.py), terminate on success (mask 0 at the success step, time-limit
truncation keeps mask 1), reward 5 r - 1, 16 envs with per-env auto-reset, demos cut at their first success and
preloaded into the online replay, SAC-REDQ core with one high-UTD update (4 critic steps on 64 rows + 1 actor step on
256 rows) per collected transition, i.e. 16 per vector step. One a_BC sample per env per step; IBRL's a_BC(s') is
the sample drawn at the next step (or, at an episode's last state, one extra sample there).
Q2RL only: 100 BC rollout episodes (their env steps count in the budget), MC return-to-go, 20k Q-Estimation updates,
then online with the hard Q-gate and the RL mode action.

Evaluation (every 20k env steps, 128 episodes, seed 10000 + 100 seed; final 512 episodes, seed 50000 + 1000 seed):
synchronous 50-step episodes with success = success_once (identical to success under terminate-on-success).
deployed = the method's own gate at eval (RL mode; Q2RL hard Q-gate; IBRL hard, target critic, min of 10);
student = RL mode alone.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp_b3_agents import ARM_CFG, B3Agent, Replay, mc_return_to_go  # noqa: E402
from experiments.exp_b3_bc import GMMBCPolicy, load_bc, truncate_at_success  # noqa: E402

ARMS = ("ibrl", "q2rl")


def taipei_now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


# ----------------------------------------------------------------------------------------------
# Demos
# ----------------------------------------------------------------------------------------------
def demo_rows(demos_path: str, scale: float, bias: float) -> Dict[str, np.ndarray]:
    """Demo transitions cut at the first success: reward scale*r + bias, mask 0 at the success step;
    bc_act = demo action, next_bc_act = next demo action (last row: its own), as the official demo loaders."""
    from experiments.tiger import demo_episodes
    demos = torch.load(demos_path, map_location="cpu", weights_only=False)
    rows = {k: [] for k in Replay.KEYS}
    for ep in demo_episodes(demos):
        e = truncate_at_success(ep)
        T = e["act"].shape[0]
        mask = np.ones(T)
        mask[-1] = 0.0
        rows["obs"].append(e["obs"][:T])
        rows["next_obs"].append(e["obs"][1:T + 1])
        rows["act"].append(e["act"])
        rows["rew"].append(scale * e["rew"] + bias)
        rows["mask"].append(mask)
        rows["bc_act"].append(e["act"])
        rows["next_bc_act"].append(np.concatenate([e["act"][1:], e["act"][-1:]]))
    return {k: np.concatenate(v).astype(np.float32) for k, v in rows.items()}


# ----------------------------------------------------------------------------------------------
# Q2RL rollouts + Q-Estimation
# ----------------------------------------------------------------------------------------------
def episode_quota(n_eps: int, num_envs: int) -> List[int]:
    """Episodes each env must finish: the selected set is the first n_eps in (episode index, env index) order,
    so which episodes are kept does not depend on how long they last (no bias toward short successes)."""
    return [n_eps // num_envs + (1 if i < n_eps % num_envs else 0) for i in range(num_envs)]


@torch.no_grad()
def bc_rollouts(env, bc_model, n_eps: int, scale: float, bias: float, gamma: float, seed: int, device):
    """Run the BC teacher with per-env auto-reset until every env finished its quota; returns the kept episodes'
    rows (obs, act (clipped), mc, logp, ent, rew, mask), stats and the env steps taken (all envs, all steps)."""
    N = env.num_envs
    quota = episode_quota(n_eps, N)
    gen = torch.Generator(device=device)
    gen.manual_seed(7000 + seed)
    pol = GMMBCPolicy(bc_model, N, device, generator=gen)
    obs, _ = env.reset(seed=20_000 + seed)
    t_ep = torch.zeros(N, dtype=torch.long, device=device)
    cur = [[] for _ in range(N)]
    done_eps = [[] for _ in range(N)]
    steps = 0
    horizon = int(getattr(env, "_max_episode_steps", 50))
    max_vec_steps = (max(quota) + 2) * horizon * 4
    for _ in range(max_vec_steps):
        if all(len(done_eps[i]) >= quota[i] for i in range(N)):
            break
        a_raw, logp, ent = pol.act(obs, t_ep)
        a = a_raw.clamp(-1.0, 1.0)
        nobs, r, term, trunc, infos = env.step(a)
        steps += N
        done = (term | trunc).bool()
        rt = scale * r.float() + bias
        mask = 1.0 - term.float()
        so = infos["final_info"]["episode"]["success_once"] if bool(done.any()) else None
        o_c, a_c, rt_c, m_c, lp_c, en_c = (x.cpu().numpy() for x in (obs, a, rt, mask, logp, ent))
        d_c = done.cpu().numpy()
        for i in range(N):
            cur[i].append((o_c[i], a_c[i], rt_c[i], m_c[i], lp_c[i], en_c[i]))
            if d_c[i]:
                if len(done_eps[i]) < quota[i]:
                    done_eps[i].append({"steps": cur[i], "success": bool(so[i])})
                cur[i] = []
        t_ep = torch.where(done, torch.zeros_like(t_ep), t_ep + 1)
        obs = nobs
    else:
        raise RuntimeError("BC rollouts did not finish their quota")
    eps = [done_eps[i][j] for j in range(max(quota)) for i in range(N) if j < len(done_eps[i])]
    assert len(eps) == n_eps
    cols = {k: [] for k in ("obs", "act", "rew", "mask", "logp", "ent", "mc")}
    for e in eps:
        st = e["steps"]
        rew = [s[2] for s in st]
        msk = [s[3] for s in st]
        cols["mc"].extend(mc_return_to_go(rew, msk, gamma, reward_neg=bias))
        for k, j in (("obs", 0), ("act", 1), ("rew", 2), ("mask", 3), ("logp", 4), ("ent", 5)):
            cols[k].extend(s[j] for s in st)
    data = {k: torch.as_tensor(np.asarray(v, dtype=np.float32), device=device) for k, v in cols.items()}
    stats = {"episodes": len(eps), "rows": int(data["obs"].shape[0]), "env_steps": steps,
             "success": float(np.mean([e["success"] for e in eps])),
             "mean_len": float(np.mean([len(e["steps"]) for e in eps])),
             "mc_mean": float(data["mc"].mean()), "logp_mean": float(data["logp"].mean()),
             "ent_mean": float(data["ent"].mean()),
             "logp_plus_ent_mean": float((data["logp"] + data["ent"]).mean()),
             "logp_plus_ent_std": float((data["logp"] + data["ent"]).std())}
    return data, stats


def q_estimation(agent: B3Agent, data: Dict[str, torch.Tensor], steps: int, batch: int, seed: int,
                 log_every: int = 1000) -> List[Dict]:
    g = torch.Generator(device=agent.device)
    g.manual_seed(8000 + seed)
    n = data["obs"].shape[0]
    log, acc = [], {}
    for u in range(1, steps + 1):
        ix = torch.randint(0, n, (batch,), device=agent.device, generator=g)
        info = agent.qest_step(data["obs"][ix], data["act"][ix], data["mc"][ix], data["logp"][ix], data["ent"][ix])
        for k, v in info.items():
            acc[k] = acc.get(k, 0.0) + v
        if u % log_every == 0:
            log.append({"update": u, **{k: v / log_every for k, v in acc.items()}})
            acc = {}
    return log


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(agent: B3Agent, bc_model, env, episodes: int, seed: int, mode: str) -> Dict[str, float]:
    N = env.num_envs
    dev = agent.device
    horizon = int(getattr(env, "_max_episode_steps", 50))
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    once, bcf, qrl, qbc = [], [], [], []
    for r in range(int(math.ceil(episodes / N))):
        obs, _ = env.reset(seed=int(seed) + r * 1000)
        pol = GMMBCPolicy(bc_model, N, dev, generator=gen) if mode == "deployed" else None
        used = torch.zeros(N, device=dev)
        final = None
        for t in range(horizon):
            a = agent.rl_action(obs, mode=True)
            if mode == "deployed":
                a_raw, logp, ent = pol.act(obs, torch.full((N,), t, dtype=torch.long, device=dev))
                use, sc = agent.gate(obs, a, a_raw.clamp(-1.0, 1.0), logp, ent, train=False)
                a = torch.where(use.unsqueeze(-1), a_raw.clamp(-1.0, 1.0), a)
                used += use.float()
                qrl.append(float(sc["q_rl"].mean()))
                qbc.append(float(sc["q_bc"].mean()))
            obs, _, _, _, infos = env.step(a)
            if "final_info" in infos:
                final = infos["final_info"]["episode"]
        once.append(final["success_once"].float())
        bcf.append(used / horizon)
    s = torch.cat(once)[:episodes]
    out = {f"eval_{mode}/success": float(s.mean()), f"eval_{mode}/episodes": int(s.numel())}
    if mode == "deployed":
        out.update({"eval_deployed/bc_frac": float(torch.cat(bcf)[:episodes].mean()),
                    "eval_deployed/q_rl": float(np.mean(qrl)), "eval_deployed/q_bc": float(np.mean(qbc))})
    return out


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--bc", required=True, help="gmm_bc.pt from exp_b3_bc.py select")
    ap.add_argument("--bc-eval", required=True, help="bc_eval.json (gate pass, confirmed success)")
    ap.add_argument("--max-steps", type=int, default=1_000_000)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--eval-episodes", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=20_000)
    ap.add_argument("--final-eval-episodes", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--utd", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--ensemble", type=int, default=10)
    ap.add_argument("--subsample", type=int, default=2)
    ap.add_argument("--reward-scale", type=float, default=5.0)
    ap.add_argument("--reward-bias", type=float, default=-1.0)
    ap.add_argument("--bc-weight", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--qest-episodes", type=int, default=100)
    ap.add_argument("--qest-steps", type=int, default=20_000)
    ap.add_argument("--buffer-size", type=int, default=0, help="0 = max_steps + demo rows (never fills, as 2e6)")
    ap.add_argument("--no-cudagraph", action="store_true")
    ap.add_argument("--sim-backend", default="gpu", choices=("gpu", "cpu"), help="cpu only for CPU tests")
    args = ap.parse_args()

    from experiments.maniskill_core import make_stackcube_env  # needs the simulator
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda:0" if (torch.cuda.is_available() and args.sim_backend == "gpu") else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    metrics_path, run_path = out / "metrics.jsonl", out / "run.json"

    bc_eval = json.loads(Path(args.bc_eval).read_text())
    if not bc_eval.get("pass"):
        raise SystemExit("BC gate not passed")
    bc_model, bc_ck = load_bc(args.bc, dev)
    cfg = ARM_CFG[args.arm]
    benv = dict(reward_mode="sparse", sim_backend=args.sim_backend)
    train_env = make_stackcube_env(num_envs=args.num_envs, seed=args.seed, ignore_terminations=False, **benv)
    eval_env = make_stackcube_env(num_envs=args.eval_envs, seed=10_000 + 100 * args.seed, ignore_terminations=True,
                                  **benv)
    obs, _ = train_env.reset(seed=args.seed)
    obs_dim, act_dim = int(obs.shape[-1]), int(train_env.single_action_space.shape[0])
    agent = B3Agent(args.arm, obs_dim, act_dim, dev, hidden=cfg["hidden"], activation=cfg["activation"],
                    actor_dropout=cfg["actor_dropout"], lr=cfg["lr"], ensemble=args.ensemble, subsample=args.subsample,
                    gamma=args.gamma, tau=args.tau, bc_weight=args.bc_weight, beta=args.beta, utd=args.utd,
                    batch=args.batch_size, use_cudagraph=not args.no_cudagraph)
    demo = demo_rows(args.demos, args.reward_scale, args.reward_bias)
    cap = args.buffer_size or (args.max_steps + demo["obs"].shape[0] + 1024)
    replay = Replay(cap, obs_dim, act_dim, dev)
    replay.add(**{k: torch.as_tensor(v) for k, v in demo.items()})

    run = {"status": "running", "arm": args.arm, "seed": args.seed, "max_env_steps": args.max_steps,
           "train_env_steps": 0, "arm_cfg": cfg, "obs_dim": obs_dim, "act_dim": act_dim,
           "demo_rows": int(demo["obs"].shape[0]), "bc": args.bc, "bc_epoch": bc_ck.get("epoch"),
           "bc_success": bc_eval["success"], "config": vars(args),
           "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "started_at_taipei": taipei_now(),
           "command": sys.argv}
    write_json(run_path, run)
    eval_seed = 10_000 + 100 * args.seed
    t0 = time.perf_counter()
    env_steps = 0
    try:
        if args.arm == "q2rl":
            tq = time.perf_counter()
            data, rstats = bc_rollouts(train_env, bc_model, args.qest_episodes, args.reward_scale, args.reward_bias,
                                       args.gamma, args.seed, dev)
            env_steps = rstats["env_steps"]
            run["qest_rollouts"] = rstats
            run["qest_log"] = q_estimation(agent, data, args.qest_steps, args.batch_size, args.seed)
            run["qest_seconds"] = time.perf_counter() - tq
            write_json(run_path, run)
            del data
            obs, _ = train_env.reset(seed=args.seed)    # online starts from the same reset as the IBRL arm

        def do_eval(step: int, extra: Dict) -> Dict:
            row = {"train_env_steps": step,
                   **evaluate(agent, bc_model, eval_env, args.eval_episodes, eval_seed, "deployed"),
                   **evaluate(agent, bc_model, eval_env, args.eval_episodes, eval_seed, "student"), **extra}
            append_jsonl(metrics_path, row)
            return row

        do_eval(env_steps, {"phase": "after_qest" if args.arm == "q2rl" else "init"})
        N = args.num_envs
        gen = torch.Generator(device=dev)
        gen.manual_seed(1000 + args.seed)
        bcp = GMMBCPolicy(bc_model, N, dev, generator=gen)
        t_ep = torch.zeros(N, dtype=torch.long, device=dev)
        pending = None
        next_eval = (env_steps // args.eval_every + 1) * args.eval_every
        t_last, s_last = time.perf_counter(), env_steps
        s_start = env_steps
        win = {"bc": 0.0, "rows": 0.0, "q_rl": 0.0, "q_bc": 0.0, "n": 0.0, "succ": [], "len": []}
        while env_steps < args.max_steps:
            a_raw, logp, ent = bcp.act(obs, t_ep)
            a_bc = a_raw.clamp(-1.0, 1.0)
            if pending is not None:          # a_BC(s') of last step's rows = this step's sample (envs not reset)
                keep = ~pending.pop("done")
                pending["next_bc_act"][keep] = a_bc[keep]
                replay.add(**pending)
            a_rl = agent.rl_action(obs, mode=(args.arm == "q2rl"))
            use, sc = agent.gate(obs, a_rl, a_bc, logp, ent, train=True)
            a = torch.where(use.unsqueeze(-1), a_bc, a_rl)
            nobs, r, term, trunc, infos = train_env.step(a)
            done = (term | trunc).bool()
            nxt = nobs.clone()
            nbc = torch.zeros_like(a)
            if bool(done.any()):
                rows = done.nonzero().squeeze(-1)
                nxt[rows] = infos["final_observation"][rows]
                nbc[rows] = bcp.peek(nxt[rows], rows, t_ep[rows] + 1).clamp(-1.0, 1.0)
                ep = infos["final_info"]["episode"]
                win["succ"].extend(ep["success_once"][rows].float().tolist())
                win["len"].extend(ep["episode_len"][rows].float().tolist())
            pending = {"obs": obs.clone(), "act": a, "rew": args.reward_scale * r.float() + args.reward_bias,
                       "next_obs": nxt, "mask": 1.0 - term.float(), "bc_act": a_bc, "next_bc_act": nbc, "done": done}
            win["bc"] += float(use.float().sum())
            win["rows"] += N
            win["q_rl"] += float(sc["q_rl"].mean())
            win["q_bc"] += float(sc["q_bc"].mean())
            win["n"] += 1
            t_ep = torch.where(done, torch.zeros_like(t_ep), t_ep + 1)
            obs = nobs
            env_steps += N
            agent.update_many(replay, N)     # one high-UTD update per collected transition
            if env_steps >= next_eval or env_steps >= args.max_steps:
                now = time.perf_counter()
                extra = {"perf/sps": (env_steps - s_last) / max(now - t_last, 1e-6),
                         "perf/avg_sps": (env_steps - s_start) / max(now - t0, 1e-6),
                         "perf/updates": agent.updates, "perf/replay_size": replay.size,
                         "exec/bc_frac": win["bc"] / max(win["rows"], 1.0),
                         "gate/q_rl": win["q_rl"] / max(win["n"], 1.0), "gate/q_bc": win["q_bc"] / max(win["n"], 1.0),
                         "train/success": float(np.mean(win["succ"])) if win["succ"] else None,
                         "train/episode_len": float(np.mean(win["len"])) if win["len"] else None,
                         "train/episodes": len(win["succ"]),
                         **agent.train_metrics()}
                if dev.type == "cuda":
                    extra["perf/gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
                row = do_eval(env_steps, extra)
                print(json.dumps({k: row.get(k) for k in ("train_env_steps", "eval_deployed/success",
                                                          "eval_student/success", "exec/bc_frac", "perf/sps")}),
                      flush=True)
                win = {k: ([] if isinstance(v, list) else 0.0) for k, v in win.items()}
                t_last, s_last = time.perf_counter(), env_steps
                next_eval += args.eval_every
                run["train_env_steps"] = env_steps
                write_json(run_path, run)

        fe_seed = 50_000 + 1000 * args.seed
        final = {"eval_seed": fe_seed, "train_env_steps": env_steps,
                 **evaluate(agent, bc_model, eval_env, args.final_eval_episodes, fe_seed, "deployed"),
                 **evaluate(agent, bc_model, eval_env, args.final_eval_episodes, fe_seed, "student")}
        write_json(out / "final_eval.json", final)
        torch.save(agent.state(), out / "final_agent.pt")
        run.update({"status": "completed", "train_env_steps": env_steps, "final_eval": final,
                    "updates": agent.updates, "warmup_updates": agent.warmup_updates,
                    "elapsed_seconds": time.perf_counter() - t0, "finished_at_taipei": taipei_now()})
        write_json(run_path, run)
    except Exception as exc:
        run.update({"status": "failed", "train_env_steps": env_steps, "error": repr(exc),
                    "failed_at_taipei": taipei_now()})
        write_json(run_path, run)
        raise
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
