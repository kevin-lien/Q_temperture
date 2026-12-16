"""EXP_B2 steps B2-2 / B2-3: train the flow-matching BC (Table 7, E.2) on the 200 StackCube demos,
evaluate it in chunk mode (execute 10 of 20, the paper's BC baseline) and step mode (first action every
step, how IBRL uses it), and set lambda_env by Eq. 5 (k = 1.5) from the chunk-mode rollouts.

  train : python experiments/exp_b2_flow_bc.py train --demos D --out flow_bc.pt
  eval  : python experiments/exp_b2_flow_bc.py eval --bc flow_bc.pt --mapping mapping.json --out bc_eval.json
GPU 1 only (scripts/run_exp_b2.sh sets CUDA_VISIBLE_DEVICES).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.tiger import (FlowBCPolicy, TigerGuide, TorchMap, chunk_targets, demo_episodes,  # noqa: E402
                               load_flow_bc, load_mapping, save_flow_bc)

BC_EVAL_SEED = 20000
GATE = (0.05, 0.85)


def build_dataset(demos):
    eps = demo_episodes(demos)
    obs = np.concatenate([e["obs"][:-1] for e in eps], axis=0)
    chunks = np.concatenate([chunk_targets(e["act"], 20) for e in eps], axis=0)
    return torch.as_tensor(obs, dtype=torch.float32), torch.as_tensor(chunks, dtype=torch.float32)


def train(args) -> None:
    dev = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    demos = torch.load(args.demos, map_location="cpu", weights_only=False)
    obs, chunks = build_dataset(demos)
    obs, chunks = obs.to(dev), chunks.to(dev)
    model = FlowBCPolicy(obs_dim=obs.shape[1], act_dim=chunks.shape[2], Ta=chunks.shape[1]).to(dev)
    model.set_normalizer(obs)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    log, t0 = [], time.time()
    n = obs.shape[0]
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch_size,), device=dev)
        loss = model.loss(obs[idx], chunks[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1.0 - args.ema)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if step % 1000 == 0 or step == 1:
            log.append({"step": step, "loss": float(loss.item()), "lr": sched.get_last_lr()[0],
                        "elapsed_s": time.time() - t0})
            print(json.dumps(log[-1]), flush=True)
    meta = {"demos": args.demos, "rows": n, "recipe": {k: getattr(args, k) for k in
            ("steps", "batch_size", "lr", "weight_decay", "ema", "seed")}, "cfg": model.cfg,
            "final_loss": log[-1]["loss"], "log": log, "uses": "EMA weights, last step (no selection by success)"}
    save_flow_bc(args.out, ema, meta)


@torch.no_grad()
def rollout(bc, env, episodes, seed, mode, guide=None, TH=10, gen=None):
    """mode chunk: execute the first TH actions of a chunk, then re-plan (TIGER's T_H = 10).
    mode step: sample a chunk every step and execute its first action. With a guide, the chunk-mode
    re-plans also refresh x^g and the per-episode TIGER progress return sum_t (m_{t+1} - m_t) is kept."""
    horizon = int(getattr(env, "_max_episode_steps", 50))
    N = env.num_envs
    rounds = int(math.ceil(episodes / N))
    succ, once, shaping, m_end = [], [], [], []
    for r in range(rounds):
        obs, _ = env.reset(seed=int(seed) + r * 1000)
        chunk = None
        ret = torch.zeros(N, device=obs.device)
        final = None
        for t in range(horizon):
            if mode == "step" or t % TH == 0:
                chunk = bc.sample(obs, generator=gen)
            act = chunk[:, 0] if mode == "step" else chunk[:, t % TH]
            if guide is not None and t % TH == 0:
                guide.refresh(obs, chunk, torch.full((N,), t == 0, device=obs.device))
                m_cur = guide.m(obs)
            nobs, _, _, _, infos = env.step(act)
            real = nobs.clone()
            if "final_observation" in infos:
                real = infos["final_observation"]
            if guide is not None:
                m_next = guide.m(real)
                ret += m_next - m_cur
                m_cur = m_next
                if (t + 1) % TH == 0:
                    m_end.append(m_next.cpu())
            if "final_info" in infos:
                final = infos["final_info"]["episode"]
            obs = nobs
        succ.append(final["success_at_end"].float().cpu())
        once.append(final["success_once"].float().cpu())
        shaping.append(ret.cpu())
    s = torch.cat(succ)[:episodes]
    out = {"success_at_end": float(s.mean()), "success_once": float(torch.cat(once)[:episodes].mean()),
           "episodes": int(s.numel()), "eval_seed": seed}
    if guide is not None:
        sh = torch.cat(shaping)[:episodes]
        fail = sh[s < 0.5]
        out.update({"shaping_return_mean": float(sh.mean()), "shaping_return_max": float(sh.max()),
                    "shaping_return_fail_max": float(fail.max()) if fail.numel() else None,
                    "shaping_return_fail_p95": float(fail.quantile(0.95)) if fail.numel() else None,
                    "m_segment_end_mean": float(torch.cat(m_end).mean())})
    return out


def evaluate(args) -> None:
    from experiments.maniskill_core import make_stackcube_env
    dev = torch.device("cuda:0")
    bc, meta = load_flow_bc(args.bc, dev)
    env = make_stackcube_env(num_envs=args.envs, seed=BC_EVAL_SEED, reward_mode="sparse")
    gen = torch.Generator(device=dev)
    gen.manual_seed(BC_EVAL_SEED)
    tmap = TorchMap(load_mapping(args.mapping), dev)
    guide = TigerGuide(tmap, args.envs, 4, device=dev)
    t0 = time.time()
    chunk = rollout(bc, env, args.episodes, BC_EVAL_SEED, "chunk", guide=guide, gen=gen)
    step = rollout(bc, env, args.episodes, BC_EVAL_SEED, "step", gen=gen)
    env.close()
    k = 1.5
    r_fail = chunk["shaping_return_fail_max"]
    lam_env = float(max(10.0, math.ceil(k * r_fail))) if r_fail is not None else 10.0
    lo, hi = GATE
    res = {"bc": args.bc, "mapping": args.mapping, "chunk_mode": chunk, "step_mode": step,
           "eq5": {"lambda_tiger": 1.0, "k": k, "R_fail": r_fail,
                   "lambda_env": lam_env, "rule": "lambda_env = max(10, ceil(k * R_fail))"},
           "gate": {"range": [lo, hi], "chunk_ok": lo <= chunk["success_at_end"] <= hi,
                    "step_ok": lo <= step["success_at_end"] <= hi},
           "elapsed_s": time.time() - t0}
    res["gate"]["pass"] = bool(res["gate"]["chunk_ok"] and res["gate"]["step_ok"])
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    if not res["gate"]["pass"]:
        sys.exit(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--demos", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=100_000)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight-decay", type=float, default=1e-6)
    t.add_argument("--ema", type=float, default=0.999)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
    e = sub.add_parser("eval")
    e.add_argument("--bc", required=True)
    e.add_argument("--mapping", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--episodes", type=int, default=512)
    e.add_argument("--envs", type=int, default=128)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
