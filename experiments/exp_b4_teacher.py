"""EXP_B4 step B4-1 (roadmap/EXP_B4_weak_teacher.md §2): weak teachers from 50 StackCube demos.

Three teachers, each trained 100k steps with an EMA checkpoint every 5k steps:
  flow       flow-matching BC (same net and recipe as EXP_B2), predicts a 20-step chunk
  mlp        plain BC: MLP 3 x 256 (LayerNorm, ReLU), tanh, MSE on the single next action
  mlp_chunk  plain BC: same MLP, MSE on the 20-step chunk (usable by TIGER)
All are evaluated one action per step (a fresh query every step, first action of the chunk).

Selection (§2.3): evaluate the last checkpoint on 512 episodes; inside [0.30, 0.50] -> use it. Otherwise
evaluate earlier checkpoints on 128 episodes, take the latest one inside the range, confirm on 512.

  train  : python experiments/exp_b4_teacher.py train --kind flow --demos D --out-dir DIR
  select : python experiments/exp_b4_teacher.py select --kind flow --out-dir DIR --mapping M --teacher-out T.pt
GPU 1 only (scripts/run_exp_b4.sh sets CUDA_VISIBLE_DEVICES).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.exp_b2_flow_bc import BC_EVAL_SEED, rollout  # noqa: E402
from experiments.tiger import (FlowBCPolicy, TigerGuide, TorchMap, chunk_targets, demo_episodes,  # noqa: E402
                               load_mapping)

RANGE = (0.30, 0.50)
KINDS = ("flow", "mlp", "mlp_chunk")
SCAN_EPISODES, CONFIRM_EPISODES = 128, 512


class MLPBCPolicy(nn.Module):
    """Plain BC: deterministic MLP on normalised state -> tanh action chunk [B, Ta, A] (Ta = 1 or 20)."""

    def __init__(self, obs_dim: int = 48, act_dim: int = 4, Ta: int = 1, hidden: int = 256, layers: int = 3) -> None:
        super().__init__()
        self.cfg = dict(obs_dim=obs_dim, act_dim=act_dim, Ta=Ta, hidden=hidden, layers=layers)
        self.obs_dim, self.act_dim, self.Ta = obs_dim, act_dim, Ta
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        mods, d = [], obs_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.ReLU()]
            d = hidden
        mods.append(nn.Linear(d, Ta * act_dim))
        self.net = nn.Sequential(*mods)

    def set_normalizer(self, obs: torch.Tensor) -> None:
        self.obs_mean.copy_(obs.mean(0))
        self.obs_std.copy_(obs.std(0).clamp_min(1e-3))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs - self.obs_mean) / self.obs_std
        return torch.tanh(self.net(x)).view(-1, self.Ta, self.act_dim)

    def loss(self, obs: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(self.forward(obs), chunk[:, :self.Ta])

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        return self.forward(obs)


def build_model(kind: str, obs_dim: int, act_dim: int) -> nn.Module:
    if kind == "flow":
        return FlowBCPolicy(obs_dim=obs_dim, act_dim=act_dim, Ta=20)
    return MLPBCPolicy(obs_dim=obs_dim, act_dim=act_dim, Ta=1 if kind == "mlp" else 20)


def save_teacher(path: Path, kind: str, model: nn.Module, meta: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "cfg": model.cfg, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "meta": meta}, path)


class IBRLMLPTeacher(nn.Module):
    """The older IBRL-recipe MLP BC (maniskill_bc.py, e.g. teachers/bc_demos200.pt: 3 x 1024, dropout 0.5, tanh, one
    action), wrapped to the EXP_B4 teacher interface: .sample(obs) -> [B, 1, A]. Eval mode, so dropout is off."""

    def __init__(self, payload: Dict) -> None:
        super().__init__()
        from experiments.maniskill_core import Actor
        self.actor = Actor(int(payload["obs_dim"]), int(payload["act_dim"]), tuple(payload["hidden_dims"]),
                           action_high=float(payload.get("action_high", 1.0)), dropout=float(payload.get("dropout", 0.0)))
        self.actor.load_state_dict(payload["actor_state_dict"])
        self.cfg = {"obs_dim": int(payload["obs_dim"]), "act_dim": int(payload["act_dim"]),
                    "hidden_dims": list(payload["hidden_dims"]), "dropout": float(payload.get("dropout", 0.0))}

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs).clamp(-self.actor.action_high, self.actor.action_high).unsqueeze(1)

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        return self.forward(obs)


def load_teacher(path, device) -> Tuple[nn.Module, Dict]:
    """Any EXP_B4 teacher (or an EXP_B2 flow file without 'kind', or an older IBRL-recipe MLP BC with
    'actor_state_dict'); returns a frozen model with .sample(obs, generator)."""
    payload = torch.load(path, map_location=device, weights_only=False)
    if "actor_state_dict" in payload:
        model = IBRLMLPTeacher(payload).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model, {"kind": "ibrl_mlp", **dict(payload.get("meta", {}))}
    kind = payload.get("kind", "flow")
    model = (FlowBCPolicy if kind == "flow" else MLPBCPolicy)(**payload["cfg"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {"kind": kind, **dict(payload.get("meta", {}))}


def dataset(demos) -> Tuple[torch.Tensor, torch.Tensor]:
    eps = demo_episodes(demos)
    obs = np.concatenate([e["obs"][:-1] for e in eps], axis=0)
    chunks = np.concatenate([chunk_targets(e["act"], 20) for e in eps], axis=0)
    return torch.as_tensor(obs, dtype=torch.float32), torch.as_tensor(chunks, dtype=torch.float32)


def train(args) -> None:
    dev = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    demos = torch.load(args.demos, map_location="cpu", weights_only=False)
    obs, chunks = dataset(demos)
    obs, chunks = obs.to(dev), chunks.to(dev)
    model = build_model(args.kind, obs.shape[1], chunks.shape[2]).to(dev)
    model.set_normalizer(obs)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    n, t0 = obs.shape[0], time.time()
    recipe = {k: getattr(args, k) for k in ("kind", "steps", "batch_size", "lr", "weight_decay", "ema", "seed",
                                            "save_every")}
    with (out / "train.log").open("a") as logf:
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
                row = {"step": step, "loss": float(loss.item()), "lr": sched.get_last_lr()[0],
                       "elapsed_s": time.time() - t0}
                logf.write(json.dumps(row) + "\n")
                logf.flush()
            if step % args.save_every == 0:
                save_teacher(out / f"ckpt_s{step:06d}.pt", args.kind, ema,
                             {"demos": args.demos, "rows": n, "recipe": recipe, "train_step": step,
                              "uses": "EMA weights"})
    (out / "train_done.json").write_text(json.dumps({"steps": args.steps, "elapsed_s": time.time() - t0}) + "\n")


def checkpoints(out: Path) -> List[Path]:
    return sorted(out.glob("ckpt_s*.pt"))


def step_success(path: Path, env, dev, episodes: int) -> Dict:
    model, _ = load_teacher(path, dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(BC_EVAL_SEED)
    return rollout(model, env, episodes, BC_EVAL_SEED, "step", gen=gen)


def pick(results: Dict[str, float], last: str, lo: float = RANGE[0], hi: float = RANGE[1]) -> Optional[str]:
    """The latest checkpoint whose (scan) success lies in [lo, hi]; the last one first. None if none does."""
    if lo <= results[last] <= hi:
        return last
    inside = [k for k in sorted(results) if lo <= results[k] <= hi]
    return inside[-1] if inside else None


def pick_best(results: Dict[str, float]) -> Optional[str]:
    """The checkpoint with the highest scan success; the latest one on ties. None if all are 0."""
    if not results or max(results.values()) <= 0.0:
        return None
    top = max(results.values())
    return sorted(k for k, v in results.items() if v == top)[-1]


def select(args) -> None:
    from experiments.maniskill_core import make_stackcube_env
    dev = torch.device("cuda:0")
    out = Path(args.out_dir)
    cks = checkpoints(out)
    if not cks:
        sys.exit(f"no checkpoints in {out}")
    env = make_stackcube_env(num_envs=args.envs, seed=BC_EVAL_SEED, reward_mode="sparse")
    t0 = time.time()
    lo, hi = args.lo, args.hi
    rec: Dict = {"kind": args.kind, "range": [lo, hi], "metric": "success_at_end, step mode (fresh query every step)",
                 "eval_seed": BC_EVAL_SEED, "checkpoints": {}}
    last = cks[-1]
    r_last = step_success(last, env, dev, CONFIRM_EPISODES)
    rec["checkpoints"][last.name] = {"episodes": CONFIRM_EPISODES, **r_last}
    rec["last"] = {"name": last.name, "success": r_last["success_at_end"]}
    scan = {last.name: r_last["success_at_end"]}
    if args.best or not (lo <= r_last["success_at_end"] <= hi):
        for c in reversed(cks[:-1]):
            r = step_success(c, env, dev, SCAN_EPISODES)
            rec["checkpoints"][c.name] = {"episodes": SCAN_EPISODES, **r}
            scan[c.name] = r["success_at_end"]
    if args.best:   # EXP_B7: the most successful checkpoint (latest on ties), confirmed on 512, no range check
        rec["rule"] = "best"
        lo, hi = 0.0, 1.0
        chosen = pick_best(scan)
    else:
        chosen = pick(scan, last.name, lo, hi)
    rec["chosen"] = chosen
    if chosen is not None and chosen != last.name:   # confirm on 512 episodes
        r = step_success(out / chosen, env, dev, CONFIRM_EPISODES)
        rec["checkpoints"][chosen + "@512"] = {"episodes": CONFIRM_EPISODES, **r}
        rec["chosen_confirm"] = r["success_at_end"]
        if not (lo <= r["success_at_end"] <= hi):   # the 512-episode confirmation must be in range too
            rec["confirm_outside_range"] = True
            rec["scan_pick"], chosen = chosen, None
            rec["chosen"] = None
    elif chosen is not None:
        rec["chosen_confirm"] = r_last["success_at_end"]
    rec["pass"] = bool(chosen is not None)
    if chosen is not None and args.kind in ("flow", "mlp_chunk") and args.mapping:
        # chunk-mode rollouts with the TIGER guide: lambda_env by Eq. 5 (as EXP_B2), plus chunk-mode success
        model, _ = load_teacher(out / chosen, dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(BC_EVAL_SEED)
        tmap = TorchMap(load_mapping(args.mapping), dev)
        guide = TigerGuide(tmap, args.envs, 4, device=dev)
        chunk = rollout(model, env, CONFIRM_EPISODES, BC_EVAL_SEED, "chunk", guide=guide, gen=gen)
        r_fail = chunk["shaping_return_fail_max"]
        lam_env = float(max(10.0, math.ceil(1.5 * r_fail))) if r_fail is not None else 10.0
        rec["chunk_mode"] = chunk
        rec["eq5"] = {"lambda_tiger": 1.0, "k": 1.5, "R_fail": r_fail, "lambda_env": lam_env,
                      "rule": "lambda_env = max(10, ceil(k * R_fail))"}
    if chosen is not None:
        conf = rec["checkpoints"].get(chosen + "@512", rec["checkpoints"][chosen])
        rec["step_mode"] = {k: conf[k] for k in ("success_at_end", "success_once", "episodes", "eval_seed")}
    env.close()
    rec["elapsed_s"] = time.time() - t0
    (out / "ckpt_eval.json").write_text(json.dumps(rec, indent=2) + "\n")
    if chosen is not None and args.teacher_out:
        model, meta = load_teacher(out / chosen, dev)
        pct = int(round(100 * rec["chosen_confirm"]))
        tpath = Path(args.teacher_out.replace("XX", f"{pct:02d}"))
        info = {**meta, "selected_checkpoint": chosen, "step_mode_success": rec["chosen_confirm"],
                "success_once": rec["step_mode"]["success_once"],
                "chunk_mode_success": rec.get("chunk_mode", {}).get("success_at_end"),
                "eval_seed": BC_EVAL_SEED, "selection": "best" if args.best else rec["range"], "source_dir": str(out)}
        if isinstance(model, IBRLMLPTeacher):   # keep the IBRL-recipe payload as is (load_teacher reads actor_state_dict)
            tpath.parent.mkdir(parents=True, exist_ok=True)
            payload = torch.load(out / chosen, map_location="cpu", weights_only=False)
            payload["meta"] = {**dict(payload.get("meta", {})), **info}
            torch.save(payload, tpath)
        else:
            save_teacher(tpath, args.kind, model, info)
        tpath.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        rec["teacher_file"] = str(tpath)
        (out / "ckpt_eval.json").write_text(json.dumps(rec, indent=2) + "\n")
        # bc_eval.json in the EXP_B2 layout, read by the RL worker (--bc-eval)
        (out / "bc_eval.json").write_text(json.dumps({"bc": str(tpath), "step_mode": rec["step_mode"],
                                                     "chunk_mode": rec.get("chunk_mode"), "eq5": rec.get("eq5")},
                                                    indent=2) + "\n")
    print(json.dumps({k: rec.get(k) for k in ("kind", "last", "chosen", "chosen_confirm", "pass", "teacher_file")}))
    if chosen is None:
        sys.exit(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--kind", choices=KINDS, required=True)
    t.add_argument("--demos", required=True)
    t.add_argument("--out-dir", required=True)
    t.add_argument("--steps", type=int, default=100_000)
    t.add_argument("--save-every", type=int, default=5_000)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight-decay", type=float, default=1e-6)
    t.add_argument("--ema", type=float, default=0.999)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None)
    s = sub.add_parser("select")
    s.add_argument("--kind", choices=KINDS, required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--mapping", default="")
    s.add_argument("--teacher-out", default="", help="path with XX = success percent, e.g. teachers/x_pXX.pt")
    s.add_argument("--envs", type=int, default=128)
    s.add_argument("--lo", type=float, default=RANGE[0])
    s.add_argument("--hi", type=float, default=RANGE[1])
    s.add_argument("--best", action="store_true", help="EXP_B7: scan every checkpoint, take the most successful one")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else select(args)


if __name__ == "__main__":
    main()
