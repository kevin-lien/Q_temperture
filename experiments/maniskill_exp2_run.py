"""Single-run ManiSkill3 StackCube-v1 worker: Experiment 2 (no-demo) and the IBRL / RLPD / EMA comparison.

Modes: learner, random, hard, soft (Exp 2); ema (Exp 3 EMA schedule); rlpd. --bootstrap adds IBRL's
teacher candidate to the TD target (roadmap/roadmap_ibrl_compare.md). Defaults reproduce Exp 2 exactly.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import wandb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_core import (
    ActionSelector,
    DEFAULT_CONTROL_MODE,
    DEFAULT_ENV_ID,
    DEFAULT_REWARD_MODE,
    FrozenTeacher,
    GPULabelBuffer,
    GPUReplayBuffer,
    SelfBCBuffer,
    TD3Agent,
    BOOTSTRAP_RULES,
    EMA_FORMS,
    evaluate_policy,
    make_stackcube_env,
    save_teacher_checkpoint,
    seed_everything,
)
from experiments.maniskill_rlpd import OfflineBuffer, RLPDAgent
from experiments.progress_model import load_progress_model
from experiments.self_bc import SELF_BC_MODES, SelfBCRound
from repro.jsrl import JSRL_MODES, add_jsrl_arguments, jsrl_kwargs

TAIPEI_TZ = timezone(timedelta(hours=8))


def taipei_now() -> str:
    return datetime.now(TAIPEI_TZ).isoformat(timespec="seconds")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(payload) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_jsrl_arguments(parser)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--mode", choices=("learner", "random", "hard", "soft", "ema", "rlpd") + JSRL_MODES, required=True)
    parser.add_argument("--probability", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--imitate", action="store_true")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--wandb-group", default="maniskill-stackcube-exp2-nodemo-5m")
    parser.add_argument("--max-steps", type=int, default=5_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--utd", type=float, default=0.125)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bc-batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--label-buffer-size", type=int, default=1_000_000)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--expl-noise", type=float, default=0.15)
    parser.add_argument("--random-eps", type=float, default=0.2)
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--no-layer-norm", action="store_true")
    parser.add_argument("--lambda1", type=float, default=1.0)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--bc-filter-mode", choices=("qfilter", "random", "qgate"), default="qfilter")
    parser.add_argument("--bc-accept-prob", type=float, default=0.5)
    parser.add_argument("--bc-q-gate-eps", type=float, default=0.05)
    parser.add_argument("--env-id", default=DEFAULT_ENV_ID)
    parser.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE)
    parser.add_argument("--reward-mode", default=DEFAULT_REWARD_MODE)
    # IBRL bootstrap proposal (TD target chooses between target actor and teacher)
    parser.add_argument("--bootstrap", choices=BOOTSTRAP_RULES, default="none")
    # EMA schedule (Exp 3 section 3; parallel-env rounds, roadmap section 3)
    parser.add_argument("--probe-every", type=int, default=5)
    parser.add_argument("--ema-alpha", type=float, default=0.02)
    parser.add_argument("--p0", type=float, default=0.6)
    parser.add_argument("--probe-noise-free", action="store_true",
                        help="ema: probe envs act with the deterministic actor (no Gaussian / random actions), "
                             "so the probe EMA measures the policy that is evaluated")
    parser.add_argument("--ema-form", choices=EMA_FORMS, default="linear")
    parser.add_argument("--teacher-success", type=float, default=None)
    # Segments (roadmap_ibrl_compare_harder.md C4): decide who executes once per K steps or a uniform 1-10 length
    parser.add_argument("--segment", default=None, help="positive integer, mix (uniform 1-10) or geo2 (geometric, mean ~2, max 10); modes ema, hard, soft")
    # RLPD
    parser.add_argument("--demo-data", default=None,
                        help="demos .pt (maniskill_demos.py) preloaded into the replay buffer, as IBRL does")
    parser.add_argument("--offline-data", default=None)
    parser.add_argument("--offline-steps", type=int, default=0, help="0 = all rows of --offline-data")
    parser.add_argument("--rlpd-critics", type=int, default=10)
    parser.add_argument("--rlpd-actor-every", type=int, default=2)
    # exp_x1 (roadmap/exp_x1_progress_self_bc.md): self-BC on rows of finished rounds + final evaluation.
    parser.add_argument("--self-bc", choices=SELF_BC_MODES, default="none")
    parser.add_argument("--progress-model", default=None, help="experiments/progress_model.py output (.pt)")
    parser.add_argument("--sbc-k", type=int, default=None, help="default: k stored in the progress model")
    parser.add_argument("--sbc-g", type=float, default=None, help="default: g stored in the progress model")
    parser.add_argument("--sbc-lambda", type=float, default=0.5)
    parser.add_argument("--sbc-batch-size", type=int, default=128)
    parser.add_argument("--sbc-buffer-size", type=int, default=1_000_000)
    parser.add_argument("--final-eval-episodes", type=int, default=0,
                        help="> 0: after training, evaluate the final student on this many episodes with new seeds")
    parser.add_argument("--final-eval-seed", type=int, default=None, help="default 50000 + 100 * seed")
    parser.add_argument("--exp-b1", choices=("hard", "shadow", "dual"))
    args = parser.parse_args()
    if args.exp_b1 and (args.mode != "hard" or args.bootstrap != "hard" or args.imitate
                        or args.self_bc != "none" or args.eval_envs != 64):
        parser.error("EXP_B1 needs hard selection/bootstrap, no BC and 64 eval envs")
    if args.mode in JSRL_MODES and (args.bootstrap != 'none' or args.imitate or args.segment is not None):
        parser.error('JSRL uses prefix execution without teacher bootstrap, imitation or segments')
    if args.mode == "rlpd" and not args.offline_data:
        parser.error("--mode rlpd needs --offline-data")
    if args.bootstrap == "lazy" and args.mode != "ema":
        parser.error("--bootstrap lazy reuses the teacher actions executed by --mode ema")
    if args.probe_noise_free and args.mode != "ema":
        parser.error("--probe-noise-free belongs to --mode ema")
    if args.bootstrap == "bernoulli" and args.mode != "ema":
        parser.error("--bootstrap bernoulli uses the EMA p and needs --mode ema")
    if args.segment is not None:
        if args.segment not in ("mix", "geo2") and not (args.segment.isdigit() and int(args.segment) >= 1):
            parser.error("--segment must be a positive integer, mix or geo2")
        if args.mode not in ("ema", "hard", "soft") or args.imitate:
            parser.error("--segment belongs to ema, hard and soft without --imitate")
    if args.mode == "rlpd" and args.bootstrap != "none":
        parser.error("RLPD has no teacher bootstrap")
    if args.self_bc != "none":
        if args.mode == "rlpd":
            parser.error("--self-bc needs the TD3 learner (not rlpd)")
        if args.self_bc not in ("none", "success") and not args.progress_model:
            parser.error(f"--self-bc {args.self_bc} needs --progress-model")
        if args.sbc_lambda <= 0.0:
            parser.error("--self-bc needs --sbc-lambda > 0")

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    progress_path = out_dir / "terminal-progress.jsonl"
    run_json_path = out_dir / "run.json"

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
        seed=10_000 + args.seed * 100,
        env_id=args.env_id,
        control_mode=args.control_mode,
        reward_mode=args.reward_mode,
        ignore_terminations=True,
    )

    obs, _ = train_env.reset(seed=args.seed)
    obs_dim = int(obs.shape[-1])
    act_dim = int(train_env.single_action_space.shape[0])
    hidden_dims = (args.hidden_dim, args.hidden_dim)

    teacher = FrozenTeacher(args.teacher, device=device)
    if teacher.actor.obs_dim != obs_dim or teacher.actor.act_dim != act_dim:
        raise ValueError(
            f"Teacher dims ({teacher.actor.obs_dim}, {teacher.actor.act_dim}) != env dims ({obs_dim}, {act_dim})"
        )
    if teacher.meta.get("env_id") and teacher.meta["env_id"] != args.env_id:
        raise ValueError(f"Teacher env_id {teacher.meta['env_id']} != {args.env_id}")
    if teacher.meta.get("control_mode") and teacher.meta["control_mode"] != args.control_mode:
        raise ValueError(
            f"Teacher control_mode {teacher.meta['control_mode']} != {args.control_mode}"
        )

    labels = (
        GPULabelBuffer(args.label_buffer_size, obs_dim, act_dim, device=device, seed=args.seed)
        if args.imitate
        else None
    )
    selector = ActionSelector(
        mode="learner" if args.mode == "rlpd" else args.mode,
        teacher=teacher,
        seed=args.seed,
        probability=args.probability,
        temperature=args.temperature,
        label=args.label,
        labels=labels,
        device=device,
        num_envs=args.num_envs,
        probe_every=args.probe_every,
        ema_alpha=args.ema_alpha,
        p0=args.p0,
        ema_form=args.ema_form,
        teacher_success=args.teacher_success,
        segment=args.segment,
        jsrl=jsrl_kwargs(args, int(train_env._max_episode_steps)),
    )

    lambda2 = args.lambda2 if args.imitate else 0.0
    progress_net, progress_meta = (None, {})
    if args.progress_model:
        progress_net, progress_meta = load_progress_model(args.progress_model, device)
        if progress_net.obs_dim != obs_dim:
            raise ValueError(f"progress model obs_dim {progress_net.obs_dim} != env {obs_dim}")
    sbc_k = int(args.sbc_k if args.sbc_k is not None else progress_meta.get("k", 5))
    sbc_g = float(args.sbc_g if args.sbc_g is not None else progress_meta.get("g", 1.0))
    sbc_buffer = (SelfBCBuffer(args.sbc_buffer_size, obs_dim, act_dim, device=device, seed=args.seed)
                  if args.self_bc != "none" else None)
    offline = None
    if args.mode == "rlpd":
        offline = OfflineBuffer(args.offline_data, device=device, max_steps=args.offline_steps)
        if offline.obs.shape[-1] != obs_dim:
            raise ValueError(f"offline obs_dim {offline.obs.shape[-1]} != env {obs_dim}")
        if offline.meta.get("reward_mode") not in (None, args.reward_mode):
            raise ValueError(f"offline data reward_mode {offline.meta.get('reward_mode')} != {args.reward_mode}")
        agent = RLPDAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            offline=offline,
            num_critics=args.rlpd_critics,
            gamma=args.gamma,
            lr=args.lr,
            actor_every=args.rlpd_actor_every,
            online_batch=args.batch_size // 2,
            offline_batch=args.batch_size - args.batch_size // 2,
        )
    else:
        agent = TD3Agent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            hidden_dims=hidden_dims,
            critic_layer_norm=not args.no_layer_norm,
            actor_lr=args.lr,
            critic_lr=args.lr,
            gamma=args.gamma,
            lambda1=args.lambda1,
            lambda2=lambda2,
            bc_batch_size=args.bc_batch_size,
            bc_filter_mode=args.bc_filter_mode,
            bc_accept_prob=args.bc_accept_prob,
            bc_q_gate_eps=args.bc_q_gate_eps,
            live_labels=labels,
            compile_updates=not args.no_cudagraph,
            bootstrap_rule=args.bootstrap,
            boot_teacher=teacher.actor if args.bootstrap not in ("none", "lazy") else None,
            boot_temperature=args.temperature,
            self_bc=sbc_buffer,
            sbc_lambda=args.sbc_lambda if sbc_buffer is not None else 0.0,
            sbc_batch_size=args.sbc_batch_size,
            b1_mode=args.exp_b1 if args.exp_b1 != "hard" else None,
        )
    if args.bootstrap == "bernoulli":
        agent.set_boot_p(selector.p)
    replay = GPUReplayBuffer(args.buffer_size, obs_dim, act_dim, device=device)
    if args.bootstrap == "lazy":
        replay.enable_next_teacher(act_dim)  # demo rows stay invalid
    horizon = int(getattr(train_env, "_max_episode_steps", 50))
    sbc_round = (SelfBCRound(args.self_bc, horizon, args.num_envs, obs_dim, act_dim, device, progress=progress_net,
                             k=sbc_k, g=sbc_g, seed=args.seed) if sbc_buffer is not None else None)
    demo_rows = 0
    if args.demo_data:
        if args.mode == "rlpd":
            raise ValueError("RLPD gets the demos through --offline-data, not --demo-data")
        demos = torch.load(args.demo_data, map_location="cpu", weights_only=False)
        if demos["obs"].shape[-1] != obs_dim or demos.get("meta", {}).get("reward_mode") not in (None, args.reward_mode):
            raise ValueError("demo data does not match this env (obs_dim / reward_mode)")
        replay.add_batch(*(demos[k].to(device).float() for k in ("obs", "act", "rew", "next_obs", "mask")))
        demo_rows = int(demos["obs"].shape[0])

    commit = git_commit()
    started_at = taipei_now()
    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "RL-finalproject"),
        entity=os.environ.get("WANDB_ENTITY") or None,
        mode=os.environ.get("WANDB_MODE", "online"),
        dir=os.environ.get("WANDB_DIR", str(Path(os.environ.get("SPRED_OUTPUT_ROOT", str(ROOT / "artifacts"))) / "wandb")),
        group=args.wandb_group,
        job_type="train",
        name=f"{args.label} s{args.seed}",
        config={
            **vars(args),
            "lambda2_effective": lambda2,
            "offline_data_meta": offline.meta if offline is not None else None,
            "offline_rows": offline.size if offline is not None else 0,
            "use_fixed_demos": bool(args.demo_data or args.offline_data),
            "env_id": args.env_id,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "execution_selection": selector.describe(),
            "git_commit": commit,
            "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "started_at_taipei": started_at,
        },
    )

    run_state = {
        "status": "running",
        "arm": args.arm,
        "label": args.label,
        "seed": args.seed,
        "env_id": args.env_id,
        "control_mode": args.control_mode,
        "reward_mode": args.reward_mode,
        "use_fixed_demos": bool(args.demo_data or args.offline_data),
        "max_env_steps": args.max_steps,
        "train_env_steps": 0,
        "execution_selection": selector.describe(),
        "lambda1": args.lambda1,
        "lambda2": lambda2,
        "bootstrap": args.bootstrap,
        "probe_noise_free": bool(args.probe_noise_free),
        "offline_data": args.offline_data,
        "offline_rows": offline.size if offline is not None else 0,
        "demo_data": args.demo_data,
        "demo_rows": demo_rows,
        "gamma": args.gamma,
        "utd": args.utd,
        "num_envs": args.num_envs,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "self_bc": args.self_bc,
        "self_bc_config": ({"progress_model": args.progress_model, "k": sbc_k, "g": sbc_g, "lambda": args.sbc_lambda,
                            "batch_size": args.sbc_batch_size, "buffer_size": args.sbc_buffer_size,
                            "horizon": horizon} if args.self_bc != "none" else None),
        "final_eval_episodes": args.final_eval_episodes,
        "git_commit": commit,
        "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "wandb_url": run.url,
        "wandb_run_id": run.id,
        "wandb_run_dir": str(run.dir),
        "wandb_sync_pending": os.environ.get("WANDB_MODE") == "offline",
        "started_at_taipei": started_at,
        "command": sys.argv,
    }
    write_json(run_json_path, run_state)

    updates_per_iter = max(2, int(round(args.num_envs * args.utd)) // 2 * 2)
    eval_seed = 10_000 + args.seed * 100
    env_steps = 0
    next_eval = args.eval_every
    t0 = time.perf_counter()
    last_eval_t = t0
    last_eval_steps = 0
    last_progress_t = t0
    last_eval_sr = None
    sbc_updates = first_sbc = warmups = 0
    prev_rows = None  # replay rows written at the last step (lazy bootstrap)
    prev_dones = None
    jsrl_returns = torch.zeros(args.num_envs, device=device)

    try:
        while env_steps < args.max_steps:
            # Learner proposal (with Gaussian + epsilon-random exploration, clipped to [-1, 1]).
            learner_act = agent.act(obs, expl_noise=args.expl_noise, random_eps=args.random_eps)
            if args.probe_noise_free:
                assert selector.probe_mask is not None
                learner_act = torch.where(selector.probe_mask.unsqueeze(-1), agent.act(obs), learner_act)
            exec_act = selector.choose(agent.critic, obs, learner_act)
            if args.bootstrap == "lazy" and prev_rows is not None:
                # obs is s' of the rows written last step unless that step ended the episode.
                assert selector.last_use is not None and selector.last_teacher_actions is not None
                replay.set_next_teacher(prev_rows, selector.last_teacher_actions, selector.last_use & ~prev_dones)

            next_obs, rew, term, trunc, infos = train_env.step(exec_act)
            dones = torch.logical_or(term, trunc)
            real_next_obs = next_obs.clone()
            if "final_observation" in infos and dones.any():
                real_next_obs[dones] = infos["final_observation"][dones]
            mask = 1.0 - term.float()
            replay.add_batch(obs, exec_act, rew.float(), real_next_obs, mask)
            prev_rows, prev_dones = replay.last_rows, dones.reshape(-1).to(device).bool()
            if sbc_round is not None:
                sbc_round.add_step(obs, exec_act, selector.last_exec_teacher, rew)
                if dones.any():
                    if not bool(dones.all()):
                        raise RuntimeError("self-BC needs synchronous episode ends (ignore_terminations=True)")
                    sbc_buffer.add_weighted(*sbc_round.finish(
                        real_next_obs, infos["final_info"]["episode"]["success_at_end"]))
            obs = next_obs
            env_steps += args.num_envs
            if selector.jsrl is not None:
                jsrl_returns += rew.reshape(-1)
                if bool(dones.any()):
                    if not bool(dones.all()):
                        raise RuntimeError('JSRL needs synchronous fixed-horizon episode ends')
                    selector.jsrl.end_episodes(jsrl_returns.cpu().numpy())
                    jsrl_returns.zero_()
            if selector.segment is not None and dones.any():
                selector.reset_segments(dones)
            if selector.mode == "ema" and dones.any():
                # Fixed horizon + ignore_terminations: all envs end the episode on the same step.
                if not bool(dones.all()):
                    raise RuntimeError("ema mode needs synchronous episode ends (ignore_terminations=True)")
                selector.end_round(infos["final_info"]["episode"]["success_at_end"])
                if args.bootstrap == "bernoulli":
                    agent.set_boot_p(selector.p)

            need_eval = env_steps >= next_eval or env_steps >= args.max_steps
            if env_steps >= args.learning_starts and replay.size >= args.batch_size:
                if args.exp_b1 or args.wandb_group in ("exp_x1-psbc", "exp_x12"):
                    if agent.use_cudagraph and agent._cg_graph is None:
                        warmups += 3 * updates_per_iter
                    if agent._use_sbc():
                        sbc_updates += updates_per_iter // agent.policy_delay
                        first_sbc = first_sbc or env_steps
                    # Keep a single graph shape, avoiding new warmup updates at each evaluation.
                    agent.update_many(replay, updates_per_iter, args.batch_size, collect_metrics=need_eval)
                elif need_eval and updates_per_iter > 2:
                    agent.update_many(replay, updates_per_iter - 2, args.batch_size, collect_metrics=False, log_grads=False)
                    agent.update_many(replay, 2, args.batch_size, collect_metrics=True, log_grads=True)
                else:
                    agent.update_many(replay, updates_per_iter, args.batch_size, collect_metrics=need_eval, log_grads=need_eval)

            now = time.perf_counter()
            if need_eval:
                ev = evaluate_policy(agent.actor, eval_env, args.eval_episodes, eval_seed=eval_seed)
                if args.exp_b1:
                    probe_seed = 1000000 + 100000 * args.seed + (next_eval // args.eval_every) * 1000
                    probe = evaluate_policy(agent.actor, eval_env, 64, eval_seed=probe_seed)
                    ev["b1/probe"] = probe["eval/success_rate"]
                    if agent.independent is not None:
                        ev.update(agent.independent.probe(ev["b1/probe"]))
                sel_m = selector.metrics()
                sps = (env_steps - last_eval_steps) / max(now - last_eval_t, 1e-6)
                avg_sps = env_steps / max(now - t0, 1e-6)
                last_eval_t = now
                last_eval_steps = env_steps
                last_eval_sr = ev["eval/success_rate"]

                row = {
                    "train_env_steps": env_steps,
                    "perf/sps": sps,
                    "perf/avg_sps": avg_sps,
                    **({"x1/critic_updates": agent.critic_updates + warmups,
                        "x1/actor_updates": agent.actor_updates + warmups // agent.policy_delay,
                        "x1/warmup_updates": warmups, "x1/sbc_updates": sbc_updates,
                        "x1/first_sbc_step": first_sbc} if args.wandb_group in ("exp_x1-psbc", "exp_x12") else {}),
                    **ev,
                    **sel_m,
                    **(agent.boot_metrics() if hasattr(agent, "boot_metrics") else {}),
                    "exec/teacher_offline_steps": float(offline.size if offline is not None else 0),
                    **agent.last_metrics,
                    **(sbc_round.metrics() if sbc_round is not None else {}),
                    **({"sbc/buffer_size": float(sbc_buffer.size)} if sbc_buffer is not None else {}),
                }
                append_jsonl(metrics_path, row)
                wandb.log(row, step=env_steps)

                append_jsonl(
                    progress_path,
                    {
                        "timestamp": taipei_now(),
                        "train_env_steps": env_steps,
                        "sps": sps,
                        "average_sps": avg_sps,
                        "eval_success_rate": ev["eval/success_rate"],
                        "eval_success_once": ev["eval/success_once"],
                        "teacher_fraction": sel_m.get("exec/teacher_fraction", 0.0),
                        "p": sel_m.get("exec/p"),
                        "phase": "train",
                    },
                )
                last_progress_t = now
                next_eval += args.eval_every
            elif now - last_progress_t >= 15.0:
                avg_sps = env_steps / max(now - t0, 1e-6)
                append_jsonl(
                    progress_path,
                    {
                        "timestamp": taipei_now(),
                        "train_env_steps": env_steps,
                        "sps": avg_sps,
                        "average_sps": avg_sps,
                        "eval_success_rate": last_eval_sr,
                        "phase": "warmup" if env_steps < args.learning_starts else "train",
                    },
                )
                last_progress_t = now

        final_eval = None
        if args.final_eval_episodes > 0:
            fe_seed = args.final_eval_seed if args.final_eval_seed is not None else 50_000 + 100 * args.seed
            final_eval = {**evaluate_policy(agent.actor, eval_env, args.final_eval_episodes, eval_seed=fe_seed),
                          "eval_seed": fe_seed, "train_env_steps": env_steps}
            write_json(out_dir / "final_eval.json", final_eval)
        final_meta = {
                "arm": args.arm,
                "label": args.label,
                "seed": args.seed,
                "train_env_steps": env_steps,
                "final_eval_success_rate": last_eval_sr,
                "env_id": args.env_id,
                "control_mode": args.control_mode,
                "reward_mode": args.reward_mode,
                "wandb_url": run.url,
                "saved_at_taipei": taipei_now(),
        }
        if isinstance(agent, RLPDAgent):
            agent.save(out_dir / "final_actor.pt", final_meta)
        else:
            save_teacher_checkpoint(out_dir / "final_actor.pt", agent.actor, final_meta)
        run_state.update(
            {
                "status": "completed",
                "train_env_steps": env_steps,
                "final_eval_success_rate": last_eval_sr,
                "teacher_fraction_total": selector.teacher_total / max(selector.total, 1),
                "teacher_queries_total": selector.teacher_queries_total(),
                "teacher_steps_total": selector.teacher_total,
                "teacher_offline_steps": offline.size if offline is not None else 0,
                "teacher_boot_queries": (agent.boot_metrics().get("exec/teacher_boot_queries", 0.0)
                                         if hasattr(agent, "boot_metrics") else 0.0),
                "student_success_ema": selector.success_ema if selector.mode == "ema" else None,
                "final_eval": final_eval,
                "self_bc_rows_total": sbc_round.rows_total if sbc_round is not None else None,
                "elapsed_seconds": time.perf_counter() - t0,
                "finished_at_taipei": taipei_now(),
            }
        )
        write_json(run_json_path, run_state)
    except Exception as exc:
        run_state.update(
            {
                "status": "failed",
                "train_env_steps": env_steps,
                "error": repr(exc),
                "failed_at_taipei": taipei_now(),
            }
        )
        write_json(run_json_path, run_state)
        raise
    finally:
        train_env.close()
        eval_env.close()
        run.finish()


if __name__ == "__main__":
    main()
