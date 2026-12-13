"""Experiment 2 on ManiSkill3 StackCube-v1 (no fixed demos): 8 arms x 3 seeds (0..2) x 5M steps.

Arms:
  rand30, rand40, rand50, rand60, rand70  (random teacher execution, lambda2=0)
  soft                                    (Q-filter soft T=0.2 execution, lambda2=0)
  hard                                    (Q-filter hard execution, lambda2=0)
  bc                                      (Live Q-filter BC on GPULabelBuffer, lambda2>0)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/tmp2/ronaldou/Q_temperture/environments/maniskill3/bin/python"
WORKER = str(ROOT / "experiments" / "maniskill_exp2_run.py")

ARMS = (
    ("rand30", "Random 30% (StackCube, no demo)", "random", ["--probability", "0.3"]),
    ("rand40", "Random 40% (StackCube, no demo)", "random", ["--probability", "0.4"]),
    ("rand50", "Random 50% (StackCube, no demo)", "random", ["--probability", "0.5"]),
    ("rand60", "Random 60% (StackCube, no demo)", "random", ["--probability", "0.6"]),
    ("rand70", "Random 70% (StackCube, no demo)", "random", ["--probability", "0.7"]),
    ("soft", "Q-filter (soft, T=0.2) (StackCube, no demo)", "soft", ["--temperature", "0.2"]),
    ("hard", "Q-filter (hard) (StackCube, no demo)", "hard", []),
    ("bc", "Live Q-filter BC (StackCube, no demo)", "learner", ["--imitate"]),
    ("bc_rand30", "Live BC Random 30% (StackCube, no demo)", "learner", ["--imitate", "--bc-filter-mode", "random", "--bc-accept-prob", "0.3"]),
    ("bc_rand50", "Live BC Random 50% (StackCube, no demo)", "learner", ["--imitate", "--bc-filter-mode", "random", "--bc-accept-prob", "0.5"]),
    ("bc_rand70", "Live BC Random 70% (StackCube, no demo)", "learner", ["--imitate", "--bc-filter-mode", "random", "--bc-accept-prob", "0.7"]),
    ("bc_qgate", "Live Q-filter BC (q_mean>=0.05) (StackCube, no demo)", "learner", ["--imitate", "--bc-filter-mode", "qgate", "--bc-q-gate-eps", "0.05"]),
)
ARM_MAP = {a[0]: a for a in ARMS}
DEFAULT_SEEDS = (0, 1, 2)
MAX_ALLOWED_CONCURRENT = 4
TAIPEI_TZ = timezone(timedelta(hours=8))


def taipei_now() -> str:
    return datetime.now(TAIPEI_TZ).isoformat(timespec="seconds")


def last_json_line(path: Path):
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - 4096))
            lines = stream.read().splitlines()
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError, IndexError):
        return None


def gpu_compute_processes(uuid: str):
    output = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line.strip() for line in output.splitlines() if line.strip().startswith(uuid)]


def gpu_telemetry(uuid: str) -> str:
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "unavailable"


def status_block(schedule, children, done_status, uuid) -> str:
    running = sum(c.poll() is None for c in children.values())
    finished = len(done_status)
    lines = [
        "[{}] ManiSkill3 StackCube Exp2 on {} ({} running, {}/{} finished | GPU: {})".format(
            taipei_now(), uuid, running, finished, len(schedule), gpu_telemetry(uuid)
        )
    ]
    for row in schedule:
        key = (row["arm"], row["seed"])
        if key in done_status:
            lines.append("  arm={:<6} seed={}  {}".format(key[0], key[1], done_status[key]))
            continue
        if key not in children:
            lines.append("  arm={:<6} seed={}  queued".format(*key))
            continue
        progress = last_json_line(Path(row["directory"]) / "terminal-progress.jsonl")
        if progress is None:
            lines.append("  arm={:<6} seed={}  starting".format(*key))
            continue
        score = progress.get("eval_success_rate")
        once = progress.get("eval_success_once")
        tf = progress.get("teacher_fraction")
        lines.append(
            "  arm={:<6} seed={}  step={:>9,}/{:<9,} SPS={:>6.0f} avg={:>6.0f} sr={} once={} tf={}".format(
                key[0],
                key[1],
                progress["train_env_steps"],
                row["max_steps"],
                progress.get("sps", 0.0),
                progress.get("average_sps", 0.0),
                "pending" if score is None else f"{score:.3f}",
                "pending" if once is None else f"{once:.3f}",
                "-" if tf is None else f"{tf:.2f}",
            )
        )
    return "\n".join(lines)


def write_summary(out_root: Path, selected_arms, selected_seeds, target_steps: int, eval_every: int) -> None:
    results = {}
    for arm in selected_arms:
        curves, curves_once, finals, finals_once, last5s, t500, tall, completed_seeds = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for seed in selected_seeds:
            d = out_root / f"s{seed}-{arm}"
            rj = d / "run.json"
            mj = d / "metrics.jsonl"
            if not (rj.exists() and mj.exists()):
                continue
            st = json.loads(rj.read_text())
            if st.get("status") != "completed" or st.get("train_env_steps", 0) < target_steps:
                continue
            rows = [json.loads(line) for line in mj.read_text().splitlines() if line.strip()]
            if not rows:
                continue
            s_vals = [float(r["eval/success_rate"]) for r in rows if r.get("eval/success_rate") is not None]
            o_vals = [float(r["eval/success_once"]) for r in rows if r.get("eval/success_once") is not None]
            t_500 = [
                float(r["exec/teacher_fraction"])
                for r in rows
                if r.get("exec/teacher_fraction") is not None and int(r["train_env_steps"]) <= 500_000
            ]
            t_all = [
                float(r["exec/teacher_fraction"])
                for r in rows
                if r.get("exec/teacher_fraction") is not None
            ]
            if not s_vals:
                continue
            c = np.asarray(s_vals, dtype=np.float64)
            co = np.asarray(o_vals, dtype=np.float64)
            curves.append(c)
            curves_once.append(co)
            finals.append(float(c[-1]))
            finals_once.append(float(co[-1]) if len(co) else 0.0)
            last5s.append(float(c[-5:].mean()))
            t500.append(float(np.mean(t_500)) if t_500 else 0.0)
            tall.append(float(np.mean(t_all)) if t_all else 0.0)
            completed_seeds.append(seed)
        if curves:
            avgs = np.asarray([c.mean() for c in curves], dtype=np.float64)
            n = len(completed_seeds)
            sd = lambda v: float(np.std(v, ddof=1)) if n > 1 else 0.0
            results[arm] = {
                "label": ARM_MAP[arm][1],
                "target_env_steps": target_steps,
                "eval_every": eval_every,
                "completed_seeds": completed_seeds,
                "n_seeds": n,
                "average_mean": float(avgs.mean()),
                "average_sd": sd(avgs),
                "final_mean": float(np.mean(finals)),
                "final_sd": sd(finals),
                "final_per_seed": finals,
                "final_once_mean": float(np.mean(finals_once)),
                "final_once_sd": sd(finals_once),
                "last5_mean": float(np.mean(last5s)),
                "last5_sd": sd(last5s),
                "teacher_first_500k_mean": float(np.mean(t500)),
                "teacher_all_mean": float(np.mean(tall)),
            }
    (out_root / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default=",".join(a[0] for a in ARMS))
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument(
        "--teacher",
        default="/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/teachers/teacher_40pct.pt",
    )
    parser.add_argument("--max-steps", type=int, default=5_000_000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--utd", type=float, default=0.125)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bc-batch-size", type=int, default=128)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--expl-noise", type=float, default=0.15)
    parser.add_argument("--random-eps", type=float, default=0.2)
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--lambda1", type=float, default=1.0)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--env-id", default="StackCube-v1")
    parser.add_argument("--reward-mode", default="normalized_dense")
    parser.add_argument("--no-layer-norm", action="store_true")
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--status-interval", type=float, default=30.0)
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--wandb-group", default="maniskill-stackcube-exp2-nodemo-5m")
    parser.add_argument(
        "--run-root",
        default="/tmp2/ronaldou/Q_temperture/artifacts/maniskill-stackcube/exp2-nodemo-5m",
    )
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.max_concurrent <= MAX_ALLOWED_CONCURRENT:
        parser.error(f"--max-concurrent must be between 1 and {MAX_ALLOWED_CONCURRENT}")

    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not selected_arms or len(set(selected_arms)) != len(selected_arms) or not set(selected_arms) <= set(ARM_MAP):
        parser.error("Invalid --arms: " + args.arms)
    selected_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not selected_seeds or len(set(selected_seeds)) != len(selected_seeds):
        parser.error("Invalid --seeds: " + args.seeds)

    teacher_path = Path(args.teacher).resolve()
    if not teacher_path.exists():
        parser.error("Teacher checkpoint not found: " + str(teacher_path))

    out_root = Path(args.run_root).resolve()
    schedule = []
    # Seed-major order: all 8 arms for seed 0 first, then seed 1, then seed 2.
    for seed in selected_seeds:
        for arm in selected_arms:
            _, base_label, mode, extra = ARM_MAP[arm]
            label = (
                base_label.replace("(StackCube, no demo)", f"(StackCube, {args.reward_mode}, no demo)")
                if args.reward_mode != "normalized_dense"
                else base_label
            )
            schedule.append(
                {
                    "arm": arm,
                    "label": label,
                    "mode": mode,
                    "seed": seed,
                    "max_steps": args.max_steps,
                    "extra_args": extra,
                    "directory": str(out_root / f"s{seed}-{arm}"),
                }
            )

    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALIDATED_NO_TRAINING",
                    "experiment": "maniskill_stackcube_exp2_nodemo",
                    "use_fixed_demos": False,
                    "teacher": str(teacher_path),
                    "arms": selected_arms,
                    "seeds": selected_seeds,
                    "max_steps": args.max_steps,
                    "max_concurrent": args.max_concurrent,
                    "total_runs": len(schedule),
                    "total_train_env_steps": sum(r["max_steps"] for r in schedule),
                    "run_root": str(out_root),
                },
                indent=2,
            )
        )
        return

    uuid = os.environ["SPRED_GPU_UUID"]
    busy = gpu_compute_processes(uuid)
    if busy and not args.allow_busy_gpu:
        parser.error(f"Selected GPU already runs compute processes ({'; '.join(busy)}); pass --allow-busy-gpu")

    out_root.mkdir(parents=True, exist_ok=True)
    lock_path = Path(os.environ.get("SPRED_OUTPUT_ROOT", "/tmp2/ronaldou/Q_temperture/artifacts")) / "selected-gpu.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another run holds {lock_path}")

        manifest = {
            "experiment": "maniskill_stackcube_exp2_nodemo",
            "started_at_taipei": taipei_now(),
            "gpu_uuid": uuid,
            "teacher": str(teacher_path),
            "reward_mode": args.reward_mode,
            "arms": selected_arms,
            "seeds": selected_seeds,
            "max_steps": args.max_steps,
            "max_concurrent": args.max_concurrent,
            "wandb_group": args.wandb_group,
            "schedule": schedule,
        }
        (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        children = {}
        log_handles = {}
        done_status = {}
        pending = []

        for row in schedule:
            key = (row["arm"], row["seed"])
            rj = Path(row["directory"]) / "run.json"
            if rj.exists():
                st = json.loads(rj.read_text())
                if st.get("status") == "completed" and st.get("train_env_steps", 0) >= row["max_steps"]:
                    done_status[key] = f"skipped (already completed, sr={st.get('final_eval_success_rate', 0.0):.3f})"
                    continue
            pending.append(row)

        stop_requested = False

        def _handle_signal(signum, _frame):
            nonlocal stop_requested
            stop_requested = True
            for proc in children.values():
                if proc.poll() is None:
                    proc.terminate()

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = uuid
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"

        last_status = 0.0
        while (pending or any(p.poll() is None for p in children.values())) and not stop_requested:
            # Reap finished children
            for key, proc in list(children.items()):
                if key in done_status:
                    continue
                rc = proc.poll()
                if rc is not None:
                    if key in log_handles:
                        log_handles[key].close()
                        del log_handles[key]
                    if rc == 0:
                        done_status[key] = "completed"
                    else:
                        done_status[key] = f"FAILED (rc={rc})"
                    write_summary(out_root, selected_arms, selected_seeds, args.max_steps, args.eval_every)

            # Launch up to max_concurrent
            running = sum(1 for k, p in children.items() if k not in done_status and p.poll() is None)
            while pending and running < args.max_concurrent and not stop_requested:
                row = pending.pop(0)
                key = (row["arm"], row["seed"])
                run_dir = Path(row["directory"])
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    PYTHON,
                    WORKER,
                    "--arm", row["arm"],
                    "--label", row["label"],
                    "--mode", row["mode"],
                    "--teacher", str(teacher_path),
                    "--seed", str(row["seed"]),
                    "--out-dir", str(run_dir),
                    "--wandb-group", args.wandb_group,
                    "--max-steps", str(args.max_steps),
                    "--num-envs", str(args.num_envs),
                    "--eval-envs", str(args.eval_envs),
                    "--eval-episodes", str(args.eval_episodes),
                    "--eval-every", str(args.eval_every),
                    "--utd", str(args.utd),
                    "--batch-size", str(args.batch_size),
                    "--bc-batch-size", str(args.bc_batch_size),
                    "--gamma", str(args.gamma),
                    "--lr", str(args.lr),
                    "--expl-noise", str(args.expl_noise),
                    "--random-eps", str(args.random_eps),
                    "--lambda1", str(args.lambda1),
                    "--lambda2", str(args.lambda2),
                    "--env-id", args.env_id,
                    "--reward-mode", args.reward_mode,
                    *row["extra_args"],
                ]
                if args.no_layer_norm:
                    cmd.append("--no-layer-norm")
                if args.no_cudagraph:
                    cmd.append("--no-cudagraph")
                fh = (run_dir / "worker.log").open("a")
                log_handles[key] = fh
                children[key] = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
                running += 1
                time.sleep(2.0)  # stagger PhysX/CUDA context init

            now = time.time()
            if now - last_status >= args.status_interval:
                print(status_block(schedule, children, done_status, uuid), flush=True)
                last_status = now
            time.sleep(2.0)

        for key, proc in children.items():
            rc = proc.wait()
            if key not in done_status:
                done_status[key] = "completed" if rc == 0 else f"FAILED (rc={rc})"
            if key in log_handles:
                log_handles[key].close()

        write_summary(out_root, selected_arms, selected_seeds, args.max_steps, args.eval_every)
        print(status_block(schedule, children, done_status, uuid), flush=True)
        failed = [k for k, v in done_status.items() if v.startswith("FAILED")]
        if failed:
            sys.exit(1)


if __name__ == "__main__":
    main()
