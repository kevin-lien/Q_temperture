"""IBRL vs RLPD vs EMA teacher schedule on ManiSkill3 StackCube-v1 (roadmap/roadmap_ibrl_compare.md).

Every arm uses the Exp 2 settings (maniskill_exp2.py defaults); only the execution rule, the TD-target
rule or the learner (RLPD) changes. Runs ONLY on GPU 1. Start it through scripts/run_maniskill_compare.sh.

Arms (default: ibrl_hard, ibrl_soft, e1, rlpd):
  ibrl_hard  IBRL greedy: act = argmax_Q{a^L, a^T}, TD target = argmax_Qtarget{a~, a^T}
  ibrl_soft  IBRL soft T=0.2: same with sigmoid((Q_T - Q_L)/T)
  e1         ours: EMA schedule, p = 0.6 * (1 - EMA probe success), TD target = student only
  rlpd       RLPD, offline data = the demos (128 online + 128 offline)
Shared by every arm: the same demos (MANISKILL_DEMOS) and the BC teacher trained on them
(MANISKILL_TEACHER, maniskill_bc.py). IBRL / EMA arms preload the demos into replay (as IBRL does).
  r50        Random 50% (anchor: checks this machine reproduces Exp 2)
  e1b        e1 + TD target uses a^T with prob p
  e2 / e3    EMA teacher-relative (s_T) / square
exp_x1 (roadmap/exp_x1_progress_self_bc.md): X1_ARMS = ibrl_hard, d_e1_hboot_nf and IBRL hard + self-BC
  x1_rand_sbc / x1_prog_sbc / x1_succ_sbc   random matched / progress-weighted / success-only self-BC
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.maniskill_exp2 import gpu_compute_processes, status_block, taipei_now  # noqa: E402

WORKER = str(ROOT / "experiments" / "maniskill_exp2_run.py")
PPO_WORKER = str(ROOT / "experiments" / "maniskill_ppo.py")  # mode "ppo": no teacher (C6-b, §11)
GPU1_UUID = "GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
GPU0_UUID = "GPU-e210c744-ce0f-b76f-fb00-ef838c014d81"  # the senior's GPU: never used
ALLOWED_GPU1_UUIDS = (
    GPU1_UUID,                                     # lab-1011 RTX 4070 Ti GPU 1
    "GPU-55c00979-9658-3e7c-daa9-8289ef5fe362",    # server1008 RTX 3080 Ti GPU 1
    "GPU-47502714-7697-fd8b-5049-e1d212ef36a7",    # user RTX 3080 Ti GPU 1
)
FORBIDDEN_GPU0_UUIDS = (
    GPU0_UUID,
    "GPU-0fee4c4c-dea8-25a9-a32b-6399cc695bc9",
)
MAX_ALLOWED_CONCURRENT = 4
ROUND_STEPS = 256 * 50

ARMS = {
    "ibrl_hard": ("IBRL (hard)", "hard", ["--bootstrap", "hard"]),
    "ibrl_soft": ("IBRL (soft, T=0.2)", "soft", ["--temperature", "0.2", "--bootstrap", "soft"]),
    "e1": ("EMA linear p0=0.6 (ours)", "ema", ["--p0", "0.6", "--ema-form", "linear"]),
    "rlpd": ("RLPD", "rlpd", []),
    "jsrl_random": ("JSRL-Random", "jsrl_random", []),
    "jsrl_curriculum": ("JSRL-Curriculum (training returns)", "jsrl_curriculum", []),
    "r50": ("Random 50% (anchor)", "random", ["--probability", "0.5"]),
    "e1b": ("EMA linear + teacher bootstrap", "ema", ["--p0", "0.6", "--ema-form", "linear", "--bootstrap", "bernoulli"]),
    "e2": ("EMA teacher-relative", "ema", ["--p0", "0.6", "--ema-form", "teacher"]),
    "e3": ("EMA square", "ema", ["--p0", "0.6", "--ema-form", "square"]),
    # C4 (roadmap_ibrl_compare_harder.md §8): who executes is decided once per segment (1, 10, mix 1-10).
    "e1_k1": ("EMA linear, segment 1", "ema", ["--p0", "0.6", "--ema-form", "linear", "--segment", "1"]),
    "e1_k10": ("EMA linear, segment 10", "ema", ["--p0", "0.6", "--ema-form", "linear", "--segment", "10"]),
    "e1_mix": ("EMA linear, segment mix 1-10", "ema", ["--p0", "0.6", "--ema-form", "linear", "--segment", "mix"]),
    # C6 (roadmap_ibrl_compare_harder.md §10): short teacher segments; control e1_k1 (from C5).
    "e1_k2": ("EMA linear, segment 2", "ema", ["--p0", "0.6", "--ema-form", "linear", "--segment", "2"]),
    "e1_k3": ("EMA linear, segment 3", "ema", ["--p0", "0.6", "--ema-form", "linear", "--segment", "3"]),
    "e1_geo2": ("EMA linear, segment geometric mean 2", "ema", ["--p0", "0.6", "--ema-form", "linear", "--segment", "geo2"]),
    "ibrl_hard_k1": ("IBRL (hard), segment 1", "hard", ["--bootstrap", "hard", "--segment", "1"]),
    "ibrl_hard_k10": ("IBRL (hard), segment 10", "hard", ["--bootstrap", "hard", "--segment", "10"]),
    "ibrl_hard_mix": ("IBRL (hard), segment mix 1-10", "hard", ["--bootstrap", "hard", "--segment", "mix"]),
    # StackCube diagnosis (why IBRL >> E1): isolate the execution rule, the TD bootstrap, the teacher share
    # and whole-episode teacher segments.
    "d_hard_noboot": ("IBRL (hard) execution only, no bootstrap", "hard", ["--bootstrap", "none"]),
    "d_e1_hboot": ("EMA linear + IBRL hard bootstrap", "ema", ["--p0", "0.6", "--ema-form", "linear", "--bootstrap", "hard"]),
    "d_r80": ("Random 80% teacher (IBRL share, no Q)", "random", ["--probability", "0.8"]),
    "e1_k50": ("EMA linear, segment 50 (whole episode)", "ema", ["--p0", "0.6", "--ema-form", "linear", "--segment", "50"]),
    # C4 on the weak-teacher StackCube setting of roadmap/exp2_stackcube_weak.md (teachers/stackcube_18pct.pt,
    # no demos, 3M): Q-filter execution WITHOUT the IBRL bootstrap, as in that experiment's hard / soft arms.
    "qh_k1": ("Q-filter (hard), segment 1", "hard", ["--bootstrap", "none", "--segment", "1"]),
    "qh_k10": ("Q-filter (hard), segment 10", "hard", ["--bootstrap", "none", "--segment", "10"]),
    "qh_mix": ("Q-filter (hard), segment mix 1-10", "hard", ["--bootstrap", "none", "--segment", "mix"]),
    "qs_k1": ("Q-filter (soft, T=0.2), segment 1", "soft", ["--temperature", "0.2", "--bootstrap", "none", "--segment", "1"]),
    "qs_k10": ("Q-filter (soft, T=0.2), segment 10", "soft", ["--temperature", "0.2", "--bootstrap", "none", "--segment", "10"]),
    "qs_mix": ("Q-filter (soft, T=0.2), segment mix 1-10", "soft",
               ["--temperature", "0.2", "--bootstrap", "none", "--segment", "mix"]),
    # C5 (roadmap_ibrl_compare_harder.md §9): Live Q-filter BC = the "bc" arm of exp2_stackcube_weak.md
    # (learner executes, lambda1 = lambda2 = 1, BC on live teacher labels kept only where Q(teacher) > Q(student)).
    # C6-b (roadmap_ibrl_compare_harder.md §11, PokeCube-v1): PPO without a teacher (ManiSkill PPO baseline).
    "ppo_sparse": ("PPO (no teacher)", "ppo", []),
    "td3": ("TD3 (no teacher)", "learner", []),
    "lqbc": ("Live Q-filter BC (lambda1 = lambda2 = 1)", "learner", ["--imitate", "--lambda1", "1.0", "--lambda2", "1.0"]),
    "lqbc_l15": ("Live Q-filter BC (lambda2 = 1.5)", "learner", ["--imitate", "--lambda1", "1.0", "--lambda2", "1.5"]),
    "bc_qgate": ("Live Q-filter BC (q_mean>=0.05)", "learner", ["--imitate", "--lambda1", "1.0", "--lambda2", "1.0", "--bc-filter-mode", "qgate", "--bc-q-gate-eps", "0.05"]),
    "bc_rand30": ("Live BC Random 30%", "learner", ["--imitate", "--lambda1", "1.0", "--lambda2", "1.0", "--bc-filter-mode", "random", "--bc-accept-prob", "0.3"]),
    "bc_rand50": ("Live BC Random 50%", "learner", ["--imitate", "--lambda1", "1.0", "--lambda2", "1.0", "--bc-filter-mode", "random", "--bc-accept-prob", "0.5"]),
    "bc_rand70": ("Live BC Random 70%", "learner", ["--imitate", "--lambda1", "1.0", "--lambda2", "1.0", "--bc-filter-mode", "random", "--bc-accept-prob", "0.7"]),
    "bc_all": ("Live BC All (100%, lambda2=1.0)", "learner", ["--imitate", "--lambda1", "1.0", "--lambda2", "1.0", "--bc-filter-mode", "random", "--bc-accept-prob", "1.0"]),
    "bc_all_l05": ("Live BC All (100%, lambda2=0.5)", "learner", ["--imitate", "--lambda1", "1.0", "--lambda2", "0.5", "--bc-filter-mode", "random", "--bc-accept-prob", "1.0"]),
    "d_e1_sboot": ("EMA linear + IBRL soft bootstrap", "ema", ["--p0", "0.6", "--ema-form", "linear", "--bootstrap", "soft", "--temperature", "0.2"]),
    "d_e1_lboot": ("EMA linear + lazy bootstrap (no extra query)", "ema", ["--p0", "0.6", "--ema-form", "linear", "--bootstrap", "lazy"]),
    "d_e1_hboot_nf": ("EMA linear + hard bootstrap, noise-free probes", "ema",
                      ["--p0", "0.6", "--ema-form", "linear", "--bootstrap", "hard", "--probe-noise-free"]),
    "d_e1_lboot_nf": ("EMA linear + lazy bootstrap, noise-free probes", "ema",
                      ["--p0", "0.6", "--ema-form", "linear", "--bootstrap", "lazy", "--probe-noise-free"]),
    # exp_x1: IBRL hard + self-BC on rows of finished rounds (experiments/self_bc.py).
    "x1_rand_sbc": ("IBRL (hard) + random matched self-BC", "hard", ["--bootstrap", "hard", "--self-bc", "random_matched"]),
    "x1_prog_sbc": ("IBRL (hard) + progress self-BC", "hard", ["--bootstrap", "hard", "--self-bc", "progress"]),
    "x1_succ_sbc": ("IBRL (hard) + success-only self-BC", "hard", ["--bootstrap", "hard", "--self-bc", "success"]),
}
X1_ARMS = ("ibrl_hard", "d_e1_hboot_nf", "x1_rand_sbc", "x1_prog_sbc", "x1_succ_sbc")
C5_ARMS = ("qs_k1", "lqbc", "e1_k1")
C6_ARMS = ("e1_k2", "e1_k3", "e1_geo2")
C4_WEAK_ARMS = ("e1_k1", "e1_k10", "e1_mix", "qh_k1", "qh_k10", "qh_mix", "qs_k1", "qs_k10", "qs_mix")
C4_ARMS = ("e1_k1", "ibrl_hard_k1", "e1_k10", "e1_mix", "ibrl_hard_k10", "ibrl_hard_mix")
DEFAULT_ARMS = ("ibrl_hard", "ibrl_soft", "e1", "rlpd")
DEFAULT_SEEDS = (0, 1, 2)


def e1_budget(out_root: Path, seeds) -> int:
    """Mean total teacher steps of the finished e1 runs, rounded up to whole rounds (time-major data)."""
    vals = []
    for seed in seeds:
        rj = out_root / f"s{seed}-e1" / "run.json"
        st = json.loads(rj.read_text()) if rj.exists() else {}
        if st.get("status") != "completed":
            raise SystemExit(f"rlpd_m needs a completed e1 run for seed {seed} ({rj})")
        vals.append(float(st["teacher_steps_total"]))
    return int(math.ceil(np.mean(vals) / ROUND_STEPS) * ROUND_STEPS)


def write_summary(out_root: Path, arms, seeds) -> None:
    results = {}
    for arm in arms:
        rows = []
        for seed in seeds:
            d = out_root / f"s{seed}-{arm}"
            rj, mj = d / "run.json", d / "metrics.jsonl"
            if not (rj.exists() and mj.exists()) or json.loads(rj.read_text()).get("status") != "completed":
                continue
            recs = [json.loads(x) for x in mj.read_text().splitlines() if x.strip()]
            sr = np.asarray([r["eval/success_rate"] for r in recs if r.get("eval/success_rate") is not None])
            st = json.loads(rj.read_text())
            rows.append({"seed": seed, "average": float(sr.mean()), "last5": float(sr[-5:].mean()),
                         "teacher_steps": st.get("teacher_steps_total", 0) + st.get("teacher_offline_steps", 0)})
        if rows:
            results[arm] = {"label": ARMS[arm][0], "seeds": [r["seed"] for r in rows],
                            "average_mean": float(np.mean([r["average"] for r in rows])),
                            "last5_mean": float(np.mean([r["last5"] for r in rows])),
                            "teacher_steps_mean": float(np.mean([r["teacher_steps"] for r in rows])),
                            "per_seed": rows}
    (out_root / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--teacher", default=os.environ.get("MANISKILL_TEACHER"))
    parser.add_argument("--teacher-success", type=float, default=None,
                        help="s_T for e2 (default: eval_success_rate stored in the teacher checkpoint's .json)")
    parser.add_argument("--demos", default=os.environ.get("MANISKILL_DEMOS"))
    parser.add_argument("--no-demos", action="store_true",
                        help="no demos in the replay buffer (roadmap/exp2_stackcube_weak.md setting); not for rlpd")
    parser.add_argument("--reward-mode", default="sparse")
    parser.add_argument("--env-id", default="StackCube-v1")
    parser.add_argument("--control-mode", default="pd_ee_delta_pos")
    parser.add_argument("--max-steps", type=int, default=5_000_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--status-interval", type=float, default=30.0)
    parser.add_argument("--allow-busy-gpu", action="store_true", help="GPU 1 may already run other jobs (e.g. Exp 3)")
    parser.add_argument("--wandb-group", default="maniskill-stackcube-ibrl-compare")
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--validate-only", action="store_true")
    # exp_x1
    parser.add_argument("--progress-model", default=os.environ.get("MANISKILL_PROGRESS_MODEL"),
                        help="progress model for the self-BC arms (also logs P for x1_succ_sbc)")
    parser.add_argument("--sbc-lambda", type=float, default=None)
    parser.add_argument("--sbc-k", type=int, default=None)
    parser.add_argument("--final-eval-episodes", type=int, default=0, help="> 0: final student eval, new seeds")
    args = parser.parse_args()

    # ---- GPU 1 only
    uuid = os.environ.get("SPRED_GPU_UUID", "")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if uuid not in ALLOWED_GPU1_UUIDS or any(g in visible for g in FORBIDDEN_GPU0_UUIDS) or visible.strip() in ("0", ""):
        parser.error(f"Refusing to run: SPRED_GPU_UUID must be a known GPU 1 ({', '.join(ALLOWED_GPU1_UUIDS)}); "
                     f"got SPRED_GPU_UUID={uuid!r}, CUDA_VISIBLE_DEVICES={visible!r}. GPU 0 is never used.")
    gpu_uuid = uuid
    python = os.environ.get("MANISKILL_PYTHON")
    if not python or not Path(python).exists():
        parser.error("Set MANISKILL_PYTHON in .env (see scripts/setup_maniskill.sh)")
    if not 1 <= args.max_concurrent <= MAX_ALLOWED_CONCURRENT:
        parser.error(f"--max-concurrent must be between 1 and {MAX_ALLOWED_CONCURRENT}")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        parser.error(f"Invalid --arms {args.arms}; choose from {','.join(ARMS)}")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error("Invalid --seeds: " + args.seeds)
    if not args.teacher or not Path(args.teacher).exists():
        parser.error(f"Teacher checkpoint not found: {args.teacher} (set MANISKILL_TEACHER in .env)")
    teacher_path = Path(args.teacher).resolve()
    if args.no_demos:
        demos = None
    else:
        if not args.demos or not Path(args.demos).exists():
            parser.error(f"Demos not found: {args.demos} (set MANISKILL_DEMOS in .env; see roadmap section 12)")
        demos = str(Path(args.demos).resolve())
    if args.teacher_success is None:
        meta_path = teacher_path.with_suffix(".json")
        args.teacher_success = json.loads(meta_path.read_text()).get("eval_success_rate") if meta_path.exists() else None

    out_root = Path(args.run_root or Path(os.environ.get("MANISKILL_OUTPUT_ROOT", ROOT / "artifacts")) / "ibrl-compare").resolve()

    schedule = []
    for seed in seeds:  # seed-major, as in Exp 2
        for arm in arms:
            label, mode, extra = ARMS[arm]
            extra = list(extra)
            if arm == "e2":
                if not args.teacher_success:
                    parser.error("e2 needs --teacher-success (not found in the teacher's .json)")
                extra += ["--teacher-success", str(args.teacher_success)]
            if mode == "ppo" and demos is not None:
                parser.error("ppo_sparse uses no demos; pass --no-demos")
            if mode == "rlpd" and demos is None:
                parser.error("rlpd needs demos as offline data; drop --no-demos")
            if demos is not None:
                extra += ["--offline-data", demos] if mode == "rlpd" else ["--demo-data", demos]
            if "--self-bc" in extra:
                if not args.progress_model or not Path(args.progress_model).exists():
                    parser.error(f"{arm} needs --progress-model (or MANISKILL_PROGRESS_MODEL); got {args.progress_model}")
                extra += ["--progress-model", str(Path(args.progress_model).resolve())]
                if args.sbc_lambda is not None:
                    extra += ["--sbc-lambda", str(args.sbc_lambda)]
                if args.sbc_k is not None:
                    extra += ["--sbc-k", str(args.sbc_k)]
            if args.final_eval_episodes > 0 and mode != "ppo":
                extra += ["--final-eval-episodes", str(args.final_eval_episodes)]
            task = args.env_id.split("-")[0]
            schedule.append({"arm": arm, "label": f"{label} ({task}, {args.reward_mode})", "mode": mode,
                             "seed": seed, "max_steps": args.max_steps, "extra_args": extra,
                             "directory": str(out_root / f"s{seed}-{arm}")})

    summary = {"status": "VALIDATED_NO_TRAINING", "gpu": f"GPU 1 ({gpu_uuid})", "teacher": str(teacher_path),
               "demos": demos, "teacher_success": args.teacher_success, "reward_mode": args.reward_mode,
               "env_id": args.env_id, "control_mode": args.control_mode, "arms": arms, "seeds": seeds,
               "max_steps": args.max_steps, "max_concurrent": args.max_concurrent, "total_runs": len(schedule),
               "run_root": str(out_root),
               "runs": [{"arm": r["arm"], "seed": r["seed"], "mode": r["mode"], "args": r["extra_args"]} for r in schedule]}
    if args.validate_only:
        print(json.dumps(summary, indent=2))
        return

    busy = gpu_compute_processes(gpu_uuid)
    if busy and not args.allow_busy_gpu:
        parser.error(f"GPU 1 already runs compute processes ({'; '.join(busy)}); pass --allow-busy-gpu to share it")

    out_root.mkdir(parents=True, exist_ok=True)
    lock_path = out_root / "launcher.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another launcher holds {lock_path}")
        (out_root / "manifest.json").write_text(json.dumps({**summary, "status": "STARTED",
                                                            "started_at_taipei": taipei_now()}, indent=2) + "\n")

        children, logs, done, pending = {}, {}, {}, []
        for row in schedule:
            rj = Path(row["directory"]) / "run.json"
            if rj.exists():
                st = json.loads(rj.read_text())
                if st.get("status") == "completed" and st.get("train_env_steps", 0) >= row["max_steps"]:
                    done[(row["arm"], row["seed"])] = "skipped (already completed)"
                    continue
            pending.append(row)

        stop = False

        def _stop(_signum, _frame):
            nonlocal stop
            stop = True
            for proc in children.values():
                if proc.poll() is None:
                    proc.terminate()

        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)

        env = os.environ.copy()
        env.update({"CUDA_VISIBLE_DEVICES": gpu_uuid, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    # keep SAPIEN's Vulkan off all GPUs (it would open GPU 0 too); physics stays CUDA on GPU 1
                    "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/lvp_icd.json", "MANISKILL_RENDER_BACKEND": "cpu"})
        last = 0.0
        while (pending or any(p.poll() is None for p in children.values())) and not stop:
            for key, proc in list(children.items()):
                if key in done:
                    continue
                rc = proc.poll()
                if rc is not None:
                    logs.pop(key).close()
                    done[key] = "completed" if rc == 0 else f"FAILED (rc={rc}, see worker.log)"
                    write_summary(out_root, arms, seeds)
            running = sum(1 for k, p in children.items() if k not in done and p.poll() is None)
            while pending and running < args.max_concurrent and not stop:
                row = pending.pop(0)
                key = (row["arm"], row["seed"])
                run_dir = Path(row["directory"])
                run_dir.mkdir(parents=True, exist_ok=True)
                worker = PPO_WORKER if row["mode"] == "ppo" else WORKER
                cmd = [python, worker, "--arm", row["arm"], "--label", row["label"], "--mode", row["mode"],
                       "--teacher", str(teacher_path), "--seed", str(row["seed"]), "--out-dir", str(run_dir),
                       "--wandb-group", args.wandb_group, "--max-steps", str(args.max_steps),
                       "--eval-every", str(args.eval_every), "--reward-mode", args.reward_mode,
                       "--env-id", args.env_id, "--control-mode", args.control_mode, *row["extra_args"]]
                (run_dir / "command.txt").write_text(" ".join(cmd) + "\n")
                logs[key] = (run_dir / "worker.log").open("a")
                children[key] = subprocess.Popen(cmd, env=env, stdout=logs[key], stderr=subprocess.STDOUT)
                running += 1
                time.sleep(2.0)
            if time.time() - last >= args.status_interval:
                print(status_block(schedule, children, done, gpu_uuid), flush=True)
                last = time.time()
            time.sleep(2.0)

        for key, proc in children.items():
            rc = proc.wait()
            done.setdefault(key, "completed" if rc == 0 else f"FAILED (rc={rc})")
            if key in logs:
                logs.pop(key).close()
        write_summary(out_root, arms, seeds)
        print(status_block(schedule, children, done, gpu_uuid), flush=True)
        if any(v.startswith("FAILED") for v in done.values()):
            sys.exit(1)


if __name__ == "__main__":
    main()
