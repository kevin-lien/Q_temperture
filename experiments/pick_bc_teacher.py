"""exp5: pick the 25% and 50% BC teachers from one bc_teacher.py run (roadmap/exp5_bc_teacher_qfilter.md §4.3).

  1. screen   every snapshot, 128 episodes (success at the final step; resumable: screen.json)
  2. confirm  the 3 snapshots closest to each target, 512 episodes, fresh reset seeds (confirm.json)
  3. pick     the confirmed snapshot closest to each target; accepted if within +-5 percentage points
  4. write    teachers/<task>_bc25|bc50.{pt,npz} + same-name .json (unified record, identical keys per task)

A target with no accepted snapshot writes no teacher (pick.json says why; FetchSlide 50% is expected to miss,
roadmap D12). Evaluation is the teacher alone, deterministic (dropout off), no noise.

  StackCube (ManiSkill python, GPU 1): physics on GPU, 64 parallel eval envs.
  Fetch (SPReD python, CPU only):      serial MuJoCo episodes, --workers processes (keep <= 10 cores).
Start it through scripts/exp5_teachers.sh.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.bc_teacher_common import (  # noqa: E402
    TASKS, closest_candidates, pick_confirmed, target_tag, teacher_record)

SEEDS = {"maniskill": {"screen": 20_000, "confirm": 90_000},   # as maniskill_bc.py / maniskill_teacher.py
         "fetch": {"screen": 900_000, "confirm": 990_000}}       # repro.teacher default 900000; disjoint


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--run-dir", default=None, help="bc_teacher.py --out-dir (default runs/exp5-teachers/<task>)")
    ap.add_argument("--targets", default="0.25,0.5")
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--screen-episodes", type=int, default=128)
    ap.add_argument("--confirm-episodes", type=int, default=512)
    ap.add_argument("--screen-seed", type=int, default=None)
    ap.add_argument("--confirm-seed", type=int, default=None)
    ap.add_argument("--eval-envs", type=int, default=64, help="ManiSkill parallel eval envs")
    ap.add_argument("--workers", type=int, default=8, help="Fetch evaluation processes")
    ap.add_argument("--teachers-dir", default=str(ROOT / "teachers"))
    ap.add_argument("--no-write", action="store_true", help="screen/confirm/pick only; do not write teachers/")
    ap.add_argument("--rescreen", action="store_true", help="ignore a previous screen.json")
    args = ap.parse_args(argv)
    args.targets = [float(t) for t in args.targets.split(",")]
    base = SEEDS[TASKS[args.task]["codebase"]]
    args.screen_seed = base["screen"] if args.screen_seed is None else args.screen_seed
    args.confirm_seed = base["confirm"] if args.confirm_seed is None else args.confirm_seed
    if args.screen_seed == args.confirm_seed:
        ap.error("screen and confirm seeds must differ")
    return args


# ----------------------------------------------------------------------------- evaluators

class ManiSkillEvaluator:
    def __init__(self, task: str, eval_envs: int):
        import torch
        from experiments.maniskill_core import make_stackcube_env
        spec = TASKS[task]
        self.torch, self.device = torch, torch.device("cuda")
        self.env = make_stackcube_env(num_envs=eval_envs, seed=20_000, env_id=spec["env_id"],
                                      control_mode=spec["control_mode"], reward_mode="sparse",
                                      ignore_terminations=True)

    def __call__(self, paths, episodes, seed):
        from experiments.bc_teacher_common import load_policy_pt
        from experiments.maniskill_core import evaluate_policy
        out = {}
        for p in paths:
            ev = evaluate_policy(load_policy_pt(p, self.device), self.env, episodes, eval_seed=seed)
            out[p] = {"success_at_end": ev["eval/success_rate"], "success_once": ev["eval/success_once"],
                      "episodes": episodes, "seed": seed}
            print(f"  {Path(p).name}: end {out[p]['success_at_end']:.3f} once {out[p]['success_once']:.3f}", flush=True)
        return out

    def close(self):
        self.env.close()


_FETCH = {}


def _fetch_init(task):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from repro.config import load_config
    from repro.env import make_env
    config = load_config(ROOT / TASKS[task]["config"])
    _FETCH.update(config=config, env=make_env(config))


def _fetch_eval_one(job):
    from experiments.bc_teacher_common import evaluate_fetch_teacher
    from repro.teacher import Teacher
    path, episodes, seed = job
    return path, evaluate_fetch_teacher(Teacher(path, _FETCH["config"]), _FETCH["env"], episodes, seed)


class FetchEvaluator:
    def __init__(self, task: str, workers: int):
        import multiprocessing as mp
        _fetch_init(task)  # build the env once here, so a broken install fails with its real error
        _FETCH["env"].close()
        # spawn, not fork: the parent may hold torch threads (fork can deadlock).
        self.pool = ProcessPoolExecutor(max_workers=workers, initializer=_fetch_init, initargs=(task,),
                                        mp_context=mp.get_context("spawn"))

    def __call__(self, paths, episodes, seed):
        out = {}
        for p, ev in self.pool.map(_fetch_eval_one, [(p, episodes, seed) for p in paths]):
            out[p] = ev
            print(f"  {Path(p).name}: end {ev['success_at_end']:.3f} once {ev['success_once']:.3f}", flush=True)
        return out

    def close(self):
        self.pool.shutdown()


# ----------------------------------------------------------------------------- main

def read_meta(path: Path) -> dict:
    if path.suffix == ".npz":
        import numpy as np
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["meta"]))
    return json.loads(path.with_suffix(".json").read_text())


def main(argv=None) -> None:
    args = parse_args(argv)
    spec = TASKS[args.task]
    run_dir = Path(args.run_dir or ROOT / "runs" / "exp5-teachers" / args.task)
    run = json.loads((run_dir / "run.json").read_text())
    if run.get("status") != "completed":
        raise SystemExit(f"{run_dir}/run.json status is {run.get('status')!r}, not 'completed'")
    snaps = sorted(str(p) for p in (run_dir / "snapshots").glob("step*" + spec["suffix"]))
    if not snaps:
        raise SystemExit(f"No snapshots in {run_dir}/snapshots")

    ev = ManiSkillEvaluator(args.task, args.eval_envs) if spec["codebase"] == "maniskill" \
        else FetchEvaluator(args.task, args.workers)
    try:
        screen_path = run_dir / "screen.json"
        screen = {} if args.rescreen or not screen_path.exists() else json.loads(screen_path.read_text())
        screen = {p: r for p, r in screen.items()
                  if r.get("episodes") == args.screen_episodes and r.get("seed") == args.screen_seed}
        todo = [p for p in snaps if p not in screen]
        print(f"[{args.task}] screen {len(todo)} of {len(snaps)} snapshots, {args.screen_episodes} episodes, "
              f"seed {args.screen_seed}", flush=True)
        for i in range(0, len(todo), 8):  # save progress every 8 snapshots
            screen.update(ev(todo[i:i + 8], args.screen_episodes, args.screen_seed))
            screen_path.write_text(json.dumps(screen, indent=2) + "\n")

        screen_sr = {p: r["success_at_end"] for p, r in screen.items() if p in snaps}
        cands = sorted({p for t in args.targets for p in closest_candidates(screen_sr, t, args.candidates)})
        print(f"[{args.task}] confirm {len(cands)} candidates, {args.confirm_episodes} episodes, "
              f"seed {args.confirm_seed}", flush=True)
        confirm = ev(cands, args.confirm_episodes, args.confirm_seed)
        (run_dir / "confirm.json").write_text(json.dumps(confirm, indent=2) + "\n")
    finally:
        ev.close()

    picks = {}
    for t in args.targets:
        mine = {p: confirm[p]["success_at_end"] for p in closest_candidates(screen_sr, t, args.candidates)}
        best, ok = pick_confirmed(mine, t, args.tolerance)
        tag = target_tag(t)
        row = {"target": t, "tolerance": args.tolerance, "snapshot": best, "accepted": ok,
               "confirm": confirm[best], "screen": screen[best],
               "max_confirmed_success": max(r["success_at_end"] for r in confirm.values()),
               "max_screen_success": max(screen_sr.values())}
        if ok and not args.no_write:
            src = Path(best)
            dst = Path(args.teachers_dir) / f"{args.task}_{tag}{spec['suffix']}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            rec = teacher_record(read_meta(src), t, confirm[best], screen[best], str(src))
            dst.with_suffix(".json").write_text(json.dumps(rec, indent=2) + "\n")
            row["written"] = str(dst)
        picks[tag] = row
        status = "ACCEPTED" if ok else "NOT within tolerance (no teacher written)"
        print(f"[{args.task}] {tag}: {Path(best).name} end {confirm[best]['success_at_end']:.3f} "
              f"once {confirm[best]['success_once']:.3f} -> {status}", flush=True)
    (run_dir / "pick.json").write_text(json.dumps(picks, indent=2) + "\n")
    print(f"saved {run_dir / 'pick.json'}")


if __name__ == "__main__":
    main()
