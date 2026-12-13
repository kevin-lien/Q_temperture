"""exp5: train one IBRL-recipe BC run per task and save snapshots (roadmap/exp5_bc_teacher_qfilter.md §4.3).

  StackCube   (ManiSkill python, GPU 1):  --task stackcube  --demos <stackcube_rl_demos200.pt>
  FetchPush   (SPReD python, GPU 1 or CPU): --task fetchpush   (demos: DemoQuality/FetchPush-v2_expert.pkl)
  FetchSlide  (SPReD python, GPU 1 or CPU): --task fetchslide  (demos: Main/FetchSlide-v2.pkl)

Every task: MLP 3x1024, ReLU, dropout 0.5 (training only), tanh output, Adam 1e-4, batch 256, grad clip 100,
200k steps, BC seed 1, successful demo episodes only. Snapshots at 1k..20k (every 1k) and 30k..200k (every 10k).
No evaluation here: experiments/pick_bc_teacher.py screens the snapshots and writes teachers/<task>_bc25|bc50.

Output (--out-dir, default runs/exp5-teachers/<task>):  snapshots/step0001000.{pt,npz}, train.jsonl, run.json
Start it through scripts/exp5_teachers.sh (GPU 1 only, CPU pinned).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.bc_teacher_common import (  # noqa: E402
    IBRL_RECIPE, TASKS, fetch_bc_data, load_fetch_episodes, make_policy, save_fetch_npz, save_maniskill_pt,
    sha256_file, snapshot_meta, snapshot_steps, taipei_now, train_bc)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--demos", default=None, help="StackCube: demos .pt (required). Fetch: default from the task table")
    ap.add_argument("--data-root", default=os.environ.get("SPRED_DATA_ROOT", str(ROOT / "Demonstrations")))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default=None, help="default: cuda if visible, else cpu")
    for key, val in IBRL_RECIPE.items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(val), default=val)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    if TASKS[args.task]["codebase"] == "maniskill" and not args.demos:
        ap.error("--demos is required for StackCube (run_maniskill_compare.sh demos 200)")
    return args


def maniskill_data(args):
    data = torch.load(args.demos, map_location="cpu", weights_only=False)
    meta = data.get("meta", {})
    lengths = meta.get("lengths")
    n_eps = len(lengths) if lengths is not None else meta.get("num_demos")
    demo = {"demo_file": str(Path(args.demos).resolve()), "demo_sha256": sha256_file(args.demos),
            "num_demos": n_eps, "num_demos_in_file": n_eps, "num_transitions": int(data["obs"].shape[0])}
    # maniskill_demos.py keeps successful official demos only (IBRL BC uses successful demos).
    return data["obs"].float(), data["act"].float(), demo, "none", None


def fetch_data(args):
    from repro.config import load_config
    spec = TASKS[args.task]
    config = load_config(ROOT / spec["config"])
    path = Path(args.demos) if args.demos else Path(args.data_root) / spec["demos"]
    episodes = load_fetch_episodes(path, config["environment"]["horizon"])
    norm, states, goals, acts, kept = fetch_bc_data(episodes, config)
    inputs = norm.transform(states, goals).astype(np.float32)
    demo = {"demo_file": str(path.resolve()), "demo_sha256": sha256_file(path), "num_demos": len(kept),
            "num_demos_in_file": len(episodes), "num_transitions": int(len(acts))}
    return torch.as_tensor(inputs), torch.as_tensor(acts), demo, "demo_welford", norm


def main(argv=None) -> None:
    args = parse_args(argv)
    spec = TASKS[args.task]
    recipe = {k: getattr(args, k) for k in IBRL_RECIPE}
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(args.out_dir or ROOT / "runs" / "exp5-teachers" / args.task)
    snap_dir = out / "snapshots"
    if snap_dir.exists() and any(snap_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"{snap_dir} is not empty (use --overwrite or another --out-dir)")
    snap_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(recipe["seed"])
    np.random.seed(recipe["seed"])
    x, y, demo, input_norm, normalizer = (maniskill_data if spec["codebase"] == "maniskill" else fetch_data)(args)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise FloatingPointError("Nonfinite demo inputs or actions")
    x, y = x.to(device), y.to(device)
    policy = make_policy(x.shape[1], y.shape[1], recipe).to(device)
    steps = snapshot_steps(recipe["steps"])
    run = {"task": args.task, "status": "running", "started_at_taipei": taipei_now(), "device": str(device),
           "recipe": recipe, "snapshot_steps": steps, "input_normalizer": input_norm, **demo,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "command": sys.argv}
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"[{args.task}] {demo['num_demos']}/{demo['num_demos_in_file']} successful demos, "
          f"{demo['num_transitions']} transitions, input {x.shape[1]}, action {y.shape[1]}, device {device}", flush=True)

    log_f = (out / "train.jsonl").open("w")
    t0 = time.perf_counter()

    def log(row):
        row["seconds"] = round(time.perf_counter() - t0, 1)
        log_f.write(json.dumps(row) + "\n")
        log_f.flush()

    def on_snapshot(step, loss):
        meta = snapshot_meta(args.task, step, loss, recipe, demo, x.shape[1], y.shape[1], input_norm)
        name = snap_dir / f"step{step:07d}{spec['suffix']}"
        if spec["codebase"] == "maniskill":
            save_maniskill_pt(name, policy, meta)
        else:
            save_fetch_npz(name, policy, normalizer, meta)
        print(f"step {step:>7,} loss {loss:.4f} -> {name.name}", flush=True)

    try:
        train_bc(policy, x, y, recipe, on_snapshot, steps, log=log)
    except BaseException:
        run.update(status="failed", ended_at_taipei=taipei_now())
        (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        raise
    log_f.close()
    run.update(status="completed", ended_at_taipei=taipei_now(), seconds=round(time.perf_counter() - t0, 1))
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"done: {len(steps)} snapshots in {snap_dir}", flush=True)


if __name__ == "__main__":
    main()
