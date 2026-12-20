"""exp_final: pick a good RL teacher from SAC dense-reward snapshots (exp6_sac_lqbc.py --snapshot-range).

The snapshots closest to --target by their 128-episode training eval are re-evaluated alone (deterministic, sparse
reward, 512 episodes from eval seed 90000); the one closest to --target with LO <= success <= HI is copied to --dest
(frozen-teacher format + .json sidecar). Writes <out>/teacher_check.json (same layout as exp_final_teacher_check.py)
and exits 1 when no snapshot qualifies.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.maniskill_core import FrozenTeacher, evaluate_policy, make_stackcube_env  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--range", type=float, nargs=2, required=True, metavar=("LO", "HI"))
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--eval-seed", type=int, default=90000)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--env-id", default="StackCube-v1")
    ap.add_argument("--control-mode", default="pd_ee_delta_pos")
    args = ap.parse_args()

    snaps = []
    for p in Path(args.snap_dir).glob("step_*_sr_*.pt"):
        m = re.match(r"step_(\d+)_sr_([\d.]+)\.pt", p.name)
        if m:
            snaps.append((abs(float(m.group(2)) - args.target), int(m.group(1)), float(m.group(2)), p))
    snaps.sort()
    if not snaps:
        print(f"no snapshots in {args.snap_dir}", flush=True)
        sys.exit(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_stackcube_env(num_envs=args.num_envs, seed=args.eval_seed, env_id=args.env_id,
                             control_mode=args.control_mode, reward_mode="sparse", ignore_terminations=True)
    rows = []
    for _, step, sr128, p in snaps[: args.top]:
        t = FrozenTeacher(p, device=device)
        ev = evaluate_policy(t.actor, env, args.episodes, eval_seed=args.eval_seed)
        rows.append(dict(path=str(p), step=step, sr128=sr128, success_at_end=ev["eval/success_rate"],
                         success_once=ev["eval/success_once"], mean_return=ev["eval/mean_return"]))
        print(f"  candidate step {step:,} sr128 {sr128:.3f} -> sr{args.episodes} {ev['eval/success_rate']:.3f} "
              f"once {ev['eval/success_once']:.3f}", flush=True)
    env.close()
    ok = [r for r in rows if args.range[0] <= r["success_at_end"] <= args.range[1]]
    best = min(ok, key=lambda r: abs(r["success_at_end"] - args.target)) if ok else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    check = {"episodes": args.episodes, "eval_seed": args.eval_seed, "candidates": rows,
             "teachers": [] if best is None else [{"tag": args.tag, "path": str(Path(args.dest).resolve()),
                                                    "success_at_end": best["success_at_end"],
                                                    "success_once": best["success_once"],
                                                    "stored_success_at_end": None, "passed": True}]}
    (out / "teacher_check.json").write_text(json.dumps(check, indent=2))
    if best is None:
        print(f"{args.tag}: no candidate within {args.range}", flush=True)
        sys.exit(1)
    payload = torch.load(best["path"], map_location="cpu", weights_only=False)
    meta = dict(payload.get("meta", {}))
    meta.update(eval_episodes_verified=args.episodes, eval_seed_verified=args.eval_seed,
                eval_success_rate=best["success_at_end"], eval_success_once=best["success_once"],
                success_at_end=best["success_at_end"], success_once=best["success_once"],
                eval_mean_return=best["mean_return"], selected_from=best["path"], teacher_tag=args.tag)
    payload["meta"] = meta
    dest = Path(args.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dest)
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{args.tag}: selected step {best['step']:,} sr{args.episodes} {best['success_at_end']:.3f} -> {dest}", flush=True)


if __name__ == "__main__":
    main()
