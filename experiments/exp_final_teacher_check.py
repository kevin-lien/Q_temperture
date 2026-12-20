"""exp_final S2 (roadmap/exp_final_3a_ii.md): re-verify frozen ManiSkill teachers on this machine.

Each teacher runs alone, deterministic, no noise, sparse --env-id / --control-mode (default StackCube-v1,
pd_ee_delta_pos), 512 episodes from eval seed
90000 (the protocol of the stored meta). Passes when |success_at_end - meta eval_success_rate| <= --tolerance.
Writes <out>/teacher_check.json and exits 1 on any failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.maniskill_core import FrozenTeacher, evaluate_policy, make_stackcube_env  # noqa: E402


def stored_success(meta: dict, path: Path) -> float | None:
    if "eval_success_rate" in meta:            # TD3 teachers (maniskill_teacher.py)
        return float(meta["eval_success_rate"])
    js = path.with_suffix(".json")             # BC teachers (exp5_demo_count) keep it in the sidecar json
    if js.exists():
        return float(json.loads(js.read_text())["success_at_end"])
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", required=True, help="tag=path pairs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--eval-seed", type=int, default=90000)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--env-id", default="StackCube-v1")
    ap.add_argument("--control-mode", default="pd_ee_delta_pos")
    ap.add_argument("--tolerance", type=float, default=0.04)
    ap.add_argument("--range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="also require LO <= success_at_end <= HI (new teachers)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_stackcube_env(num_envs=args.num_envs, seed=args.eval_seed, env_id=args.env_id,
                             control_mode=args.control_mode, reward_mode="sparse", ignore_terminations=True)
    rows, ok = [], True
    for item in args.teachers:
        tag, path = item.split("=", 1)
        t = FrozenTeacher(path, device=device)
        ev = evaluate_policy(t.actor, env, args.episodes, eval_seed=args.eval_seed)
        ref = stored_success(t.meta, Path(path))
        passed = ref is None or abs(ev["eval/success_rate"] - ref) <= args.tolerance
        if args.range is not None:
            passed = passed and args.range[0] <= ev["eval/success_rate"] <= args.range[1]
        ok &= passed
        rows.append({"tag": tag, "path": str(Path(path).resolve()), "success_at_end": ev["eval/success_rate"],
                     "success_once": ev["eval/success_once"], "stored_success_at_end": ref, "passed": passed})
        print(f"{tag}: success_at_end {ev['eval/success_rate']:.3f} once {ev['eval/success_once']:.3f} "
              f"(stored {ref}) {'PASS' if passed else 'FAIL'}", flush=True)
    env.close()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "teacher_check.json").write_text(json.dumps({"episodes": args.episodes, "eval_seed": args.eval_seed,
                                                        "tolerance": args.tolerance, "teachers": rows}, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
