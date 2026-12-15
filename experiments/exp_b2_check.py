"""EXP_B2 run checks (roadmap B2-4 smoke, B2-5 per batch). CPU only.

  python experiments/exp_b2_check.py smoke  runs/tmp2/EXP_B2/smoke  --steps 100000
  python experiments/exp_b2_check.py formal runs/tmp2/EXP_B2/formal --steps 1000000 --runs ibrl_soft:0 tiger_soft:0
Writes <dir>/<kind>_check.json; exit 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SMOKE_ARMS = ("ibrl_soft", "tiger_soft", "ibrl_hard", "tiger_hard", "tiger_soft_nopre")


def finite(x) -> bool:
    return x is None or (isinstance(x, (int, float)) and math.isfinite(x))


def check_run(d: Path, steps: int) -> dict:
    arm = d.name.rsplit("-s", 1)[0]
    c: dict = {}
    run_p, met_p = d / "run.json", d / "metrics.jsonl"
    if not run_p.exists() or not met_p.exists():
        return {"exists": False}
    run = json.loads(run_p.read_text())
    rows = [json.loads(line) for line in met_p.read_text().splitlines() if line.strip()]
    train = [r for r in rows if r["train_env_steps"] > 0]
    # A run of a larger budget stopped after passing `steps` (marker truncated.json, budget cut 3M -> 1M)
    # counts as complete; only its rows up to the budget are checked, and it has no 512-episode final eval.
    truncated = (d / "truncated.json").exists()
    if truncated:
        rows = [r for r in rows if r["train_env_steps"] <= steps + run["config"]["eval_every"] // 2]
    train = [r for r in rows if r["train_env_steps"] > 0]
    c["completed"] = (run.get("status") == "completed" and run.get("train_env_steps", 0) >= steps) or (
        truncated and bool(train) and train[-1]["train_env_steps"] >= steps)
    c["evals"] = len(rows) >= 1 + steps // run["config"]["eval_every"]
    c["all_finite"] = all(finite(v) for r in rows for v in r.values() if not isinstance(v, str))
    fe = run.get("final_eval") or {}
    c["final_eval_512"] = truncated or (fe.get("eval_deployed/episodes") == 512 and fe.get("eval_student/episodes") == 512)
    c["updates_running"] = bool(train) and train[-1].get("perf/updates", 0) > 0
    tf = [r["exec/teacher_frac"] for r in train if r.get("exec/teacher_frac") is not None]
    c["teacher_frac_in_0_1"] = bool(tf) and 0.0 < sum(tf) / len(tf) < 1.0
    bf = [r["boot/teacher_frac"] for r in train if r.get("boot/teacher_frac") is not None]
    c["boot_frac_in_0_1"] = bool(bf) and 0.0 < sum(bf) / len(bf) < 1.0
    if run.get("pretrain"):
        log = run.get("pretrain_log") or []
        c["pretrain_logged"] = len(log) == run["config"]["pretrain_epochs"] and all(
            finite(v) for r in log for v in r.values())
    if run.get("tiger"):
        fails = [r["tiger/shaping_fail_max"] for r in train if r.get("tiger/shaping_fail_max") is not None]
        c["eq5_fail_shaping_below_lambda_env"] = all(f * 1.0 < run["lambda_env"] for f in fails)
        c["obs_dim_55"] = run["obs_dim"] == 55
    else:
        c["obs_dim_48"] = run["obs_dim"] == 48
    info = {"arm": arm, "seed": run.get("seed"), "status": "truncated" if truncated else run.get("status"),
            "steps": train[-1]["train_env_steps"] if truncated and train else run.get("train_env_steps"),
            "avg_sps": train[-1].get("perf/avg_sps") if train else None,
            "elapsed_s": run.get("elapsed_seconds"),
            "deployed_last": train[-1].get("eval_deployed/success") if train else None,
            "student_last": train[-1].get("eval_student/success") if train else None,
            "step0_deployed": rows[0].get("eval_deployed/success"), "step0_student": rows[0].get("eval_student/success"),
            "lambda_env": run.get("lambda_env"), "q_max": run.get("q_max"),
            "pretrain_seconds": run.get("pretrain_seconds")}
    return {"checks": c, "pass": all(c.values()), "info": info}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("smoke", "formal"))
    ap.add_argument("dir")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--runs", nargs="*", default=None, help="arm:seed (default: smoke arms, seed 0)")
    args = ap.parse_args()
    root = Path(args.dir)
    jobs = args.runs or [f"{a}:0" for a in SMOKE_ARMS]
    res = {}
    for j in jobs:
        arm, seed = j.split(":")
        res[f"{arm}-s{seed}"] = check_run(root / f"{arm}-s{seed}", args.steps)
    out = {"kind": args.kind, "steps": args.steps, "runs": res,
           "all_pass": all(r.get("pass", False) for r in res.values())}
    if args.kind == "smoke":
        sps = {k: (r.get("info") or {}).get("avg_sps") for k, r in res.items()}
        out["sps"] = sps
    name = f"{args.kind}_check.json" if args.kind == "smoke" else f"check_{'_'.join(jobs).replace(':', 's')}.json"
    (root / name).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
