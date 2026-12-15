"""EXP_B3 automatic checks (CPU). Writes <dir>/smoke_check.json or <dir>/formal_check.json; exit 0 = all pass.

  python experiments/exp_b3_check.py smoke  runs/tmp2/EXP_B3/smoke  --steps 60000
  python experiments/exp_b3_check.py formal runs/tmp2/EXP_B3/formal --steps 1000000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

RUNS = {"smoke": ["ibrl-s0", "q2rl-s0"],
        "formal": [f"{a}-s{s}" for s in (0, 1, 2) for a in ("ibrl", "q2rl")]}


def finite(x) -> bool:
    return x is None or (isinstance(x, (int, float)) and math.isfinite(x))


def check_run(d: Path, steps: int, eval_every: int = 20_000) -> dict:
    c: dict = {}
    run_p, met_p = d / "run.json", d / "metrics.jsonl"
    if not run_p.exists():
        return {"exists": False}
    run = json.loads(run_p.read_text())
    rows = [json.loads(x) for x in met_p.read_text().splitlines() if x.strip()] if met_p.exists() else []
    c["completed"] = run.get("status") == "completed" and (d / "final_eval.json").exists()
    c["reached_steps"] = bool(rows) and rows[-1]["train_env_steps"] >= steps
    got = {r["train_env_steps"] // eval_every for r in rows}
    c["evals_every_20k"] = all(k in got for k in range(1, steps // eval_every + 1))
    c["init_eval"] = bool(rows) and rows[0].get("phase") in ("init", "after_qest")
    c["all_finite"] = all(finite(v) for r in rows for v in r.values() if not isinstance(v, str)) and all(
        finite(v) for v in run.get("final_eval", {}).values())
    c["sps_measured"] = any(r.get("perf/sps") for r in rows)
    bc = [r.get("exec/bc_frac") for r in rows if r.get("exec/bc_frac") is not None]
    info = {"exec_bc_frac": bc, "deployed": [r.get("eval_deployed/success") for r in rows],
            "student": [r.get("eval_student/success") for r in rows],
            "sps": [r.get("perf/sps") for r in rows if r.get("perf/sps")],
            "gpu_mem_gb": max([r.get("perf/gpu_mem_gb") or 0 for r in rows] or [0])}
    if run.get("arm") == "q2rl":
        q = run.get("qest_log") or []
        ro = run.get("qest_rollouts") or {}
        c["qest_logged"] = len(q) >= 2
        c["qest_critic_loss_down"] = len(q) >= 2 and q[-1]["critic_loss"] < q[0]["critic_loss"]
        c["qest_value_loss_down"] = len(q) >= 2 and q[-1]["value_loss"] < q[0]["value_loss"]
        c["qest_actor_nll_down"] = len(q) >= 2 and q[-1]["actor_nll"] < q[0]["actor_nll"]
        c["q_hat_bc_terms_finite"] = all(finite(ro.get(k)) for k in ("mc_mean", "logp_mean", "ent_mean"))
        c["gate_scores_finite"] = all(finite(r.get("gate/q_rl")) and finite(r.get("gate/q_bc")) for r in rows)
        info.update({"rollouts": ro, "qest_first": q[0] if q else None, "qest_last": q[-1] if q else None})
    # report only (not a gate): BC share strictly inside (0, 1) over the run
    info["bc_frac_inside_0_1"] = bool(bc) and 0.0 < sum(bc) / len(bc) < 1.0
    return {"checks": c, "pass": all(c.values()), "info": info}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("smoke", "formal"))
    ap.add_argument("dir")
    ap.add_argument("--steps", type=int, required=True)
    args = ap.parse_args()
    root = Path(args.dir)
    res = {name: check_run(root / name, args.steps) for name in RUNS[args.kind]}
    out = {"kind": args.kind, "steps": args.steps, "runs": res,
           "all_pass": all(r.get("pass", False) for r in res.values())}
    (root / f"{args.kind}_check.json").write_text(json.dumps(out, indent=2))
    for name, r in res.items():
        bad = [k for k, v in r.get("checks", {"exists": False}).items() if not v]
        print(f"{name}: {'PASS' if r.get('pass') else 'FAIL ' + ','.join(bad)}")
    sys.exit(0 if out["all_pass"] else 1)


if __name__ == "__main__":
    main()
