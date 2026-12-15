"""exp_x1 step X4: automatic smoke checks (roadmap/exp_x1_progress_self_bc.md section 7). CPU only.

  every run      run.json completed with >= --max-steps; every logged number finite; final_eval.json with
                 --final-eval-episodes episodes
  self-BC arms   rows were added and the self-BC term is > 0 at the end
  x1_prog_sbc    mean sbc/accept_rate in [0.01, 0.60]
  x1_rand_sbc    every window: rows added == the progress count of the same rounds (matched)
  x1_succ_sbc    rows are added exactly in the windows that had a successful training episode
  speed          avg SPS of each self-BC arm >= 0.85 x ibrl_hard (runs share the GPU, so this is approximate)
Writes <root>/smoke_check.json; exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Dict, List

SBC_ARMS = ("x1_rand_sbc", "x1_prog_sbc", "x1_succ_sbc")
ALL_ARMS = ("ibrl_hard", "d_e1_hboot_nf", *SBC_ARMS)


def load_rows(path: Path) -> List[Dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def check_run(d: Path, arm: str, max_steps: int, final_eps: int) -> Dict:
    out: Dict[str, object] = {"dir": str(d)}
    fails: List[str] = []
    rj = d / "run.json"
    st = json.loads(rj.read_text()) if rj.exists() else {}
    if st.get("status") != "completed" or st.get("train_env_steps", 0) < max_steps:
        fails.append(f"run not completed (status={st.get('status')}, steps={st.get('train_env_steps')})")
    rows = load_rows(d / "metrics.jsonl")
    if not rows:
        fails.append("no metrics rows")
    bad = [(r.get("train_env_steps"), k) for r in rows for k, v in r.items()
           if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(v)]
    if bad:
        fails.append(f"non-finite values: {bad[:5]}")
    seed = int(d.name.split("-")[0][1:])
    if (st.get("arm") != arm or st.get("seed") != seed or st.get("demo_rows") != 9897
            or st.get("gpu_uuid") != "GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"
            or st.get("reward_mode") != "sparse" or st.get("env_id") != "StackCube-v1"
            or st.get("bootstrap") != "hard" or not (d / "final_actor.pt").is_file()
            or st.get("train_env_steps", 0) >= max_steps + 256):
        fails.append("configuration or checkpoint mismatch")
    if len(rows) != max_steps // 25000:
        fails.append("incomplete evaluations")
    for i, r in enumerate(rows, 1):
        step = r.get("train_env_steps", 0)
        if not (0 <= step-i*25000 < 256 and r.get("eval/episodes") == 128
                and r.get("perf/avg_sps",0) > 0 and all(0 <= r.get(k,-1) <= 1 for k in
                ("eval/success_rate", "exec/teacher_fraction", "exec/boot_teacher_fraction"))):
            fails.append(f"invalid eval {i}")
        if r.get("x1/critic_updates") != (step//256-39)*32+96 or r.get("x1/actor_updates",0)*2 != r.get("x1/critic_updates"):
            fails.append(f"invalid update budget {i}")
    final = {}
    if final_eps > 0:
        fe = d / "final_eval.json"
        final = json.loads(fe.read_text()) if fe.exists() else {}
        n = final.get("eval/episodes")
        if (not 0 <= final.get("eval/success_rate",-1) <= 1 or final != st.get("final_eval")
                or final.get("eval_seed") != 50000 + 100*seed):
            fails.append("invalid final evaluation")
        if n != final_eps:
            fails.append(f"final_eval.json episodes {n} != {final_eps}")
    out["avg_sps"] = rows[-1].get("perf/avg_sps") if rows else None
    out["final_eval_sr"] = final.get("eval/success_rate")
    if arm in SBC_ARMS and rows:
        total = rows[-1].get("sbc/rows_added_total", 0.0)
        out["rows_added_total"] = total
        if arm != "x1_succ_sbc" and not total > 0:
            fails.append("no self-BC rows added")
        if total >= 128 and not rows[-1].get("train/sbc_term", 0.0) > 0:
            fails.append("self-BC term is 0 at the end although rows exist")
        acc = [r["sbc/accept_rate"] for r in rows if "sbc/accept_rate" in r]
        out["mean_accept_rate"] = sum(acc) / len(acc) if acc else None
        out["teacher_src_frac_last"] = rows[-1].get("sbc/teacher_src_frac")
        out["from_failed_ep_frac_last"] = rows[-1].get("sbc/from_failed_ep_frac")
        if max_steps == 200000 and arm == "x1_prog_sbc" and not (acc and 0.01 <= out["mean_accept_rate"] <= 0.60):
            fails.append(f"mean accept rate {out['mean_accept_rate']} outside [0.01, 0.60]")
        if arm == "x1_rand_sbc":
            mism = [r["train_env_steps"] for r in rows if r.get("sbc/rows_added") != r.get("sbc/progress_rows")]
            if mism:
                fails.append(f"random rows != progress count at steps {mism[:5]}")
        if arm == "x1_succ_sbc":
            mism = [r["train_env_steps"] for r in rows
                    if (r.get("sbc/rows_added", 0) > 0) != (r.get("sbc/success_episodes", 0) > 0)]
            if mism:
                fails.append(f"success-only rows do not follow successful episodes at steps {mism[:5]}")
    out["fails"] = fails
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=200_000)
    ap.add_argument("--final-eval-episodes", type=int, default=512)
    args = ap.parse_args()
    root = Path(args.root)
    res = {arm: check_run(root / f"s{args.seed}-{arm}", arm, args.max_steps, args.final_eval_episodes) for arm in ALL_ARMS}
    base = res["ibrl_hard"].get("avg_sps")
    for arm in SBC_ARMS:
        sps = res[arm].get("avg_sps")
        if base and sps and sps < 0.85 * base:
            res[arm]["fails"].append(f"avg SPS {sps:.0f} < 0.85 x ibrl_hard {base:.0f}")
    passed = all(not r["fails"] for r in res.values())
    (root / "smoke_check.json").write_text(json.dumps({"all_pass": passed, "runs": res}, indent=2) + "\n")
    for arm, r in res.items():
        print(f"{'PASS' if not r['fails'] else 'FAIL'}  {arm:15s} sr={r.get('final_eval_sr')} sps={r.get('avg_sps')} "
              f"accept={r.get('mean_accept_rate')} rows={r.get('rows_added_total')}  {'; '.join(r['fails'])}")
    print("SMOKE CHECK", "PASSED" if passed else "FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
