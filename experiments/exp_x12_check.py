"""EXP_X1.2 validation, with the original X1 smoke thresholds."""
import json
import sys
from pathlib import Path
from exp_x1_smoke_check import check_run, load_rows

ARMS = ("none", "random_recovery", "peak", "recovery", "success")


def validate(root, seed, steps):
    checks = {}
    for arm in ARMS:
        d = root / f"s{seed}-{arm}"
        result = check_run(d, arm, steps, 512)
        checks[arm] = result
        rows = load_rows(d / "metrics.jsonl")
        if json.loads((d / "run.json").read_text())["self_bc"] != arm:
            result["fails"].append("wrong SBC mode")
        if not rows or arm == "none":
            continue
        rate = sum(r["sbc/accept_rate"] for r in rows)/len(rows)
        result["rate"] = rate
        if not rows[-1]["x1/sbc_updates"] or rows[-1]["train/sbc_term"] <= 0:
            result["fails"].append("missing SBC updates")
        if arm == "random_recovery" and any(r["sbc/rows_added"] != r["sbc/progress_rows"] for r in rows):
            result["fails"].append("unmatched")
        if arm == "success" and any(r["sbc/from_failed_ep_frac"] for r in rows if r["sbc/rows_added"]):
            result["fails"].append("failed episode in E")
        if steps == 200000:
            if arm == "recovery" and not .01 <= rate <= .60:
                result["fails"].append("D outside 1–60%")
            if result["avg_sps"] < .85 * checks["none"]["avg_sps"]:
                result["fails"].append("SPS below 85%")
    return checks


if __name__ == "__main__":
    root = Path(sys.argv[1])
    checks = validate(root, int(sys.argv[2]), int(sys.argv[3]))
    report = json.dumps(checks, indent=2)
    (root / f"check{sys.argv[2]}.json").write_text(report)
    print(report)
    sys.exit(int(any(c["fails"] for c in checks.values())))
