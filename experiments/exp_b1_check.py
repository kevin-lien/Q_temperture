"""Fail closed before promotion from smoke to formal."""
import json
import math
from pathlib import Path
import sys

ARMS = ("hard", "shadow", "dual")
GPU = "GPU-c8a07b96-f3f6-7cf0-a329-3ec69caa4a7e"


def check(root, seed, arm, steps):
    path = Path(root) / f"s{seed}-{arm}"
    run = json.loads((path / "run.json").read_text())
    rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    final = run["final_eval"]
    assert run["status"] == "completed" and run["gpu_uuid"] == GPU
    assert run["arm"] == arm and run["seed"] == seed and run["demo_rows"] == 9897
    assert run["reward_mode"] == "sparse" and run["env_id"] == "StackCube-v1"
    assert steps <= run["train_env_steps"] < steps + 256 and len(rows) == steps // 50000
    assert final["eval/episodes"] == 512 and final["eval_seed"] == 50000 + 1000 * seed
    assert 0 <= final["eval/success_rate"] <= 1 and (path / "final_actor.pt").is_file()
    alpha, updates = 0., 0
    for i, r in enumerate(rows, 1):
        assert all(math.isfinite(x) for x in r.values())
        assert 50000*i <= r["train_env_steps"] < 50000*i + 256
        assert r["eval/episodes"] == 128 and 0 <= r["eval/success_rate"] <= 1
        assert 0 <= r["b1/probe"] <= 1
        for key in ("exec/teacher_fraction", "exec/boot_teacher_fraction"):
            assert 0.001 < r[key] < .999, (key, r[key])
        if arm != "hard":
            assert r["b1/updates"] > updates and r["b1/loss"] >= 0
            updates = r["b1/updates"]
            assert abs(r["b1/alpha"] - alpha) < 1e-5
            if arm == "dual":
                alpha = .8 * alpha + .2 * r["b1/probe"]
            assert abs(r["b1/next_alpha"] - alpha) < 1e-5
    return run, rows


if __name__ == "__main__":
    for name in ARMS:
        check(sys.argv[1], int(sys.argv[2]), name, int(sys.argv[3]))
        print(name, "PASS")
