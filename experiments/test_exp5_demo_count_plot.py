"""CPU test for experiments/exp5_demo_count_plot.py with synthetic runs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp5_demo_count_plot as m  # noqa: E402


def _run(d: Path, status: str, n: int, frac: float):
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"status": status}))
    rows = [{"train_env_steps": 50_000 * (i + 1), "eval/success_rate": i / n, "exec/teacher_fraction": frac}
            for i in range(n)]
    rows.insert(1, {"train_env_steps": 60_000, "train/loss": 0.1})  # rows without eval are skipped
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_plot_completed_and_partial(tmp_path):
    root = tmp_path / "n100"
    _run(root / "s0-ibrl_soft", "completed", 6, 0.5)
    _run(root / "s0-e1", "completed", 6, 0.48)
    _run(root / "s0-lqbc", "running", 4, 0.0)

    data = m.collect(root, [0], partial=False)
    assert set(data) == {"ibrl_soft", "e1"}
    assert len(data["e1"][0]["sr"]) == 6

    out = tmp_path / "fig.png"
    m.main(["--root", str(root), "--n-demos", "100", "--teacher-success", "0.24", "--out", str(out), "--partial"])
    assert out.exists() and out.stat().st_size > 10_000
    data = m.collect(root, [0], partial=True)
    assert set(data) == {"ibrl_soft", "e1", "lqbc"}
