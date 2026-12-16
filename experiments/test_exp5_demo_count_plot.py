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


def test_summary_across_n(tmp_path):
    from experiments import exp5_demo_count_summary as s

    def run(d, n_evals, peak, frac):
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"status": "completed", "max_env_steps": 50_000 * n_evals}))
        rows = [{"train_env_steps": 50_000 * (i + 1), "eval/success_rate": peak * (i + 1) / n_evals,
                 "exec/teacher_steps_total": frac * 50_000 * (i + 1)} for i in range(n_evals)]
        (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    root, tdir = tmp_path / "runs", tmp_path / "teachers"
    tdir.mkdir()
    for n, ib in ((25, 0.5), (100, 1.0)):
        (tdir / f"stackcube_n{n}.json").write_text(json.dumps({"success_at_end": n / 1000}))
        run(root / f"n{n}" / "s0-ibrl_soft", 20, ib, 0.5)
        run(root / f"n{n}" / "s0-e1", 20, 0.8, 0.2)
        run(root / f"n{n}" / "s0-td3", 20, 0.7, 0.0)

    out = tmp_path / "out"
    s.main(["--root", str(root), "--ns", "25,100", "--seeds", "0", "--out", str(out), "--teachers-dir", str(tdir)])
    data = json.loads((out / "summary.json").read_text())
    e1_25 = data["25"]["arms"]["e1"]
    assert abs(e1_25["delta_vs_ibrl"] - (0.8 - 0.5) * 10.5 / 20) < 1e-9  # Avg = peak * mean(i/20)
    assert data["100"]["arms"]["ibrl_soft"]["reached_0.9"] == 1 and data["25"]["arms"]["ibrl_soft"]["reached_0.9"] == 0
    assert data["25"]["teacher_sr"] == 0.025 and data["100"]["arms"]["td3"]["teacher_steps"] == 0
    assert (out / "fig_demo_count.png").stat().st_size > 10_000
    md = (out / "summary.md").read_text()
    assert "NOT FINISHED" in md and "| 25 | 0.025 | E1 (ours)" in md
