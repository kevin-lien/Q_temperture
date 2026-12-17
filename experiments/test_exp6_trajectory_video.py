"""CPU-only tests: no environment construction, CUDA, or real rollout collection."""
import argparse
import json

import numpy as np
import pytest

from experiments.exp6_trajectory_video import (
    collection_backend, frame_state, parse_students, path_statistics, render, same_start, successful_records,
    trace_label_index,
)


def test_cpu_collection_requires_gpu_isolation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert collection_backend("cpu") == "cpu"
    assert collection_backend("cuda:0") == "gpu"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError, match="CPU collection requires"):
        collection_backend("cpu")
    with pytest.raises(ValueError):
        collection_backend("cuda:1")


def test_trace_numbers_stay_distributed_despite_long_terminal_pause():
    moving = np.c_[np.linspace(0, 1, 20), np.zeros(20)]
    paused = np.r_[moving, np.repeat(moving[-1:], 100, axis=0)]
    indices = [trace_label_index(paused, k, 10) for k in range(1, 11)]
    assert len(set(indices)) == 10
    assert max(indices) < 20
    assert trace_label_index(np.zeros((51, 2)), 5, 10) == 0


def test_matched_start_rejects_changed_configuration():
    same_start(np.zeros((1, 48)), np.full((1, 48), 1e-7))
    with pytest.raises(RuntimeError, match="matched initial state"):
        same_start(np.zeros((1, 48)), np.full((1, 48), .01))
    with pytest.raises(RuntimeError):
        same_start(np.zeros((1, 48)), np.zeros((48,)))


def test_failed_attempts_count_without_becoming_traces():
    panel = {"attempts": [{"attempt": i, "success_at_end": i in (3, 7)} for i in range(1, 10)]}
    records = successful_records(panel)
    assert frame_state(records, 0, 51, 9) == (0, 0, 3)
    assert frame_state(records, 51, 51, 9) == (1, 0, 7)
    assert frame_state(records, 102, 51, 9) == (2, None, 9)
    assert frame_state([], 0, 51, 500) == (0, None, 500)


def test_teacher_overlap_and_known_spatial_diversity():
    reference = np.zeros((51, 3))
    repeat = path_statistics([reference] * 10, reference)
    assert repeat["teacher_distance_mean_m"] == 0
    assert repeat["pairwise_distance_mean_m"] == 0
    displaced = reference + [0, 0, 1]
    stats = path_statistics([reference, displaced], reference)
    assert stats["teacher_distance_mean_m"] == pytest.approx(.5)
    assert stats["teacher_distance_sd_m"] == pytest.approx(2 ** -.5)
    assert stats["pairwise_distance_mean_m"] == pytest.approx(1)
    assert path_statistics([], reference)["teacher_distance_mean_m"] is None
    assert path_statistics([reference], reference)["teacher_distance_sd_m"] is None


def test_student_inputs_cannot_silently_replace_a_phase(tmp_path):
    actor = tmp_path / "actor.pt"
    actor.touch()
    assert parse_students([f"1M={actor}"])[0][0] == "1M"
    with pytest.raises(ValueError, match="Duplicate"):
        parse_students([f"1M={actor}", f"1M={actor}"])
    with pytest.raises(FileNotFoundError):
        parse_students([f"2M={tmp_path / 'missing.pt'}"])


def test_render_smoke_creates_honest_partial_artifacts(tmp_path):
    # Deliberately synthetic data, used ONLY inside the test's temporary directory.
    import imageio.v2 as imageio
    raw = tmp_path / "raw"
    raw.mkdir()
    start = np.array([[0, 0, .25], [.05, .05, .02], [-.05, 0, .02]])
    trajectory = np.repeat(start[None], 51, axis=0)
    trajectory[:, 0, 0] = np.linspace(0, -.05, 51)
    panel = {"label": "Teacher n150", "checkpoint_meta": {}, "status": "complete",
             "attempts": [{"attempt": 1, "success_at_end": True, "array_key": "p0_a1"}]}
    manifest = {"status": "complete", "env_seed": 10000, "horizon": 50,
                "student_mode": "sample", "requested_successes": 1, "panels": [panel],
                "initial_xyz": start.tolist(), "target_cubeA_xyz": [-.05, 0, .06],
                "teacher_seed_search": [{"env_seed": 10000, "success_at_end": True}]}
    (raw / "manifest.json").write_text(json.dumps(manifest))
    np.savez_compressed(raw / "trajectories.npz", p0_a1=trajectory)
    render(argparse.Namespace(data_dir=str(raw), out_dir=str(tmp_path / "out"),
                              fps=2, dpi=25, formats=["mp4", "gif"]))
    out = tmp_path / "out/partial"
    assert (out / "fig_exp6_n150_trajectories.png").stat().st_size > 0
    stats = json.loads((out / "results.json").read_text())
    assert stats["status"] == "NOT FINISHED"
    assert stats["panels"][0]["attempts"] == 1
    with imageio.get_reader(out / "exp6_n150_trajectories.mp4") as reader:
        assert reader.count_frames() == 55
    with imageio.get_reader(out / "exp6_n150_trajectories.gif") as reader:
        assert reader.get_data(0).shape[-1] == 3


@pytest.mark.parametrize("capped", [False, True])
def test_five_phase_panels_only_complete_when_all_have_ten_successes(tmp_path, capped):
    raw = tmp_path / "raw"
    raw.mkdir()
    start = np.array([[0, -.15, .3], [.1, -.1, .02], [-.1, .1, .02]])
    panels, arrays = [], {}
    for index, step in enumerate((0, 1000000, 1500000, 2000000, 3000000)):
        records = []
        count = 0 if capped and index == 2 else 10
        for attempt in range(1, count + 1):
            key = f"p{index}_a{attempt}"
            trajectory = np.repeat(start[None], 51, axis=0)
            trajectory[:, 0, 0] = np.linspace(0, -.1, 51)
            trajectory[:, 0, 1] += np.sin(np.linspace(0, np.pi, 51)) * .01 * attempt
            arrays[key] = trajectory
            records.append({"attempt": attempt, "success_at_end": True, "array_key": key})
        if not count:
            records = [{"attempt": i, "success_at_end": False} for i in range(1, 501)]
        panels.append({"label": "Teacher n150" if not step else f"{step / 1e6:g}M",
                       "checkpoint_meta": {"requested_env_steps": step, "train_env_steps": step},
                       "status": "complete" if count else "insufficient_successes", "attempts": records})
    manifest = {"status": "incomplete" if capped else "complete", "panels": panels,
                "env_seed": 10000, "horizon": 50, "student_mode": "sample", "requested_successes": 10,
                "initial_xyz": start.tolist(), "target_cubeA_xyz": [-.1, .1, .06],
                "teacher_seed_search": [{"env_seed": 10000, "success_at_end": True}]}
    (raw / "manifest.json").write_text(json.dumps(manifest))
    np.savez_compressed(raw / "trajectories.npz", **arrays)
    render(argparse.Namespace(data_dir=str(raw), out_dir=str(tmp_path / "out"),
                              fps=20, dpi=60, formats=[]))
    out = tmp_path / "out" / "partial" if capped else tmp_path / "out"
    results = json.loads((out / "results.json").read_text())
    assert results["status"] == ("NOT FINISHED" if capped else "complete")
    assert len(results["panels"]) == 5
    if capped:
        assert results["panels"][2]["attempts"] == 500
        assert results["panels"][2]["successful_rollouts"] == 0
