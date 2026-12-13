"""CPU tests for the exp5 BC teachers (bc_teacher_common.py, bc_teacher.py, pick_bc_teacher.py, repro/teacher.py).

  CUDA_VISIBLE_DEVICES="" python experiments/test_bc_teacher.py      (no pytest needed, as test_fetchpush_ibrl.py)
  CUDA_VISIBLE_DEVICES="" python -m pytest -q experiments/test_bc_teacher.py   (also works)
The end-to-end Fetch test needs gymnasium-robotics + MuJoCo (SPReD python); it is skipped without them.
No ManiSkill import: StackCube compatibility is checked through the saved payload and state_dict keys.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np
import tempfile
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from experiments import bc_teacher_common as C  # noqa: E402
from repro.config import load_config  # noqa: E402
from repro.teacher import Teacher, layer_names  # noqa: E402

DEMOS = ROOT / "Demonstrations"


def test_snapshot_schedule_dense_early_then_every_10k():
    s = C.snapshot_steps(200_000)
    assert s[:20] == list(range(1_000, 20_001, 1_000))
    assert s[20:] == list(range(30_000, 200_001, 10_000))
    assert len(s) == 38 and s[-1] == 200_000
    assert C.snapshot_steps(30) == [30]


def test_policy_layout_matches_maniskill_actor():
    pol = C.make_policy(48, 4, C.IBRL_RECIPE)
    keys = [k for k in pol.state_dict() if k.endswith("weight")]
    # maniskill_core._build_mlp with dropout: Linear, ReLU, Dropout per hidden layer, then Linear.
    assert keys == ["net.0.weight", "net.3.weight", "net.6.weight", "net.9.weight"]
    assert [l.weight.shape for l in pol.linear_layers()] == [(1024, 48), (1024, 1024), (1024, 1024), (4, 1024)]
    pol.eval()
    x = torch.randn(5, 48)
    assert torch.equal(pol(x), pol(x)) and pol(x).abs().max() <= 1.0  # dropout off at eval, tanh bounded


def test_pt_payload_matches_frozen_teacher_format(tmp_path):
    pol = C.BCPolicy(6, 2, (16, 16, 16), dropout=0.5).eval()
    meta = {"kind": C.TEACHER_KIND, "bc_step": 7}
    p = C.save_maniskill_pt(tmp_path / "step0000007.pt", pol, meta)
    payload = torch.load(p, weights_only=False)
    # keys read by maniskill_core.FrozenTeacher
    assert {"obs_dim", "act_dim", "hidden_dims", "action_high", "dropout", "actor_state_dict", "meta"} <= set(payload)
    assert payload["hidden_dims"] == [16, 16, 16] and payload["dropout"] == 0.5
    assert json.loads(p.with_suffix(".json").read_text()) == meta
    x = torch.randn(3, 6)
    assert torch.allclose(C.load_policy_pt(p)(x), pol(x))


def test_fetch_demo_counts_and_success_rule():
    cfg = load_config(ROOT / "configs/fetchpush.yaml")
    push = C.load_fetch_episodes(DEMOS / C.TASKS["fetchpush"]["demos"], 50)
    slide = C.load_fetch_episodes(DEMOS / C.TASKS["fetchslide"]["demos"], 50)
    assert len(push) == len(slide) == 100
    assert sum(map(C.fetch_episode_success, push)) == 100
    assert sum(map(C.fetch_episode_success, slide)) == 53
    norm, states, goals, acts, kept = C.fetch_bc_data(slide, cfg)
    assert len(kept) == 53 and len(acts) == 53 * 50 and norm.obs.count == 53 * 50
    assert np.abs(acts).max() <= 1.0


def test_fetch_npz_loads_in_repro_teacher_and_matches_torch(tmp_path):
    cfg = load_config(ROOT / "configs/fetchslide.yaml")
    eps = C.load_fetch_episodes(DEMOS / C.TASKS["fetchslide"]["demos"], 50)
    norm, states, goals, acts, _ = C.fetch_bc_data(eps, cfg)
    pol = C.make_policy(28, 4, C.IBRL_RECIPE).eval()
    path = C.save_fetch_npz(tmp_path / "step0001000.npz", pol, norm, {"kind": C.TEACHER_KIND, "train_env_steps": 0})
    teacher = Teacher(path, cfg)
    assert len(teacher.layers) == 4
    got = teacher.actions(states[:20], goals[:20])
    with torch.no_grad():
        want = pol(torch.as_tensor(norm.transform(states[:20], goals[:20]), dtype=torch.float32)).numpy()
    np.testing.assert_allclose(got, want, atol=2e-5)


def test_old_three_layer_teachers_still_load():
    cfg = load_config(ROOT / "configs/fetchpush.yaml")
    with np.load(ROOT / "teachers/weak.npz") as data:
        assert layer_names(data) == ["l1", "l2", "l3"]
    t = Teacher(ROOT / "teachers/weak.npz", cfg)
    assert len(t.layers) == 3
    assert t.actions(np.zeros((2, 25)), np.zeros((2, 3))).shape == (2, 4)


def test_candidate_and_pick_rules():
    screen = {"a": 0.10, "b": 0.22, "c": 0.27, "d": 0.31, "e": 0.48, "f": 0.60}
    assert C.closest_candidates(screen, 0.25, 3) == ["c", "b", "d"]  # by distance
    assert C.closest_candidates(screen, 0.5, 2) == ["e", "f"]
    assert C.pick_confirmed({"b": 0.19, "c": 0.26, "d": 0.33}, 0.25, 0.05) == ("c", True)
    assert C.pick_confirmed({"e": 0.41, "f": 0.62}, 0.5, 0.05) == ("e", False)
    assert C.pick_confirmed({"x": 0.30}, 0.25, 0.05) == ("x", True)  # boundary is accepted
    assert C.pick_confirmed({}, 0.25, 0.05) == (None, False)
    assert C.target_tag(0.25) == "bc25" and C.target_tag(0.5) == "bc50"


def test_teacher_record_has_identical_keys():
    meta = C.snapshot_meta("fetchpush", 1000, 0.1, C.IBRL_RECIPE,
                           {"demo_file": "x", "demo_sha256": "y", "num_demos": 100, "num_demos_in_file": 100,
                            "num_transitions": 5000}, 28, 4, "demo_welford")
    ev = {"success_at_end": 0.25, "success_once": 0.4, "episodes": 512, "seed": 990000}
    rec = C.teacher_record(meta, 0.25, ev, {**ev, "episodes": 128, "seed": 900000}, "snap")
    assert tuple(rec) == C.TEACHER_JSON_KEYS
    assert rec["arch"]["hidden_dims"] == [1024, 1024, 1024] and rec["kind"] == "bc_ibrl"


def test_end_to_end_fetchslide_tiny(tmp_path):
    if not all(importlib.util.find_spec(m) for m in ("gymnasium_robotics", "mujoco")):
        print("SKIP test_end_to_end_fetchslide_tiny (no gymnasium_robotics / mujoco)")
        return
    from experiments import bc_teacher, pick_bc_teacher
    out = tmp_path / "run"
    bc_teacher.main(["--task", "fetchslide", "--out-dir", str(out), "--device", "cpu", "--steps", "40",
                     "--hidden", "32"])
    run = json.loads((out / "run.json").read_text())
    assert run["status"] == "completed" and run["num_demos"] == 53 and run["snapshot_steps"] == [40]
    assert len(list((out / "snapshots").glob("*.npz"))) == 1
    teachers = tmp_path / "teachers"
    pick_bc_teacher.main(["--task", "fetchslide", "--run-dir", str(out), "--screen-episodes", "2",
                          "--confirm-episodes", "3", "--workers", "1", "--candidates", "1",
                          "--tolerance", "1.0", "--teachers-dir", str(teachers)])
    picks = json.loads((out / "pick.json").read_text())
    assert set(picks) == {"bc25", "bc50"} and all(r["accepted"] for r in picks.values())
    rec = json.loads((teachers / "fetchslide_bc25.json").read_text())
    assert tuple(rec) == C.TEACHER_JSON_KEYS and rec["eval_episodes"] == 3 and rec["screen_episodes"] == 2
    assert rec["num_demos"] == 53 and rec["input_normalizer"] == "demo_welford"
    assert Teacher(teachers / "fetchslide_bc50.npz", load_config(ROOT / "configs/fetchslide.yaml")).layers


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            if "tmp_path" in inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory() as d:
                    fn(Path(d))
            else:
                fn()
            print("PASS", name)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL", name, repr(exc))
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
