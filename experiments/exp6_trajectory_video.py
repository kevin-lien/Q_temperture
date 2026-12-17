"""Matched-state exp6 trajectory collection and CPU-only trace animation.

The teacher is deterministic; student sampling uses the checkpoint's learned
Gaussian (no extra noise). Render reads recorded XYZ data and never creates an env.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def parse_students(values):
    result = []
    for value in values:
        label, sep, path = value.partition("=")
        if not sep or not label.strip() or not path:
            raise ValueError("Each --student must be LABEL=/path/to/actor.pt")
        if label == "Teacher n150" or label in [x[0] for x in result]:
            raise ValueError(f"Duplicate/reserved panel label: {label}")
        p = Path(path).resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        result.append((label, p))
    return result


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collection_backend(device):
    if device == "cpu":
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError('CPU collection requires CUDA_VISIBLE_DEVICES=""')
        return "cpu"
    if device != "cuda:0":
        raise ValueError("Use cpu with GPUs hidden, or cuda:0 through GPU-1 launcher isolation")
    return "gpu"


def same_start(reference, observed, atol=1e-6):
    if reference.shape != observed.shape or not np.allclose(reference, observed, atol=atol, rtol=0):
        raise RuntimeError("Environment reset did not reproduce the matched initial state")


def successful_records(panel):
    return [r for r in panel["attempts"] if r["success_at_end"]]


def path_statistics(paths, teacher_path):
    """Descriptive distances over success-conditioned paths, in meters.

    Equal simulator time indices are compared; these are not time-warped paths.
    No training-seed inference is possible from this one-checkpoint visualization.
    """
    if len(paths) == 0:
        return {"successful_rollouts": 0, "teacher_distance_mean_m": None,
                "teacher_distance_sd_m": None, "pairwise_distance_mean_m": None}
    paths = np.asarray(paths)
    distance = np.linalg.norm(paths - teacher_path, axis=-1).mean(axis=-1)
    pairs = [float(np.linalg.norm(a - b, axis=-1).mean())
             for i, a in enumerate(paths) for b in paths[i + 1:]]
    return {"successful_rollouts": len(paths),
            "teacher_distance_mean_m": float(distance.mean()),
            "teacher_distance_sd_m": float(distance.std(ddof=1)) if len(distance) > 1 else None,
            "pairwise_distance_mean_m": float(np.mean(pairs)) if pairs else None}


def collect(args):
    backend = collection_backend(args.device)
    # All imports that can touch the simulator are confined to this command.
    import gymnasium as gym
    import torch
    import mani_skill.envs  # noqa: F401
    from experiments.exp6_sac_lqbc import TanhGaussianActor
    from experiments.maniskill_core import FrozenTeacher

    students = parse_students(args.student)
    for path in [Path(args.teacher), *[p for _, p in students]]:
        if not path.is_file():
            raise FileNotFoundError(path)
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"Refusing to overwrite {out / 'manifest.json'}; choose a fresh --out-dir")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    teacher = FrozenTeacher(args.teacher, device)
    policies = [("Teacher n150", teacher.actor, Path(args.teacher), "deterministic", teacher.meta)]
    for label, path in students:
        payload = torch.load(path, map_location=device, weights_only=False)
        if payload.get("kind") != "sac_tanh_gaussian":
            raise ValueError(f"Expected exp6 SAC actor: {path}")
        meta = payload.get("meta", {})
        if meta.get("arm") != "soft_lqbc" or meta.get("teacher_tag") != "n150":
            raise ValueError(f"Expected n150 soft_lqbc checkpoint: {path}")
        actor = TanhGaussianActor(payload["obs_dim"], payload["act_dim"],
                                  hidden_dims=payload["hidden_dims"],
                                  action_high=payload.get("action_high", 1.0),
                                  log_std_max=meta.get("log_std_max", -1.6)).to(device)
        actor.load_state_dict(payload["actor_state_dict"])
        actor.eval()
        policies.append((label, actor, path, args.student_mode, meta))

    env = gym.make("StackCube-v1", num_envs=1, obs_mode="state",
                   control_mode="pd_ee_delta_pos", reward_mode="sparse",
                   sim_backend=backend, render_backend="cpu", max_episode_steps=50)
    base = env.unwrapped
    if backend == "cpu" and args.cpu_ik == "tensor":
        # Native CPU control uses full-pose Pinocchio IK, whereas training's
        # pd_ee_delta_pos uses a position-only tensor Jacobian pseudoinverse.
        # Despite its upstream method name, this setup follows kin.device and
        # builds every tensor/chain on CPU. It never selects a CUDA device.
        kin = base.agent.controller.controllers["arm"].kinematics
        if kin.device.type != "cpu":
            raise RuntimeError("CPU tensor IK must remain on CPU")
        kin._setup_gpu()

    def xyz():
        return np.stack([p.detach().cpu().numpy()[0] for p in
                         (base.agent.tcp.pose.p, base.cubeA.pose.p, base.cubeB.pose.p)])

    @torch.no_grad()
    def rollout(actor, mode, reset_seed, action_seed, reference=None):
        obs, _ = env.reset(seed=reset_seed)
        start_obs = obs.detach().cpu().numpy().copy()
        if reference is not None:
            same_start(reference, start_obs)
        torch.manual_seed(action_seed)
        coords = [xyz()]
        actions = []
        success_once = False
        success_end = False
        for _ in range(50):
            action = actor.sample(obs)[0] if mode == "sample" else actor(obs)
            if not torch.isfinite(action).all():
                raise FloatingPointError("Non-finite action")
            action = action.clamp(-actor.action_high, actor.action_high)
            actions.append(action.detach().cpu().numpy()[0])
            obs, _, _, _, info = env.step(action)
            success_end = bool(info["success"].item())
            success_once |= success_end
            coords.append(xyz())
        trajectory = np.asarray(coords)
        if not np.isfinite(trajectory).all():
            raise FloatingPointError("Non-finite trajectory")
        return start_obs, trajectory, np.asarray(actions), success_end, success_once

    manifest = {"created_at_taipei": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
                "status": "collecting", "env_id": "StackCube-v1", "horizon": 50,
                "control_frequency_hz": 20, "success_definition": "success at step 50 (not success once)",
                "requested_successes": args.successes, "max_attempts": args.max_attempts,
                "student_mode": args.student_mode, "action_seed_base": args.action_seed,
                "sim_backend": backend, "policy_device": args.device,
                "ik_backend": args.cpu_ik if backend == "cpu" else "tensor",
                "teacher_seed_search": [], "panels": [],
                "notes": ["Same seeded full initial state, checked observation equality on every reset.",
                          "Same stacking target; successful final positions may differ within task tolerance.",
                          "Teacher is deterministic: repeated traces are repeats, not independent samples.",
                          "Only successful traces drawn; every failed attempt remains in the manifest.",
                          "This is a teacher-success-conditioned initial state and success-conditioned paths.",
                          "XYZ traces show simulated gripper/cube motion; these are not camera recordings."]}
    arrays = {}
    write_json(out / "manifest.json", manifest)
    try:
        # The first teacher-successful seed is chosen BEFORE looking at students.
        for seed in range(args.env_seed, args.env_seed + args.seed_search_limit):
            ref, trajectory, probe_actions, success, once = rollout(teacher.actor, "deterministic", seed, args.action_seed)
            probe_key = f"teacher_probe_{seed}"
            arrays[probe_key] = trajectory
            arrays[probe_key + "_actions"] = probe_actions
            manifest["teacher_seed_search"].append({"env_seed": seed, "success_at_end": success,
                                                   "success_once": once, "array_key": probe_key,
                                                   "initial_observation": ref.tolist()})
            write_json(out / "manifest.json", manifest)
            if success:
                break
        else:
            raise RuntimeError("No teacher-successful state found within --seed-search-limit")
        manifest.update(env_seed=seed, initial_observation=ref.tolist(),
                        initial_xyz=trajectory[0].tolist(),
                        target_cubeA_xyz=(trajectory[0, 2] + [0, 0, 0.04]).tolist())
        for panel_idx, (label, actor, checkpoint, mode, meta) in enumerate(policies):
            panel = {"label": label, "checkpoint": str(checkpoint.resolve()),
                     "checkpoint_sha256": fingerprint(checkpoint), "checkpoint_meta": meta,
                     "mode": mode, "attempts": [], "status": "collecting"}
            manifest["panels"].append(panel)
            successes = 0
            for attempt in range(1, args.max_attempts + 1):
                action_seed = args.action_seed + attempt  # matched across student phases
                _, trajectory, actions, success, once = rollout(actor, mode, seed, action_seed, ref)
                same_start(np.asarray(manifest["initial_xyz"]), trajectory[0])
                key = f"p{panel_idx}_a{attempt}"
                arrays[key] = trajectory
                arrays[key + "_actions"] = actions
                successes += int(success)
                panel["attempts"].append({"attempt": attempt, "action_seed": action_seed,
                                          "success_at_end": success, "success_once": once,
                                          "trace_number": successes if success else None, "array_key": key})
                write_json(out / "manifest.json", manifest)
                print(f"{label}: attempts={attempt}, successes={successes}/{args.successes}", flush=True)
                if successes >= args.successes:
                    break
                # A failed deterministic rollout repeats forever from this exact state.
                if mode == "deterministic" and not success:
                    panel["stop_reason"] = "Deterministic failure at the fixed initial state"
                    break
            panel["status"] = "complete" if successes == args.successes else "insufficient_successes"
            np.savez_compressed(out / "trajectories.npz", **arrays)
            write_json(out / "manifest.json", manifest)
        manifest["status"] = "complete" if all(p["status"] == "complete" for p in manifest["panels"]) else "incomplete"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        np.savez_compressed(out / "trajectories.npz", **arrays)
        write_json(out / "manifest.json", manifest)
        env.close()


def frame_state(records, frame, frames_per_trace, total_attempts):
    """Successful-only playback, preserving original attempt indices and final count."""
    completed, within = divmod(frame, frames_per_trace)
    if completed >= len(records):
        return len(records), None, total_attempts
    record = records[completed]
    return completed, within, record["attempt"]


def trace_label_index(projected_path, trace_number, total_traces):
    """Space numbers by projected arc length; terminal pauses must not pile up labels."""
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(projected_path, axis=0), axis=-1))]
    if lengths[-1] == 0:
        return 0
    return int(np.searchsorted(lengths, lengths[-1] * trace_number / (total_traces + 1)))


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, PillowWriter
    from matplotlib.patches import Rectangle

    raw = Path(args.data_dir).resolve()
    manifest = json.loads((raw / "manifest.json").read_text())
    arrays = np.load(raw / "trajectories.npz", allow_pickle=False)
    panels = manifest["panels"]
    if not panels or "initial_xyz" not in manifest:
        raise ValueError("No collected panels to render")
    expected_phases = {1_000_000, 1_500_000, 2_000_000, 3_000_000}
    phases = {int(p["checkpoint_meta"].get("requested_env_steps",
                   round(p["checkpoint_meta"].get("train_env_steps", 0) / 1000) * 1000)) for p in panels[1:]}
    partial = manifest["status"] != "complete" or not expected_phases.issubset(phases)
    out = Path(args.out_dir).resolve()
    if partial and "partial" not in out.parts:
        out = out / "partial"
    out.mkdir(parents=True, exist_ok=True)
    n = len(panels)
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(2, n, figsize=(max(10, 4.1 * n), 8.3), squeeze=False)
    fig.subplots_adjust(left=.055, right=.98, top=.73, bottom=.17, hspace=.40, wspace=.30)
    headline = "exp6 n150 | matched-state successful trajectories"
    if partial:
        headline = "NOT FINISHED - " + headline
    fig.suptitle(headline, fontsize=17, fontweight="bold", y=.98)
    fig.text(.5, .93, f"Fixed reset seed {manifest['env_seed']} | 50 steps (2.5 s) | "
             f"Teacher: deterministic | Student: {manifest['student_mode']} | "
             f"Physics: {manifest.get('sim_backend', 'unspecified')}", ha="center", fontsize=10)
    fig.text(.5, .89, "Solid: gripper TCP   Dashed: red cube   Circle: initial TCP   "
             "Red square: cube start   Green star: stacking target", ha="center", fontsize=10)
    fig.text(.5, .055, "Success at step 50 only. Failed attempts counted, paths omitted. "
             "Shared target; endpoints vary within task tolerance.", ha="center", fontsize=10)
    fig.text(.5, .025, f"Teacher seed-selection probes: {len(manifest['teacher_seed_search'])}. "
             "Repeated deterministic teacher traces overlap. One training seed; descriptive visualization.",
             ha="center", fontsize=10)
    start = np.asarray(manifest["initial_xyz"])
    goal = np.asarray(manifest["target_cubeA_xyz"])
    records = [successful_records(p) for p in panels]
    all_paths = [start]
    all_paths += [arrays[r["array_key"]].reshape(-1, 3) for rr in records for r in rr]
    bounds = np.concatenate(all_paths + [goal[None]])
    lower, upper = bounds.min(axis=0) - .045, bounds.max(axis=0) + .045
    objects = []
    for col, panel in enumerate(panels):
        lines, texts = [], []
        box = axes[0, col].get_position()
        center = (box.x0 + box.x1) / 2
        counter = fig.text(center, .82, "", ha="center", fontsize=11, fontweight="bold")
        for row, dims in enumerate(((0, 1), (0, 2))):
            ax = axes[row, col]
            ax.set_xlim(lower[0], upper[0])
            ax.set_ylim(lower[dims[1]], upper[dims[1]])
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=.20)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)" if row == 0 else "z (m)")
            if row == 0:
                steps = panel["checkpoint_meta"].get("train_env_steps")
                subtitle = f"actual {steps:,} steps" if steps else "frozen BC teacher"
                ax.set_title(f"{panel['label']}\n{subtitle}", fontsize=12, pad=8)
            a, b = dims
            ax.scatter(start[0, a], start[0, b], marker="o", c="black", s=24, zorder=6)
            for idx, color in ((1, "#d9534f"), (2, "#64b583")):
                ax.add_patch(Rectangle((start[idx, a] - .02, start[idx, b] - .02),
                                       .04, .04, color=color, alpha=.22))
            ax.scatter(goal[a], goal[b], marker="*", c="#16834b", s=120, zorder=5)
            row_lines, row_texts = [], []
            for k in range(manifest["requested_successes"]):
                color = colors[k % 10]
                tcp, = ax.plot([], [], color=color, lw=1.6, alpha=.85)
                cube, = ax.plot([], [], color=color, lw=1, ls="--", alpha=.60)
                label = ax.text(0, 0, str(k + 1), color=color, fontsize=9, fontweight="bold",
                                bbox={"facecolor": "white", "alpha": .6, "edgecolor": "none", "pad": .3},
                                visible=False)
                row_lines.append((tcp, cube))
                row_texts.append(label)
            lines.append(row_lines)
            texts.append(row_texts)
        legend = fig.text(center, .105, "", ha="center", fontsize=9)
        objects.append((lines, texts, counter, legend))

    steps = manifest["horizon"] + 1
    total_frames = manifest["requested_successes"] * steps + args.fps * 2

    def update(frame):
        for col, panel in enumerate(panels):
            complete, within, attempts = frame_state(records[col], frame, steps, len(panel["attempts"]))
            lines, texts, counter, legend = objects[col]
            visible = complete + int(within is not None)
            done = complete >= len(records[col])
            counter.set_text(f"Attempts: {attempts} | Successes: {complete}/{manifest['requested_successes']}" +
                             ("\nCAP REACHED / STOPPED" if done and panel["status"] != "complete" else ""))
            legend.set_text("Trace " + ", ".join(str(i + 1) for i in range(visible)) if visible else "No successful traces")
            for row, dims in enumerate(((0, 1), (0, 2))):
                for k, (tcp, cube) in enumerate(lines[row]):
                    if k >= visible:
                        tcp.set_data([], [])
                        cube.set_data([], [])
                        texts[row][k].set_visible(False)
                        continue
                    stop = within + 1 if k == complete and within is not None else steps
                    full = arrays[records[col][k]["array_key"]]
                    trajectory = full[:stop]
                    a, b = dims
                    tcp.set_data(trajectory[:, 0, a], trajectory[:, 0, b])
                    cube.set_data(trajectory[:, 1, a], trajectory[:, 1, b])
                    idx = min(len(trajectory) - 1, trace_label_index(
                        full[:, 0][:, [a, b]], k + 1, manifest["requested_successes"]))
                    texts[row][k].set_position((trajectory[idx, 0, a], trajectory[idx, 0, b]))
                    texts[row][k].set_visible(True)

    teacher_records = records[0]
    stats = []
    if teacher_records:
        teacher_path = np.mean([arrays[r["array_key"]][:, 0] for r in teacher_records], axis=0, dtype=np.float64)
        for panel, rr in zip(panels, records):
            paths = [arrays[r["array_key"]][:, 0] for r in rr]
            stats.append({"label": panel["label"], "attempts": len(panel["attempts"]),
                          **path_statistics(paths, teacher_path)})
    write_json(out / "results.json", {"status": "NOT FINISHED" if partial else "complete",
               "data_dir": str(raw), "panels": stats,
               "metric_note": "Time-aligned TCP distances, successful rollouts only; SD across rollouts, not training seeds."})
    update(total_frames - 1)
    fig.savefig(out / "fig_exp6_n150_trajectories.png", dpi=150)
    for extension, writer in (("mp4", FFMpegWriter(fps=args.fps, bitrate=2500, extra_args=["-threads", "2"])),
                              ("gif", PillowWriter(fps=args.fps))):
        if extension not in args.formats:
            continue
        path = out / f"exp6_n150_trajectories.{extension}"
        with writer.saving(fig, str(path), dpi=args.dpi):
            for frame in range(total_frames):
                update(frame)
                writer.grab_frame()
        print(path, flush=True)
    plt.close(fig)
    print(out / "fig_exp6_n150_trajectories.png", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect", help="GPU work: run only with user authorization, through launcher")
    p.add_argument("--teacher", default=str(ROOT / "teachers/exp5_demo_count/stackcube_n150.pt"))
    p.add_argument("--student", action="append", required=True, help="LABEL=PATH (repeat in display order)")
    p.add_argument("--student-mode", choices=("sample", "deterministic"), default="sample")
    p.add_argument("--env-seed", type=int, default=10000)
    p.add_argument("--seed-search-limit", type=int, default=100)
    p.add_argument("--action-seed", type=int, default=20261217)
    p.add_argument("--successes", type=int, default=10)
    p.add_argument("--max-attempts", type=int, default=500)
    p.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    p.add_argument("--cpu-ik", choices=("tensor", "native"), default="tensor",
                   help="CPU tensor IK matches training's position-only delta IK; native uses full-pose Pinocchio")
    p.add_argument("--out-dir", required=True)
    p = sub.add_parser("render", help="CPU-only animation from collected data")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--dpi", type=int, default=85)
    p.add_argument("--formats", choices=("mp4", "gif"), nargs="*", default=["mp4"])
    args = parser.parse_args(argv)
    if args.command == "collect":
        if args.successes <= 0 or args.max_attempts < args.successes or args.seed_search_limit <= 0:
            parser.error("Need positive successes and seed-search-limit; max-attempts >= successes")
        collect(args)
    else:
        if args.fps <= 0 or args.dpi <= 0:
            parser.error("fps and dpi must be positive")
        render(args)


if __name__ == "__main__":
    main()
