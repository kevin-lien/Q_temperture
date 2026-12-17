"""Render actual ManiSkill robot scenes for the recorded exp6 n150 comparison.

CPU physics and software Vulkan only. Replay recorded actions and verify the
recorded XYZ paths before using any rendered frame in the comparison.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp6_trajectory_video import same_start, successful_records, trace_label_index, write_json

COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
          (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
          (188, 189, 34), (23, 190, 207)]


def require_cpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError('Actual-scene rendering requires CUDA_VISIBLE_DEVICES=""')
    if os.environ.get("VK_ICD_FILENAMES") != "/usr/share/vulkan/icd.d/lvp_icd.json":
        raise ValueError("Use the CPU lavapipe Vulkan ICD")


def make_env(width, height):
    require_cpu()
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import torch
    from mani_skill.utils.sapien_utils import look_at

    torch.set_num_threads(1)
    env = gym.make("StackCube-v1", num_envs=1, obs_mode="state",
                   control_mode="pd_ee_delta_pos", reward_mode="sparse",
                   sim_backend="cpu", render_backend="cpu", render_mode="rgb_array",
                   max_episode_steps=50, human_render_camera_configs={
                       "width": width, "height": height, "shader_pack": "minimal",
                       "pose": look_at([.55, .70, .65], [-.20, .04, .14]), "fov": 1.0,
                   })
    # Same tensor delta IK as the validated collection, on CPU tensors only.
    kin = env.unwrapped.agent.controller.controllers["arm"].kinematics
    assert kin.device.type == "cpu"
    kin._setup_gpu()
    return env


def camera_rgb(base):
    frame = base.render_rgb_array()
    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().numpy()
    if frame.ndim == 4:
        frame = frame[0]
    if frame.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB, got {frame.dtype}")
    return frame[:, :, :3].copy()


def camera_matrices(base):
    camera = base._human_render_cameras["render_camera"].camera
    return {"intrinsic": camera.get_intrinsic_matrix()[0].cpu().numpy().tolist(),
            "extrinsic": camera.get_extrinsic_matrix()[0].cpu().numpy().tolist()}


def project_points(xyz, intrinsic, extrinsic):
    """OpenCV camera projection, with explicit rejection of points behind camera."""
    xyz = np.asarray(xyz)
    homogeneous = np.c_[xyz, np.ones(len(xyz))]
    camera = homogeneous @ np.asarray(extrinsic)[:3, :4].T
    image = camera @ np.asarray(intrinsic).T
    valid = np.isfinite(image).all(axis=1) & (camera[:, 2] > 1e-6)
    pixels = np.full((len(xyz), 2), np.nan)
    pixels[valid] = image[valid, :2] / image[valid, 2:3]
    return pixels, valid


def smoke(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(args.width, args.height)
    try:
        env.reset(seed=10003)
        frame = camera_rgb(env.unwrapped)
        Image.fromarray(frame).save(out / "robot_scene_smoke.png")
        write_json(out / "camera.json", camera_matrices(env.unwrapped))
        print(f"Rendered actual scene: shape={frame.shape}, std={frame.std():.2f}", flush=True)
        assert frame.std() > 10
    finally:
        env.close()


def record(args):
    """Replay original actions; cache real rendered RGB only after trajectory checks."""
    import torch

    raw, out = Path(args.data_dir).resolve(), Path(args.out_dir).resolve()
    source = json.loads((raw / "manifest.json").read_text())
    if source.get("sim_backend") != "cpu" or source.get("ik_backend") != "tensor":
        raise ValueError("This renderer must replay the collected CPU tensor-IK trajectories")
    data = np.load(raw / "trajectories.npz", allow_pickle=False)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "scene_manifest.json").exists():
        raise FileExistsError("Choose a fresh scene-cache output directory")
    manifest = {"status": "recording", "source_data_dir": str(raw), "width": args.width,
                "height": args.height, "env_seed": source["env_seed"], "panels": [],
                "sim_backend": "cpu", "render_backend": "software Vulkan lavapipe",
                "ik_backend": "tensor on CPU", "trajectory_tolerance_m": 2e-5}
    env = make_env(args.width, args.height)
    base = env.unwrapped
    reused = {}
    try:
        for panel in source["panels"]:
            rendered = {"label": panel["label"], "source_attempt_count": len(panel["attempts"]),
                        "records": []}
            manifest["panels"].append(rendered)
            selected = successful_records(panel)
            if args.max_traces:
                selected = selected[:args.max_traces]
            for record in selected:
                key = record["array_key"]
                trajectory, actions = data[key], data[key + "_actions"]
                digest = hashlib.sha256(actions.tobytes() + trajectory.tobytes()).hexdigest()
                if digest in reused:
                    entry = dict(reused[digest], array_key=key, attempt=record["attempt"],
                                 trace_number=record["trace_number"], reused_identical_replay=True)
                    rendered["records"].append(entry)
                    write_json(out / "scene_manifest.json", manifest)
                    print(f"{panel['label']} trace {record['trace_number']}: identical replay cache", flush=True)
                    continue
                obs, _ = env.reset(seed=source["env_seed"])
                same_start(np.asarray(source["initial_observation"]), obs.cpu().numpy())
                if "camera" not in manifest:
                    manifest["camera"] = camera_matrices(base)

                def xyz():
                    return np.stack([p.cpu().numpy()[0] for p in
                                     (base.agent.tcp.pose.p, base.cubeA.pose.p, base.cubeB.pose.p)])

                actual = [xyz()]
                frames = [camera_rgb(base)]
                flags = [bool(base.evaluate()["success"].item())]
                for step, action in enumerate(actions, 1):
                    _, _, _, _, info = env.step(torch.from_numpy(action[None].copy()))
                    actual.append(xyz())
                    flags.append(bool(info["success"].item()))
                    error = float(np.max(np.abs(actual[-1] - trajectory[step])))
                    if error > 2e-5:
                        raise RuntimeError(f"Replay diverged: {key} step {step}, max XYZ error {error:g} m")
                    frames.append(camera_rgb(base))
                if not flags[-1]:
                    raise RuntimeError(f"Replay no longer succeeds at end: {key}")
                error = float(np.max(np.abs(np.asarray(actual) - trajectory)))
                path = out / f"{key}_rgb.npz"
                np.savez_compressed(path, rgb=np.asarray(frames, dtype=np.uint8))
                entry = {"array_key": key, "attempt": record["attempt"],
                         "trace_number": record["trace_number"], "frames_file": path.name,
                         "success_flags": flags, "first_success_step": next(i for i, v in enumerate(flags) if v),
                         "max_xyz_error_m": error, "reused_identical_replay": False}
                reused[digest] = entry
                rendered["records"].append(entry)
                write_json(out / "scene_manifest.json", manifest)
                print(f"{panel['label']} trace {record['trace_number']}: success from step "
                      f"{entry['first_success_step']}, replay error={error:.3g} m", flush=True)
        manifest["status"] = "smoke_complete" if args.max_traces else "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(out / "scene_manifest.json", manifest)
        env.close()


@lru_cache(maxsize=16)
def font(size, bold=False):
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{filename}", size)


def draw_projected_path(draw, points, valid, color, dashed=False, width=3):
    for i in range(1, len(points)):
        if not (valid[i - 1] and valid[i]) or (dashed and i % 4 >= 2):
            continue
        segment = [tuple(points[i - 1]), tuple(points[i])]
        draw.line(segment, fill=(255, 255, 255, 210), width=width + 2)
        draw.line(segment, fill=color, width=width)


def overlay_scene(rgb, paths, intrinsic, extrinsic, target=10):
    """Project persistent TCP/cube traces onto an actual rendered camera frame."""
    image = Image.fromarray(rgb).convert("RGBA")
    layer = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(layer)
    for k, trajectory in enumerate(paths):
        color = COLORS[k % len(COLORS)]
        tcp, valid = project_points(trajectory[:, 0], intrinsic, extrinsic)
        cube, cube_valid = project_points(trajectory[:, 1], intrinsic, extrinsic)
        draw_projected_path(draw, tcp, valid, color + (230,), width=3)
        draw_projected_path(draw, cube, cube_valid, color + (160,), dashed=True, width=1)
        if valid.any():
            finite = np.where(valid)[0]
            idx = trace_label_index(tcp[valid], k + 1, target)
            x, y = tcp[finite[idx]]
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=(255, 255, 255, 240),
                         outline=color + (255,), width=2)
            draw.text((x, y), str(k + 1), font=font(14, True), fill=color + (255,), anchor="mm")
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def compose(args):
    import imageio.v2 as imageio
    import imageio_ffmpeg
    import subprocess

    cache, out = Path(args.data_dir).resolve(), Path(args.out_dir).resolve()
    scene = json.loads((cache / "scene_manifest.json").read_text())
    if scene["status"] not in ("complete", "smoke_complete") or len(scene["panels"]) != 2:
        raise ValueError("Need a completed teacher/student scene replay")
    source = Path(scene["source_data_dir"])
    original = json.loads((source / "manifest.json").read_text())
    data = np.load(source / "trajectories.npz", allow_pickle=False)
    out.mkdir(parents=True, exist_ok=True)
    camera = scene["camera"]
    width, height = scene["width"], scene["height"]
    total_traces = max(len(p["records"]) for p in scene["panels"])
    header, panel_header, footer = 72, 96, 92
    shape = (width * 2, header + panel_header + height + footer)
    rgb_cache = {}
    for panel in scene["panels"]:
        for record in panel["records"]:
            key = record["frames_file"]
            if key not in rgb_cache:
                with np.load(cache / key) as clip:
                    rgb_cache[key] = clip["rgb"]

    def composite(frame_index):
        trace, step = divmod(frame_index, 51)
        final = trace >= total_traces
        if final:
            trace, step = total_traces - 1, 50
        canvas = Image.new("RGB", shape, "#101820")
        draw = ImageDraw.Draw(canvas)
        draw.text((22, 12), "exp6 n150 | BC teacher and soft LQBC student at 3M", font=font(25, True), fill="white")
        draw.text((22, 45), f"Same start and target | reset seed {scene['env_seed']} | "
                  "CPU physics and software rendering | Teacher deterministic; student SAC sampling",
                  font=font(15), fill="#d4dce4")
        for col, panel in enumerate(scene["panels"]):
            x = width * col
            records = panel["records"]
            current = min(trace, len(records) - 1)
            current_step = step if trace < len(records) else 50
            record = records[current]
            completed = current + int(current_step == 50)
            attempts = panel["source_attempt_count"] if final else record["attempt"]
            title = "BC teacher (n150)" if col == 0 else "soft LQBC student (3,000,064 steps)"
            draw.text((x + 18, header + 8), title, font=font(23, True), fill="white")
            draw.text((x + 18, header + 39), f"Attempts: {attempts}   Successes: {completed}/{total_traces}   "
                      f"Trace: {current + 1}", font=font(20, True), fill="#f5d46c")
            live = record["success_flags"][current_step]
            first = record["first_success_step"]
            text = f"Step {current_step:02d}/50 | Task success: {'YES' if live else 'NO'}"
            if current_step >= first:
                text += f" | first at {first}"
            draw.text((x + 18, header + 69), text, font=font(17), fill="#73e4a2" if live else "#d4dce4")
            paths = [data[r["array_key"]] for r in records[:current]]
            paths.append(data[record["array_key"]][:current_step + 1])
            rgb = rgb_cache[record["frames_file"]][current_step]
            overlay = overlay_scene(rgb, paths, camera["intrinsic"], camera["extrinsic"], total_traces)
            canvas.paste(Image.fromarray(overlay), (x, header + panel_header))
            y = header + panel_header + height
            for k in range(total_traces):
                bx = x + 28 + k * (width - 56) / max(1, total_traces - 1)
                color = COLORS[k % 10] if k <= current else (70, 78, 86)
                draw.ellipse((bx - 12, y + 9, bx + 12, y + 33), fill=color)
                draw.text((bx, y + 21), str(k + 1), font=font(14, True), fill="white", anchor="mm")
        y = header + panel_header + height
        draw.text((18, y + 43), "Solid = gripper TCP   Dashed = red cube   Numbered paths persist after each successful rollout.",
                  font=font(16), fill="white")
        draw.text((18, y + 67), "Simulation continues after task success. 3M view complete; earlier learning-phase comparison NOT FINISHED.",
                  font=font(14), fill="#bdc9d3")
        return np.asarray(canvas)

    mp4 = out / "exp6_n150_3m_robot_side_by_side.mp4"
    frame_count = total_traces * 51 + args.fps * 2
    first = composite(0)
    Image.fromarray(first).save(out / "fig_robot_first_frame.png")
    Image.fromarray(composite(frame_count - 1)).save(out / "fig_robot_final_traces.png")
    with imageio.get_writer(mp4, fps=args.fps, codec="libx264", quality=8,
                            macro_block_size=1, ffmpeg_params=["-threads", "2"]) as video:
        for frame in range(frame_count):
            video.append_data(composite(frame))
    print(mp4, flush=True)
    if not args.no_gif:
        gif = out / "exp6_n150_3m_robot_side_by_side.gif"
        # Encode from the actual completed MP4 to avoid rerendering 3D scenes.
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-threads", "2", "-i", str(mp4),
                        "-filter_complex_threads", "2", "-filter_complex",
                        "fps=10,scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
                        "-loop", "0", str(gif)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print(gif, flush=True)
    write_json(out / "robot_results.json", {"status": "complete", "scene_cache": str(cache),
               "source_data": str(source), "frames": frame_count, "fps": args.fps,
               "seconds": frame_count / args.fps, "size": list(shape),
               "panels": [{"label": p["label"], "successes": len(p["records"]),
                           "attempts": p["source_attempt_count"],
                           "first_success_steps": [r["first_success_step"] for r in p["records"]]}
                          for p in scene["panels"]],
               "note": "Actual CPU-rendered robot and environment, verified action replay; traces are projected overlays."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "record", "compose"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--max-traces", type=int, default=0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args(argv)
    if args.width <= 0 or args.height <= 0 or args.fps <= 0 or args.max_traces < 0:
        parser.error("Dimensions/fps must be positive, max-traces nonnegative")
    if args.command != "smoke" and not args.data_dir:
        parser.error("record and compose require --data-dir")
    {"smoke": smoke, "record": record, "compose": compose}[args.command](args)


if __name__ == "__main__":
    main()
