"""S0 environment and S1 protocol checks; never imports training entry points."""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback


def command(args):
    return subprocess.check_output(args, text=True, timeout=30).strip()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_versions():
    names = [
        "mujoco", "gym", "gymnasium", "gymnasium-robotics", "torch", "numpy",
        "pandas", "Cython", "matplotlib", "wandb", "PyYAML", "imageio",
        "imageio-ffmpeg", "typing-extensions",
    ]
    return {name: importlib.metadata.version(name) for name in names}


def observation_check(obs, env, np):
    assert set(obs) == {"observation", "achieved_goal", "desired_goal"}
    for key, size in [("observation", 25), ("achieved_goal", 3), ("desired_goal", 3)]:
        assert obs[key].shape == (size,), (key, obs[key].shape)
        assert np.isfinite(obs[key]).all(), key
    assert env.observation_space.contains(obs)
    assert np.array_equal(obs["achieved_goal"], obs["observation"][3:6])


def cuda_check():
    import numpy as np
    import torch

    selected = os.environ["SPRED_GPU_UUID"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == selected
    assert torch.cuda.is_available(), "CUDA unavailable in this interpreter"
    assert torch.cuda.device_count() == 1, "Exactly one physical GPU must be visible"
    assert os.environ.get("SPRED_DEVICE") == "cuda:0"
    devices = command([
        "nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader",
    ]).splitlines()
    selected_row = next(row for row in devices if selected in row)
    assert selected_row.startswith("1,"), selected_row

    torch.manual_seed(0)
    model = torch.nn.Linear(16, 4).to("cuda:0")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    inputs = torch.randn(32, 16, device="cuda:0")
    before = model.weight.detach().clone()
    loss = model(inputs).square().mean()
    optimizer.zero_grad()
    loss.backward()
    assert all(torch.isfinite(p.grad).all().item() for p in model.parameters())
    optimizer.step()
    torch.cuda.synchronize()
    assert not torch.equal(before, model.weight)
    assert torch.isfinite(loss).item()
    products = (inputs @ inputs.T).cpu().numpy()
    assert np.isfinite(products).all()
    own_process = [row for row in command([
        "nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
        "--format=csv,noheader",
    ]).splitlines() if row.split(",")[0].strip() == str(os.getpid())]
    assert own_process and all(selected in row for row in own_process), own_process
    return {
        "status": "PASS", "visible_device_count": torch.cuda.device_count(),
        "physical_index": 1, "physical_uuid": selected,
        "physical_device": selected_row, "logical_device": "cuda:0",
        "name": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "optimizer_smoke_loss": loss.item(), "own_gpu_processes": own_process,
        "note": "Synthetic tensor/optimizer check; no RL training or replay updates.",
    }


def egl_identity():
    """Resolve EGL's selected DRM node to its PCI device when exposed by driver."""
    from mujoco.egl import EGL

    index = int(os.environ["MUJOCO_EGL_DEVICE_ID"])
    devices = EGL.eglQueryDevicesEXT()
    assert 0 <= index < len(devices)
    result = {"backend": os.environ["MUJOCO_GL"], "device_index": index,
              "enumerated_devices": len(devices)}
    # EGL_EXT_device_drm / EGL_EXT_device_drm_render_node are driver extensions.
    import ctypes
    address = EGL.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    if address:
        query = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(address)
        raw_extensions = query(ctypes.cast(devices[index], ctypes.c_void_p), 0x3055)
        extensions = raw_extensions.decode().split() if raw_extensions else []
        result["device_extensions"] = extensions
        if "EGL_EXT_device_persistent_id" in extensions:
            import uuid
            binary_address = EGL.eglGetProcAddress(b"eglQueryDeviceBinaryEXT")
            assert binary_address, "EGL UUID extension advertised without query function"
            binary_query = ctypes.CFUNCTYPE(
                ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
            )(binary_address)
            value = (ctypes.c_ubyte * 16)()
            size = ctypes.c_int()
            success = binary_query(ctypes.cast(devices[index], ctypes.c_void_p),
                                   0x335C, 16, value, ctypes.byref(size))
            assert success and size.value == 16
            result["device_uuid"] = "GPU-" + str(uuid.UUID(bytes=bytes(value)))
            assert result["device_uuid"].lower() == os.environ["SPRED_GPU_UUID"].lower()
            result["physical_gpu_match"] = True
        for name, token, extension in [
            ("drm_device_file", 0x3233, "EGL_EXT_device_drm"),
            ("drm_render_node", 0x3377, "EGL_EXT_device_drm_render_node"),
        ]:
            if extension not in extensions:
                continue
            raw = query(ctypes.cast(devices[index], ctypes.c_void_p), token)
            if raw:
                node = raw.decode()
                result[name] = node
                device_path = Path("/sys/class/drm") / Path(node).name / "device"
                if device_path.exists():
                    result["pci_device"] = device_path.resolve().name
    if "pci_device" in result:
        selected_bus = command([
            "nvidia-smi", "--id=" + os.environ["SPRED_GPU_UUID"],
            "--query-gpu=pci.bus_id", "--format=csv,noheader",
        ])
        assert result["pci_device"].lower().endswith(selected_bus.lower()[4:]), result
        result["physical_gpu_match"] = True
    return result


def environment_check(args):
    import gymnasium as gym
    import gymnasium_robotics
    import imageio.v2 as imageio
    import imageio_ffmpeg
    import numpy as np

    egl = egl_identity()
    if args.env not in gym.registry:
        gymnasium_robotics.register_robotics_envs()
    spec = gym.spec(args.env)
    assert spec.id == "FetchPush-v2"
    assert spec.entry_point == "gymnasium_robotics.envs.fetch.push:MujocoFetchPushEnv"
    assert spec.max_episode_steps == 50
    assert spec.kwargs["reward_type"] == "sparse"
    env = gym.make(args.env, render_mode="rgb_array")
    episodes = []
    frames = 0
    env_steps = 0
    video_path = Path(args.video)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    assert env.action_space.shape == (4,)
    assert np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)
    assert env.unwrapped.distance_threshold == 0.05
    env.action_space.seed(0)
    writer = imageio.get_writer(str(video_path), fps=25, codec="libx264")
    try:
        for episode in range(args.episodes):
            initial = env.reset(seed=episode)
            assert isinstance(initial, tuple) and len(initial) == 2
            obs, info = initial
            assert isinstance(info, dict)
            observation_check(obs, env, np)
            reset_hash = hashlib.sha256(obs["observation"].tobytes()).hexdigest()
            frame = env.render()
            assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
            assert int(frame.max()) > int(frame.min()), "Uniform/blank render"
            writer.append_data(frame)
            frames += 1
            if episode == 0:
                imageio.imwrite(str(video_path.with_suffix(".png")), frame)
            return_sum = 0.0
            for step in range(1, 51):
                action = env.action_space.sample()
                transition = env.step(action)
                assert len(transition) == 5
                obs, reward, terminated, truncated, info = transition
                observation_check(obs, env, np)
                assert float(reward) in (-1.0, 0.0)
                assert float(reward) == float(env.unwrapped.compute_reward(
                    obs["achieved_goal"], obs["desired_goal"], info))
                expected_success = float(np.linalg.norm(
                    obs["achieved_goal"] - obs["desired_goal"]) < 0.05)
                assert float(info["is_success"]) == expected_success
                assert not terminated, "FetchPush-v2 is a continuing task"
                assert bool(truncated) == (step == 50)
                env_steps += 1
                return_sum += float(reward)
                frame = env.render()
                assert frame.dtype == np.uint8 and np.isfinite(frame).all()
                writer.append_data(frame)
                frames += 1
            episodes.append({
                "seed": episode, "reset_observation_sha256": reset_hash,
                "length": step, "return": return_sum,
                "final_is_success": float(info["is_success"]),
                "terminated": bool(terminated), "truncated": bool(truncated),
                "episode_end": bool(terminated or truncated),
                "bootstrap_mask": float(not terminated),
            })
    finally:
        writer.close()
        env.close()

    success_env = gym.make(args.env)
    try:
        obs, _ = success_env.reset(seed=42)
        success_env.unwrapped.goal = obs["achieved_goal"].copy()
        obs, reward, terminated, truncated, info = success_env.step(np.zeros(4))
        assert info["is_success"] == 1 and reward == 0
        assert not terminated and not truncated
        continuing = {"is_success": float(info["is_success"]),
                      "terminated": bool(terminated), "truncated": bool(truncated)}
    finally:
        success_env.close()
    probe = json.loads(command([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,nb_frames,duration", "-of", "json", str(video_path),
    ]))
    assert int(probe["streams"][0]["nb_frames"]) == frames
    assert video_path.stat().st_size > 0
    return {
        "status": "PASS", "env_id": spec.id, "entry_point": spec.entry_point,
        "reward_type": spec.kwargs["reward_type"], "horizon": spec.max_episode_steps,
        "observation_shapes": {"observation": [25], "achieved_goal": [3], "desired_goal": [3]},
        "action_shape": [4], "action_bounds": [-1, 1], "distance_threshold": 0.05,
        "reward_rule": "-(norm(next_achieved_goal - desired_goal) > 0.05)",
        "success_rule": "norm(next_achieved_goal - desired_goal) < 0.05",
        "episodes": episodes, "success_continues_episode_check": continuing,
        "smoke_env_interactions": env_steps + 1, "training_env_interactions": 0,
        "egl": egl, "video": str(video_path.resolve()), "video_sha256": sha256(video_path),
        "video_frames": frames, "video_probe": probe,
        "ffmpeg": imageio_ffmpeg.get_ffmpeg_version(),
    }


def wandb_check(result, args):
    import wandb

    assert os.environ.get("WANDB_MODE") == "online"
    entity = os.environ.get("WANDB_ENTITY") or wandb.Api(timeout=30).default_entity
    assert entity, "Authenticated W&B entity unavailable"
    run = wandb.init(
        project=os.environ["WANDB_PROJECT"], entity=entity, mode="online",
        job_type="environment-check", group="s0-environment",
        name="s0-fetchpush-env-smoke-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
        tags=["s0", "smoke", "not-training"],
        config={"stage": "s0", "is_training": False, "packages": result["packages"],
                "physical_gpu_uuid": os.environ["SPRED_GPU_UUID"],
                "environment": args.env}, settings=wandb.Settings(init_timeout=60),
    )
    assert run.settings.mode == "online"
    try:
        run.log({"s0/env_smoke_pass": 1, "s0/cuda_smoke_pass": 1,
                 "s0/training_env_steps": 0,
                 "s0/smoke_env_interactions": result["environment"]["smoke_env_interactions"],
                 "s0/random_policy_video": wandb.Video(args.video, format="mp4")})
        run.summary["s0_status"] = "PASS"
        record = {"status": "PASS", "mode": "online", "entity": run.entity,
                  "project": run.project, "run_id": run.id, "url": run.url,
                  "job_type": "environment-check", "training_run": False}
        result["wandb"] = dict(record, remote_readback_verified=False)
    finally:
        run.finish()
    # W&B summary/history indexing can lag behind a completed file upload.
    deadline = time.monotonic() + 60
    attempts = 0
    while True:
        attempts += 1
        public_run = wandb.Api(timeout=20).run("{}/{}/{}".format(
            record["entity"], record["project"], record["run_id"]))
        rows = list(public_run.scan_history(keys=[
            "s0/env_smoke_pass", "s0/cuda_smoke_pass", "s0/training_env_steps",
        ], page_size=10))
        if public_run.summary.get("s0_status") == "PASS" and rows:
            assert rows[-1]["s0/env_smoke_pass"] == 1
            assert rows[-1]["s0/cuda_smoke_pass"] == 1
            assert rows[-1]["s0/training_env_steps"] == 0
            video_files = [f for f in public_run.files() if f.name.endswith(".mp4")]
            assert video_files and all(f.size > 0 for f in video_files)
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("Online upload finished but remote metrics are still unverified")
        time.sleep(5)
    record["remote_readback_verified"] = True
    record["remote_history_rows_verified"] = len(rows)
    record["remote_video_files"] = [f.name for f in video_files]
    record["readback_attempts"] = attempts
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="check", required=True)
    env_parser = subparsers.add_parser("env")
    env_parser.add_argument("--env", default="FetchPush-v2")
    env_parser.add_argument("--episodes", type=int, default=2)
    env_parser.add_argument("--video", required=True)
    env_parser.add_argument("--out", required=True)
    env_parser.add_argument("--wandb-online", action="store_true")
    data_parser = subparsers.add_parser("data")
    data_parser.add_argument("--path", required=True)
    data_parser.add_argument("--env", default="FetchPush-v2")
    data_parser.add_argument("--out", required=True)
    bank_parser = subparsers.add_parser("eval-bank")
    bank_parser.add_argument("--config", required=True)
    bank_parser.add_argument("--out", required=True)
    protocol_parser = subparsers.add_parser("protocol")
    protocol_parser.add_argument("--config", required=True)
    protocol_parser.add_argument("--protocol", required=True)
    protocol_parser.add_argument("--out", required=True)
    protocol_parser.add_argument("--wandb-online", action="store_true")
    args = parser.parse_args()
    if args.check != "env":
        from repro.s1_checks import data_check, eval_bank_check, protocol_check
        from repro.config import load_config
        try:
            if args.check == "data":
                result = data_check(args.path, args.env, args.out)
            elif args.check == "eval-bank":
                result = eval_bank_check(load_config(args.config), args.out)
            else:
                result = protocol_check(args.config, args.protocol, args.out)
                if args.wandb_online:
                    from repro.s1_checks import publish_protocol_audit
                    result["wandb"] = publish_protocol_audit(result,args.config,args.protocol)
                    write_json(args.out,result)
        except Exception as exc:
            write_json(args.out, {"status": "FAIL", "stage": "s1", "check": args.check,
                                  "error": {"type": type(exc).__name__, "message": str(exc)}})
            raise
        print("S1 {}: {}".format(args.check, result["status"]))
        return
    assert args.episodes >= 2
    result = {"stage": "s0", "started_at_utc": datetime.datetime.now(
        datetime.timezone.utc).isoformat(), "status": "RUNNING", "python": sys.version,
        "interpreter": sys.executable, "platform": platform.platform(),
        "packages": package_versions()}
    started = time.monotonic()
    try:
        result["cuda"] = cuda_check()
        print("CUDA smoke PASS on physical GPU 1 / logical cuda:0", flush=True)
        result["environment"] = environment_check(args)
        print("FetchPush-v2 / 50-step horizon / EGL / MP4 smoke PASS", flush=True)
        write_json(args.out, result)
        if args.wandb_online:
            result["wandb"] = wandb_check(result, args)
            print("W&B online/readback PASS: " + result["wandb"]["url"], flush=True)
        else:
            result["wandb"] = {"status": "NOT_CHECKED"}
        result["status"] = "PASS" if args.wandb_online else "ENV_PASS_WANDB_PENDING"
    except Exception as exc:
        result["status"] = "FAIL"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        traceback.print_exc()
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        write_json(args.out, result)


if __name__ == "__main__":
    main()
