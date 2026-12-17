"""Geometry/overlay checks only; no simulator or GPU initialization."""
import numpy as np
import pytest

from experiments.exp6_robot_video import overlay_scene, project_points, require_cpu


def test_camera_projection_and_behind_camera_rejection():
    intrinsic = np.array([[100, 0, 320], [0, 100, 240], [0, 0, 1]])
    extrinsic = np.eye(4)
    xyz = np.array([[0, 0, 1], [1, 2, 2], [0, 0, -1]])
    pixels, valid = project_points(xyz, intrinsic, extrinsic)
    assert valid.tolist() == [True, True, False]
    np.testing.assert_allclose(pixels[:2], [[320, 240], [370, 340]])
    assert np.isnan(pixels[-1]).all()
    extrinsic[0, 3] = -1
    shifted, _ = project_points(xyz, intrinsic, extrinsic)
    assert shifted[0, 0] == pytest.approx(220)


def test_overlay_accumulates_paths_without_changing_input_pixels():
    rgb = np.full((100, 100, 3), 80, np.uint8)
    original = rgb.copy()
    intrinsic = np.array([[50, 0, 50], [0, 50, 50], [0, 0, 1]])
    trajectory = np.zeros((10, 3, 3))
    trajectory[:, :, 2] = 1
    trajectory[:, 0, 0] = np.linspace(-.5, .5, 10)
    trajectory[:, 1, 1] = np.linspace(-.5, .5, 10)
    first = overlay_scene(rgb, [trajectory], intrinsic, np.eye(4))
    second = trajectory.copy()
    second[:, 0, 1] = .5
    accumulated = overlay_scene(rgb, [trajectory, second], intrinsic, np.eye(4))
    assert first.shape == rgb.shape and first.dtype == np.uint8
    assert not np.array_equal(first, rgb)
    assert not np.array_equal(first, accumulated)
    np.testing.assert_array_equal(rgb, original)
    behind = trajectory.copy()
    behind[:, :, 2] = -1
    np.testing.assert_array_equal(overlay_scene(rgb, [behind], intrinsic, np.eye(4)), rgb)


def test_software_renderer_isolation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json")
    require_cpu()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        require_cpu()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("VK_ICD_FILENAMES", "/bad/icd.json")
    with pytest.raises(ValueError, match="lavapipe"):
        require_cpu()
