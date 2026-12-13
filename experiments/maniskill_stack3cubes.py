"""Custom ManiSkill3 vertical 3-cube stacking task: Stack3Cubes-v1.

Task: Stack red cube (cubeA) onto green base cube (cubeB), then stack blue cube (cubeC)
onto red cube (cubeA) to form a static, ungrasped 3-cube vertical tower (B -> A -> C).
"""
from __future__ import annotations

from typing import Any, Union

import numpy as np
import sapien
import torch

from mani_skill.agents.robots import Fetch, Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.utils import randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose


@register_env("Stack3Cubes-v1", max_episode_steps=100)
class Stack3CubesEnv(BaseEnv):
    """Vertical 3-cube tower stacking task (cubeB base -> cubeA middle -> cubeC top)."""

    SUPPORTED_ROBOTS = ["panda_wristcam", "panda", "fetch"]
    agent: Union[Panda, Fetch]

    def __init__(
        self, *args, robot_uids="panda_wristcam", robot_init_qpos_noise=0.02, **kwargs
    ):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.6], target=[-0.1, 0, 0.1])
        return [CameraConfig("base_camera", pose, 128, 128, np.pi / 2, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.cube_half_size = common.to_tensor([0.02] * 3, device=self.device)
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()
        self.cubeA = actors.build_cube(
            self.scene,
            half_size=0.02,
            color=[1, 0, 0, 1],
            name="cubeA",
            initial_pose=sapien.Pose(p=[0, 0, 0.1]),
        )
        self.cubeB = actors.build_cube(
            self.scene,
            half_size=0.02,
            color=[0, 1, 0, 1],
            name="cubeB",
            initial_pose=sapien.Pose(p=[1, 0, 0.1]),
        )
        self.cubeC = actors.build_cube(
            self.scene,
            half_size=0.02,
            color=[0, 0, 1, 1],
            name="cubeC",
            initial_pose=sapien.Pose(p=[2, 0, 0.1]),
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            xyz = torch.zeros((b, 3))
            xyz[:, 2] = 0.02
            xy = torch.rand((b, 2)) * 0.2 - 0.1
            region = [[-0.1, -0.2], [0.1, 0.2]]
            sampler = randomization.UniformPlacementSampler(
                bounds=region, batch_size=b, device=self.device
            )
            radius = torch.linalg.norm(torch.tensor([0.02, 0.02])) + 0.005
            cubeA_xy = xy + sampler.sample(radius, 100)
            cubeB_xy = xy + sampler.sample(radius, 100, verbose=False)
            cubeC_xy = xy + sampler.sample(radius, 100, verbose=False)

            for cube, cxy in ((self.cubeA, cubeA_xy), (self.cubeB, cubeB_xy), (self.cubeC, cubeC_xy)):
                p = xyz.clone()
                p[:, :2] = cxy
                qs = randomization.random_quaternions(
                    b, lock_x=True, lock_y=True, lock_z=False
                )
                cube.set_pose(Pose.create_from_pq(p=p, q=qs))

    def _is_on_top(self, upper, lower) -> torch.Tensor:
        offset = upper.pose.p - lower.pose.p
        xy_flag = (
            torch.linalg.norm(offset[..., :2], axis=1)
            <= torch.linalg.norm(self.cube_half_size[:2]) + 0.005
        )
        z_flag = torch.abs(offset[..., 2] - self.cube_half_size[..., 2] * 2) <= 0.005
        return torch.logical_and(xy_flag, z_flag)

    def evaluate(self):
        is_cubeA_on_cubeB = self._is_on_top(self.cubeA, self.cubeB)
        is_cubeC_on_cubeA = self._is_on_top(self.cubeC, self.cubeA)

        # NOTE: GPU PhysX 3-cube contact stacks have slightly higher micro-jitter than 2-cube stacks.
        is_cubeA_static = self.cubeA.is_static(lin_thresh=5e-2, ang_thresh=1.0)
        is_cubeC_static = self.cubeC.is_static(lin_thresh=5e-2, ang_thresh=1.0)
        is_cubeA_grasped = self.agent.is_grasping(self.cubeA)
        is_cubeC_grasped = self.agent.is_grasping(self.cubeC)

        stage1_success = is_cubeA_on_cubeB & is_cubeA_static & (~is_cubeA_grasped)
        success = stage1_success & is_cubeC_on_cubeA & is_cubeC_static & (~is_cubeC_grasped)
        return {
            "is_cubeA_grasped": is_cubeA_grasped,
            "is_cubeC_grasped": is_cubeC_grasped,
            "is_cubeA_on_cubeB": is_cubeA_on_cubeB,
            "is_cubeC_on_cubeA": is_cubeC_on_cubeA,
            "is_cubeA_static": is_cubeA_static,
            "is_cubeC_static": is_cubeC_static,
            "stage1_success": stage1_success.bool(),
            "success": success.bool(),
        }

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if "state" in self.obs_mode:
            obs.update(
                cubeA_pose=self.cubeA.pose.raw_pose,
                cubeB_pose=self.cubeB.pose.raw_pose,
                cubeC_pose=self.cubeC.pose.raw_pose,
                tcp_to_cubeA_pos=self.cubeA.pose.p - self.agent.tcp.pose.p,
                tcp_to_cubeB_pos=self.cubeB.pose.p - self.agent.tcp.pose.p,
                tcp_to_cubeC_pos=self.cubeC.pose.p - self.agent.tcp.pose.p,
                cubeA_to_cubeB_pos=self.cubeB.pose.p - self.cubeA.pose.p,
                cubeC_to_cubeA_pos=self.cubeA.pose.p - self.cubeC.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        tcp_pose = self.agent.tcp.pose.p
        cubeA_pos = self.cubeA.pose.p
        cubeB_pos = self.cubeB.pose.p
        cubeC_pos = self.cubeC.pose.p

        gripper_width = (self.agent.robot.get_qlimits()[0, -1, 1] * 2).to(self.device)
        gripper_open = torch.sum(self.agent.robot.get_qpos()[:, -2:], axis=1) / gripper_width

        # --- Stage 1 (0..6): stack cubeA onto cubeB ---
        cubeA_to_tcp_dist = torch.linalg.norm(tcp_pose - cubeA_pos, axis=1)
        reward = 1.5 * (1.0 - torch.tanh(5.0 * cubeA_to_tcp_dist))

        goalA_xyz = torch.hstack(
            [cubeB_pos[:, 0:2], (cubeB_pos[:, 2] + self.cube_half_size[2] * 2)[:, None]]
        )
        cubeA_to_goal_dist = torch.linalg.norm(goalA_xyz - cubeA_pos, axis=1)
        placeA_reward = 1.0 - torch.tanh(5.0 * cubeA_to_goal_dist)
        is_cubeA_grasped = info["is_cubeA_grasped"]
        reward[is_cubeA_grasped] = (3.0 + 1.5 * placeA_reward)[is_cubeA_grasped]

        ungraspA = gripper_open.clone()
        ungraspA[~is_cubeA_grasped] = 1.0
        vA = torch.linalg.norm(self.cubeA.linear_velocity, axis=1)
        avA = torch.linalg.norm(self.cubeA.angular_velocity, axis=1)
        staticA = 1.0 - torch.tanh(vA * 10.0 + avA)
        is_A_on_B = info["is_cubeA_on_cubeB"]
        reward[is_A_on_B] = (5.0 + (ungraspA + staticA) / 2.0)[is_A_on_B]

        # --- Stage 2 (6..18): once cubeA is placed on cubeB and ungrasped, lift & stack cubeC onto cubeA ---
        stage1_placed = is_A_on_B & (~is_cubeA_grasped)
        cubeC_to_tcp_dist = torch.linalg.norm(tcp_pose - cubeC_pos, axis=1)
        stage2_reward = 6.0 + 2.0 * (1.0 - torch.tanh(5.0 * cubeC_to_tcp_dist))

        goalC_xyz = torch.hstack(
            [cubeA_pos[:, 0:2], (cubeA_pos[:, 2] + self.cube_half_size[2] * 2)[:, None]]
        )
        liftC_reward = torch.clamp((cubeC_pos[:, 2] - 0.02) / 0.08, 0.0, 1.0)
        cubeC_to_goal_dist = torch.linalg.norm(goalC_xyz - cubeC_pos, axis=1)
        placeC_reward = 1.0 - torch.tanh(5.0 * cubeC_to_goal_dist)
        is_cubeC_grasped = info["is_cubeC_grasped"]
        stage2_reward[is_cubeC_grasped] = (10.0 + 2.0 * liftC_reward + 2.0 * placeC_reward)[is_cubeC_grasped]

        ungraspC = gripper_open.clone()
        ungraspC[~is_cubeC_grasped] = 1.0
        vC = torch.linalg.norm(self.cubeC.linear_velocity, axis=1)
        avC = torch.linalg.norm(self.cubeC.angular_velocity, axis=1)
        staticC = 1.0 - torch.tanh(vC * 10.0 + avC)
        is_C_on_A = info["is_cubeC_on_cubeA"]
        stage2_reward[is_C_on_A] = (15.0 + (ungraspC + staticC) / 2.0)[is_C_on_A]

        reward[stage1_placed] = stage2_reward[stage1_placed]
        reward[info["success"]] = 18.0
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: dict
    ):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 18.0
