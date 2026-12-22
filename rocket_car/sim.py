"""Vectorized RocketCarSim environment with zero-copy PyTorch tensor views."""

from __future__ import annotations

import numpy as np
import torch

from .config import (
    ACT_DIM,
    LIDAR_DIM,
    NUM_COLLISION_SENSORS,
    NUM_THRUSTERS,
    NUM_WHEELS,
    OBS_DIM,
    PERI_DIM,
    SimConfig,
)
from .kernels import lidar_kernel, peri_lidar_kernel, reset_all_kernel, seed_rng_kernel, step_kernel
from .world import WorldGeometry


class RocketCarSim:
    """Vectorized rigid-body rocket car simulator holding N independent cars."""

    def __init__(
        self,
        num_cars: int,
        world: WorldGeometry | None = None,
        config: SimConfig | None = None,
        seed: int = 42,
        auto_reset: bool = True,
        enable_lidar: bool = True,
    ) -> None:
        self.num_cars = int(num_cars)
        self.config = config if config is not None else SimConfig()
        self.world = world if world is not None else WorldGeometry.flat_platform()
        self.seed = int(seed)
        self.auto_reset = bool(auto_reset)
        self.enable_lidar = bool(enable_lidar)

        # Compile static world and config arrays (all contiguous float32)
        self._geom = self.world.compile()
        self._params = np.ascontiguousarray(self.config.pack_params(), dtype=np.float32)
        self._wheel_mounts = np.ascontiguousarray(self.config.wheel_mounts, dtype=np.float32)
        self._hull_points = np.ascontiguousarray(self.config.hull_points, dtype=np.float32)
        self._thruster_pos = np.ascontiguousarray(self.config.thruster_pos, dtype=np.float32)
        self._thruster_dir = np.ascontiguousarray(self.config.thruster_dir, dtype=np.float32)
        self._thruster_force = np.ascontiguousarray(self.config.thruster_force, dtype=np.float32)
        self._obs_ray_dirs = np.ascontiguousarray(self.config.obs_ray_dirs, dtype=np.float32)
        self._lidar_ray_dirs = np.ascontiguousarray(self.config.lidar_ray_dirs, dtype=np.float32)
        self._peri_ray_dirs = np.ascontiguousarray(self.config.peri_ray_dirs, dtype=np.float32)

        n = self.num_cars

        # Preallocated contiguous state arrays (SoA, float32)
        self.pos = np.zeros((n, 3), dtype=np.float32)
        self.quat = np.zeros((n, 4), dtype=np.float32)
        self.quat[:, 0] = 1.0
        self.vel = np.zeros((n, 3), dtype=np.float32)
        self.angvel = np.zeros((n, 3), dtype=np.float32)

        self.wheel_comp = np.zeros((n, NUM_WHEELS), dtype=np.float32)
        self.wheel_contact = np.zeros((n, NUM_WHEELS), dtype=np.float32)
        self.wheel_spin = np.zeros((n, NUM_WHEELS), dtype=np.float32)
        self.wheel_steer = np.zeros((n, 2), dtype=np.float32)

        self.suction_strength = np.zeros((n,), dtype=np.float32)
        self.suction_normal = np.zeros((n, 3), dtype=np.float32)
        self.suction_normal[:, 1] = 1.0
        self.thruster_level = np.zeros((n, NUM_THRUSTERS), dtype=np.float32)
        # Hull collision detectors: [front, back, left, right, top, bottom, any_hull (excl. wheels)]
        self.hull_collision = np.zeros((n, NUM_COLLISION_SENSORS), dtype=np.float32)

        self.prev_action = np.zeros((n, ACT_DIM), dtype=np.float32)
        self.step_count = np.zeros((n,), dtype=np.int32)
        self.rng_state = np.zeros((n, 4), dtype=np.uint32)

        # In-place RL output buffers
        self.obs = np.zeros((n, OBS_DIM), dtype=np.float32)
        self.lidar = np.ones((n, LIDAR_DIM), dtype=np.float32)
        self.peri_lidar = np.ones((n, PERI_DIM), dtype=np.float32)
        self.car_goals = np.tile(np.array(self.config.goal_pos, dtype=np.float32), (n, 1))
        self.rew = np.zeros((n,), dtype=np.float32)
        self.terminated = np.zeros((n,), dtype=np.bool_)
        self.truncated = np.zeros((n,), dtype=np.bool_)
        self.done = np.zeros((n,), dtype=np.bool_)

        # Zero-copy PyTorch tensor views sharing the exact underlying memory.
        # Callers storing rollouts must copy into their rollout buffer (never alias these views).
        self.obs_t = torch.from_numpy(self.obs)
        self.rew_t = torch.from_numpy(self.rew)
        self.terminated_t = torch.from_numpy(self.terminated)
        self.truncated_t = torch.from_numpy(self.truncated)
        self.done_t = torch.from_numpy(self.done)
        self.hull_collision_t = torch.from_numpy(self.hull_collision)
        self.car_goals_t = torch.from_numpy(self.car_goals)
        self.lidar_t = torch.from_numpy(self.lidar)
        self.peri_lidar_t = torch.from_numpy(self.peri_lidar)

        self.reset(seed=self.seed)

    def sync_pole_obs(self) -> None:
        """Write per-car relative goal vector (obs[:, 9:12]) and normalized world pole XYZ (obs[:, 50:53])."""
        g = self.car_goals
        d = g - self.pos
        qw = self.quat[:, 0]
        qx = self.quat[:, 1]
        qy = self.quat[:, 2]
        qz = self.quat[:, 3]
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy - qw * qz)
        r02 = 2.0 * (qx * qz + qw * qy)
        r10 = 2.0 * (qx * qy + qw * qz)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz - qw * qx)
        r20 = 2.0 * (qx * qz - qw * qy)
        r21 = 2.0 * (qy * qz + qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        self.obs[:, 9] = np.clip((r00 * dx + r10 * dy + r20 * dz) * np.float32(1.0 / 50.0), -2.0, 2.0)
        self.obs[:, 10] = np.clip((r01 * dx + r11 * dy + r21 * dz) * np.float32(1.0 / 50.0), -2.0, 2.0)
        self.obs[:, 11] = np.clip((r02 * dx + r12 * dy + r22 * dz) * np.float32(1.0 / 50.0), -2.0, 2.0)

        self.obs[:, 50] = np.clip(g[:, 0] * np.float32(1.0 / 30.0), -2.0, 2.0)
        self.obs[:, 51] = np.clip(g[:, 1] * np.float32(1.0 / 20.0), -2.0, 2.0)
        self.obs[:, 52] = np.clip(g[:, 2] * np.float32(1.0 / 30.0), -2.0, 2.0)

    def compute_lidar(self) -> np.ndarray:
        """Cast the 16x16 forward long-range laser grid into self.lidar [N, 256]."""
        lidar_kernel(
            self.pos,
            self.quat,
            self._lidar_ray_dirs,
            np.float32(self.config.lidar_max_dist),
            self._geom["box_center"],
            self._geom["box_half"],
            self._geom["box_rot"],
            self._geom["arc_center"],
            self._geom["arc_rot"],
            self._geom["arc_params"],
            self._geom["arc_bsphere"],
            self.lidar,
        )
        peri_lidar_kernel(
            self.pos,
            self.quat,
            self._peri_ray_dirs,
            np.float32(self.config.peri_max_dist),
            self._geom["box_center"],
            self._geom["box_half"],
            self._geom["box_rot"],
            self._geom["arc_center"],
            self._geom["arc_rot"],
            self._geom["arc_params"],
            self._geom["arc_bsphere"],
            self.peri_lidar,
        )
        return self.lidar

    def reset(self, seed: int | None = None) -> np.ndarray:
        """Reset all N cars deterministically in parallel."""
        if seed is not None:
            self.seed = int(seed)
        seed_rng_kernel(self.rng_state, np.uint64(self.seed))
        reset_all_kernel(
            self.pos,
            self.quat,
            self.vel,
            self.angvel,
            self.wheel_comp,
            self.wheel_contact,
            self.wheel_spin,
            self.wheel_steer,
            self.suction_strength,
            self.suction_normal,
            self.thruster_level,
            self.hull_collision,
            self.prev_action,
            self.step_count,
            self.rng_state,
            self.obs,
            self.rew,
            self.terminated,
            self.truncated,
            self.done,
            self._params,
            self._obs_ray_dirs,
            self._geom["box_center"],
            self._geom["box_half"],
            self._geom["box_rot"],
            self._geom["arc_center"],
            self._geom["arc_rot"],
            self._geom["arc_params"],
            self._geom["arc_bsphere"],
        )
        self.sync_pole_obs()
        if self.enable_lidar:
            self.compute_lidar()
        return self.obs

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Step all N cars by one policy step (config.substeps physics substeps).

        Returns in-place views: (obs, rew, terminated, truncated).
        """
        if actions.dtype != np.float32 or not actions.flags["C_CONTIGUOUS"]:
            actions = np.ascontiguousarray(actions, dtype=np.float32)
        step_kernel(
            actions,
            np.int32(self.config.substeps),
            np.int32(self.config.max_episode_steps),
            self.auto_reset,
            self.pos,
            self.quat,
            self.vel,
            self.angvel,
            self.wheel_comp,
            self.wheel_contact,
            self.wheel_spin,
            self.wheel_steer,
            self.suction_strength,
            self.suction_normal,
            self.thruster_level,
            self.hull_collision,
            self.prev_action,
            self.step_count,
            self.rng_state,
            self.obs,
            self.rew,
            self.terminated,
            self.truncated,
            self.done,
            self._params,
            self._wheel_mounts,
            self._hull_points,
            self._thruster_pos,
            self._thruster_dir,
            self._thruster_force,
            self._obs_ray_dirs,
            self._geom["box_center"],
            self._geom["box_half"],
            self._geom["box_rot"],
            self._geom["box_bsphere"],
            self._geom["arc_center"],
            self._geom["arc_rot"],
            self._geom["arc_params"],
            self._geom["arc_bsphere"],
        )
        self.sync_pole_obs()
        if self.enable_lidar:
            self.compute_lidar()
        return self.obs, self.rew, self.terminated, self.truncated

    def step_torch(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-copy PyTorch step wrapper. Expects CPU float32 contiguous tensor [N, ACT_DIM]."""
        act_np = actions.detach().numpy()
        self.step(act_np)
        return self.obs_t, self.rew_t, self.terminated_t, self.truncated_t
