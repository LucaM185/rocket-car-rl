"""Typed configuration for the rocket car simulator and thread management."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import math
import numpy as np


OBS_DIM: int = 53  # 0..42 base, 43..49 hull collision sensors, 50..52 world pole xyz
ACT_DIM: int = 9
NUM_WHEELS: int = 4
NUM_THRUSTERS: int = 6
NUM_HULL_POINTS: int = 10
NUM_OBS_RAYS: int = 16
LIDAR_GRID: int = 16
LIDAR_DIM: int = LIDAR_GRID * LIDAR_GRID  # 256 forward high-res fovea laser rays
VISION_FEAT_DIM: int = 16                 # compact fovea CNN features fed into policy MLP
PERI_AZ: int = 48                         # 360 deg / 48 = 7.5 deg step (~1/3 fovea's 2.67 deg)
PERI_EL: int = 12                         # [-40, +48] deg = 8.0 deg step (exact 1/3 fovea!)
PERI_DIM: int = PERI_AZ * PERI_EL         # 576 360-degree peripheral laser rays
PERI_FEAT_DIM: int = 16                   # compact 360-deg peripheral CNN features
NUM_COLLISION_SENSORS: int = 7
COLLISION_SENSOR_NAMES: tuple[str, ...] = (
    "front",
    "back",
    "left",
    "right",
    "top",
    "bottom",
    "any_hull",
)


@dataclass(frozen=True)
class ThreadConfig:
    """Explicit thread counts for Numba and PyTorch to avoid core oversubscription."""

    numba_threads: int = 4
    torch_threads: int = 2
    torch_interop_threads: int = 1


def configure_threads(cfg: ThreadConfig) -> ThreadConfig:
    """Apply thread counts to Numba and PyTorch safely."""
    import numba
    import torch

    max_cores = os.cpu_count() or 1
    nb_threads = max(1, min(cfg.numba_threads, max_cores))
    numba.set_num_threads(nb_threads)

    pt_threads = max(1, min(cfg.torch_threads, max_cores))
    torch.set_num_threads(pt_threads)
    # set_num_interop_threads can only be called once before parallel work starts
    try:
        torch.set_num_interop_threads(max(1, min(cfg.torch_interop_threads, max_cores)))
    except RuntimeError:
        pass
    return ThreadConfig(
        numba_threads=nb_threads,
        torch_threads=pt_threads,
        torch_interop_threads=cfg.torch_interop_threads,
    )


def _default_wheel_mounts() -> np.ndarray:
    """Wheel attachment points in body frame (m): FL, FR, RL, RR.
    Coordinate system: +X left, +Y up, +Z forward.
    """
    return np.array(
        [
            [+0.88, -0.10, +1.35],  # FL
            [-0.88, -0.10, +1.35],  # FR
            [+0.88, -0.10, -1.35],  # RL
            [-0.88, -0.10, -1.35],  # RR
        ],
        dtype=np.float32,
    )


def _default_hull_points() -> np.ndarray:
    """10 hull contact points in body frame (m): 8 box corners + mid-roof + mid-belly."""
    hx, hy_lo, hy_hi, hz = 0.96, -0.35, 0.72, 2.15
    return np.array(
        [
            [+hx, hy_lo, +hz],
            [-hx, hy_lo, +hz],
            [+hx, hy_lo, -hz],
            [-hx, hy_lo, -hz],
            [+hx, hy_hi, +hz],
            [-hx, hy_hi, +hz],
            [+hx, hy_hi, -hz],
            [-hx, hy_hi, -hz],
            [0.0, hy_hi, 0.0],  # mid-roof
            [0.0, hy_lo, 0.0],  # mid-belly
        ],
        dtype=np.float32,
    )


def _default_thruster_pos() -> np.ndarray:
    """Fixed thruster positions in body frame (m). None point out of the roof."""
    return np.array(
        [
            [0.0, 0.0, -2.15],    # 0: rear -> pushes +Z
            [0.0, 0.0, +2.15],    # 1: front -> pushes -Z
            [+0.96, +0.22, 0.0],  # 2: left -> pushes -X (strafe right + roll right)
            [-0.96, +0.22, 0.0],  # 3: right -> pushes +X (strafe left + roll left)
            [0.0, -0.35, +1.40],  # 4: underbody front -> pushes +Y (lift + pitch nose up)
            [0.0, -0.35, -1.40],  # 5: underbody rear -> pushes +Y (lift + pitch nose down)
        ],
        dtype=np.float32,
    )


def _default_thruster_dir() -> np.ndarray:
    """Unit force direction applied TO the car by each thruster group in body frame."""
    return np.array(
        [
            [0.0, 0.0, +1.0],  # rear
            [0.0, 0.0, -1.0],  # front
            [-1.0, 0.0, 0.0],  # left
            [+1.0, 0.0, 0.0],  # right
            [0.0, +1.0, 0.0],  # underbody front
            [0.0, +1.0, 0.0],  # underbody rear
        ],
        dtype=np.float32,
    )


def _default_thruster_force() -> np.ndarray:
    """Max thrust force (N) per thruster group."""
    return np.array(
        [
            28000.0,  # rear (4 back nozzles, ~2.3g)
            16000.0,  # front (2 front retro nozzles)
            14000.0,  # left (FL + RL lateral nozzles)
            14000.0,  # right (FR + RR lateral nozzles)
            24000.0,  # underbody front pair (combined 48kN = 4.0g vertical lift for effortless island jumps)
            24000.0,  # underbody rear pair
        ],
        dtype=np.float32,
    )


def _default_obs_ray_dirs() -> np.ndarray:
    """16 unit ray directions in body frame covering 360 deg + up/down/diagonals."""
    raw = np.array(
        [
            # 8 horizontal rays
            [0.0, 0.0, 1.0],
            [0.7071, 0.0, 0.7071],
            [1.0, 0.0, 0.0],
            [0.7071, 0.0, -0.7071],
            [0.0, 0.0, -1.0],
            [-0.7071, 0.0, -0.7071],
            [-1.0, 0.0, 0.0],
            [-0.7071, 0.0, 0.7071],
            # 2 vertical rays (up, down)
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            # 4 upward-angled rays
            [0.0, 0.5, 0.8660],
            [0.0, 0.5, -0.8660],
            [0.8660, 0.5, 0.0],
            [-0.8660, 0.5, 0.0],
            # 2 downward-forward / downward-back rays
            [0.0, -0.5, 0.8660],
            [0.0, -0.5, -0.8660],
        ],
        dtype=np.float32,
    )
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return (raw / norms).astype(np.float32)


def _default_lidar_ray_dirs(
    fov_deg: float = 40.0,
    pitch_deg: float = 10.0,
    grid: int = LIDAR_GRID,
) -> np.ndarray:
    """16x16 forward laser grid (256 unit vectors in body frame: +X left, +Y up, +Z forward).

    Spans `fov_deg` (default 40 deg => +/-20 deg) horizontally & vertically,
    pitched upward by `pitch_deg` (default +10 deg => [-10 deg, +30 deg] vertical).
    Row 0 = top pitch, col 0 = left (+X).
    """
    half = 0.5 * math.radians(fov_deg)
    pitch0 = math.radians(pitch_deg)
    yaws = np.linspace(half, -half, grid, dtype=np.float32)              # left (+X) -> right (-X)
    pitches = np.linspace(pitch0 + half, pitch0 - half, grid, dtype=np.float32)  # top -> bottom
    dirs = np.empty((grid * grid, 3), dtype=np.float32)
    idx = 0
    for p in pitches:
        cp = math.cos(float(p))
        sp = math.sin(float(p))
        for y in yaws:
            dirs[idx, 0] = cp * math.sin(float(y))
            dirs[idx, 1] = sp
            dirs[idx, 2] = cp * math.cos(float(y))
            idx += 1
    return dirs


def _default_peri_ray_dirs(
    az_bins: int = PERI_AZ,
    el_bins: int = PERI_EL,
    el_min_deg: float = -40.0,
    el_max_deg: float = 48.0,
) -> np.ndarray:
    """360-degree peripheral laser grid at ~1/3 fovea angular resolution (48x12 = 576 rays).

    Azimuth spans full [-pi, +pi) wrapping seamlessly around the car (row 0 = top elevation).
    Elevation spans [-40 deg, +48 deg] covering floor, walls, curves, and overhead ceilings.
    """
    azimuths = np.linspace(math.pi, -math.pi, az_bins, endpoint=False, dtype=np.float32)
    elevs = np.linspace(math.radians(el_max_deg), math.radians(el_min_deg), el_bins, dtype=np.float32)
    dirs = np.empty((el_bins * az_bins, 3), dtype=np.float32)
    idx = 0
    for el in elevs:
        ce = math.cos(float(el))
        se = math.sin(float(el))
        for az in azimuths:
            dirs[idx, 0] = ce * math.sin(float(az))
            dirs[idx, 1] = se
            dirs[idx, 2] = ce * math.cos(float(az))
            idx += 1
    return dirs


@dataclass
class SimConfig:
    """Configuration for the vectorized rocket car physics simulation."""

    # Timing
    physics_hz: float = 120.0
    policy_hz: float = 30.0
    max_episode_steps: int = 300  # 10 s at 30 Hz

    # Rigid body
    mass: float = 1200.0
    inertia: tuple[float, float, float] = (1800.0, 2400.0, 650.0)  # (Ix, Iy, Iz) kg*m^2
    gravity: float = 9.81
    linear_drag: float = 0.08     # s^-1 (air drag)
    angular_drag: float = 0.35    # s^-1 (rotational damping)

    # Wheels & suspension
    wheel_radius: float = 0.34
    suspension_rest_len: float = 0.36
    suspension_stiffness: float = 42000.0   # N/m (4 wheels * 42k * 0.07m ~ 11.8kN = mg)
    suspension_damping: float = 5200.0      # N*s/m (~critical damping)
    max_drive_force: float = 14000.0        # N total (split across driven wheels)
    max_brake_force: float = 18000.0        # N total
    max_steer_angle: float = 0.52           # rad (~30 deg)
    tire_cornering_stiffness: float = 28000.0  # N / (m/s)
    tire_friction: float = 1.35

    # Hull contact
    hull_restitution: float = 0.15
    hull_friction: float = 0.55
    hull_slop: float = 0.002
    hull_pos_correction: float = 0.45

    # Underbody suction
    suction_max_force: float = 32000.0  # N (~2.7g, holds car firmly on ceiling)
    suction_max_dist: float = 1.10      # m from underbody ray origin
    suction_min_cos: float = 0.50       # cos(60 deg): fades smoothly to 0 past 60 deg
    suction_ray_y: float = -0.35        # body-frame Y of underbody intake

    # Observation rays & normalization
    obs_ray_max_dist: float = 40.0
    lidar_max_dist: float = 120.0   # 3x standard ray range (fovea)
    peri_max_dist: float = 40.0     # standard range (360-deg peripheral)
    lidar_fov_deg: float = 40.0     # +/-20 deg around forward
    lidar_pitch_deg: float = 10.0   # pitched up 10 deg
    fall_y_threshold: float = -15.0

    # Spawn & goal defaults
    spawn_pos: tuple[float, float, float] = (0.0, 0.72, 0.0)
    spawn_yaw_noise: float = 0.0
    spawn_pos_noise: float = 0.0
    goal_pos: tuple[float, float, float] = (0.0, 0.72, 30.0)
    goal_radius: float = 2.5

    # Geometry arrays (body frame)
    wheel_mounts: np.ndarray = field(default_factory=_default_wheel_mounts)
    hull_points: np.ndarray = field(default_factory=_default_hull_points)
    thruster_pos: np.ndarray = field(default_factory=_default_thruster_pos)
    thruster_dir: np.ndarray = field(default_factory=_default_thruster_dir)
    thruster_force: np.ndarray = field(default_factory=_default_thruster_force)
    obs_ray_dirs: np.ndarray = field(default_factory=_default_obs_ray_dirs)
    lidar_ray_dirs: np.ndarray = field(default_factory=_default_lidar_ray_dirs)
    peri_ray_dirs: np.ndarray = field(default_factory=_default_peri_ray_dirs)

    @property
    def substeps(self) -> int:
        ratio = self.physics_hz / self.policy_hz
        steps = int(round(ratio))
        if steps < 1:
            raise ValueError(f"physics_hz ({self.physics_hz}) must be >= policy_hz ({self.policy_hz})")
        return steps

    @property
    def dt(self) -> np.float32:
        return np.float32(1.0 / (self.policy_hz * self.substeps))

    def pack_params(self) -> np.ndarray:
        """Pack scalar physics parameters into a contiguous float32 array for Numba."""
        ix, iy, iz = self.inertia
        return np.array(
            [
                float(self.dt),
                1.0 / self.mass,
                1.0 / ix,
                1.0 / iy,
                1.0 / iz,
                ix,
                iy,
                iz,
                self.gravity,
                self.linear_drag,
                self.angular_drag,
                self.wheel_radius,
                self.suspension_rest_len,
                self.suspension_stiffness,
                self.suspension_damping,
                self.max_drive_force * 0.25,  # per wheel (AWD)
                self.max_brake_force * 0.25,  # per wheel
                self.max_steer_angle,
                self.tire_cornering_stiffness,
                self.tire_friction,
                self.hull_restitution,
                self.hull_friction,
                self.hull_slop,
                self.hull_pos_correction,
                self.suction_max_force,
                self.suction_max_dist,
                self.suction_min_cos,
                self.suction_ray_y,
                self.obs_ray_max_dist,
                self.fall_y_threshold,
                self.spawn_pos[0],
                self.spawn_pos[1],
                self.spawn_pos[2],
                self.spawn_pos_noise,
                self.spawn_yaw_noise,
                self.goal_pos[0],
                self.goal_pos[1],
                self.goal_pos[2],
                self.goal_radius,
            ],
            dtype=np.float32,
        )
