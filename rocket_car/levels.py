"""Level definitions, curriculum scaling, fixed success functions, and shaped rewards.

IMPORTANT:
- Every level's `check_success()` is FIXED code representing the true objective.
- Reward weights (`reward_weights`) steer learning behavior ONLY and can be tuned by the LLM.
- Every reward term is returned separately for diagnostics and HTML reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable
import numpy as np

from .config import SimConfig
from .sim import RocketCarSim
from .world import WorldGeometry


@dataclass(frozen=True)
class WeightBound:
    low: float
    high: float
    default: float
    description: str = ""


@dataclass
class LevelState:
    """Per-car episode tracking state used by level reward & fixed success functions."""

    num_cars: int
    prev_dist: np.ndarray = field(init=False)
    prev_rot_rad: np.ndarray = field(init=False)
    prev_h_cap: np.ndarray = field(init=False)
    cum_pitch: np.ndarray = field(init=False)
    cum_roll: np.ndarray = field(init=False)
    prev_up_y: np.ndarray = field(init=False)
    max_height: np.ndarray = field(init=False)
    airborne_ever: np.ndarray = field(init=False)
    passed_gate: np.ndarray = field(init=False)
    ceiling_held_steps: np.ndarray = field(init=False)
    stable_land_steps: np.ndarray = field(init=False)
    crashed_ever: np.ndarray = field(init=False)
    side_at_gate: np.ndarray = field(init=False)
    start_pos: np.ndarray = field(init=False)
    sim_time: np.ndarray = field(init=False)
    # Pole-chase dynamic tracking
    pole_hold_steps: np.ndarray = field(init=False)
    poles_reached: np.ndarray = field(init=False)
    pole_timer: np.ndarray = field(init=False)
    relocate_after: np.ndarray = field(init=False)
    post_reach_delay: np.ndarray = field(init=False)
    inverted_steps: np.ndarray = field(init=False)
    stuck_steps: np.ndarray = field(init=False)
    prev_vert_err: np.ndarray = field(init=False)
    wp_idx: np.ndarray = field(init=False)
    max_wp_idx: np.ndarray = field(init=False)
    # Optional dynamic box indices for overtake traffic
    traffic_t: float = 0.0

    def __post_init__(self) -> None:
        n = self.num_cars
        self.prev_dist = np.zeros(n, dtype=np.float32)
        self.prev_rot_rad = np.zeros(n, dtype=np.float32)
        self.prev_h_cap = np.zeros(n, dtype=np.float32)
        self.cum_pitch = np.zeros(n, dtype=np.float32)
        self.cum_roll = np.zeros(n, dtype=np.float32)
        self.prev_up_y = np.ones(n, dtype=np.float32)
        self.max_height = np.zeros(n, dtype=np.float32)
        self.airborne_ever = np.zeros(n, dtype=np.bool_)
        self.passed_gate = np.zeros(n, dtype=np.bool_)
        self.ceiling_held_steps = np.zeros(n, dtype=np.int32)
        self.stable_land_steps = np.zeros(n, dtype=np.int32)
        self.crashed_ever = np.zeros(n, dtype=np.bool_)
        self.side_at_gate = np.zeros(n, dtype=np.bool_)
        self.start_pos = np.zeros((n, 3), dtype=np.float32)
        self.sim_time = np.zeros(n, dtype=np.float32)
        self.pole_hold_steps = np.zeros(n, dtype=np.int32)
        self.poles_reached = np.zeros(n, dtype=np.int32)
        self.pole_timer = np.zeros(n, dtype=np.int32)
        self.relocate_after = np.full(n, 140, dtype=np.int32)
        self.post_reach_delay = np.full(n, -1, dtype=np.int32)
        self.inverted_steps = np.zeros(n, dtype=np.int32)
        self.stuck_steps = np.zeros(n, dtype=np.int32)
        self.prev_vert_err = np.zeros(n, dtype=np.float32)
        self.wp_idx = np.zeros(n, dtype=np.int32)
        self.max_wp_idx = np.zeros(n, dtype=np.int32)

    def reset_mask(self, mask: np.ndarray, pos: np.ndarray, goal: np.ndarray) -> None:
        if not np.any(mask):
            return
        d = np.linalg.norm(pos[mask] - goal[None, :], axis=1).astype(np.float32)
        self.prev_dist[mask] = d
        self.prev_rot_rad[mask] = 0.0
        self.prev_h_cap[mask] = 0.0
        self.cum_pitch[mask] = 0.0
        self.cum_roll[mask] = 0.0
        self.prev_up_y[mask] = 1.0
        self.max_height[mask] = pos[mask, 1]
        self.airborne_ever[mask] = False
        self.passed_gate[mask] = False
        self.ceiling_held_steps[mask] = 0
        self.stable_land_steps[mask] = 0
        self.crashed_ever[mask] = False
        self.side_at_gate[mask] = False
        self.start_pos[mask] = pos[mask]
        self.sim_time[mask] = 0.0
        self.pole_hold_steps[mask] = 0
        self.poles_reached[mask] = 0
        self.pole_timer[mask] = 0
        self.post_reach_delay[mask] = -1
        self.inverted_steps[mask] = 0
        self.stuck_steps[mask] = 0
        self.prev_vert_err[mask] = 0.0
        self.wp_idx[mask] = 0
        self.max_wp_idx[mask] = 0


def _body_up_y(quat: np.ndarray) -> np.ndarray:
    """World Y component of body +Y axis for quat [N, 4] = (w, x, y, z)."""
    qx = quat[:, 1]
    qz = quat[:, 3]
    return 1.0 - 2.0 * (qx * qx + qz * qz)


def _body_right_y(quat: np.ndarray) -> np.ndarray:
    """World Y component of body +X axis (|ry| ~ 1 when car is on its side)."""
    qw = quat[:, 0]
    qx = quat[:, 1]
    qy = quat[:, 2]
    qz = quat[:, 3]
    return 2.0 * (qx * qy + qw * qz)


def _heading_vel_align_xz(quat: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """2D XZ dot product between car's forward orientation (+Z) and horizontal velocity direction.

    Ignores height (Y) completely. Scaled smoothly to 0 when nearly stationary (h_spd < 5 m/s)
    so standing still cannot farm it. Returns values in [-1, +1].
    """
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    fwd_x = 2.0 * (qx * qz + qw * qy)
    fwd_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    fwd_norm = np.hypot(fwd_x, fwd_z).astype(np.float32) + np.float32(1e-5)
    fx = fwd_x / fwd_norm
    fz = fwd_z / fwd_norm
    vx = vel[:, 0]
    vz = vel[:, 2]
    h_spd = np.hypot(vx, vz).astype(np.float32)
    dot = (fx * vx + fz * vz) / (h_spd + np.float32(1e-5))
    gate = np.clip((h_spd - np.float32(0.5)) / np.float32(4.5), np.float32(0.0), np.float32(1.0))
    return (np.clip(dot, np.float32(-1.0), np.float32(1.0)) * gate).astype(np.float32)


def _is_upright_stable(sim: RocketCarSim, up_y_min: float = 0.85, max_speed: float = 6.0) -> np.ndarray:
    up_y = _body_up_y(sim.quat)
    n_wheels = np.sum(sim.wheel_contact > 0.5, axis=1)
    speed = np.linalg.norm(sim.vel, axis=1)
    ang = np.linalg.norm(sim.angvel, axis=1)
    return (up_y >= up_y_min) & (n_wheels >= 3) & (speed <= max_speed) & (ang <= 2.5)


class LevelEnv:
    """Wraps RocketCarSim with fixed objective success checks, shaped rewards, and curriculum."""

    def __init__(
        self,
        level_name: str,
        num_cars: int,
        seed: int = 42,
        difficulty: float = 0.0,
        reward_weights: dict[str, float] | None = None,
        dynamic_pole: bool = True,
        recovery_spawns: bool = False,
    ) -> None:
        if level_name not in LEVEL_SPECS:
            raise ValueError(f"Unknown level '{level_name}'. Available: {list(LEVEL_SPECS)}")
        self.level_name = level_name
        self.spec = LEVEL_SPECS[level_name]
        self.num_cars = int(num_cars)
        self.seed = int(seed)
        self.difficulty = float(np.clip(difficulty, 0.0, 1.0))
        self.dynamic_pole = bool(dynamic_pole)
        self.recovery_spawns = bool(recovery_spawns)
        self._pole_rng = np.random.default_rng(self.seed + 1337)
        if level_name not in LEVEL_SPECS:
            raise ValueError(f"Unknown level '{level_name}'. Available: {list(LEVEL_SPECS)}")
        self.level_name = level_name
        self.spec = LEVEL_SPECS[level_name]
        self.num_cars = int(num_cars)
        self.seed = int(seed)
        self.difficulty = float(np.clip(difficulty, 0.0, 1.0))

        self.reward_weights = self.spec.default_weights()
        if reward_weights is not None:
            for k, v in reward_weights.items():
                if k in self.reward_weights:
                    self.reward_weights[k] = float(v)

        self.world, self.config = self.spec.build_world(self.difficulty)
        self.vision_holes = np.array(_extract_vision_holes(self.world), dtype=np.float32) if level_name == "level11_vision_holes" else None
        self.proc_waypoints = np.array(_generate_proc_arena_waypoints(self.world, np.random.default_rng(self.seed + 77)), dtype=np.float32) if level_name == "level12_proc_arena" else None
        self.sim = RocketCarSim(
            num_cars=self.num_cars,
            world=self.world,
            config=self.config,
            seed=self.seed,
            auto_reset=True,
        )
        self.goal_np = np.array(self.config.goal_pos, dtype=np.float32)
        self.state = LevelState(self.num_cars)
        # Rolling episode outcome buffers (for metrics & outcome clustering)
        self.ep_successes: list[float] = []
        self.ep_returns: list[float] = []
        self.cur_return = np.zeros(self.num_cars, dtype=np.float32)
        self.reset(seed=self.seed)

    def set_difficulty(self, difficulty: float) -> None:
        """Rebuild world geometry smoothly at new curriculum difficulty (keeps weights)."""
        new_d = float(np.clip(difficulty, 0.0, 1.0))
        if abs(new_d - self.difficulty) < 0.02:
            return
        self.difficulty = new_d
        self.world, self.config = self.spec.build_world(self.difficulty)
        if self.level_name == "level11_vision_holes":
            self.vision_holes = np.array(_extract_vision_holes(self.world), dtype=np.float32)
        if self.level_name == "level12_proc_arena":
            self.proc_waypoints = np.array(_generate_proc_arena_waypoints(self.world, self._pole_rng), dtype=np.float32)
        self.sim = RocketCarSim(
            num_cars=self.num_cars,
            world=self.world,
            config=self.config,
            seed=self.seed,
            auto_reset=True,
        )
        self.goal_np = np.array(self.config.goal_pos, dtype=np.float32)
        self.reset()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.seed = int(seed)
        obs = self.sim.reset(seed=self.seed)
        all_mask = np.ones(self.num_cars, dtype=np.bool_)
        self.state.reset_mask(all_mask, self.sim.pos, self.goal_np)
        self.state.traffic_t = 0.0
        self.cur_return.fill(0.0)
        if self.level_name == "level10_gauntlet":
            self._sync_gauntlet_waypoints(all_mask)
            self.sim.sync_pole_obs()
        if self.level_name == "level9_pole_chase":
            if self.dynamic_pole:
                self._randomize_poles(all_mask)
            else:
                # Deterministic multi-height eval: cover floor + Low + Mid + High islands evenly!
                targets = np.array(
                    [
                        [0.0, 0.72, 16.0],     # floor
                        [-14.0, 3.42, 14.0],   # low island (top y=2.7)
                        [14.0, 5.92, 14.0],    # mid island (top y=5.2)
                        [0.0, 8.42, -16.0],    # high island (top y=7.7)
                    ],
                    dtype=np.float32,
                )
                for i in range(self.num_cars):
                    self.sim.car_goals[i] = targets[i % 4]
                self.state.prev_dist[:] = np.linalg.norm(self.sim.pos - self.sim.car_goals, axis=1).astype(np.float32)
                self.state.prev_vert_err[:] = np.abs(self.sim.car_goals[:, 1] - self.sim.pos[:, 1]).astype(np.float32)
            self.sim.sync_pole_obs()
        if self.level_name == "level11_vision_holes":
            self.sim.car_goals[:, :] = self.goal_np[None, :]
            self.sim.sync_pole_obs()
            if self.vision_holes is not None:
                h0 = self.vision_holes[0]
                self.state.prev_dist[:] = np.linalg.norm(self.sim.pos - h0[None, :], axis=1).astype(np.float32)
        if self.level_name == "level12_proc_arena":
            self._assign_proc_targets(all_mask)
            self.sim.sync_pole_obs()
        if self.level_name in ("level13_suction_lab", "level14_vertical_nav", "level15_omni_proc"):
            self._assign_new_proc_targets(all_mask)
            self.sim.sync_pole_obs()
        return obs

    def randomize_layout(self, seed: int | None = None) -> np.ndarray | None:
        """Procedurally randomize geometry/waypoints in place (level11..level15)."""
        rng = np.random.default_rng(seed) if seed is not None else self._pole_rng
        if self.level_name == "level11_vision_holes":
            holes = randomize_vision_holes(self.world, self.sim._geom, rng, self.difficulty)
            self.vision_holes = np.array(holes, dtype=np.float32)
            return self.reset()
        if self.level_name == "level12_proc_arena":
            wps = randomize_proc_arena(self.world, self.sim._geom, rng, self.difficulty)
            self.proc_waypoints = np.array(wps, dtype=np.float32)
            return self.reset()
        if self.level_name == "level13_suction_lab":
            randomize_suction_lab(self.world, self.sim._geom, rng, self.difficulty)
            return self.reset()
        if self.level_name == "level14_vertical_nav":
            randomize_vertical_nav(self.world, self.sim._geom, rng, self.difficulty)
            return self.reset()
        if self.level_name == "level15_omni_proc":
            randomize_omni_proc(self.world, self.sim._geom, rng, self.difficulty)
            return self.reset()
        return None

    def _assign_new_proc_targets(self, mask: np.ndarray) -> None:
        """Assign 1-step procedural exercises for level13 (suction), level14 (vertical), and level15 (omni)."""
        idxs = np.nonzero(mask)[0]
        if idxs.size == 0:
            return
        if self.level_name == "level13_suction_lab":
            assign_suction_lab_exercises(self.world, self.sim, self.state, idxs, self._pole_rng)
        elif self.level_name == "level14_vertical_nav":
            assign_vertical_nav_exercises(self.world, self.sim, self.state, idxs, self._pole_rng)
        elif self.level_name == "level15_omni_proc":
            assign_omni_proc_exercises(self.world, self.sim, self.state, idxs, self._pole_rng)

    def _assign_proc_targets(self, mask: np.ndarray) -> None:
        """Assign each car in `mask` ONE focused 1-step 3D exercise (islands/air/floor + 25% random suction)."""
        idxs = np.nonzero(mask)[0]
        if idxs.size == 0:
            return
        islands = _get_proc_arena_islands(self.world)
        suction_spots = _get_proc_arena_suction_spots(self.world)
        for ci in idxs:
            ci_i = int(ci)
            # 35% of exercises spawn on top of a random floating island; 65% on the main floor
            if islands and self._pole_rng.random() < 0.35:
                ix, iy, iz, ihx, ihz = islands[int(self._pole_rng.integers(0, len(islands)))]
                self.sim.pos[ci_i, 0] = float(self._pole_rng.uniform(ix - ihx * 0.55, ix + ihx * 0.55))
                self.sim.pos[ci_i, 1] = iy + 0.72
                self.sim.pos[ci_i, 2] = float(self._pole_rng.uniform(iz - ihz * 0.55, iz + ihz * 0.55))
            else:
                self.sim.pos[ci_i, 0] = float(self._pole_rng.uniform(-24.0, 24.0))
                self.sim.pos[ci_i, 1] = 0.72
                self.sim.pos[ci_i, 2] = float(self._pole_rng.uniform(-24.0, 24.0))
            pt, is_suc = sample_proc_arena_target(islands, self.sim.pos[ci_i], self._pole_rng, suction_spots=suction_spots)
            self.sim.car_goals[ci_i, :] = pt
            self.state.side_at_gate[ci_i] = is_suc
            d0 = float(np.linalg.norm(self.sim.pos[ci_i] - pt))
            self.state.prev_dist[ci_i] = d0
            self.state.prev_vert_err[ci_i] = abs(float(pt[1]) - float(self.sim.pos[ci_i, 1]))
            self.state.prev_h_cap[ci_i] = max(10.0, d0)  # store initial distance for fair normalized speed bonus!

    def _sync_gauntlet_waypoints(self, mask: np.ndarray | None = None) -> None:
        """Set each car's active target pole (sim.car_goals) to its current gauntlet waypoint."""
        wps = _get_gauntlet_course().waypoints
        if mask is None:
            idxs = np.arange(self.num_cars)
        else:
            idxs = np.nonzero(mask)[0]
        if idxs.size == 0:
            return
        max_i = len(wps) - 1
        for idx in idxs:
            wi = min(int(self.state.wp_idx[idx]), max_i)
            wx, wy, wz = wps[wi].pos
            self.sim.car_goals[idx, 0] = wx
            self.sim.car_goals[idx, 1] = wy
            self.sim.car_goals[idx, 2] = wz
            self.state.prev_dist[idx] = float(np.linalg.norm(self.sim.pos[idx] - self.sim.car_goals[idx]))
            self.state.prev_vert_err[idx] = abs(wy - float(self.sim.pos[idx, 1]))
        self.sim.sync_pole_obs()

    def _randomize_poles(self, mask: np.ndarray) -> None:
        """Relocate poles across 3 floating islands of different heights (75%) and main floor (25%)."""
        idxs = np.nonzero(mask)[0]
        if idxs.size == 0:
            return
        # (center_x, center_z, half_span, pole_y)
        islands = (
            (-14.0, 14.0, 5.5, 3.42),   # Low island (top y=2.7)
            (14.0, 14.0, 6.0, 5.92),    # Mid island (top y=5.2)
            (0.0, -16.0, 5.5, 8.42),    # High island (top y=7.7)
        )
        for idx in idxs:
            cx, cz = float(self.sim.pos[idx, 0]), float(self.sim.pos[idx, 2])
            if self._pole_rng.random() < 0.75:
                isl = islands[int(self._pole_rng.integers(0, len(islands)))]
                gx = float(self._pole_rng.uniform(isl[0] - isl[2], isl[0] + isl[2]))
                gz = float(self._pole_rng.uniform(isl[1] - isl[2], isl[1] + isl[2]))
                gy = isl[3]
            else:
                gy = 0.72
                gx, gz = 0.0, 16.0
                for _ in range(16):
                    cx_g = float(self._pole_rng.uniform(-24.0, 24.0))
                    cz_g = float(self._pole_rng.uniform(-24.0, 24.0))
                    in_shadow = any(abs(cx_g - ix) <= hs + 3.0 and abs(cz_g - iz) <= hs + 3.0 for ix, iz, hs, _ in islands)
                    if not in_shadow and math.hypot(cx_g - cx, cz_g - cz) >= 7.0:
                        gx, gz = cx_g, cz_g
                        break
            self.sim.car_goals[idx, 0] = gx
            self.sim.car_goals[idx, 1] = gy
            self.sim.car_goals[idx, 2] = gz
            self.state.prev_dist[idx] = float(np.linalg.norm(self.sim.pos[idx] - self.sim.car_goals[idx]))
            self.state.prev_vert_err[idx] = abs(gy - float(self.sim.pos[idx, 1]))
            self.state.pole_hold_steps[idx] = 0
            self.state.pole_timer[idx] = 0
            self.state.post_reach_delay[idx] = -1
            self.state.relocate_after[idx] = int(self._pole_rng.integers(80, 220))
        self.sim.sync_pole_obs()

    def _update_dynamic_traffic(self) -> None:
        """Move truck & oncoming bus OBBs in level8_overtake without reallocating."""
        if self.level_name != "level8_overtake":
            return
        dt = 1.0 / self.config.policy_hz
        self.state.traffic_t += dt
        t = self.state.traffic_t
        bc = self.sim._geom["box_center"]
        # Index 1: slow truck with trailer in right lane (x=0, moving +Z at 5 m/s, wraps)
        # Index 2: oncoming bus in left lane (x=+4.2, moving -Z at 10 m/s, wraps)
        if bc.shape[0] >= 3:
            truck_z = 16.0 + (t * 5.0) % 45.0
            bus_z = 68.0 - (t * 10.0) % 68.0
            bc[1, 2] = np.float32(truck_z)
            bc[2, 2] = np.float32(bus_z)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Step simulator and compute (obs, reward, terminated, truncated, info).

        `info` contains `success` (bool[N]), `reward_terms` (mean scalar per term),
        and `features` (final state summary for any cars that finished this step).
        """
        self._update_dynamic_traffic()

        # Capture pre-step state before auto-reset overwrites finished cars
        pre_pos = self.sim.pos.copy()
        pre_vel = self.sim.vel.copy()
        pre_quat = self.sim.quat.copy()
        pre_ang = self.sim.angvel.copy()
        pre_wc = self.sim.wheel_contact.copy()
        pre_suc = self.sim.suction_strength.copy()

        # Temporarily disable auto_reset so we can compute exact terminal reward/success on final pose
        prev_ar = self.sim.auto_reset
        self.sim.auto_reset = False
        obs, _, raw_term, raw_trunc = self.sim.step(actions)
        self.sim.auto_reset = prev_ar

        pos = self.sim.pos
        vel = self.sim.vel
        quat = self.sim.quat
        ang = self.sim.angvel
        dt = float(1.0 / self.config.policy_hz)
        st = self.state
        st.sim_time += dt

        # Detect NaNs / falls from simulator termination flag
        nan_mask = ~np.all(np.isfinite(pos), axis=1) | ~np.all(np.isfinite(vel), axis=1) | ~np.all(np.isfinite(quat), axis=1)
        fell_mask = (pos[:, 1] < self.config.fall_y_threshold) | nan_mask

        # Update tracking metrics
        up_y = _body_up_y(quat)
        n_wheels = np.sum(self.sim.wheel_contact > 0.5, axis=1)
        st.max_height = np.maximum(st.max_height, pos[:, 1])
        st.airborne_ever |= (n_wheels == 0) & (pos[:, 1] > 1.2)
        st.cum_pitch += ang[:, 0] * dt
        st.cum_roll += ang[:, 2] * dt
        st.prev_up_y = up_y

        # Evaluate FIXED success function & per-term shaped reward
        rew, terms, level_success, level_fail = self.spec.compute_reward_and_success(
            self, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions
        )
        rew = np.where(np.isfinite(rew), rew, np.float32(-10.0)).astype(np.float32)

        terminated = level_success | level_fail | fell_mask
        truncated = (~terminated) & (self.sim.step_count >= self.config.max_episode_steps)
        done = terminated | truncated

        self.cur_return += rew
        finished_indices = np.nonzero(done)[0]
        finished_features: list[dict[str, float]] = []

        if finished_indices.size > 0:
            for idx in finished_indices:
                self.ep_successes.append(float(level_success[idx]))
                self.ep_returns.append(float(self.cur_return[idx]))
                finished_features.append(
                    {
                        "final_x": float(pos[idx, 0]),
                        "final_y": float(pos[idx, 1]),
                        "final_z": float(pos[idx, 2]),
                        "dist_goal": float(np.linalg.norm(pos[idx] - self.goal_np)),
                        "dist_start": float(np.linalg.norm(pos[idx] - st.start_pos[idx])),
                        "max_height": float(st.max_height[idx]),
                        "pitch_deg": float(math.degrees(abs(st.cum_pitch[idx]))),
                        "roll_deg": float(math.degrees(abs(st.cum_roll[idx]))),
                        "up_y": float(up_y[idx]),
                        "speed": float(np.linalg.norm(vel[idx])),
                        "ceiling_s": float(st.ceiling_held_steps[idx] * dt),
                        "success": float(level_success[idx]),
                        "fell": float(fell_mask[idx]),
                        "steps": float(self.sim.step_count[idx]),
                    }
                )
            if len(self.ep_successes) > 2000:
                self.ep_successes = self.ep_successes[-2000:]
                self.ep_returns = self.ep_returns[-2000:]

            # Reset ONLY finished cars in place without disturbing running cars
            self._partial_reset(done)

        info = {
            "success": level_success,
            "failed": level_fail | fell_mask,
            "reward_terms": {k: float(np.mean(v)) for k, v in terms.items()},
            "finished_features": finished_features,
            "done_count": int(finished_indices.size),
        }
        return self.sim.obs, rew, terminated, truncated, info

    def _partial_reset(self, mask: np.ndarray) -> None:
        """Reset cars where mask is True using deterministic per-car RNG stream."""
        idxs = np.nonzero(mask)[0]
        if idxs.size == 0:
            return
        cfg = self.config
        rng_vals = (self.sim.rng_state[idxs, 0].astype(np.float32) / np.float32(2**32)) * 2.0 - 1.0
        rng_vals2 = (self.sim.rng_state[idxs, 1].astype(np.float32) / np.float32(2**32)) * 2.0 - 1.0
        rng_vals3 = (self.sim.rng_state[idxs, 2].astype(np.float32) / np.float32(2**32)) * 2.0 - 1.0
        # Advance simple LCG mix on those slots so subsequent resets differ deterministically
        self.sim.rng_state[idxs, 0] = (self.sim.rng_state[idxs, 0] * np.uint32(1664525) + np.uint32(1013904223))
        self.sim.rng_state[idxs, 1] = (self.sim.rng_state[idxs, 1] * np.uint32(22695477) + np.uint32(1))
        self.sim.rng_state[idxs, 2] = (self.sim.rng_state[idxs, 2] * np.uint32(1103515245) + np.uint32(12345))

        sx, sy, sz = cfg.spawn_pos
        self.sim.pos[idxs, 0] = sx + rng_vals * cfg.spawn_pos_noise
        self.sim.pos[idxs, 1] = sy
        self.sim.pos[idxs, 2] = sz + rng_vals2 * cfg.spawn_pos_noise

        yaw = rng_vals3 * cfg.spawn_yaw_noise
        self.sim.quat[idxs, 0] = np.cos(0.5 * yaw)
        self.sim.quat[idxs, 1] = 0.0
        self.sim.quat[idxs, 2] = np.sin(0.5 * yaw)
        self.sim.quat[idxs, 3] = 0.0

        self.sim.vel[idxs] = 0.0
        self.sim.angvel[idxs] = 0.0
        self.sim.wheel_comp[idxs] = 0.0
        self.sim.wheel_contact[idxs] = 0.0
        self.sim.wheel_spin[idxs] = 0.0
        self.sim.wheel_steer[idxs] = 0.0
        self.sim.suction_strength[idxs] = 0.0
        self.sim.suction_normal[idxs] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.sim.thruster_level[idxs] = 0.0
        self.sim.hull_collision[idxs] = 0.0
        self.sim.prev_action[idxs] = 0.0
        self.sim.step_count[idxs] = 0
        self.sim.terminated[idxs] = False
        self.sim.truncated[idxs] = False
        self.sim.done[idxs] = False

        # Recompute goal & pose portion of obs quickly (full rays update next step)
        self.sim.obs[idxs, :6] = 0.0
        self.sim.obs[idxs, 6] = 0.0
        self.sim.obs[idxs, 7] = -1.0
        self.sim.obs[idxs, 8] = 0.0
        self.sim.obs[idxs, 12] = np.float32(sy / 20.0)
        self.sim.obs[idxs, 13:27] = 0.0
        self.sim.obs[idxs, 43:50] = 0.0

        self.state.reset_mask(mask, self.sim.pos, self.goal_np)
        if self.level_name == "level12_proc_arena":
            self._assign_proc_targets(mask)
            self.sim.sync_pole_obs()
        if self.level_name in ("level13_suction_lab", "level14_vertical_nav", "level15_omni_proc"):
            self._assign_new_proc_targets(mask)
            self.sim.sync_pole_obs()
        if self.level_name == "level10_gauntlet":
            self._sync_gauntlet_waypoints(mask)
            if self.recovery_spawns:
                n_r = idxs.size
                u = self._pole_rng.random(n_r)
                # 10% under-platform recovery, 50% random mid-course stage curriculum, 40% real start (WP 0)
                rec_mask = u < 0.10
                stage_mask = (u >= 0.10) & (u < 0.60)
                rec_idxs = idxs[rec_mask]
                if rec_idxs.size > 0:
                    side = np.where(self._pole_rng.random(rec_idxs.size) < 0.5, -1.0, 1.0).astype(np.float32)
                    self.sim.pos[rec_idxs, 0] = side * self._pole_rng.uniform(4.2, 8.5, size=rec_idxs.size).astype(np.float32)
                    self.sim.pos[rec_idxs, 1] = self._pole_rng.uniform(-2.8, -0.6, size=rec_idxs.size).astype(np.float32)
                    self.sim.pos[rec_idxs, 2] = self._pole_rng.uniform(2.0, 22.0, size=rec_idxs.size).astype(np.float32)
                    tilt = self._pole_rng.uniform(-0.25, 0.25, size=rec_idxs.size).astype(np.float32)
                    ryaw = self._pole_rng.uniform(-0.35, 0.35, size=rec_idxs.size).astype(np.float32)
                    cy, sy_q = np.cos(0.5 * ryaw), np.sin(0.5 * ryaw)
                    cr, sr = np.cos(0.5 * tilt), np.sin(0.5 * tilt)
                    self.sim.quat[rec_idxs, 0] = cy * cr
                    self.sim.quat[rec_idxs, 1] = 0.0
                    self.sim.quat[rec_idxs, 2] = sy_q * cr
                    self.sim.quat[rec_idxs, 3] = cy * sr
                    self.sim.obs[rec_idxs, 12] = self.sim.pos[rec_idxs, 1] / np.float32(20.0)
                    self.state.prev_dist[rec_idxs] = np.linalg.norm(
                        self.sim.pos[rec_idxs] - self.sim.car_goals[rec_idxs], axis=1
                    ).astype(np.float32)
                    self.state.prev_vert_err[rec_idxs] = np.abs(
                        self.sim.car_goals[rec_idxs, 1] - self.sim.pos[rec_idxs, 1]
                    ).astype(np.float32)

                st_idxs = idxs[stage_mask]
                if st_idxs.size > 0:
                    wps = _get_gauntlet_course().waypoints
                    n_wp = len(wps)
                    # Build safe spawn poses just behind each module's entry waypoint (auto-adapts to course!)
                    anchors: list[tuple[int, float, float, float]] = [
                        (1, 0.0, 0.72, 26.0),     # before narrow_slalom #1
                        (2, 3.0, 0.72, 35.5),     # before narrow_slalom #2
                        (3, 0.0, 0.72, 46.0),     # before jump_gap
                        (5, 0.0, 3.22, 65.0),     # before wall_hole
                        (7, 0.0, 3.22, 89.0),     # before side_wall_bank
                        (9, 0.0, 3.22, 108.0),    # before ceiling_tunnel
                        (11, 0.0, 3.22, 127.0),   # before curved_ramp
                        (13, 0.0, 9.12, 146.5),   # before elevated_finish
                    ]
                    valid_anchors = [a for a in anchors if a[0] < n_wp]
                    if valid_anchors and _get_gauntlet_course().name == "gemma_gauntlet":
                        picks = self._pole_rng.integers(0, len(valid_anchors), size=st_idxs.size)
                        for k_i, car_idx in enumerate(st_idxs):
                            wi, ax, ay, az = valid_anchors[int(picks[k_i])]
                            self.state.wp_idx[car_idx] = wi
                            self.state.max_wp_idx[car_idx] = wi
                            self.sim.pos[car_idx, 0] = ax + float(self._pole_rng.uniform(-0.8, 0.8))
                            self.sim.pos[car_idx, 1] = ay
                            self.sim.pos[car_idx, 2] = az + float(self._pole_rng.uniform(-0.8, 0.8))
                            self.sim.quat[car_idx, 0] = 1.0
                            self.sim.quat[car_idx, 1] = 0.0
                            self.sim.quat[car_idx, 2] = 0.0
                            self.sim.quat[car_idx, 3] = 0.0
                            self.sim.obs[car_idx, 12] = np.float32(ay / 20.0)
                        st_mask = np.zeros(self.num_cars, dtype=np.bool_)
                        st_mask[st_idxs] = True
                        self._sync_gauntlet_waypoints(st_mask)
            self.sim.sync_pole_obs()
        if self.level_name == "level9_pole_chase":
            if self.dynamic_pole:
                self._randomize_poles(mask)
            else:
                self.sim.car_goals[idxs] = self.goal_np[None, :]
                self.state.prev_dist[idxs] = np.linalg.norm(self.sim.pos[idxs] - self.sim.car_goals[idxs], axis=1).astype(np.float32)
            self.sim.sync_pole_obs()
        self.cur_return[idxs] = 0.0


@dataclass(frozen=True)
class LevelSpec:
    name: str
    objective_text: str
    weight_bounds: dict[str, WeightBound]
    build_world: Callable[[float], tuple[WorldGeometry, SimConfig]]
    compute_reward_and_success: Callable[..., tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]]

    def default_weights(self) -> dict[str, float]:
        return {k: v.default for k, v in self.weight_bounds.items()}


# ---------------------------------------------------------------------------
# Level 1: Drive to the light
# ---------------------------------------------------------------------------
def _build_level1(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    w = WorldGeometry.flat_platform(width=36.0, length=80.0, thickness=1.0)
    goal_z = 22.0 + 18.0 * difficulty
    goal_x = 0.0 if difficulty < 0.2 else 6.0 * difficulty * math.sin(1.7)
    cfg = SimConfig(
        spawn_pos=(0.0, 0.72, 0.0),
        spawn_pos_noise=1.5,
        spawn_yaw_noise=0.4 + 0.5 * difficulty,
        goal_pos=(goal_x, 0.72, goal_z),
        goal_radius=3.2,
        max_episode_steps=240,
    )
    return w, cfg


def _rew_level1(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    dist = np.linalg.norm(pos - env.goal_np[None, :], axis=1).astype(np.float32)
    delta_dist = env.state.prev_dist - dist
    env.state.prev_dist = dist

    success = (dist <= env.config.goal_radius) & (~fell_mask)
    fail = np.zeros_like(success)

    r_prog = wt["w_progress"] * delta_dist
    r_time = np.full_like(dist, -wt["w_time"])
    r_succ = wt["w_success"] * success.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_ctrl = -wt["w_ctrl"] * np.mean(actions * actions, axis=1).astype(np.float32)

    rew = r_prog + r_time + r_succ + r_fall + r_ctrl
    terms = {"progress": r_prog, "time": r_time, "success": r_succ, "fall": r_fall, "ctrl": r_ctrl}
    return rew, terms, success, fail


# ---------------------------------------------------------------------------
# Level 2: Jump a wall and land
# ---------------------------------------------------------------------------
def _build_level2(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    w = WorldGeometry.flat_platform(width=30.0, length=80.0, thickness=1.0)
    wall_h = 1.6 + 2.6 * difficulty  # 1.6 m -> 4.2 m
    w.add_box(center=(0.0, 0.5 * wall_h, 16.0), half_extents=(14.0, 0.5 * wall_h, 0.35))
    cfg = SimConfig(
        spawn_pos=(0.0, 0.72, 0.0),
        spawn_pos_noise=0.5,
        spawn_yaw_noise=0.1,
        goal_pos=(0.0, 0.72, 32.0),
        goal_radius=4.5,
        max_episode_steps=300,
    )
    return w, cfg


def _rew_level2(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    dist = np.linalg.norm(pos - env.goal_np[None, :], axis=1).astype(np.float32)
    delta_dist = env.state.prev_dist - dist
    env.state.prev_dist = dist

    # Capped potential-based height shaping before wall (no flying off forever)
    wall_h = 1.6 + 2.6 * env.difficulty
    over_wall = (pre_pos[:, 2] < 16.0) & (pos[:, 2] >= 16.0) & (pos[:, 1] > wall_h + 0.3)
    env.state.passed_gate |= over_wall
    stable = _is_upright_stable(env.sim, up_y_min=0.85, max_speed=10.0) & env.state.passed_gate
    env.state.stable_land_steps = np.where(stable, env.state.stable_land_steps + 1, 0)

    success = (env.state.stable_land_steps >= 10) & (pos[:, 2] > 20.0) & (~fell_mask)
    fail = np.zeros_like(success)

    up_y = _body_up_y(env.sim.quat)
    h_cap = np.minimum(np.maximum(0.0, pos[:, 1] - 0.7), wall_h + 1.8)
    d_h = h_cap - env.state.prev_h_cap
    env.state.prev_h_cap = h_cap
    before_wall = (~env.state.passed_gate).astype(np.float32)
    r_prog = wt["w_progress"] * delta_dist
    r_height = wt["w_height"] * d_h * before_wall
    r_gate = wt["w_gate"] * over_wall.astype(np.float32)
    r_upright = 0.05 * np.maximum(0.0, up_y) * env.state.passed_gate.astype(np.float32)
    r_succ = wt["w_success"] * success.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    rew = r_prog + r_height + r_gate + r_upright + r_succ + r_fall + r_time
    terms = {"progress": r_prog, "height": r_height, "gate": r_gate, "upright": r_upright, "success": r_succ, "fall": r_fall, "time": r_time}
    return rew, terms, success, fail


# ---------------------------------------------------------------------------
# Level 3: Flip — take off, rotate once, land upright near the start
# ---------------------------------------------------------------------------
def _build_level3(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    w = WorldGeometry.flat_platform(width=44.0, length=44.0, thickness=1.0)
    # Shift floor center to z=0 for flip
    w = WorldGeometry()
    w.add_box(center=(0.0, -0.5, 0.0), half_extents=(22.0, 0.5, 22.0))
    cfg = SimConfig(
        spawn_pos=(0.0, 0.72, 0.0),
        spawn_pos_noise=0.25,
        spawn_yaw_noise=0.05,
        goal_pos=(0.0, 0.72, 0.0),
        goal_radius=6.0 - 2.0 * difficulty,  # 6m -> 4m near start
        max_episode_steps=210,  # 7 seconds
    )
    return w, cfg


def _rew_level3(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    ang = env.sim.angvel
    up_y = _body_up_y(env.sim.quat)
    dt = float(1.0 / env.config.policy_hz)

    rot_rad = np.maximum(np.abs(env.state.cum_pitch), np.abs(env.state.cum_roll))
    # Target rotation 2*pi (360 deg). Fixed success: rotated >= 300 deg, airborne, landed upright near start & held 12 ticks.
    flipped_enough = rot_rad >= (math.radians(300.0))
    dist_start = np.linalg.norm(pos - env.state.start_pos, axis=1).astype(np.float32)
    near_start = dist_start <= env.config.goal_radius

    landed_stable = _is_upright_stable(env.sim, up_y_min=0.82, max_speed=8.0) & flipped_enough & env.state.airborne_ever & near_start
    env.state.stable_land_steps = np.where(landed_stable, env.state.stable_land_steps + 1, 0)

    success = (env.state.stable_land_steps >= 12) & (~fell_mask)
    fail = np.zeros_like(success)

    # Potential-based flip rotation progress (strictly capped at 2*pi, zero farming!)
    cur_rot = np.minimum(rot_rad, 2.0 * math.pi)
    d_rot = np.maximum(0.0, cur_rot - env.state.prev_rot_rad)
    env.state.prev_rot_rad = np.maximum(env.state.prev_rot_rad, cur_rot)

    # Potential-based takeoff height (capped at 4.5 m, only before flip completes; penalize soaring too high)
    h_cap = np.minimum(np.maximum(0.0, pos[:, 1] - 0.72), 4.5)
    d_h = h_cap - env.state.prev_h_cap
    env.state.prev_h_cap = h_cap
    too_high = np.maximum(0.0, pos[:, 1] - 7.0)

    # Reward returning down & upright near start after completing flip
    post_flip = flipped_enough.astype(np.float32)
    near_floor = (pos[:, 1] < 2.2).astype(np.float32)
    r_height = wt["w_height"] * d_h * (~flipped_enough).astype(np.float32) - 0.05 * too_high
    r_rot = wt["w_rot"] * d_rot
    r_upright = wt["w_upright"] * np.maximum(0.0, up_y) * post_flip * (0.04 + 0.16 * near_floor)
    # Pull back toward start & down to floor after flip completes
    d_goal = np.linalg.norm(pos - env.state.start_pos, axis=1).astype(np.float32)
    r_near = -wt["w_dist"] * d_goal * (0.01 + 0.03 * post_flip)
    r_succ = wt["w_success"] * success.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist_start, -wt["w_time"])
    r_ctrl = -wt["w_ctrl"] * np.mean(actions * actions, axis=1).astype(np.float32)

    rew = r_height + r_rot + r_upright + r_near + r_succ + r_fall + r_time + r_ctrl
    terms = {
        "height": r_height,
        "rot": r_rot,
        "upright": r_upright,
        "dist": r_near,
        "success": r_succ,
        "fall": r_fall,
        "time": r_time,
        "ctrl": r_ctrl,
    }
    return rew, terms, success, fail


# ---------------------------------------------------------------------------
# Level 4: Fly through a shrinking hole
# ---------------------------------------------------------------------------
def _build_level4(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    w = WorldGeometry.flat_platform(width=36.0, length=80.0, thickness=1.0)
    # Wall at z=20 with rectangular hole centered at (0, 4.5, 20)
    hole_hw = 3.2 - 1.8 * difficulty   # half-width: 3.2m -> 1.4m (car half-width ~0.96m)
    hole_hh = 2.6 - 1.6 * difficulty   # half-height: 2.6m -> 1.0m (car half-height ~0.55m)
    hole_y = 4.5
    wall_z = 20.0
    wall_t = 0.4
    # Left panel
    w.add_box(center=(-(hole_hw + 8.0), 6.0, wall_z), half_extents=(8.0, 6.0, wall_t))
    # Right panel
    w.add_box(center=(+(hole_hw + 8.0), 6.0, wall_z), half_extents=(8.0, 6.0, wall_t))
    # Bottom panel
    bot_h = hole_y - hole_hh
    w.add_box(center=(0.0, 0.5 * bot_h, wall_z), half_extents=(hole_hw, 0.5 * bot_h, wall_t))
    # Top panel
    top_y0 = hole_y + hole_hh
    w.add_box(center=(0.0, top_y0 + 3.0, wall_z), half_extents=(hole_hw, 3.0, wall_t))
    cfg = SimConfig(
        spawn_pos=(0.0, 0.72, 0.0),
        goal_pos=(0.0, 0.72, 34.0),
        goal_radius=4.5,
        max_episode_steps=300,
    )
    return w, cfg


def _rew_level4(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    hole_hw = 3.2 - 1.8 * env.difficulty
    hole_hh = 2.6 - 1.6 * env.difficulty
    hole_center = np.array([0.0, 4.5, 20.0], dtype=np.float32)

    crossed = (pre_pos[:, 2] < 20.0) & (pos[:, 2] >= 20.0)
    in_hole = crossed & (np.abs(pos[:, 0]) < hole_hw + 0.1) & (np.abs(pos[:, 1] - 4.5) < hole_hh + 0.1)
    env.state.passed_gate |= in_hole

    target = np.where(env.state.passed_gate[:, None], env.goal_np[None, :], hole_center[None, :])
    dist = np.linalg.norm(pos - target, axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist, -5.0, 5.0)
    env.state.prev_dist = dist

    stable = _is_upright_stable(env.sim, up_y_min=0.82, max_speed=12.0) & env.state.passed_gate
    env.state.stable_land_steps = np.where(stable, env.state.stable_land_steps + 1, 0)
    success = (env.state.stable_land_steps >= 10) & (~fell_mask)
    fail = np.zeros_like(success)

    r_prog = wt["w_progress"] * delta_dist
    r_gate = wt["w_gate"] * in_hole.astype(np.float32)
    r_succ = wt["w_success"] * success.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    rew = r_prog + r_gate + r_succ + r_fall + r_time
    terms = {"progress": r_prog, "gate": r_gate, "success": r_succ, "fall": r_fall, "time": r_time}
    return rew, terms, success, fail


# ---------------------------------------------------------------------------
# Level 5: Fly through a vertical slit (fits only on its side)
# ---------------------------------------------------------------------------
def _build_level5(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    w = WorldGeometry.flat_platform(width=36.0, length=80.0, thickness=1.0)
    slit_hw = 1.35 - 0.50 * difficulty  # 1.35m -> 0.85m (smaller than car width 1.92m, fits car height 1.07m on side!)
    slit_hh = 2.8
    slit_y = 4.5
    wall_z = 20.0
    wall_t = 0.35
    w.add_box(center=(-(slit_hw + 8.0), 6.0, wall_z), half_extents=(8.0, 6.0, wall_t))
    w.add_box(center=(+(slit_hw + 8.0), 6.0, wall_z), half_extents=(8.0, 6.0, wall_t))
    bot_h = slit_y - slit_hh
    w.add_box(center=(0.0, 0.5 * bot_h, wall_z), half_extents=(slit_hw, 0.5 * bot_h, wall_t))
    w.add_box(center=(0.0, slit_y + slit_hh + 3.0, wall_z), half_extents=(slit_hw, 3.0, wall_t))
    cfg = SimConfig(spawn_pos=(0.0, 0.72, 0.0), goal_pos=(0.0, 0.72, 34.0), goal_radius=4.5, max_episode_steps=300)
    return w, cfg


def _rew_level5(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    slit_hw = 1.35 - 0.50 * env.difficulty
    slit_center = np.array([0.0, 4.5, 20.0], dtype=np.float32)

    right_y = np.abs(_body_right_y(env.sim.quat))  # ~1 when rolled 90 deg on side
    crossed = (pre_pos[:, 2] < 20.0) & (pos[:, 2] >= 20.0)
    in_slit = crossed & (np.abs(pos[:, 0]) < slit_hw + 0.1) & (np.abs(pos[:, 1] - 4.5) < 2.9)
    env.state.passed_gate |= in_slit
    env.state.side_at_gate |= in_slit & (right_y > 0.75)

    target = np.where(env.state.passed_gate[:, None], env.goal_np[None, :], slit_center[None, :])
    dist = np.linalg.norm(pos - target, axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist, -5.0, 5.0)
    env.state.prev_dist = dist

    stable = _is_upright_stable(env.sim, up_y_min=0.80, max_speed=12.0) & env.state.passed_gate
    env.state.stable_land_steps = np.where(stable, env.state.stable_land_steps + 1, 0)
    success = (env.state.stable_land_steps >= 10) & (~fell_mask)
    fail = np.zeros_like(success)

    r_prog = wt["w_progress"] * delta_dist
    r_roll = wt["w_roll"] * right_y * (~env.state.passed_gate).astype(np.float32) * (pos[:, 1] > 2.2).astype(np.float32) * (pos[:, 2] > 10.0).astype(np.float32) * 0.08
    r_gate = wt["w_gate"] * in_slit.astype(np.float32)
    r_succ = wt["w_success"] * success.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    rew = r_prog + r_roll + r_gate + r_succ + r_fall + r_time
    terms = {"progress": r_prog, "roll": r_roll, "gate": r_gate, "success": r_succ, "fall": r_fall, "time": r_time}
    return rew, terms, success, fail


# ---------------------------------------------------------------------------
# Level 6: Stick to the ceiling, then come back down and land
# ---------------------------------------------------------------------------
def _build_level6(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    w = WorldGeometry.flat_platform(width=36.0, length=80.0, thickness=1.0)
    ceil_y = 6.5 + 2.0 * difficulty  # bottom face of ceiling slab
    w.add_box(center=(0.0, ceil_y + 0.5, 20.0), half_extents=(14.0, 0.5, 16.0))
    cfg = SimConfig(spawn_pos=(0.0, 0.72, 0.0), goal_pos=(0.0, 0.72, 32.0), goal_radius=5.0, max_episode_steps=360)
    return w, cfg


def _rew_level6(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    up_y = _body_up_y(env.sim.quat)
    ceil_y = 6.5 + 2.0 * env.difficulty
    on_ceiling = (pos[:, 1] > ceil_y - 1.5) & (up_y < -0.6) & (env.sim.suction_strength > 0.3)
    env.state.ceiling_held_steps += on_ceiling.astype(np.int32)
    touched_ceiling = env.state.ceiling_held_steps >= 15

    stable_floor = _is_upright_stable(env.sim, up_y_min=0.85, max_speed=10.0) & (pos[:, 1] < 2.0) & touched_ceiling
    env.state.stable_land_steps = np.where(stable_floor, env.state.stable_land_steps + 1, 0)
    success = (env.state.stable_land_steps >= 10) & (~fell_mask)
    fail = np.zeros_like(success)

    dist_goal = np.linalg.norm(pos - env.goal_np[None, :], axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist_goal, -5.0, 5.0)
    env.state.prev_dist = dist_goal

    r_ceil = wt["w_ceiling"] * on_ceiling.astype(np.float32) * 0.5
    r_height = wt["w_height"] * np.minimum(pos[:, 1], ceil_y) * (~touched_ceiling).astype(np.float32) * 0.03
    r_prog = wt["w_progress"] * delta_dist * touched_ceiling.astype(np.float32)
    r_succ = wt["w_success"] * success.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist_goal, -wt["w_time"])
    rew = r_ceil + r_height + r_prog + r_succ + r_fall + r_time
    terms = {"ceiling": r_ceil, "height": r_height, "progress": r_prog, "success": r_succ, "fall": r_fall, "time": r_time}
    return rew, terms, success, fail


# ---------------------------------------------------------------------------
# Level 7: Land in the only free parking spot
# ---------------------------------------------------------------------------
def _build_level7(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    w = WorldGeometry.flat_platform(width=36.0, length=80.0, thickness=1.0)
    # Row of parked vehicles at z=24 leaving only the center slot free (shrinks with difficulty)
    slot_hw = 2.6 - 0.9 * difficulty  # 2.6m -> 1.7m
    w.add_box(center=(-(slot_hw + 2.5), 1.0, 24.0), half_extents=(1.3, 1.0, 2.8))
    w.add_box(center=(+(slot_hw + 2.5), 1.0, 24.0), half_extents=(1.3, 1.0, 2.8))
    w.add_box(center=(-(slot_hw + 6.5), 1.0, 24.0), half_extents=(1.3, 1.0, 2.8))
    w.add_box(center=(+(slot_hw + 6.5), 1.0, 24.0), half_extents=(1.3, 1.0, 2.8))
    # Back curb
    w.add_box(center=(0.0, 0.7, 28.0), half_extents=(12.0, 0.7, 0.35))
    cfg = SimConfig(spawn_pos=(0.0, 3.5, 4.0), goal_pos=(0.0, 0.72, 24.0), goal_radius=slot_hw, max_episode_steps=270)
    return w, cfg


def _rew_level7(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    slot_hw = 2.6 - 0.9 * env.difficulty
    dist = np.linalg.norm(pos - env.goal_np[None, :], axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist, -5.0, 5.0)
    env.state.prev_dist = dist

    in_slot = (np.abs(pos[:, 0]) <= slot_hw) & (np.abs(pos[:, 2] - 24.0) <= 3.0) & (pos[:, 1] < 2.0)
    parked = in_slot & _is_upright_stable(env.sim, up_y_min=0.90, max_speed=2.5)
    env.state.stable_land_steps = np.where(parked, env.state.stable_land_steps + 1, 0)
    success = (env.state.stable_land_steps >= 15) & (~fell_mask)
    fail = np.zeros_like(success)

    r_prog = wt["w_progress"] * delta_dist
    r_slot = wt["w_slot"] * in_slot.astype(np.float32) * 0.03 * (~parked).astype(np.float32)
    r_succ = wt["w_success"] * success.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    rew = r_prog + r_slot + r_succ + r_fall + r_time
    terms = {"progress": r_prog, "slot": r_slot, "success": r_succ, "fall": r_fall, "time": r_time}
    return rew, terms, success, fail


# ---------------------------------------------------------------------------
# Level 8: Overtake a truck without hitting the oncoming bus
# ---------------------------------------------------------------------------
def _build_level8(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    w = WorldGeometry.flat_platform(width=18.0, length=110.0, thickness=1.0)
    # Index 1: slow truck with trailer (right lane x=0)
    w.add_box(center=(0.0, 1.8, 16.0), half_extents=(1.35, 1.8, 5.5), flags=1)
    # Index 2: oncoming bus (left lane x=+4.2)
    w.add_box(center=(4.2, 1.6, 68.0), half_extents=(1.35, 1.6, 4.5), flags=2)
    cfg = SimConfig(spawn_pos=(0.0, 0.72, -10.0), goal_pos=(0.0, 0.72, 52.0 + 12.0 * difficulty), goal_radius=4.5, max_episode_steps=300)
    return w, cfg


def _rew_level8(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    bc = env.sim._geom["box_center"]
    dist = np.linalg.norm(pos - env.goal_np[None, :], axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist, -5.0, 5.0)
    env.state.prev_dist = dist

    truck_z = float(bc[1, 2]) if bc.shape[0] >= 2 else 16.0
    bus_z = float(bc[2, 2]) if bc.shape[0] >= 3 else 68.0
    hit_truck = (np.abs(pos[:, 0] - 0.0) < 2.2) & (np.abs(pos[:, 2] - truck_z) < 6.8) & (pos[:, 1] < 3.6)
    hit_bus = (np.abs(pos[:, 0] - 4.2) < 2.2) & (np.abs(pos[:, 2] - bus_z) < 5.8) & (pos[:, 1] < 3.4)
    crashed = hit_truck | hit_bus
    env.state.crashed_ever |= crashed

    overtook = pos[:, 2] > truck_z + 7.5
    success = (dist <= env.config.goal_radius) & overtook & (~env.state.crashed_ever) & (~fell_mask)
    fail = crashed

    r_prog = wt["w_progress"] * delta_dist
    r_crash = -wt["w_crash"] * crashed.astype(np.float32)
    r_succ = wt["w_success"] * success.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    rew = r_prog + r_crash + r_succ + r_fall + r_time
    terms = {"progress": r_prog, "crash": r_crash, "success": r_succ, "fall": r_fall, "time": r_time}
    return rew, terms, success, fail


# ---------------------------------------------------------------------------
# Level 9: Dynamic Pole Chase + 3 Multi-Height Floating Islands (Up & Down)
# ---------------------------------------------------------------------------
def _build_level9(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    w = WorldGeometry()
    # Main platform: 60x60m, top surface at y = 0.0
    w.add_box(center=(0.0, -0.5, 0.0), half_extents=(30.0, 0.5, 30.0), flags=0)
    # 3 floating islands of different heights (flags=1 => NO support posts in viewer):
    w.add_box(center=(-14.0, 2.2, 14.0), half_extents=(8.0, 0.5, 8.0), flags=1)   # Low island: top y = 2.7
    w.add_box(center=(14.0, 4.7, 14.0), half_extents=(8.5, 0.5, 8.5), flags=1)    # Mid island: top y = 5.2
    w.add_box(center=(0.0, 7.2, -16.0), half_extents=(8.0, 0.5, 8.0), flags=1)    # High island: top y = 7.7
    cfg = SimConfig(
        spawn_pos=(0.0, 0.72, 0.0),
        spawn_pos_noise=2.0,
        spawn_yaw_noise=math.pi,
        goal_pos=(14.0, 5.92, 14.0),
        goal_radius=2.2,
        max_episode_steps=390,
    )
    return w, cfg


def _rew_level9(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    vel = env.sim.vel
    goals = env.sim.car_goals
    diff = goals - pos
    dist = np.linalg.norm(diff, axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist, -5.0, 5.0)
    env.state.prev_dist = dist

    # Strict potential-based vertical error delta (works symmetrically UP to islands & DOWN to floor, zero farming!)
    vert_err = np.abs(goals[:, 1] - pos[:, 1]).astype(np.float32)
    delta_vert = np.clip(env.state.prev_vert_err - vert_err, -2.0, 2.0)
    env.state.prev_vert_err = vert_err

    # Also compute horizontal XZ distance so we can guide lift when pole is above!
    horiz_dist = np.hypot(diff[:, 0], diff[:, 2]).astype(np.float32)
    speed = np.linalg.norm(vel, axis=1).astype(np.float32)
    up_y = _body_up_y(env.sim.quat)
    dir_unit = diff / (dist[:, None] + 1e-5)
    v_toward = np.sum(vel * dir_unit, axis=1).astype(np.float32)

    # Track belly-up inversion and roof (TOP) collisions
    roof_hit = env.sim.hull_collision[:, 4]  # TOP sensor
    inverted = up_y < -0.25
    env.state.inverted_steps = np.where(inverted, env.state.inverted_steps + 1, 0)
    belly_fail = env.state.inverted_steps >= 25  # ~0.83s upside-down => terminal fail!

    at_pole = (dist <= 2.6) & (speed <= 2.2) & (up_y >= 0.80)
    env.state.pole_hold_steps = np.where(at_pole, env.state.pole_hold_steps + 1, 0)
    captured = env.state.pole_hold_steps == 12
    env.state.poles_reached += captured.astype(np.int32)
    env.state.pole_timer += 1

    # Reward terms:
    far = (dist > 4.5).astype(np.float32)
    close = (dist <= 4.5).astype(np.float32)
    same_level = (vert_err < 1.5).astype(np.float32)
    need_jump = (goals[:, 1] > pos[:, 1] + 1.0).astype(np.float32)
    # Give strong vertical shaping + balanced lift thrust signal when pole is above
    lift_thr_min = np.minimum(env.sim.thruster_level[:, 4], env.sim.thruster_level[:, 5])
    r_prog = wt["w_progress"] * delta_dist
    r_vert = 2.8 * delta_vert
    # Only reward horizontal approach speed when at the right altitude (prevents parking under islands!)
    r_speed = wt["w_speed"] * np.clip(v_toward, -20.0, 30.0) * far * same_level * 0.02
    # Gentle shaping to discover simultaneous balanced underbody lift (undF AND undR together) when jumping
    r_jump = 0.08 * lift_thr_min * need_jump * (horiz_dist < 28.0).astype(np.float32) * np.maximum(0.0, up_y)
    r_brake = -wt["w_brake"] * np.minimum(speed, 25.0) * close * same_level * 0.03
    r_hold = wt["w_hold"] * at_pole.astype(np.float32) * 0.35
    # Allow normal takeoff pitch (up_y >= 0.55) without penalty, hammer tilting/belly-up (< 0.55) and roof hits!
    r_flip = -wt.get("w_flip", 1.2) * np.maximum(0.0, 0.55 - up_y) * 0.65
    r_roof = -wt.get("w_roof", 2.0) * roof_hit - 18.0 * belly_fail.astype(np.float32)
    r_succ = (wt["w_success"] + 20.0 * (goals[:, 1] > 2.0).astype(np.float32)) * captured.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    r_ctrl = -wt["w_ctrl"] * np.mean(actions * actions, axis=1).astype(np.float32)

    rew = r_prog + r_vert + r_speed + r_jump + r_brake + r_hold + r_flip + r_roof + r_succ + r_fall + r_time + r_ctrl
    terms = {
        "progress": r_prog,
        "vert": r_vert,
        "speed": r_speed,
        "jump": r_jump,
        "brake": r_brake,
        "hold": r_hold,
        "flip_pen": r_flip,
        "roof_pen": r_roof,
        "success": r_succ,
        "fall": r_fall,
        "time": r_time,
        "ctrl": r_ctrl,
    }

    if env.dynamic_pole:
        reloc_mask = np.zeros(env.num_cars, dtype=np.bool_)
        cap_idxs = np.nonzero(captured)[0]
        for idx in cap_idxs:
            if env._pole_rng.random() < 0.75:
                reloc_mask[idx] = True
            else:
                env.state.post_reach_delay[idx] = int(env._pole_rng.integers(30, 60))
        waiting = env.state.post_reach_delay > 0
        env.state.post_reach_delay[waiting] -= 1
        reloc_mask |= (env.state.post_reach_delay == 0)
        reloc_mask |= (env.state.pole_timer >= env.state.relocate_after) & (~at_pole)
        if np.any(reloc_mask):
            env._randomize_poles(reloc_mask)
        success = np.zeros(env.num_cars, dtype=np.bool_)
    else:
        success = (env.state.poles_reached >= 1) & (~fell_mask) & (~belly_fail)

    fail = belly_fail
    return rew, terms, success, fail
    return rew, terms, success, fail


# ---------------------------------------------------------------------------
# Level 10: Procedural Multi-Step Gauntlet (walls, ceiling, hole, slalom, ramp, islands)
# ---------------------------------------------------------------------------
_CACHED_GAUNTLET_COURSE = None


def _get_gauntlet_course():
    """Return the active procedural gauntlet course (uses Gemma recipe if present, else showcase)."""
    global _CACHED_GAUNTLET_COURSE
    if _CACHED_GAUNTLET_COURSE is None:
        from pathlib import Path
        import json
        from .procgen import build_procedural_map, showcase_gauntlet_recipe

        gemma_path = Path("runs/gauntlet/gemma_recipes.json")
        recipe = showcase_gauntlet_recipe()
        name = "showcase_gauntlet"
        if gemma_path.exists():
            try:
                recipes = json.loads(gemma_path.read_text(encoding="utf-8"))
                if isinstance(recipes, list) and recipes and isinstance(recipes[0], list):
                    recipe = recipes[0]
                    name = "gemma_gauntlet"
            except Exception:
                pass
        _CACHED_GAUNTLET_COURSE = build_procedural_map(recipe, name=name)
    return _CACHED_GAUNTLET_COURSE


def _build_level10(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    course = _get_gauntlet_course()
    last_wp = course.waypoints[-1].pos
    cfg = SimConfig(
        spawn_pos=course.spawn_pos,
        spawn_pos_noise=0.6,
        spawn_yaw_noise=0.12,
        goal_pos=last_wp,
        goal_radius=3.8,
        max_episode_steps=720,  # 24 s to traverse full multi-step course
        fall_y_threshold=-10.0,
    )
    return course.world, cfg


def _rew_level10(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    course = _get_gauntlet_course()
    wps = course.waypoints
    n_wp = len(wps)
    pos = env.sim.pos
    vel = env.sim.vel
    quat = env.sim.quat
    goals = env.sim.car_goals
    up_y = _body_up_y(quat)
    suc = env.sim.suction_strength
    speed = np.linalg.norm(vel, axis=1).astype(np.float32)

    diff = goals - pos
    dist = np.linalg.norm(diff, axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist, -5.0, 5.0)
    env.state.prev_dist = dist

    vert_err = np.abs(goals[:, 1] - pos[:, 1]).astype(np.float32)
    delta_vert = np.clip(env.state.prev_vert_err - vert_err, -2.0, 2.0)
    env.state.prev_vert_err = vert_err

    # Per-car waypoint radius & surface hint
    wi = np.clip(env.state.wp_idx, 0, n_wp - 1)
    radii = np.array([wp.radius for wp in wps], dtype=np.float32)[wi]
    # Surface kind bitmasks: 0=floor/island, 1=air, 2=wall, 3=ceiling
    kind_code = np.array([{"floor": 0, "island": 0, "air": 1, "wall": 2, "ceiling": 3}.get(wp.kind, 0) for wp in wps], dtype=np.int32)[wi]
    is_stunt_surface = (kind_code == 2) | (kind_code == 3)
    is_flat_surface = kind_code == 0
    non_stunt = (~is_stunt_surface).astype(np.float32)

    # Track belly-up inversion on non-stunt sections (prevent staying upside-down under/on platforms)
    inverted = (up_y < -0.25) & (~is_stunt_surface)
    env.state.inverted_steps = np.where(inverted, env.state.inverted_steps + 1, 0)
    belly_fail = env.state.inverted_steps >= 30  # ~1.0s upside-down => terminal fail

    # Body +Z forward axis (horizontal projection) for straightness alignment on flat/slalom sections
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    fwd_x = 2.0 * (qx * qz + qw * qy)
    fwd_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    h_dist = np.hypot(diff[:, 0], diff[:, 2]).astype(np.float32) + 1e-4
    align = np.clip((fwd_x * diff[:, 0] + fwd_z * diff[:, 2]) / h_dist, -1.0, 1.0).astype(np.float32)

    # Hull collisions: penalize roof (TOP) slams, ANY wall hit (F/B/L/R), gentle hull scraping, AND high-speed impact crashes!
    wall_hit = np.maximum.reduce([
        env.sim.hull_collision[:, 0],  # front
        env.sim.hull_collision[:, 1],  # back
        env.sim.hull_collision[:, 2],  # left
        env.sim.hull_collision[:, 3],  # right
    ])
    roof_hit = env.sim.hull_collision[:, 4]
    any_hull = env.sim.hull_collision[:, 6]
    pre_speed = np.linalg.norm(pre_vel, axis=1).astype(np.float32)
    speed_drop = np.maximum(0.0, pre_speed - speed).astype(np.float32)
    hard_crash = ((any_hull > 0.5) & (speed_drop > 1.8)).astype(np.float32)
    env.state.crashed_ever |= ((wall_hit > 0.5) | (roof_hit > 0.5)) & (~is_stunt_surface)

    # Negative reward whenever below platform deck height (y < 0) + upward recovery shaping!
    below_flag = (pos[:, 1] < -0.15).astype(np.float32)
    depth_below = np.maximum(0.0, 0.0 - pos[:, 1]).astype(np.float32)
    delta_y = np.clip(pos[:, 1] - pre_pos[:, 1], -2.0, 2.0).astype(np.float32)
    lift_thr_min = np.minimum(env.sim.thruster_level[:, 4], env.sim.thruster_level[:, 5])

    reached_wp = dist <= radii
    finished = reached_wp & (env.state.wp_idx >= n_wp - 1) & (~fell_mask) & (~belly_fail)
    advance_mask = reached_wp & (env.state.wp_idx < n_wp - 1)

    if np.any(advance_mask):
        env.state.wp_idx[advance_mask] += 1
        env.state.max_wp_idx = np.maximum(env.state.max_wp_idx, env.state.wp_idx)
        env._sync_gauntlet_waypoints(advance_mask)

    r_prog = wt["w_progress"] * delta_dist
    r_vert = 1.6 * delta_vert
    r_stage = wt["w_stage"] * advance_mask.astype(np.float32)
    r_suction = wt["w_suction"] * suc * is_stunt_surface.astype(np.float32) * 0.35
    # Encourage straight driving while moving + 2D XZ look-where-you-move alignment
    r_straight = wt.get("w_straight", 0.03) * align * is_flat_surface.astype(np.float32) * np.minimum(speed / 6.0, 1.0)
    r_look = wt.get("w_look", 0.12) * _heading_vel_align_xz(quat, vel) * non_stunt
    r_flip = -wt["w_flip"] * np.maximum(0.0, 0.55 - up_y) * non_stunt * 0.55
    r_scrape = -wt.get("w_scrape", 0.80) * any_hull * non_stunt - 8.0 * roof_hit * non_stunt - 4.0 * roof_hit * is_stunt_surface.astype(np.float32) - 16.0 * belly_fail.astype(np.float32)
    r_wall = -wt.get("w_wall_hit", 4.00) * wall_hit * non_stunt - 1.5 * env.sim.hull_collision[:, 0] * is_stunt_surface.astype(np.float32)
    r_crash = -wt.get("w_crash", 14.0) * (0.35 * speed_drop * any_hull + 2.0 * hard_crash) * non_stunt
    # Speed reward: approach velocity toward active waypoint (only when not scraping a wall) + fast-finish bonus
    dir_goal = diff / (dist[:, None] + 1e-4)
    approach_spd = np.clip(np.sum(vel * dir_goal, axis=1), 0.0, 35.0).astype(np.float32)
    r_speed = wt.get("w_speed", 0.12) * approach_spd * (1.0 - wall_hit) * non_stunt
    # Physics-based stuck detector + VERY strong anti-sitting-still penalty (so staying still is NEVER a safe reward hack!)
    total_thrust = np.abs(actions[:, 0]) + np.sum(env.sim.thruster_level, axis=1)
    accel_mag = np.linalg.norm(vel - pre_vel, axis=1).astype(np.float32) * float(env.config.policy_hz)
    thrust_stuck = (total_thrust > 0.35) & (speed < 2.5) & (accel_mag < 3.5) & (~finished) & (~is_stunt_surface)
    idle_stall = (speed < 2.5) & (~finished) & (~is_stunt_surface)
    is_stuck = thrust_stuck | idle_stall
    env.state.stuck_steps = np.where(is_stuck, np.minimum(env.state.stuck_steps + 1, 40), 0)
    esc = 1.0 + 0.04 * env.state.stuck_steps.astype(np.float32)
    r_stall = (
        -wt.get("w_stuck", 1.5) * thrust_stuck.astype(np.float32) * esc
        - 0.60 * idle_stall.astype(np.float32) * esc
    )
    # Balanced lift discovery when the next waypoint is above (jump_gap, wall_hole, curved_ramp, finish island)
    need_lift = (goals[:, 1] > pos[:, 1] + 0.8).astype(np.float32)
    r_lift = 0.06 * lift_thr_min * need_lift * non_stunt * np.maximum(0.0, up_y)
    # Clear negative reward for being below the platform + strong balanced lift recovery back up
    r_below = -wt.get("w_below", 0.35) * below_flag - 0.15 * depth_below
    r_recover = (2.5 * delta_y + 0.12 * lift_thr_min * np.maximum(0.0, up_y)) * below_flag
    time_rem = np.clip(1.0 - (env.state.sim_time * float(env.config.policy_hz)) / float(max(1, env.config.max_episode_steps)), 0.0, 1.0)
    r_succ = (
        (wt["w_success"] + 100.0 * time_rem) * finished.astype(np.float32)
        + 80.0 * (finished & (~env.state.crashed_ever)).astype(np.float32)
    )
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    r_ctrl = -wt["w_ctrl"] * np.mean(actions * actions, axis=1).astype(np.float32)

    rew = r_prog + r_vert + r_stage + r_suction + r_straight + r_look + r_speed + r_flip + r_scrape + r_wall + r_crash + r_stall + r_lift + r_below + r_recover + r_succ + r_fall + r_time + r_ctrl
    terms = {
        "progress": r_prog,
        "vert": r_vert,
        "stage": r_stage,
        "suction": r_suction,
        "straight": r_straight,
        "look_xz": r_look,
        "speed": r_speed,
        "flip_pen": r_flip,
        "scrape_pen": r_scrape,
        "wall_pen": r_wall,
        "crash_pen": r_crash,
        "stuck_pen": r_stall,
        "lift": r_lift,
        "below_pen": r_below,
        "recover": r_recover,
        "success": r_succ,
        "fall": r_fall,
        "time": r_time,
        "ctrl": r_ctrl,
    }
    fail = belly_fail
    return rew, terms, finished, fail


# ---------------------------------------------------------------------------
# Level 11: Procedural Random Wall Holes (Pure Vision Navigation)
# ---------------------------------------------------------------------------
VISION_HOLE_WALL_ZS: tuple[float, ...] = (22.0, 44.0, 66.0, 88.0, 110.0, 132.0)
_VH_CORRIDOR_HW: float = 12.0
_VH_CEIL_Y: float = 11.0
_VH_WALL_HZ: float = 0.55


def _hole_boxes_for_wall(
    wz: float, hx: float, hy: float, hw: float, hh: float
) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Return 4 OBB (center, half_extents) tuples forming a solid wall with a rectangular hole."""
    x_min, x_max = -_VH_CORRIDOR_HW, _VH_CORRIDOR_HW
    y_min, y_max = 0.0, _VH_CEIL_Y
    hl = max(x_min + 0.8, hx - 0.5 * hw)
    hr = min(x_max - 0.8, hx + 0.5 * hw)
    hb = max(y_min + 0.05, hy - 0.5 * hh)
    ht = min(y_max - 0.8, hy + 0.5 * hh)

    # 1. Left jamb
    lw = max(0.2, hl - x_min)
    b_left = ((x_min + 0.5 * lw, 0.5 * y_max, wz), (0.5 * lw, 0.5 * y_max, _VH_WALL_HZ))
    # 2. Right jamb
    rw = max(0.2, x_max - hr)
    b_right = ((hr + 0.5 * rw, 0.5 * y_max, wz), (0.5 * rw, 0.5 * y_max, _VH_WALL_HZ))
    # 3. Bottom sill (under hole)
    bw = max(0.2, hr - hl)
    bh = max(0.05, hb - y_min)
    b_bot = ((0.5 * (hl + hr), y_min + 0.5 * bh, wz), (0.5 * bw, 0.5 * bh, _VH_WALL_HZ))
    # 4. Top lintel (above hole)
    th = max(0.2, y_max - ht)
    b_top = ((0.5 * (hl + hr), ht + 0.5 * th, wz), (0.5 * bw, 0.5 * th, _VH_WALL_HZ))
    return [b_left, b_right, b_bot, b_top]


def randomize_vision_holes(
    world: WorldGeometry,
    sim_geom: dict[str, np.ndarray] | None,
    rng: np.random.Generator,
    difficulty: float = 0.0,
) -> list[tuple[float, float, float]]:
    """Overwrite the 6 wall-hole segments in place (boxes 4..27) with fresh random holes.

    Returns list of (hole_x, hole_y, wall_z) for diagnostics/logging only — NEVER fed to obs!
    """
    d = float(np.clip(difficulty, 0.0, 1.0))
    hole_w = 6.4 - 2.0 * d   # 6.4m -> 4.4m (car width ~1.9m)
    hole_h = 4.4 - 1.4 * d   # 4.4m -> 3.0m (car height ~1.1m)
    holes: list[tuple[float, float, float]] = []
    box_idx = 4  # 0=floor, 1=left rail, 2=right rail, 3=ceiling
    for wz in VISION_HOLE_WALL_ZS:
        hx = float(rng.uniform(-6.5, 6.5))
        hy = float(rng.uniform(2.0, 5.6))
        holes.append((hx, hy, wz))
        segs = _hole_boxes_for_wall(wz, hx, hy, hole_w, hole_h)
        for center, half in segs:
            world._boxes[box_idx] = (center, half, (0.0, 0.0, 0.0), 1)
            if sim_geom is not None and box_idx < sim_geom["box_center"].shape[0]:
                sim_geom["box_center"][box_idx] = np.array(center, dtype=np.float32)
                sim_geom["box_half"][box_idx] = np.array(half, dtype=np.float32)
            box_idx += 1
    return holes


def _extract_vision_holes(world: WorldGeometry) -> list[tuple[float, float, float]]:
    """Recover the 6 (hole_x, hole_y, wall_z) centers from boxes 4..27 for privileged reward shaping ONLY."""
    holes: list[tuple[float, float, float]] = []
    for k, wz in enumerate(VISION_HOLE_WALL_ZS):
        b_idx = 4 + k * 4
        if b_idx + 3 < len(world._boxes):
            bc_bot, bh_bot, _, _ = world._boxes[b_idx + 2]
            bc_top, bh_top, _, _ = world._boxes[b_idx + 3]
            hx = float(bc_bot[0])
            hy = 0.5 * ((float(bc_bot[1]) + float(bh_bot[1])) + (float(bc_top[1]) - float(bh_top[1])))
            holes.append((hx, hy, wz))
        else:
            holes.append((0.0, 2.8, wz))
    return holes


def _build_level11(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    """Enclosed 156m corridor with 6 procedural random-hole walls (vision-only navigation)."""
    w = WorldGeometry()
    # Box 0: Floor (z in [-8, 148], top at y=0)
    w.add_box(center=(0.0, -0.5, 70.0), half_extents=(_VH_CORRIDOR_HW, 0.5, 78.0), flags=0)
    # Box 1 & 2: Left & Right corridor walls (prevent bypassing around outside)
    w.add_box(center=(-(_VH_CORRIDOR_HW + 0.5), 0.5 * _VH_CEIL_Y, 70.0), half_extents=(0.5, 0.5 * _VH_CEIL_Y, 78.0), flags=1)
    w.add_box(center=((_VH_CORRIDOR_HW + 0.5), 0.5 * _VH_CEIL_Y, 70.0), half_extents=(0.5, 0.5 * _VH_CEIL_Y, 78.0), flags=1)
    # Box 3: Corridor ceiling (prevents flying over walls; must thread the holes!)
    w.add_box(center=(0.0, _VH_CEIL_Y + 0.5, 70.0), half_extents=(_VH_CORRIDOR_HW + 1.0, 0.5, 78.0), flags=1)
    # Boxes 4..27: 6 walls x 4 segments (seeded deterministically; randomized per rollout in training)
    rng = np.random.default_rng(55555)
    d = float(np.clip(difficulty, 0.0, 1.0))
    hole_w = 6.4 - 2.0 * d
    hole_h = 4.4 - 1.4 * d
    for wz in VISION_HOLE_WALL_ZS:
        hx = float(rng.uniform(-6.5, 6.5))
        hy = float(rng.uniform(2.0, 5.6))
        for center, half in _hole_boxes_for_wall(wz, hx, hy, hole_w, hole_h):
            w.add_box(center=center, half_extents=half, flags=1)

    cfg = SimConfig(
        spawn_pos=(0.0, 0.72, 0.0),
        spawn_pos_noise=1.2,
        spawn_yaw_noise=0.15,
        # Centerline goal ONLY — never leaks random hole (x, y)!
        goal_pos=(0.0, 2.5, 142.0),
        goal_radius=5.0,
        max_episode_steps=450,
    )
    return w, cfg


def _rew_level11(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    vel = env.sim.vel
    quat = env.sim.quat
    up_y = _body_up_y(quat)
    speed = np.linalg.norm(vel, axis=1).astype(np.float32)

    # Count how many of the 6 walls each car has cleared
    wall_zs = np.array(VISION_HOLE_WALL_ZS, dtype=np.float32)
    cleared = np.sum(pos[:, 2:3] > (wall_zs[None, :] + 1.2), axis=1).astype(np.int32)
    newly_cleared = np.maximum(0, cleared - env.state.wp_idx).astype(np.float32)
    env.state.wp_idx = np.maximum(env.state.wp_idx, cleared)
    env.state.max_wp_idx = np.maximum(env.state.max_wp_idx, env.state.wp_idx)

    # Privileged-reward / Pure-vision-obs shaping:
    # Policy NEVER receives (hole_x, hole_y) in obs (goal stays fixed at (0, 2.5, 142)),
    # but reward shapes potential-based 3D distance + approach speed to the next random hole!
    if env.vision_holes is not None:
        targets = np.vstack([env.vision_holes, np.array([[0.0, 2.5, 142.0]], dtype=np.float32)])
        t_idx = np.clip(env.state.wp_idx, 0, len(VISION_HOLE_WALL_ZS))
        active_t = targets[t_idx]
        diff_t = active_t - pos
        hole_dist = np.linalg.norm(diff_t, axis=1).astype(np.float32)
        delta_prog = np.where(newly_cleared > 0.5, 0.0, np.clip(env.state.prev_dist - hole_dist, -5.0, 5.0)).astype(np.float32)
        env.state.prev_dist = hole_dist
        dir_t = diff_t / (hole_dist[:, None] + 1e-4)
        approach_spd = np.clip(np.sum(vel * dir_t, axis=1), 0.0, 35.0).astype(np.float32)
    else:
        delta_prog = np.clip(pos[:, 2] - pre_pos[:, 2], -5.0, 5.0).astype(np.float32)
        env.state.prev_dist = np.maximum(0.0, 142.0 - pos[:, 2]).astype(np.float32)
        approach_spd = np.clip(vel[:, 2], 0.0, 35.0).astype(np.float32)

    inverted = up_y < -0.25
    env.state.inverted_steps = np.where(inverted, env.state.inverted_steps + 1, 0)
    belly_fail = env.state.inverted_steps >= 30

    wall_hit = np.maximum.reduce([
        env.sim.hull_collision[:, 0],
        env.sim.hull_collision[:, 1],
        env.sim.hull_collision[:, 2],
        env.sim.hull_collision[:, 3],
    ])
    roof_hit = env.sim.hull_collision[:, 4]
    any_hull = env.sim.hull_collision[:, 6]
    pre_speed = np.linalg.norm(pre_vel, axis=1).astype(np.float32)
    speed_drop = np.maximum(0.0, pre_speed - speed).astype(np.float32)
    hard_crash = ((any_hull > 0.5) & (speed_drop > 2.5)).astype(np.float32)
    env.state.crashed_ever |= (wall_hit > 0.5) | (roof_hit > 0.5)

    # Fixed objective: pass all 6 random walls and reach the end zone (z >= 138m)
    finished = (pos[:, 2] >= 138.0) & (~fell_mask) & (~belly_fail)

    # Physics-based stuck detector + BIG escalating penalty for staying still BEFORE reaching the goal!
    total_thrust = np.abs(actions[:, 0]) + np.sum(env.sim.thruster_level, axis=1)
    accel_mag = np.linalg.norm(vel - pre_vel, axis=1).astype(np.float32) * float(env.config.policy_hz)
    thrust_stuck = (total_thrust > 0.35) & (speed < 3.5) & (accel_mag < 3.5) & (~finished)
    idle_stall = (speed < 3.5) & (~finished)
    is_stuck = thrust_stuck | idle_stall
    env.state.stuck_steps = np.where(is_stuck, np.minimum(env.state.stuck_steps + 1, 50), 0)
    esc = 1.0 + 0.06 * env.state.stuck_steps.astype(np.float32)

    # Frontier exploration bonus: reward every new meter of corridor (+Z) reached without hitting walls!
    new_max_z = np.maximum(env.state.prev_h_cap, pos[:, 2]).astype(np.float32)
    delta_explore = np.clip(new_max_z - env.state.prev_h_cap, 0.0, 5.0).astype(np.float32)
    env.state.prev_h_cap = new_max_z

    r_prog = wt["w_progress"] * delta_prog
    r_explore = wt.get("w_explore", 1.2) * delta_explore * (1.0 - wall_hit)
    r_speed = wt.get("w_speed", 0.25) * approach_spd * (1.0 - wall_hit)
    # Way stronger reward for looking in the direction of movement (2D XZ dot product of heading & velocity)
    r_look = wt.get("w_look", 0.65) * _heading_vel_align_xz(quat, vel) * (1.0 - wall_hit)
    gate_spd_bonus = 15.0 * np.clip(vel[:, 2] / 18.0, 0.0, 1.0).astype(np.float32)
    r_gate = (wt["w_gate"] + gate_spd_bonus + 12.0 * (1.0 - wall_hit)) * newly_cleared
    r_wall = -wt["w_wall_hit"] * wall_hit
    r_crash = -wt["w_crash"] * (0.35 * speed_drop * any_hull + 2.2 * hard_crash)
    r_scrape = -wt["w_scrape"] * any_hull - 5.0 * roof_hit - 14.0 * belly_fail.astype(np.float32)
    r_flip = -wt["w_flip"] * np.maximum(0.0, 0.55 - up_y) * 0.5
    r_stuck = (
        -wt.get("w_stuck", 3.5) * thrust_stuck.astype(np.float32) * esc
        - 2.20 * idle_stall.astype(np.float32) * esc
    )
    time_rem = np.clip(1.0 - (env.state.sim_time * float(env.config.policy_hz)) / float(max(1, env.config.max_episode_steps)), 0.0, 1.0)
    r_succ = (
        (wt["w_success"] + 300.0 * time_rem) * finished.astype(np.float32)
        + 120.0 * (finished & (~env.state.crashed_ever)).astype(np.float32)
    )
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(delta_prog, -wt["w_time"])
    r_ctrl = -wt["w_ctrl"] * np.mean(actions * actions, axis=1).astype(np.float32)

    rew = r_prog + r_explore + r_speed + r_look + r_gate + r_wall + r_crash + r_scrape + r_flip + r_stuck + r_succ + r_fall + r_time + r_ctrl
    terms = {
        "progress": r_prog,
        "explore": r_explore,
        "speed": r_speed,
        "look_xz": r_look,
        "gate": r_gate,
        "wall_pen": r_wall,
        "crash_pen": r_crash,
        "scrape_pen": r_scrape,
        "flip_pen": r_flip,
        "stuck_pen": r_stuck,
        "success": r_succ,
        "fall": r_fall,
        "time": r_time,
        "ctrl": r_ctrl,
    }
    fail = belly_fail
    return rew, terms, finished, fail


# ---------------------------------------------------------------------------
# Level 12: Procedurally Generated 3D World + Random Waypoints (Speed Focus)
# ---------------------------------------------------------------------------
_PA_HALF: float = 36.0
_PA_N_ISLANDS: int = 6
_PA_N_WALLS: int = 10
_PA_N_BRIDGES: int = 4
_PA_N_WAYPOINTS: int = 6


def _sample_proc_arena_boxes(
    rng: np.random.Generator, difficulty: float = 0.0
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float], int]], list[tuple[float, float, float]]]:
    """Generate 20 procedural obstacle boxes (6 islands + 10 walls + 4 bridges) + 6 random 3D waypoints."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], int]] = []
    islands: list[tuple[float, float, float, float, float]] = []

    for _ in range(_PA_N_ISLANDS):
        hx = float(rng.uniform(4.2, 6.8))
        hz = float(rng.uniform(4.2, 6.8))
        top_y = float(rng.uniform(2.2, 7.2 + 1.5 * d))
        cx, cz = 18.0, 18.0
        for _try in range(24):
            tx = float(rng.uniform(-_PA_HALF + hx + 2.0, _PA_HALF - hx - 2.0))
            tz = float(rng.uniform(-_PA_HALF + hz + 2.0, _PA_HALF - hz - 2.0))
            if math.hypot(tx, tz) < 10.5:
                continue
            if all(abs(tx - ix) > (hx + ihx + 3.0) or abs(tz - iz) > (hz + ihz + 3.0) for ix, _, iz, ihx, ihz in islands):
                cx, cz = tx, tz
                break
        islands.append((cx, top_y, cz, hx, hz))
        boxes.append(((cx, top_y - 0.5, cz), (hx, 0.5, hz), 1))

    for _ in range(_PA_N_WALLS):
        orient_x = bool(rng.random() < 0.5)
        span = float(rng.uniform(3.2, 6.2 + 1.5 * d))
        h = float(rng.uniform(2.0, 4.2 + 1.2 * d))
        hx, hz = (span, 0.55) if orient_x else (0.55, span)
        wx, wz = 14.0, -14.0
        for _try in range(20):
            tx = float(rng.uniform(-_PA_HALF + 5.0, _PA_HALF - 5.0))
            tz = float(rng.uniform(-_PA_HALF + 5.0, _PA_HALF - 5.0))
            if math.hypot(tx, tz) < 8.5:
                continue
            wx, wz = tx, tz
            break
        boxes.append(((wx, h, wz), (hx, h, hz), 1))

    for _ in range(_PA_N_BRIDGES):
        bx = float(rng.uniform(-22.0, 22.0))
        bz = float(rng.uniform(-22.0, 22.0))
        by = float(rng.uniform(5.5, 9.0))
        if rng.random() < 0.5:
            boxes.append(((bx, by, bz), (float(rng.uniform(4.5, 7.5)), 0.45, 2.2), 1))
        else:
            boxes.append(((bx, by, bz), (2.2, 0.45, float(rng.uniform(4.5, 7.5))), 1))

    waypoints: list[tuple[float, float, float]] = []
    prev = (0.0, 0.72, 0.0)
    for _ in range(_PA_N_WAYPOINTS):
        best_pt = (0.0, 0.72, 20.0)
        for _try in range(30):
            roll = float(rng.random())
            if roll < 0.55 and islands:
                ix, iy, iz, ihx, ihz = islands[int(rng.integers(0, len(islands)))]
                pt = (
                    float(rng.uniform(ix - ihx * 0.65, ix + ihx * 0.65)),
                    iy + 0.85,
                    float(rng.uniform(iz - ihz * 0.65, iz + ihz * 0.65)),
                )
            elif roll < 0.78:
                pt = (
                    float(rng.uniform(-28.0, 28.0)),
                    float(rng.uniform(2.8, 7.0)),
                    float(rng.uniform(-28.0, 28.0)),
                )
            else:
                pt = (
                    float(rng.uniform(-28.0, 28.0)),
                    0.85,
                    float(rng.uniform(-28.0, 28.0)),
                )
            if math.hypot(pt[0] - prev[0], pt[2] - prev[2]) >= 16.0:
                best_pt = pt
                break
        waypoints.append(best_pt)
        prev = best_pt
    return boxes, waypoints


def _get_proc_arena_islands(world: WorldGeometry) -> list[tuple[float, float, float, float, float]]:
    """Extract (cx, top_y, cz, hx, hz) for the 6 procedural floating islands (boxes 5..10)."""
    islands: list[tuple[float, float, float, float, float]] = []
    for idx in range(5, min(5 + _PA_N_ISLANDS, len(world._boxes))):
        c, h, _, _ = world._boxes[idx]
        islands.append((float(c[0]), float(c[1] + h[1]), float(c[2]), float(h[0]), float(h[2])))
    return islands


def _get_proc_arena_suction_spots(world: WorldGeometry) -> list[tuple[float, float, float]]:
    """Extract random underside-of-bridge (ceiling) & vertical-wall-face suction target anchor spots."""
    spots: list[tuple[float, float, float]] = []
    # Boxes 11..20 are the 10 vertical obstacle walls; boxes 21..24 are the 4 overhead bridges
    wall_start = 5 + _PA_N_ISLANDS
    bridge_start = wall_start + _PA_N_WALLS
    for idx in range(wall_start, min(bridge_start, len(world._boxes))):
        c, h, _, _ = world._boxes[idx]
        if h[1] >= 2.2:
            # Place spot flush against one side of the vertical wall at mid-height
            if h[0] > h[2]:
                spots.append((float(c[0]), float(c[1]) + 0.4, float(c[2]) - float(h[2]) - 0.75))
                spots.append((float(c[0]), float(c[1]) + 0.4, float(c[2]) + float(h[2]) + 0.75))
            else:
                spots.append((float(c[0]) - float(h[0]) - 0.75, float(c[1]) + 0.4, float(c[2])))
                spots.append((float(c[0]) + float(h[0]) + 0.75, float(c[1]) + 0.4, float(c[2])))
    for idx in range(bridge_start, min(bridge_start + _PA_N_BRIDGES, len(world._boxes))):
        c, h, _, _ = world._boxes[idx]
        # Place spot directly underneath the overhead bridge ceiling slab
        spots.append((float(c[0]), float(c[1]) - float(h[1]) - 0.65, float(c[2])))
    return spots


def sample_proc_arena_target(
    islands: list[tuple[float, float, float, float, float]],
    car_pos: np.ndarray,
    rng: np.random.Generator,
    suction_spots: list[tuple[float, float, float]] | None = None,
) -> tuple[np.ndarray, bool]:
    """Sample one random 3D target in [16, 26]m band across islands, suction walls/ceilings, air & floor."""
    cx, cz = float(car_pos[0]), float(car_pos[2])
    # 25% of exercises require sticking to a random wall face or overhead bridge ceiling with suction!
    if suction_spots and float(rng.random()) < 0.25:
        best_s = suction_spots[int(rng.integers(0, len(suction_spots)))]
        best_err = 1e9
        for _ in range(16):
            sp = suction_spots[int(rng.integers(0, len(suction_spots)))]
            d = math.hypot(sp[0] - cx, sp[2] - cz)
            if 14.0 <= d <= 26.0:
                return np.array(sp, dtype=np.float32), True
            err = abs(d - 20.0)
            if err < best_err:
                best_err = err
                best_s = sp
        return np.array(best_s, dtype=np.float32), True

    best = (18.0, 0.85, 18.0)
    best_err = 1e9
    for _ in range(32):
        roll = float(rng.random())
        if roll < 0.50 and islands:
            ix, iy, iz, ihx, ihz = islands[int(rng.integers(0, len(islands)))]
            pt = (
                float(rng.uniform(ix - ihx * 0.65, ix + ihx * 0.65)),
                iy + 0.85,
                float(rng.uniform(iz - ihz * 0.65, iz + ihz * 0.65)),
            )
        elif roll < 0.75:
            pt = (
                float(rng.uniform(-28.0, 28.0)),
                float(rng.uniform(2.8, 7.0)),
                float(rng.uniform(-28.0, 28.0)),
            )
        else:
            tx = float(rng.uniform(-28.0, 28.0))
            tz = float(rng.uniform(-28.0, 28.0))
            if any(abs(tx - ix) <= ihx + 1.5 and abs(tz - iz) <= ihz + 1.5 for ix, _, iz, ihx, ihz in islands):
                continue
            pt = (tx, 0.85, tz)
        d = math.hypot(pt[0] - cx, pt[2] - cz)
        if 16.0 <= d <= 26.0:
            return np.array(pt, dtype=np.float32), False
        err = abs(d - 21.0)
        if err < best_err:
            best_err = err
            best = pt
    return np.array(best, dtype=np.float32), False


def _generate_proc_arena_waypoints(world: WorldGeometry, rng: np.random.Generator) -> list[tuple[float, float, float]]:
    """Sample 6 random 3D waypoints compatible with existing proc arena boxes."""
    islands = []
    for idx in range(5, min(5 + _PA_N_ISLANDS, len(world._boxes))):
        c, h, _, _ = world._boxes[idx]
        islands.append((float(c[0]), float(c[1] + h[1]), float(c[2]), float(h[0]), float(h[2])))
    waypoints: list[tuple[float, float, float]] = []
    prev = (0.0, 0.72, 0.0)
    for _ in range(_PA_N_WAYPOINTS):
        best_pt = (16.0, 0.85, 16.0)
        for _try in range(30):
            if rng.random() < 0.55 and islands:
                ix, iy, iz, ihx, ihz = islands[int(rng.integers(0, len(islands)))]
                pt = (float(rng.uniform(ix - ihx * 0.6, ix + ihx * 0.6)), iy + 0.85, float(rng.uniform(iz - ihz * 0.6, iz + ihz * 0.6)))
            elif rng.random() < 0.5:
                pt = (float(rng.uniform(-28.0, 28.0)), float(rng.uniform(2.8, 7.0)), float(rng.uniform(-28.0, 28.0)))
            else:
                pt = (float(rng.uniform(-28.0, 28.0)), 0.85, float(rng.uniform(-28.0, 28.0)))
            if math.hypot(pt[0] - prev[0], pt[2] - prev[2]) >= 16.0:
                best_pt = pt
                break
        waypoints.append(best_pt)
        prev = best_pt
    return waypoints


def randomize_proc_arena(
    world: WorldGeometry,
    sim_geom: dict[str, np.ndarray] | None,
    rng: np.random.Generator,
    difficulty: float = 0.0,
) -> list[tuple[float, float, float]]:
    """Overwrite procedural obstacle boxes (5..24) in place and return 6 fresh random 3D waypoints."""
    boxes, waypoints = _sample_proc_arena_boxes(rng, difficulty)
    for k, (center, half, flags) in enumerate(boxes):
        b_idx = 5 + k
        if b_idx < len(world._boxes):
            world._boxes[b_idx] = (center, half, (0.0, 0.0, 0.0), flags)
            if sim_geom is not None and b_idx < sim_geom["box_center"].shape[0]:
                sim_geom["box_center"][b_idx] = np.array(center, dtype=np.float32)
                sim_geom["box_half"][b_idx] = np.array(half, dtype=np.float32)
    return waypoints


def _build_level12(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    """72x72m procedurally generated 3D obstacle arena with 6 random 3D waypoints (speed-focused)."""
    w = WorldGeometry()
    w.add_box(center=(0.0, -0.5, 0.0), half_extents=(_PA_HALF, 0.5, _PA_HALF), flags=0)
    w.add_box(center=(-(_PA_HALF + 0.5), 3.0, 0.0), half_extents=(0.5, 3.0, _PA_HALF + 1.0), flags=1)
    w.add_box(center=((_PA_HALF + 0.5), 3.0, 0.0), half_extents=(0.5, 3.0, _PA_HALF + 1.0), flags=1)
    w.add_box(center=(0.0, 3.0, -(_PA_HALF + 0.5)), half_extents=(_PA_HALF + 1.0, 3.0, 0.5), flags=1)
    w.add_box(center=(0.0, 3.0, (_PA_HALF + 0.5)), half_extents=(_PA_HALF + 1.0, 3.0, 0.5), flags=1)
    rng = np.random.default_rng(77777)
    boxes, waypoints = _sample_proc_arena_boxes(rng, difficulty)
    for center, half, flags in boxes:
        w.add_box(center=center, half_extents=half, flags=flags)

    cfg = SimConfig(
        spawn_pos=(0.0, 0.72, 0.0),
        spawn_pos_noise=1.5,
        spawn_yaw_noise=math.pi,
        goal_pos=waypoints[0],
        goal_radius=3.5,
        max_episode_steps=180,
    )
    return w, cfg


def _rew_level12(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    vel = env.sim.vel
    quat = env.sim.quat
    up_y = _body_up_y(quat)
    speed = np.linalg.norm(vel, axis=1).astype(np.float32)

    n_wp = _PA_N_WAYPOINTS
    goals = env.sim.car_goals
    diff = goals - pos
    dist = np.linalg.norm(diff, axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist, -6.0, 6.0).astype(np.float32)
    env.state.prev_dist = dist

    # Strict potential-based vertical error delta (works symmetrically UP to islands & DOWN off islands!)
    dy = (goals[:, 1] - pos[:, 1]).astype(np.float32)
    vert_err = np.abs(dy)
    delta_vert = np.clip(env.state.prev_vert_err - vert_err, -3.0, 3.0).astype(np.float32)
    env.state.prev_vert_err = vert_err

    h_dist = np.hypot(diff[:, 0], diff[:, 2]).astype(np.float32)
    dir_g = diff / (dist[:, None] + 1e-4)
    approach_spd = np.clip(np.sum(vel * dir_g, axis=1), 0.0, 40.0).astype(np.float32)
    # Zero approach-speed reward if parked horizontally near target while still far off vertically!
    vert_blocked = (vert_err >= 1.4) & (h_dist < 6.0)
    lift_thr_min = np.minimum(env.sim.thruster_level[:, 4], env.sim.thruster_level[:, 5])

    is_suc_ex = env.state.side_at_gate
    suc = env.sim.suction_strength
    non_suc = (~is_suc_ex).astype(np.float32)
    inverted = (up_y < -0.25) & (~is_suc_ex)
    env.state.inverted_steps = np.where(inverted, env.state.inverted_steps + 1, 0)
    belly_fail = env.state.inverted_steps >= 30

    wall_hit = np.maximum.reduce([
        env.sim.hull_collision[:, 0],
        env.sim.hull_collision[:, 1],
        env.sim.hull_collision[:, 2],
        env.sim.hull_collision[:, 3],
    ])
    roof_hit = env.sim.hull_collision[:, 4]
    any_hull = env.sim.hull_collision[:, 6]
    pre_speed = np.linalg.norm(pre_vel, axis=1).astype(np.float32)
    speed_drop = np.maximum(0.0, pre_speed - speed).astype(np.float32)
    hard_crash = ((any_hull > 0.5) & (speed_drop > 2.5)).astype(np.float32)
    env.state.crashed_ever |= ((wall_hit > 0.5) | (roof_hit > 0.5)) & (~is_suc_ex)

    # Single-target 1-step exercise:
    # - Normal targets: MUST land upright on wheels (>=2), slow down (<3.0 m/s), and hold at the pole for 12 ticks (0.4s)!
    # - Suction exercises (wall face / bridge ceiling): MUST engage suction (suc >= 0.25) and hold for 10 ticks!
    wheels_on = np.sum(env.sim.wheel_contact, axis=1)
    in_zone = dist <= env.config.goal_radius
    at_pole_norm = in_zone & (up_y > 0.80) & (wheels_on >= 2) & (speed < 3.0)
    at_pole_suc = in_zone & (suc >= 0.25)
    at_pole = np.where(is_suc_ex, at_pole_suc, at_pole_norm)
    env.state.pole_hold_steps = np.where(at_pole, env.state.pole_hold_steps + 1, 0)
    req_hold = np.where(is_suc_ex, 10, 12)
    finished = (env.state.pole_hold_steps >= req_hold) & (~fell_mask) & (~belly_fail)
    env.state.wp_idx = np.where(finished, 1, env.state.wp_idx)
    env.state.max_wp_idx = np.maximum(env.state.max_wp_idx, env.state.wp_idx)

    # Never penalize slowing down/stopping when ALREADY near the pole (dist <= 4.5 m)!
    far_from_pole = dist > 4.5
    total_thrust = np.abs(actions[:, 0]) + np.sum(env.sim.thruster_level, axis=1)
    accel_mag = np.linalg.norm(vel - pre_vel, axis=1).astype(np.float32) * float(env.config.policy_hz)
    thrust_stuck = (total_thrust > 0.35) & (speed < 2.5) & (accel_mag < 3.5) & far_from_pole & (~finished) & (~is_suc_ex)
    idle_stall = (speed < 2.5) & far_from_pole & (~finished) & (~is_suc_ex)
    is_stuck = thrust_stuck | idle_stall
    env.state.stuck_steps = np.where(is_stuck, np.minimum(env.state.stuck_steps + 1, 40), 0)
    esc = 1.0 + 0.04 * env.state.stuck_steps.astype(np.float32)

    r_prog = wt["w_progress"] * delta_dist
    r_vert = wt.get("w_vert", 3.5) * delta_vert
    # Balanced underbody lift shaping when target is ABOVE the car (+ vertical climb velocity)
    need_up = (dy > 1.2).astype(np.float32)
    r_lift = (0.12 * lift_thr_min * np.maximum(0.0, up_y) + 0.10 * np.clip(vel[:, 1], 0.0, 18.0)) * need_up
    # Suction reward on suction exercises (encourages sticking to bridge ceilings & vertical walls)
    near_suc = (is_suc_ex & (dist < 8.0)).astype(np.float32)
    r_suction = wt.get("w_suction", 1.8) * suc * near_suc
    # Strong penalty for circling/parking directly above/below target without changing altitude!
    no_vert_climb = ((dy > 1.4) & (vel[:, 1] < 1.2)) | ((dy < -1.4) & (vel[:, 1] > -1.2))
    r_vert_park = -1.5 * (vert_blocked & no_vert_climb).astype(np.float32)
    r_speed = wt["w_speed"] * approach_spd * (1.0 - wall_hit) * (~vert_blocked).astype(np.float32) * far_from_pole.astype(np.float32)
    r_look = wt.get("w_look", 0.12) * _heading_vel_align_xz(quat, vel) * non_suc * (~vert_blocked).astype(np.float32) * far_from_pole.astype(np.float32)
    ang_mag = np.linalg.norm(env.sim.angvel, axis=1).astype(np.float32)
    r_spin = -wt.get("w_spin", 0.22) * (np.maximum(0.0, ang_mag - 1.2) ** 2) * non_suc
    r_wall = -wt["w_wall_hit"] * wall_hit * non_suc
    # Extra penalty for wedging/leaning slowly against a blocking wall + lift shaping to hop over it
    wall_wedged = ((wall_hit > 0.5) & (speed < 4.5) & far_from_pole & (~finished) & (~is_suc_ex)).astype(np.float32)
    fovea_center_min = np.min(env.sim.lidar[:, 96:160], axis=1).astype(np.float32)
    front_blocked = ((fovea_center_min < 0.06) & (dist > 5.0) & (~finished) & (~is_suc_ex)).astype(np.float32)
    r_wall = r_wall - 2.5 * wall_wedged * esc
    r_lift = r_lift + 0.12 * np.clip(vel[:, 1], 0.0, 12.0).astype(np.float32) * np.maximum(wall_wedged, front_blocked) * np.maximum(0.0, up_y)
    r_crash = -wt["w_crash"] * (0.30 * speed_drop * any_hull + 1.8 * hard_crash) * non_suc
    r_scrape = -wt["w_scrape"] * any_hull * non_suc - 4.0 * roof_hit * non_suc - 14.0 * belly_fail.astype(np.float32)
    r_flip = -wt["w_flip"] * np.maximum(0.0, 0.55 - up_y) * 0.5 * non_suc
    r_stuck = (
        -wt["w_stuck"] * thrust_stuck.astype(np.float32) * esc
        - 0.60 * idle_stall.astype(np.float32) * esc
    )
    # Clean landing, braking, and wheel-driving shaping:
    # - Drive on wheels when target is not above and no wall blocks ahead (rockets only for climbs/jumps/suction!)
    # - Near the pole (< 6m): strongly reward landing on wheels, cutting thrusters, braking, and holding parked!
    near_t = np.clip((10.0 - dist) / 6.0, 0.0, 1.0).astype(np.float32) * non_suc * (~finished).astype(np.float32)
    v_rad = np.sum(vel * dir_g, axis=1).astype(np.float32)
    v_tan = np.sqrt(np.maximum(0.0, speed * speed - v_rad * v_rad)).astype(np.float32)
    airborne = (wheels_on < 2).astype(np.float32)
    at_target_alt = (vert_err < 1.6).astype(np.float32)
    thr_mean_sq = np.mean(env.sim.thruster_level * env.sim.thruster_level, axis=1).astype(np.float32)
    r_orbit = -wt.get("w_orbit", 0.22) * np.maximum(0.0, v_tan - 1.2) * near_t * (1.0 - wall_hit)
    flat_open = ((dy < 1.0) & (front_blocked < 0.5) & (~is_suc_ex)).astype(np.float32)
    in_park_zone = ((dist <= 5.5) & (~is_suc_ex) & (vert_err < 1.6)).astype(np.float32)
    r_hover = (
        -wt.get("w_hover", 0.75) * 1.6 * airborne * at_target_alt * near_t
        - 1.8 * thr_mean_sq * in_park_zone
        - 0.20 * np.maximum(0.0, speed - 2.5) * in_park_zone
        - 0.45 * airborne * flat_open
        + 0.85 * np.clip(1.0 - speed / 6.0, 0.0, 1.0).astype(np.float32) * (1.0 - airborne) * (up_y > 0.80).astype(np.float32) * in_park_zone
        + 2.5 * at_pole.astype(np.float32)
    )
    # Thruster fuel efficiency penalty: incentivizes using wheels & suction instead of burning rockets nonstop!
    r_fuel = -wt.get("w_fuel", 0.45) * thr_mean_sq - 0.35 * thr_mean_sq * flat_open
    # Distance-normalized effective speed (m/s) — stronger reward for fast completion!
    elapsed_s = np.maximum(env.state.sim_time, 0.5)
    eff_speed = env.state.prev_h_cap / elapsed_s
    speed_bonus = 180.0 * np.clip(eff_speed / 16.0, 0.0, 1.6).astype(np.float32)
    r_succ = (
        (wt["w_success"] + speed_bonus) * finished.astype(np.float32)
        + 40.0 * (finished & (~env.state.crashed_ever)).astype(np.float32)
    )
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    r_ctrl = -wt["w_ctrl"] * np.mean(actions * actions, axis=1).astype(np.float32)

    rew = r_prog + r_vert + r_lift + r_suction + r_vert_park + r_speed + r_look + r_spin + r_orbit + r_hover + r_wall + r_crash + r_scrape + r_flip + r_stuck + r_fuel + r_succ + r_fall + r_time + r_ctrl
    terms = {
        "progress": r_prog,
        "vert": r_vert,
        "lift": r_lift,
        "suction": r_suction,
        "vert_park": r_vert_park,
        "speed": r_speed,
        "look_xz": r_look,
        "spin_pen": r_spin,
        "orbit_pen": r_orbit,
        "hover_pen": r_hover,
        "fuel_pen": r_fuel,
        "wall_pen": r_wall,
        "crash_pen": r_crash,
        "scrape_pen": r_scrape,
        "flip_pen": r_flip,
        "stuck_pen": r_stuck,
        "success": r_succ,
        "fall": r_fall,
        "time": r_time,
        "ctrl": r_ctrl,
    }
    fail = belly_fail
    return rew, terms, finished, fail


# ---------------------------------------------------------------------------
# Level 13: Procedural Suction Lab (Ceilings, Vertical Walls, Curved Arc Ramp)
# ---------------------------------------------------------------------------
_SL_HALF: float = 30.0


def _sample_suction_lab_boxes(
    rng: np.random.Generator, difficulty: float = 0.0
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], int]]:
    """3 random overhead ceilings + 4 random vertical suction walls."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], int]] = []
    # 3 random overhead ceiling slabs (y = 4.6..7.2m)
    ceil_anchors = [(-12.0, -8.0), (12.0, -8.0), (0.0, 12.0)]
    for ax, az in ceil_anchors:
        cx = ax + float(rng.uniform(-4.0, 4.0))
        cz = az + float(rng.uniform(-4.0, 4.0))
        cy = float(rng.uniform(4.8, 6.8 + 1.0 * d))
        hx = float(rng.uniform(5.5, 8.0))
        hz = float(rng.uniform(5.5, 8.0))
        boxes.append(((cx, cy, cz), (hx, 0.45, hz), 1))
    # 4 random tall vertical suction walls (height 6.5..8.5m)
    wall_anchors = [(-16.0, 8.0, False), (16.0, 8.0, False), (0.0, -20.0, True), (0.0, 22.0, True)]
    for ax, az, orient_x in wall_anchors:
        wx = ax + float(rng.uniform(-3.0, 3.0))
        wz = az + float(rng.uniform(-3.0, 3.0))
        span = float(rng.uniform(6.5, 9.5))
        h = float(rng.uniform(3.6, 4.6))
        hx, hz = (span, 0.55) if orient_x else (0.55, span)
        boxes.append(((wx, h, wz), (hx, h, hz), 1))
    return boxes


def randomize_suction_lab(
    world: WorldGeometry,
    sim_geom: dict[str, np.ndarray] | None,
    rng: np.random.Generator,
    difficulty: float = 0.0,
) -> None:
    boxes = _sample_suction_lab_boxes(rng, difficulty)
    for k, (center, half, flags) in enumerate(boxes):
        b_idx = 5 + k
        if b_idx < len(world._boxes):
            world._boxes[b_idx] = (center, half, (0.0, 0.0, 0.0), flags)
            if sim_geom is not None and b_idx < sim_geom["box_center"].shape[0]:
                sim_geom["box_center"][b_idx] = np.array(center, dtype=np.float32)
                sim_geom["box_half"][b_idx] = np.array(half, dtype=np.float32)


def _suction_lab_anchors(world: WorldGeometry) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
    """Return list of (spawn_pos, target_pos, spawn_yaw) suction exercises for level13."""
    anchors: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    # Ceilings: boxes 5..7 (spawn beneath/nearby, target on underside of ceiling)
    for idx in range(5, min(8, len(world._boxes))):
        c, h, _, _ = world._boxes[idx]
        cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
        ceil_bot = cy - float(h[1]) - 0.55
        anchors.append(((cx, 0.72, cz - 7.5), (cx, ceil_bot, cz), 0.0))
        anchors.append(((cx, 0.72, cz + 7.5), (cx, ceil_bot, cz), math.pi))
    # Vertical walls: boxes 8..11 (spawn facing wall, target high on wall face)
    for idx in range(8, min(12, len(world._boxes))):
        c, h, _, _ = world._boxes[idx]
        wx, wy, wz = float(c[0]), float(c[1]), float(c[2])
        if h[0] > h[2]:
            face_z = wz - float(h[2]) - 0.65 if wz > 0 else wz + float(h[2]) + 0.65
            sp_z = face_z - 7.5 if wz > 0 else face_z + 7.5
            yaw = 0.0 if wz > 0 else math.pi
            anchors.append(((wx, 0.72, sp_z), (wx, wy + 0.6, face_z), yaw))
        else:
            face_x = wx - float(h[0]) - 0.65 if wx > 0 else wx + float(h[0]) + 0.65
            sp_x = face_x - 7.5 if wx > 0 else face_x + 7.5
            yaw = 0.5 * math.pi if wx > 0 else -0.5 * math.pi
            anchors.append(((sp_x, 0.72, wz), (face_x, wy + 0.6, wz), yaw))
    return anchors


def assign_suction_lab_exercises(world: WorldGeometry, sim: RocketCarSim, state: LevelState, idxs: np.ndarray, rng: np.random.Generator) -> None:
    anchors = _suction_lab_anchors(world)
    if not anchors:
        return
    for ci in idxs:
        ci_i = int(ci)
        sp, tp, yaw = anchors[int(rng.integers(0, len(anchors)))]
        sim.pos[ci_i, 0] = sp[0] + float(rng.uniform(-2.0, 2.0))
        sim.pos[ci_i, 1] = sp[1]
        sim.pos[ci_i, 2] = sp[2] + float(rng.uniform(-2.0, 2.0))
        y_j = yaw + float(rng.uniform(-0.35, 0.35))
        sim.quat[ci_i, :] = np.array([math.cos(0.5 * y_j), 0.0, math.sin(0.5 * y_j), 0.0], dtype=np.float32)
        pt = np.array([tp[0] + float(rng.uniform(-2.0, 2.0)), tp[1], tp[2] + float(rng.uniform(-1.5, 1.5))], dtype=np.float32)
        sim.car_goals[ci_i, :] = pt
        state.side_at_gate[ci_i] = True
        d0 = float(np.linalg.norm(sim.pos[ci_i] - pt))
        state.prev_dist[ci_i] = d0
        state.prev_vert_err[ci_i] = abs(float(pt[1]) - float(sim.pos[ci_i, 1]))
        state.prev_h_cap[ci_i] = max(8.0, d0)


def _build_level13(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    """Procedural Suction Lab: 3 random overhead ceilings + 4 vertical walls + curved transition ramp."""
    w = WorldGeometry()
    w.add_box(center=(0.0, -0.5, 0.0), half_extents=(_SL_HALF, 0.5, _SL_HALF), flags=0)
    w.add_box(center=(-(_SL_HALF + 0.5), 4.5, 0.0), half_extents=(0.5, 4.5, _SL_HALF + 1.0), flags=1)
    w.add_box(center=((_SL_HALF + 0.5), 4.5, 0.0), half_extents=(0.5, 4.5, _SL_HALF + 1.0), flags=1)
    w.add_box(center=(0.0, 4.5, -(_SL_HALF + 0.5)), half_extents=(_SL_HALF + 1.0, 4.5, 0.5), flags=1)
    w.add_box(center=(0.0, 4.5, (_SL_HALF + 0.5)), half_extents=(_SL_HALF + 1.0, 4.5, 0.5), flags=1)
    rng = np.random.default_rng(13131)
    for center, half, flags in _sample_suction_lab_boxes(rng, difficulty):
        w.add_box(center=center, half_extents=half, flags=flags)
    # Curved cylindrical arc ramp smoothly curving from floor y=0 (theta=pi) up to vertical/ceiling!
    w.add_arc(center=(0.0, 7.85, 14.0), radius=7.5, width=10.0, thickness=0.7, theta_min=0.40 * math.pi, theta_max=1.0 * math.pi, flags=0)
    cfg = SimConfig(spawn_pos=(0.0, 0.72, 0.0), spawn_pos_noise=1.5, spawn_yaw_noise=0.4, goal_pos=(0.0, 5.2, 12.0), goal_radius=3.5, max_episode_steps=180)
    return w, cfg


def _rew_level13(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    vel = env.sim.vel
    quat = env.sim.quat
    suc = env.sim.suction_strength
    speed = np.linalg.norm(vel, axis=1).astype(np.float32)

    goals = env.sim.car_goals
    diff = goals - pos
    dist = np.linalg.norm(diff, axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist, -5.0, 5.0).astype(np.float32)
    env.state.prev_dist = dist

    dy = (goals[:, 1] - pos[:, 1]).astype(np.float32)
    vert_err = np.abs(dy)
    delta_vert = np.clip(env.state.prev_vert_err - vert_err, -3.0, 3.0).astype(np.float32)
    env.state.prev_vert_err = vert_err

    dir_g = diff / (dist[:, None] + 1e-4)
    approach_spd = np.clip(np.sum(vel * dir_g, axis=1), 0.0, 35.0).astype(np.float32)

    # Fixed objective: reach target on wall/ceiling WHILE engaging suction (suc >= 0.25)
    in_zone = dist <= env.config.goal_radius
    finished = in_zone & (suc >= 0.25) & (~fell_mask)
    env.state.wp_idx = np.where(finished, 1, env.state.wp_idx)
    env.state.max_wp_idx = np.maximum(env.state.max_wp_idx, env.state.wp_idx)

    # Reward suction strongly (especially off the ground y > 1.2m or near target!)
    elevated_suc = ((pos[:, 1] > 1.2) | (dist < 8.0)).astype(np.float32)
    r_suction = wt["w_suction"] * suc * (0.25 + 0.75 * elevated_suc)
    r_prog = wt["w_progress"] * delta_dist
    r_vert = wt["w_vert"] * delta_vert
    r_speed = wt["w_speed"] * approach_spd
    r_look = wt["w_look"] * _heading_vel_align_xz(quat, vel)
    thr_mean_sq = np.mean(env.sim.thruster_level * env.sim.thruster_level, axis=1).astype(np.float32)
    r_fuel = -wt["w_fuel"] * thr_mean_sq

    # Anti-sitting-still on the floor
    idle_stall = (speed < 2.0) & (suc < 0.2) & (~finished)
    env.state.stuck_steps = np.where(idle_stall, np.minimum(env.state.stuck_steps + 1, 40), 0)
    r_stuck = -0.50 * idle_stall.astype(np.float32) * (1.0 + 0.04 * env.state.stuck_steps.astype(np.float32))

    elapsed_s = np.maximum(env.state.sim_time, 0.5)
    eff_speed = env.state.prev_h_cap / elapsed_s
    speed_bonus = 140.0 * np.clip(eff_speed / 14.0, 0.0, 1.5).astype(np.float32)
    r_succ = (wt["w_success"] + speed_bonus) * finished.astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    r_ctrl = -wt["w_ctrl"] * np.mean(actions * actions, axis=1).astype(np.float32)

    rew = r_prog + r_vert + r_suction + r_speed + r_look + r_fuel + r_stuck + r_succ + r_fall + r_time + r_ctrl
    terms = {
        "progress": r_prog, "vert": r_vert, "suction": r_suction, "speed": r_speed,
        "look_xz": r_look, "fuel_pen": r_fuel, "stuck_pen": r_stuck,
        "success": r_succ, "fall": r_fall, "time": r_time, "ctrl": r_ctrl,
    }
    fail = np.zeros_like(finished)
    return rew, terms, finished, fail


# ---------------------------------------------------------------------------
# Level 14: Procedural Vertical Navigation (ON TOP & BELOW Stacked Platforms)
# ---------------------------------------------------------------------------
_VN_HALF: float = 32.0


def _sample_vertical_nav_boxes(
    rng: np.random.Generator, difficulty: float = 0.0
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], int]]:
    """9 staggered stacked decks across 3 height tiers (3.4m, 6.8m, 10.2m) creating real overhangs & shafts."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], int]] = []
    tiers = (3.4, 6.8, 10.2 + 1.0 * d)
    for ti, base_y in enumerate(tiers):
        placed: list[tuple[float, float, float, float]] = []
        for k in range(3):
            hx = float(rng.uniform(5.2, 7.8))
            hz = float(rng.uniform(5.2, 7.8))
            cx, cz = (k - 1) * 14.0, (ti - 1) * 10.0
            for _try in range(20):
                tx = float(rng.uniform(-22.0, 22.0))
                tz = float(rng.uniform(-22.0, 22.0))
                if all(abs(tx - px) > (hx + phx + 2.5) or abs(tz - pz) > (hz + phz + 2.5) for px, pz, phx, phz in placed):
                    cx, cz = tx, tz
                    break
            placed.append((cx, cz, hx, hz))
            top_y = base_y + float(rng.uniform(-0.35, 0.35))
            boxes.append(((cx, top_y - 0.5, cz), (hx, 0.5, hz), 1))
    return boxes


def randomize_vertical_nav(
    world: WorldGeometry,
    sim_geom: dict[str, np.ndarray] | None,
    rng: np.random.Generator,
    difficulty: float = 0.0,
) -> None:
    boxes = _sample_vertical_nav_boxes(rng, difficulty)
    for k, (center, half, flags) in enumerate(boxes):
        b_idx = 5 + k
        if b_idx < len(world._boxes):
            world._boxes[b_idx] = (center, half, (0.0, 0.0, 0.0), flags)
            if sim_geom is not None and b_idx < sim_geom["box_center"].shape[0]:
                sim_geom["box_center"][b_idx] = np.array(center, dtype=np.float32)
                sim_geom["box_half"][b_idx] = np.array(half, dtype=np.float32)


def assign_vertical_nav_exercises(world: WorldGeometry, sim: RocketCarSim, state: LevelState, idxs: np.ndarray, rng: np.random.Generator) -> None:
    """50% UP (below overhang -> on top of high deck), 50% DOWN (on top of high deck -> below overhang / lower deck)."""
    decks: list[tuple[float, float, float, float, float]] = []  # (cx, top_y, cz, hx, hz)
    for idx in range(5, min(14, len(world._boxes))):
        c, h, _, _ = world._boxes[idx]
        decks.append((float(c[0]), float(c[1] + h[1]), float(c[2]), float(h[0]), float(h[2])))
    if not decks:
        return
    for ci in idxs:
        ci_i = int(ci)
        go_up = bool(rng.random() < 0.5)
        if go_up:
            # Pick a high deck as target (ON TOP), spawn BELOW on floor or lower deck (often near/under overhang!)
            td = decks[int(rng.integers(0, len(decks)))]
            tx = td[0] + float(rng.uniform(-td[3] * 0.55, td[3] * 0.55))
            tz = td[2] + float(rng.uniform(-td[4] * 0.55, td[4] * 0.55))
            ty = td[1] + 0.85
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(8.0, 16.0))
            sx = float(np.clip(td[0] + math.cos(ang) * rad, -26.0, 26.0))
            sz = float(np.clip(td[2] + math.sin(ang) * rad, -26.0, 26.0))
            sy = 0.72
        else:
            # Pick a high deck (Tier 2 or 3) to spawn ON TOP, target BELOW on floor (often under an overhang!)
            hi_decks = [d for d in decks if d[1] >= 5.5] or decks
            sd = hi_decks[int(rng.integers(0, len(hi_decks)))]
            sx = sd[0] + float(rng.uniform(-sd[3] * 0.5, sd[3] * 0.5))
            sz = sd[2] + float(rng.uniform(-sd[4] * 0.5, sd[4] * 0.5))
            sy = sd[1] + 0.72
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(8.0, 18.0))
            tx = float(np.clip(sd[0] + math.cos(ang) * rad, -26.0, 26.0))
            tz = float(np.clip(sd[2] + math.sin(ang) * rad, -26.0, 26.0))
            ty = 0.85
        sim.pos[ci_i, :] = np.array([sx, sy, sz], dtype=np.float32)
        yaw = math.atan2(tx - sx, tz - sz) + float(rng.uniform(-0.8, 0.8))
        sim.quat[ci_i, :] = np.array([math.cos(0.5 * yaw), 0.0, math.sin(0.5 * yaw), 0.0], dtype=np.float32)
        pt = np.array([tx, ty, tz], dtype=np.float32)
        sim.car_goals[ci_i, :] = pt
        state.side_at_gate[ci_i] = False
        d0 = float(np.linalg.norm(sim.pos[ci_i] - pt))
        state.prev_dist[ci_i] = d0
        state.prev_vert_err[ci_i] = abs(float(pt[1]) - sy)
        state.prev_h_cap[ci_i] = max(10.0, d0)


def _build_level14(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    """Procedural Multi-Tier Vertical Navigation Arena (9 staggered decks across 3 heights)."""
    w = WorldGeometry()
    w.add_box(center=(0.0, -0.5, 0.0), half_extents=(_VN_HALF, 0.5, _VN_HALF), flags=0)
    w.add_box(center=(-(_VN_HALF + 0.5), 6.0, 0.0), half_extents=(0.5, 6.0, _VN_HALF + 1.0), flags=1)
    w.add_box(center=((_VN_HALF + 0.5), 6.0, 0.0), half_extents=(0.5, 6.0, _VN_HALF + 1.0), flags=1)
    w.add_box(center=(0.0, 6.0, -(_VN_HALF + 0.5)), half_extents=(_VN_HALF + 1.0, 6.0, 0.5), flags=1)
    w.add_box(center=(0.0, 6.0, (_VN_HALF + 0.5)), half_extents=(_VN_HALF + 1.0, 6.0, 0.5), flags=1)
    rng = np.random.default_rng(14141)
    for center, half, flags in _sample_vertical_nav_boxes(rng, difficulty):
        w.add_box(center=center, half_extents=half, flags=flags)
    cfg = SimConfig(spawn_pos=(0.0, 0.72, 0.0), spawn_pos_noise=1.5, spawn_yaw_noise=math.pi, goal_pos=(0.0, 7.6, 12.0), goal_radius=3.5, max_episode_steps=180)
    return w, cfg


def _rew_level14(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    wt = env.reward_weights
    pos = env.sim.pos
    vel = env.sim.vel
    quat = env.sim.quat
    up_y = _body_up_y(quat)
    speed = np.linalg.norm(vel, axis=1).astype(np.float32)

    goals = env.sim.car_goals
    diff = goals - pos
    dist = np.linalg.norm(diff, axis=1).astype(np.float32)
    delta_dist = np.clip(env.state.prev_dist - dist, -6.0, 6.0).astype(np.float32)
    env.state.prev_dist = dist

    dy = (goals[:, 1] - pos[:, 1]).astype(np.float32)
    vert_err = np.abs(dy)
    delta_vert = np.clip(env.state.prev_vert_err - vert_err, -3.5, 3.5).astype(np.float32)
    env.state.prev_vert_err = vert_err

    h_dist = np.hypot(diff[:, 0], diff[:, 2]).astype(np.float32)
    dir_g = diff / (dist[:, None] + 1e-4)
    approach_spd = np.clip(np.sum(vel * dir_g, axis=1), 0.0, 40.0).astype(np.float32)
    vert_blocked = (vert_err >= 1.5) & (h_dist < 6.5)
    lift_thr_min = np.minimum(env.sim.thruster_level[:, 4], env.sim.thruster_level[:, 5])

    inverted = up_y < -0.25
    env.state.inverted_steps = np.where(inverted, env.state.inverted_steps + 1, 0)
    belly_fail = env.state.inverted_steps >= 30

    wall_hit = np.maximum.reduce([
        env.sim.hull_collision[:, 0], env.sim.hull_collision[:, 1],
        env.sim.hull_collision[:, 2], env.sim.hull_collision[:, 3],
    ])
    roof_hit = env.sim.hull_collision[:, 4]
    any_hull = env.sim.hull_collision[:, 6]
    pre_speed = np.linalg.norm(pre_vel, axis=1).astype(np.float32)
    speed_drop = np.maximum(0.0, pre_speed - speed).astype(np.float32)
    hard_crash = ((any_hull > 0.5) & (speed_drop > 2.5)).astype(np.float32)
    env.state.crashed_ever |= (wall_hit > 0.5) | (roof_hit > 0.5)

    finished = (dist <= env.config.goal_radius) & (~fell_mask) & (~belly_fail)
    env.state.wp_idx = np.where(finished, 1, env.state.wp_idx)
    env.state.max_wp_idx = np.maximum(env.state.max_wp_idx, env.state.wp_idx)

    total_thrust = np.abs(actions[:, 0]) + np.sum(env.sim.thruster_level, axis=1)
    accel_mag = np.linalg.norm(vel - pre_vel, axis=1).astype(np.float32) * float(env.config.policy_hz)
    thrust_stuck = (total_thrust > 0.35) & (speed < 2.5) & (accel_mag < 3.5) & (~finished)
    idle_stall = (speed < 2.5) & (~finished)
    is_stuck = thrust_stuck | idle_stall
    env.state.stuck_steps = np.where(is_stuck, np.minimum(env.state.stuck_steps + 1, 40), 0)
    esc = 1.0 + 0.04 * env.state.stuck_steps.astype(np.float32)

    r_prog = wt["w_progress"] * delta_dist
    r_vert = wt["w_vert"] * delta_vert
    need_up = ((dy > 1.2) & (roof_hit < 0.5)).astype(np.float32)
    r_lift = (0.14 * lift_thr_min * np.maximum(0.0, up_y) + 0.10 * np.clip(vel[:, 1], 0.0, 18.0)) * need_up
    no_vert_climb = ((dy > 1.5) & (vel[:, 1] < 1.2)) | ((dy < -1.5) & (vel[:, 1] > -1.2))
    r_vert_park = -2.0 * (vert_blocked & no_vert_climb).astype(np.float32)
    r_speed = wt["w_speed"] * approach_spd * (1.0 - wall_hit) * (~vert_blocked).astype(np.float32)
    r_look = wt["w_look"] * _heading_vel_align_xz(quat, vel) * (~vert_blocked).astype(np.float32)
    ang_mag = np.linalg.norm(env.sim.angvel, axis=1).astype(np.float32)
    r_spin = -wt.get("w_spin", 0.22) * (np.maximum(0.0, ang_mag - 1.2) ** 2)
    r_wall = -wt["w_wall_hit"] * wall_hit
    r_crash = -wt["w_crash"] * (0.30 * speed_drop * any_hull + 1.8 * hard_crash)
    r_scrape = -wt["w_scrape"] * any_hull - 4.5 * roof_hit - 14.0 * belly_fail.astype(np.float32)
    r_flip = -wt["w_flip"] * np.maximum(0.0, 0.55 - up_y) * 0.5
    r_stuck = -wt["w_stuck"] * thrust_stuck.astype(np.float32) * esc - 0.60 * idle_stall.astype(np.float32) * esc
    thr_mean_sq = np.mean(env.sim.thruster_level * env.sim.thruster_level, axis=1).astype(np.float32)
    r_fuel = -wt["w_fuel"] * thr_mean_sq

    elapsed_s = np.maximum(env.state.sim_time, 0.5)
    eff_speed = env.state.prev_h_cap / elapsed_s
    speed_bonus = 180.0 * np.clip(eff_speed / 16.0, 0.0, 1.6).astype(np.float32)
    r_succ = (wt["w_success"] + speed_bonus) * finished.astype(np.float32) + 40.0 * (finished & (~env.state.crashed_ever)).astype(np.float32)
    r_fall = -wt["w_fall"] * fell_mask.astype(np.float32)
    r_time = np.full_like(dist, -wt["w_time"])
    r_ctrl = -wt["w_ctrl"] * np.mean(actions * actions, axis=1).astype(np.float32)

    rew = r_prog + r_vert + r_lift + r_vert_park + r_speed + r_look + r_spin + r_wall + r_crash + r_scrape + r_flip + r_stuck + r_fuel + r_succ + r_fall + r_time + r_ctrl
    terms = {
        "progress": r_prog, "vert": r_vert, "lift": r_lift, "vert_park": r_vert_park,
        "speed": r_speed, "look_xz": r_look, "spin_pen": r_spin, "fuel_pen": r_fuel, "wall_pen": r_wall,
        "crash_pen": r_crash, "scrape_pen": r_scrape, "flip_pen": r_flip, "stuck_pen": r_stuck,
        "success": r_succ, "fall": r_fall, "time": r_time, "ctrl": r_ctrl,
    }
    fail = belly_fail
    return rew, terms, finished, fail


# ---------------------------------------------------------------------------
# Level 15: Ultimate Procedural Omni-Arena (ALL Obstacles, Thousands of Maps)
# ---------------------------------------------------------------------------
_OMNI_HALF: float = 38.0


def _sample_omni_proc_boxes(
    rng: np.random.Generator, difficulty: float = 0.0
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], int]]:
    """22 procedural obstacle boxes combining ALL obstacle types:
    - Boxes 5..10 (6): Multi-tier stacked overhanging platforms (vertical nav UP & DOWN)
    - Boxes 11..14 (4): Wall-with-random-hole divider (pure vision hole threading)
    - Boxes 15..18 (4): Tall vertical suction walls
    - Boxes 19..21 (3): Overhead suction ceiling bridges
    - Boxes 22..26 (5): Narrow slalom pillars / obstacles
    """
    d = float(np.clip(difficulty, 0.0, 1.0))
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], int]] = []

    # 1. Six multi-tier stacked floating platforms (y = 3.2m, 6.5m, 9.8m)
    tier_ys = (3.2, 3.6, 6.5, 6.8, 9.6, 10.0)
    for k, ty in enumerate(tier_ys):
        hx = float(rng.uniform(4.8, 7.2))
        hz = float(rng.uniform(4.8, 7.2))
        cx = float(rng.uniform(-26.0, 26.0))
        cz = float(rng.uniform(-26.0, 26.0))
        if abs(cz) < 6.0 and abs(cx) < 12.0:
            cz = 14.0 if k % 2 == 0 else -14.0
        boxes.append(((cx, ty - 0.5, cz), (hx, 0.5, hz), 1))

    # 2. Wall-with-random-hole divider across central corridor (z = random in [-4, +4], 4 segments)
    wz = float(rng.uniform(-4.0, 4.0))
    hx_hole = float(rng.uniform(-7.0, 7.0))
    hy_hole = float(rng.uniform(2.2, 5.8))
    hw = 6.0 - 1.6 * d
    hh = 4.2 - 1.2 * d
    for center, half in _hole_boxes_for_wall(wz, hx_hole, hy_hole, hw, hh):
        boxes.append((center, half, 1))

    # 3. Four tall vertical suction walls
    for k in range(4):
        orient_x = (k % 2 == 0)
        span = float(rng.uniform(5.5, 8.5))
        h = float(rng.uniform(3.8, 4.8))
        hx, hz = (span, 0.55) if orient_x else (0.55, span)
        wx = float(rng.uniform(-26.0, 26.0))
        wz_w = float(rng.uniform(-26.0, 26.0))
        if abs(wz_w - wz) < 5.0:
            wz_w = wz + (14.0 if k % 2 == 0 else -14.0)
        boxes.append(((wx, h, wz_w), (hx, h, hz), 1))

    # 4. Three overhead ceiling bridges (suction ceilings + under-passes)
    for k in range(3):
        bx = float(rng.uniform(-22.0, 22.0))
        bz = float(rng.uniform(-22.0, 22.0))
        by = float(rng.uniform(5.2, 7.6))
        boxes.append(((bx, by, bz), (float(rng.uniform(5.5, 8.0)), 0.45, float(rng.uniform(4.0, 6.5))), 1))

    # 5. Five random slalom pillars
    for _ in range(5):
        px = float(rng.uniform(-28.0, 28.0))
        pz = float(rng.uniform(-28.0, 28.0))
        ph = float(rng.uniform(2.5, 5.0))
        boxes.append(((px, ph, pz), (float(rng.uniform(0.8, 1.8)), ph, float(rng.uniform(0.8, 1.8))), 1))

    return boxes


def randomize_omni_proc(
    world: WorldGeometry,
    sim_geom: dict[str, np.ndarray] | None,
    rng: np.random.Generator,
    difficulty: float = 0.0,
) -> None:
    boxes = _sample_omni_proc_boxes(rng, difficulty)
    for k, (center, half, flags) in enumerate(boxes):
        b_idx = 5 + k
        if b_idx < len(world._boxes):
            world._boxes[b_idx] = (center, half, (0.0, 0.0, 0.0), flags)
            if sim_geom is not None and b_idx < sim_geom["box_center"].shape[0]:
                sim_geom["box_center"][b_idx] = np.array(center, dtype=np.float32)
                sim_geom["box_half"][b_idx] = np.array(half, dtype=np.float32)


def assign_omni_proc_exercises(world: WorldGeometry, sim: RocketCarSim, state: LevelState, idxs: np.ndarray, rng: np.random.Generator) -> None:
    """Balanced 4-mode 1-step exercises inside the unified omni-arena (all land-and-parkable!):
    25% UP onto high stacked platform, 25% DOWN off high deck, 25% THROUGH random wall hole,
    25% RANDOM RECOVERY from awkward/bad mid-air tilted & moving states!
    """
    decks: list[tuple[float, float, float, float, float]] = []
    for idx in range(5, min(11, len(world._boxes))):
        c, h, _, _ = world._boxes[idx]
        decks.append((float(c[0]), float(c[1] + h[1]), float(c[2]), float(h[0]), float(h[2])))
    # Recover random wall-hole center from boxes 11..14 (b_bot=13, b_top=14)
    hole_x, hole_y, hole_z = 0.0, 3.5, 0.0
    if len(world._boxes) > 14:
        bc_b, bh_b, _, _ = world._boxes[13]
        bc_t, bh_t, _, _ = world._boxes[14]
        hole_x = float(bc_b[0])
        hole_z = float(bc_b[2])
        hole_y = 0.5 * ((float(bc_b[1]) + float(bh_b[1])) + (float(bc_t[1]) - float(bh_t[1])))

    for ci in idxs:
        ci_i = int(ci)
        mode = int(rng.integers(0, 4))
        is_suc = False
        pitch = 0.0
        roll = 0.0
        vx = vy = vz = 0.0
        if mode == 0 and decks:
            # UP vertical nav onto high stacked platform
            td = decks[int(rng.integers(0, len(decks)))]
            tx = td[0] + float(rng.uniform(-td[3] * 0.5, td[3] * 0.5))
            tz = td[2] + float(rng.uniform(-td[4] * 0.5, td[4] * 0.5))
            ty = td[1] + 0.85
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(9.0, 17.0))
            sx = float(np.clip(td[0] + math.cos(ang) * rad, -30.0, 30.0))
            sz = float(np.clip(td[2] + math.sin(ang) * rad, -30.0, 30.0))
            sy = 0.72
            yaw = math.atan2(tx - sx, tz - sz) + float(rng.uniform(-0.6, 0.6))
        elif mode == 1 and decks:
            # DOWN vertical nav off high deck to lower floor/under-overhang
            hi = [d for d in decks if d[1] >= 5.5] or decks
            sd = hi[int(rng.integers(0, len(hi)))]
            sx = sd[0] + float(rng.uniform(-sd[3] * 0.5, sd[3] * 0.5))
            sz = sd[2] + float(rng.uniform(-sd[4] * 0.5, sd[4] * 0.5))
            sy = sd[1] + 0.72
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(9.0, 18.0))
            tx = float(np.clip(sd[0] + math.cos(ang) * rad, -30.0, 30.0))
            tz = float(np.clip(sd[2] + math.sin(ang) * rad, -30.0, 30.0))
            ty = 0.85
            yaw = math.atan2(tx - sx, tz - sz) + float(rng.uniform(-0.6, 0.6))
        elif mode == 2:
            # THROUGH random wall-hole vision sprint — target sits cleanly on the floor (ty=0.85) so car can land & park!
            sx = float(rng.uniform(-8.0, 8.0))
            sy = 0.72
            sz = hole_z - float(rng.uniform(11.0, 15.0))
            tx = hole_x + float(rng.uniform(-2.5, 2.5))
            ty = 0.85
            tz = hole_z + float(rng.uniform(7.0, 12.0))
            yaw = float(rng.uniform(-0.35, 0.35))
        else:
            # RANDOM RECOVERY: awkward mid-air/tilted/moving spawn anywhere in the arena -> recover upright, navigate, land & park!
            sx = float(rng.uniform(-26.0, 26.0))
            sz = float(rng.uniform(-26.0, 26.0))
            sy = float(rng.uniform(1.8, 7.5))
            yaw = float(rng.uniform(-math.pi, math.pi))
            pitch = float(rng.uniform(-0.75, 0.75))  # up to +-43 deg pitch
            roll = float(rng.uniform(-0.85, 0.85))   # up to +-49 deg roll
            vx = float(rng.uniform(-7.0, 7.0))
            vy = float(rng.uniform(-3.0, 4.0))
            vz = float(rng.uniform(-7.0, 7.0))
            if decks and rng.random() < 0.45:
                td = decks[int(rng.integers(0, len(decks)))]
                tx = td[0] + float(rng.uniform(-td[3] * 0.5, td[3] * 0.5))
                tz = td[2] + float(rng.uniform(-td[4] * 0.5, td[4] * 0.5))
                ty = td[1] + 0.85
            else:
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                rad = float(rng.uniform(10.0, 20.0))
                tx = float(np.clip(sx + math.cos(ang) * rad, -28.0, 28.0))
                tz = float(np.clip(sz + math.sin(ang) * rad, -28.0, 28.0))
                ty = 0.85

        sim.pos[ci_i, :] = np.array([sx, sy, sz], dtype=np.float32)
        cy, sy_a = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        cp, sp_a = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
        cr, sr_a = math.cos(0.5 * roll), math.sin(0.5 * roll)
        sim.quat[ci_i, :] = np.array([
            cy * cp * cr + sy_a * sp_a * sr_a,
            cy * sp_a * cr + sy_a * cp * sr_a,
            sy_a * cp * cr - cy * sp_a * sr_a,
            cy * cp * sr_a - sy_a * sp_a * cr,
        ], dtype=np.float32)
        sim.vel[ci_i, :] = np.array([vx, vy, vz], dtype=np.float32)
        pt = np.array([tx, ty, tz], dtype=np.float32)
        sim.car_goals[ci_i, :] = pt
        state.side_at_gate[ci_i] = is_suc
        d0 = float(np.linalg.norm(sim.pos[ci_i] - pt))
        state.prev_dist[ci_i] = d0
        state.prev_vert_err[ci_i] = abs(ty - sy)
        state.prev_h_cap[ci_i] = max(10.0, d0)


def _build_level15(difficulty: float) -> tuple[WorldGeometry, SimConfig]:
    """Ultimate Procedural Omni-Arena containing ALL obstacle types (thousands of random versions)."""
    w = WorldGeometry()
    w.add_box(center=(0.0, -0.5, 0.0), half_extents=(_OMNI_HALF, 0.5, _OMNI_HALF), flags=0)
    w.add_box(center=(-(_OMNI_HALF + 0.5), 6.0, 0.0), half_extents=(0.5, 6.0, _OMNI_HALF + 1.0), flags=1)
    w.add_box(center=((_OMNI_HALF + 0.5), 6.0, 0.0), half_extents=(0.5, 6.0, _OMNI_HALF + 1.0), flags=1)
    w.add_box(center=(0.0, 6.0, -(_OMNI_HALF + 0.5)), half_extents=(_OMNI_HALF + 1.0, 6.0, 0.5), flags=1)
    w.add_box(center=(0.0, 6.0, (_OMNI_HALF + 0.5)), half_extents=(_OMNI_HALF + 1.0, 6.0, 0.5), flags=1)
    rng = np.random.default_rng(15151)
    for center, half, flags in _sample_omni_proc_boxes(rng, difficulty):
        w.add_box(center=center, half_extents=half, flags=flags)
    # Curved cylindrical arc transition ramp
    w.add_arc(center=(-20.0, 7.85, 18.0), radius=7.5, width=9.0, thickness=0.7, theta_min=0.40 * math.pi, theta_max=1.0 * math.pi, flags=0)
    cfg = SimConfig(spawn_pos=(0.0, 0.72, -12.0), spawn_pos_noise=1.5, spawn_yaw_noise=0.5, goal_pos=(0.0, 6.5, 12.0), goal_radius=3.5, max_episode_steps=240)
    return w, cfg


def _rew_level15(env: LevelEnv, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions):
    # Reuses the unified omni reward (vertical delta + suction + speed + 2D XZ look + fuel + crash + anti-idle)
    return _rew_level12(env, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell_mask, actions)


_STD_BOUNDS = {
    "w_progress": WeightBound(0.2, 5.0, 1.0, "Delta-distance progress weight"),
    "w_success": WeightBound(5.0, 50.0, 20.0, "Terminal success bonus"),
    "w_fall": WeightBound(2.0, 30.0, 10.0, "Fall / NaN penalty"),
    "w_time": WeightBound(0.0, 0.05, 0.005, "Per-step time cost"),
    "w_ctrl": WeightBound(0.0, 0.05, 0.002, "Action magnitude penalty"),
}

LEVEL_SPECS: dict[str, LevelSpec] = {
    "level1_drive": LevelSpec(
        name="level1_drive",
        objective_text="Drive quickly and cleanly to the glowing goal light on the flat platform.",
        weight_bounds=_STD_BOUNDS,
        build_world=_build_level1,
        compute_reward_and_success=_rew_level1,
    ),
    "level2_wall_jump": LevelSpec(
        name="level2_wall_jump",
        objective_text="Jump over the thin wall using thrusters and land stably upright on the far side toward the goal.",
        weight_bounds={**_STD_BOUNDS, "w_height": WeightBound(0.0, 5.0, 1.0, "Capped pre-wall height bonus"), "w_gate": WeightBound(0.0, 20.0, 6.0, "Clearing wall bonus")},
        build_world=_build_level2,
        compute_reward_and_success=_rew_level2,
    ),
    "level3_flip": LevelSpec(
        name="level3_flip",
        objective_text="Take off from the platform, perform a full 360-degree flip in the air, land upright near the start, and stay stable.",
        weight_bounds={
            "w_height": WeightBound(0.0, 6.0, 2.0, "Capped takeoff height bonus before flip completes"),
            "w_rot": WeightBound(0.5, 10.0, 3.0, "Progress reward per radian of flip rotation (capped at 2*pi)"),
            "w_upright": WeightBound(0.0, 6.0, 2.0, "Upright alignment reward after completing flip"),
            "w_dist": WeightBound(0.0, 4.0, 0.5, "Penalty for drifting far from start"),
            "w_success": WeightBound(5.0, 60.0, 25.0, "Terminal bonus for full flip + stable upright landing"),
            "w_fall": WeightBound(2.0, 30.0, 10.0, "Fall / NaN penalty"),
            "w_time": WeightBound(0.0, 0.05, 0.004, "Per-step time cost"),
            "w_ctrl": WeightBound(0.0, 0.05, 0.002, "Action smoothness/cost"),
        },
        build_world=_build_level3,
        compute_reward_and_success=_rew_level3,
    ),
    "level4_hole": LevelSpec(
        name="level4_hole",
        objective_text="Launch and fly cleanly through the shrinking wall aperture, then land stably on the far side.",
        weight_bounds={**_STD_BOUNDS, "w_gate": WeightBound(0.0, 25.0, 8.0, "Passing through hole bonus")},
        build_world=_build_level4,
        compute_reward_and_success=_rew_level4,
    ),
    "level5_slit": LevelSpec(
        name="level5_slit",
        objective_text="Roll onto the car's side to fit through the narrow vertical slit, then recover upright and land stably.",
        weight_bounds={**_STD_BOUNDS, "w_roll": WeightBound(0.0, 6.0, 1.5, "Side-roll alignment bonus before slit"), "w_gate": WeightBound(0.0, 25.0, 8.0, "Passing through slit bonus")},
        build_world=_build_level5,
        compute_reward_and_success=_rew_level5,
    ),
    "level6_ceiling": LevelSpec(
        name="level6_ceiling",
        objective_text="Climb to the overhead ceiling, stick upside-down using underbody suction, then detach and land upright on the floor at the goal.",
        weight_bounds={**_STD_BOUNDS, "w_ceiling": WeightBound(0.0, 8.0, 2.0, "Reward for holding upside-down on ceiling with suction"), "w_height": WeightBound(0.0, 5.0, 1.0, "Capped height reward before reaching ceiling")},
        build_world=_build_level6,
        compute_reward_and_success=_rew_level6,
    ),
    "level7_parking": LevelSpec(
        name="level7_parking",
        objective_text="Land cleanly and come to a stable stop inside the single free parking spot between parked vehicles.",
        weight_bounds={**_STD_BOUNDS, "w_slot": WeightBound(0.0, 8.0, 2.0, "In-slot alignment bonus")},
        build_world=_build_level7,
        compute_reward_and_success=_rew_level7,
    ),
    "level8_overtake": LevelSpec(
        name="level8_overtake",
        objective_text="Overtake the slow truck with trailer while avoiding the oncoming bus, then reach the goal zone cleanly.",
        weight_bounds={**_STD_BOUNDS, "w_crash": WeightBound(2.0, 40.0, 12.0, "Collision penalty with truck or bus")},
        build_world=_build_level8,
        compute_reward_and_success=_rew_level8,
    ),
    "level9_pole_chase": LevelSpec(
        name="level9_pole_chase",
        objective_text="Sprint to the luminous pole as fast as possible and stop stably at its base; adapt immediately whenever the pole moves.",
        weight_bounds={
            "w_progress": WeightBound(0.5, 5.0, 1.5, "Delta-distance progress weight"),
            "w_speed": WeightBound(0.0, 4.0, 1.0, "Approach speed reward when far from pole"),
            "w_brake": WeightBound(0.0, 5.0, 1.5, "Braking penalty when close to pole"),
            "w_hold": WeightBound(0.0, 5.0, 1.5, "Reward for holding stopped upright at pole"),
            "w_success": WeightBound(10.0, 60.0, 25.0, "Capture bonus on 15-tick stop at pole"),
            "w_fall": WeightBound(2.0, 30.0, 10.0, "Fall / NaN penalty"),
            "w_time": WeightBound(0.0, 0.05, 0.008, "Per-step time cost"),
            "w_ctrl": WeightBound(0.0, 0.05, 0.002, "Action cost"),
            "w_flip": WeightBound(0.2, 5.0, 1.2, "Penalty for tilting/flipping belly-up"),
            "w_roof": WeightBound(0.5, 10.0, 2.0, "Penalty per roof (TOP) hull contact tick"),
        },
        build_world=_build_level9,
        compute_reward_and_success=_rew_level9,
    ),
    "level10_gauntlet": LevelSpec(
        name="level10_gauntlet",
        objective_text="Traverse the full procedural multi-step stunt course (slalom walls, jump gap, hole, suction wall, ceiling tunnel, curved ramp, elevated finish island).",
        weight_bounds={
            "w_progress": WeightBound(0.5, 5.0, 2.5, "Delta-distance progress to active waypoint"),
            "w_speed": WeightBound(0.0, 0.5, 0.12, "Approach-speed reward toward active waypoint"),
            "w_stage": WeightBound(5.0, 60.0, 35.0, "Bonus per waypoint reached"),
            "w_suction": WeightBound(0.0, 6.0, 2.5, "Suction engagement reward on wall/ceiling sections"),
            "w_flip": WeightBound(0.0, 4.0, 0.45, "Anti-tilt/flip penalty on non-stunt sections"),
            "w_straight": WeightBound(0.0, 0.3, 0.03, "Heading straightness reward while moving toward waypoint"),
            "w_look": WeightBound(0.0, 0.5, 0.12, "2D XZ dot-product reward for looking in direction of movement"),
            "w_scrape": WeightBound(0.0, 3.0, 0.80, "Hard hull-scraping penalty on non-stunt sections"),
            "w_wall_hit": WeightBound(0.0, 10.0, 4.00, "Very hard per-step penalty for hitting any wall (F/B/L/R)"),
            "w_crash": WeightBound(0.0, 25.0, 14.0, "Very hard wall/obstacle impact crash penalty"),
            "w_stuck": WeightBound(0.0, 8.0, 1.8, "Strong penalty for thrusting with near-zero acceleration (wedged/stuck)"),
            "w_below": WeightBound(0.0, 2.0, 0.35, "Per-step negative reward for being below platform height"),
            "w_success": WeightBound(20.0, 150.0, 100.0, "Terminal finish bonus (+ up to +100 speed bonus)"),
            "w_fall": WeightBound(2.0, 30.0, 10.0, "Fall / NaN penalty"),
            "w_time": WeightBound(0.0, 0.15, 0.05, "Per-step time cost (rewards faster completion)"),
            "w_ctrl": WeightBound(0.0, 0.05, 0.001, "Action cost"),
        },
        build_world=_build_level10,
        compute_reward_and_success=_rew_level10,
    ),
    "level11_vision_holes": LevelSpec(
        name="level11_vision_holes",
        objective_text="Use Fovea + 360° Lidar vision to locate and fly cleanly through 6 procedurally randomized wall holes in an enclosed corridor without hitting walls.",
        weight_bounds={
            "w_progress": WeightBound(0.5, 5.0, 2.5, "Privileged potential-based progress toward next random hole (obs stays vision-only)"),
            "w_explore": WeightBound(0.0, 4.0, 1.2, "Frontier exploration bonus per new meter of corridor explored cleanly"),
            "w_speed": WeightBound(0.0, 0.8, 0.25, "Strong approach-speed reward toward next random hole"),
            "w_look": WeightBound(0.0, 1.5, 0.65, "Way stronger 2D XZ dot-product reward for looking in direction of movement"),
            "w_gate": WeightBound(5.0, 80.0, 45.0, "High bonus per random wall hole cleared (+ speed & clean bonus)"),
            "w_wall_hit": WeightBound(0.0, 12.0, 4.5, "Very strong per-step penalty for hitting any wall (F/B/L/R)"),
            "w_crash": WeightBound(0.0, 35.0, 20.0, "Very strong high-speed wall impact crash penalty"),
            "w_scrape": WeightBound(0.0, 3.0, 0.80, "Strong hull scraping penalty"),
            "w_stuck": WeightBound(0.0, 10.0, 3.5, "Big escalating penalty for staying still / getting stuck before goal"),
            "w_flip": WeightBound(0.0, 4.0, 0.5, "Anti-tilt/flip penalty"),
            "w_success": WeightBound(50.0, 400.0, 250.0, "Large full-path finish bonus (+ up to +300 speed bonus)"),
            "w_fall": WeightBound(2.0, 30.0, 10.0, "Fall / NaN penalty"),
            "w_time": WeightBound(0.0, 0.20, 0.08, "Strong per-step time cost (rewards blasting through fast)"),
            "w_ctrl": WeightBound(0.0, 0.05, 0.001, "Action magnitude cost"),
        },
        build_world=_build_level11,
        compute_reward_and_success=_rew_level11,
    ),
    "level12_proc_arena": LevelSpec(
        name="level12_proc_arena",
        objective_text="Race at maximum speed through 6 randomly generated 3D waypoints inside a procedurally generated 3D obstacle world (floating islands, walls, bridges) using vision.",
        weight_bounds={
            "w_progress": WeightBound(0.5, 5.0, 2.8, "Delta-distance progress to active random 3D waypoint"),
            "w_vert": WeightBound(0.5, 8.0, 3.5, "Potential-based vertical altitude delta reward (UP & DOWN)"),
            "w_speed": WeightBound(0.0, 1.0, 0.45, "Strong approach-speed reward toward target"),
            "w_look": WeightBound(0.0, 0.5, 0.12, "2D XZ dot-product reward for looking in direction of movement"),
            "w_spin": WeightBound(0.0, 1.0, 0.22, "Quadratic anti-spin/donut damping penalty on excessive angular velocity"),
            "w_orbit": WeightBound(0.0, 1.0, 0.22, "Penalty for needlessly orbiting sideways around the target"),
            "w_hover": WeightBound(0.0, 2.0, 0.75, "Penalty for needlessly hovering/burning rockets near the target instead of landing"),
            "w_suction": WeightBound(0.0, 5.0, 1.8, "Suction engagement reward on random wall/ceiling suction exercises"),
            "w_fuel": WeightBound(0.0, 0.5, 0.12, "Thruster fuel-efficiency penalty (encourages wheels & suction over constant rockets)"),
            "w_stage": WeightBound(10.0, 100.0, 50.0, "Unused in 1-step mode (kept for compat)"),
            "w_wall_hit": WeightBound(0.0, 10.0, 2.0, "Strong per-step penalty for hitting walls/obstacles"),
            "w_crash": WeightBound(0.0, 25.0, 10.0, "Strong high-speed impact crash penalty"),
            "w_scrape": WeightBound(0.0, 2.0, 0.35, "Hull scraping penalty"),
            "w_stuck": WeightBound(0.0, 10.0, 2.5, "Even stronger escalating penalty for sitting still / getting stuck"),
            "w_flip": WeightBound(0.0, 4.0, 0.5, "Anti-tilt/flip penalty"),
            "w_success": WeightBound(50.0, 400.0, 250.0, "Large 1-step finish bonus (+ up to +288 normalized speed bonus)"),
            "w_fall": WeightBound(2.0, 30.0, 10.0, "Fall / NaN penalty"),
            "w_time": WeightBound(0.0, 0.25, 0.10, "Strong per-step time cost (rewards fast completion)"),
            "w_ctrl": WeightBound(0.0, 0.05, 0.001, "Action magnitude cost"),
        },
        build_world=_build_level12,
        compute_reward_and_success=_rew_level12,
    ),
    "level13_suction_lab": LevelSpec(
        name="level13_suction_lab",
        objective_text="Procedural suction arena: climb curved ramps, stick upside-down to random overhead ceilings and sideways to vertical walls using underbody suction.",
        weight_bounds={
            "w_progress": WeightBound(0.5, 5.0, 2.5, "Delta-distance progress to ceiling/wall suction target"),
            "w_vert": WeightBound(0.5, 8.0, 3.0, "Vertical climb delta toward ceiling/wall target"),
            "w_suction": WeightBound(0.5, 8.0, 3.5, "Strong reward for engaging suction on walls & ceilings"),
            "w_speed": WeightBound(0.0, 1.0, 0.25, "Approach-speed reward"),
            "w_look": WeightBound(0.0, 0.5, 0.10, "2D XZ look-where-you-move alignment"),
            "w_fuel": WeightBound(0.0, 0.5, 0.08, "Thruster fuel-efficiency penalty"),
            "w_success": WeightBound(50.0, 400.0, 250.0, "Finish bonus for reaching wall/ceiling target with suction engaged"),
            "w_fall": WeightBound(2.0, 30.0, 10.0, "Fall / NaN penalty"),
            "w_time": WeightBound(0.0, 0.20, 0.08, "Per-step time cost"),
            "w_ctrl": WeightBound(0.0, 0.05, 0.001, "Action magnitude cost"),
        },
        build_world=_build_level13,
        compute_reward_and_success=_rew_level13,
    ),
    "level14_vertical_nav": LevelSpec(
        name="level14_vertical_nav",
        objective_text="Procedural multi-tier vertical navigation: use vision to route around overhangs, fly ON TOP of high stacked platforms, and dive BELOW platforms fast.",
        weight_bounds={
            "w_progress": WeightBound(0.5, 5.0, 2.5, "Delta-distance progress to 3D platform target"),
            "w_vert": WeightBound(1.0, 10.0, 4.5, "Strong potential-based vertical delta reward (UP & DOWN)"),
            "w_speed": WeightBound(0.0, 1.0, 0.35, "Approach-speed reward toward target"),
            "w_look": WeightBound(0.0, 0.5, 0.12, "2D XZ look-where-you-move alignment"),
            "w_wall_hit": WeightBound(0.0, 10.0, 2.0, "Strong wall/overhang collision penalty"),
            "w_crash": WeightBound(0.0, 25.0, 10.0, "Strong impact crash penalty"),
            "w_scrape": WeightBound(0.0, 2.0, 0.35, "Hull scraping penalty"),
            "w_stuck": WeightBound(0.0, 10.0, 1.5, "Escalating anti-sitting-still / stuck penalty"),
            "w_fuel": WeightBound(0.0, 0.5, 0.10, "Thruster fuel-efficiency penalty"),
            "w_flip": WeightBound(0.0, 4.0, 0.5, "Anti-tilt/flip penalty"),
            "w_success": WeightBound(50.0, 400.0, 250.0, "Finish bonus (+ distance-normalized speed bonus)"),
            "w_fall": WeightBound(2.0, 30.0, 10.0, "Fall / NaN penalty"),
            "w_time": WeightBound(0.0, 0.25, 0.09, "Per-step time cost"),
            "w_ctrl": WeightBound(0.0, 0.05, 0.001, "Action magnitude cost"),
        },
        build_world=_build_level14,
        compute_reward_and_success=_rew_level14,
    ),
    "level15_omni_proc": LevelSpec(
        name="level15_omni_proc",
        objective_text="Ultimate procedural omni-arena combining ALL obstacle types (stacked overhangs, wall holes, suction walls/ceilings, curved ramp, slalom pillars) across thousands of random maps.",
        weight_bounds={
            "w_progress": WeightBound(0.5, 5.0, 2.8, "Delta-distance progress to active 3D target"),
            "w_vert": WeightBound(1.0, 10.0, 4.0, "Strong vertical delta reward (UP & DOWN)"),
            "w_speed": WeightBound(0.0, 1.0, 0.45, "Strong approach-speed reward"),
            "w_look": WeightBound(0.0, 0.5, 0.12, "2D XZ look-where-you-move alignment"),
            "w_spin": WeightBound(0.0, 1.0, 0.22, "Quadratic anti-spin/donut damping penalty on excessive angular velocity"),
            "w_orbit": WeightBound(0.0, 1.0, 0.22, "Penalty for needlessly orbiting sideways around the target"),
            "w_hover": WeightBound(0.0, 2.0, 0.75, "Penalty for needlessly hovering/burning rockets near the target instead of landing"),
            "w_suction": WeightBound(0.5, 8.0, 3.0, "Suction engagement reward on wall/ceiling exercises"),
            "w_fuel": WeightBound(0.0, 0.5, 0.12, "Thruster fuel-efficiency penalty"),
            "w_wall_hit": WeightBound(0.0, 10.0, 2.0, "Strong obstacle collision penalty"),
            "w_crash": WeightBound(0.0, 25.0, 10.0, "Strong impact crash penalty"),
            "w_scrape": WeightBound(0.0, 2.0, 0.35, "Hull scraping penalty"),
            "w_stuck": WeightBound(0.0, 10.0, 1.5, "Escalating anti-sitting-still / stuck penalty"),
            "w_flip": WeightBound(0.0, 4.0, 0.5, "Anti-tilt/flip penalty"),
            "w_success": WeightBound(50.0, 400.0, 250.0, "Finish bonus (+ distance-normalized speed bonus)"),
            "w_fall": WeightBound(2.0, 30.0, 10.0, "Fall / NaN penalty"),
            "w_time": WeightBound(0.0, 0.25, 0.10, "Per-step time cost"),
            "w_ctrl": WeightBound(0.0, 0.05, 0.001, "Action magnitude cost"),
        },
        build_world=_build_level15,
        compute_reward_and_success=_rew_level15,
    ),
}
