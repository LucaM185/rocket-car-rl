"""Unit tests for Milestone 1: rigid-body physics, contacts, suction, determinism, and float32 types."""

from __future__ import annotations

import io
import math
import numpy as np
import numba
import pytest
import torch

from rocket_car import RocketCarSim, SimConfig, ThreadConfig, WorldGeometry, configure_threads
from rocket_car.config import ACT_DIM, OBS_DIM
from rocket_car.kernels import step_kernel


def test_free_fall_analytic():
    """Free fall with zero drag matches analytic y(t) = y0 - 0.5*g*t^2 and vy(t) = -g*t."""
    cfg = SimConfig(
        physics_hz=120.0,
        policy_hz=30.0,
        linear_drag=0.0,
        angular_drag=0.0,
        spawn_pos=(0.0, 100.0, 0.0),
        fall_y_threshold=-1000.0,
        max_episode_steps=1000,
    )
    world = WorldGeometry()  # empty void
    sim = RocketCarSim(num_cars=4, world=world, config=cfg, seed=1, auto_reset=False)
    actions = np.zeros((4, ACT_DIM), dtype=np.float32)

    n_steps = 60  # 2.0 seconds at 30 Hz
    for _ in range(n_steps):
        sim.step(actions)

    t = n_steps / cfg.policy_hz  # 2.0 s
    g = cfg.gravity
    expected_vy = -g * t
    # Semi-implicit Euler has O(dt) offset of -0.5*g*t*dt relative to continuous -0.5*g*t^2
    dt = float(cfg.dt)
    expected_y_analytic = 100.0 - 0.5 * g * t * t
    expected_y_sie = expected_y_analytic - 0.5 * g * t * dt

    assert np.allclose(sim.vel[:, 1], expected_vy, atol=1e-3)
    assert np.allclose(sim.pos[:, 1], expected_y_sie, atol=1e-3)
    assert np.allclose(sim.pos[:, 1], expected_y_analytic, atol=0.1)


def test_quaternion_norm_under_spin():
    """Quaternion remains unit length under sustained multi-axis thruster torques."""
    cfg = SimConfig(spawn_pos=(0.0, 50.0, 0.0), fall_y_threshold=-1000.0, max_episode_steps=500)
    sim = RocketCarSim(num_cars=8, world=WorldGeometry(), config=cfg, seed=7, auto_reset=False)
    actions = np.zeros((8, ACT_DIM), dtype=np.float32)
    actions[:, 4] = 1.0  # left thruster (roll)
    actions[:, 6] = 1.0  # underbody front (pitch up)

    for _ in range(150):
        sim.step(actions)

    norms = np.linalg.norm(sim.quat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert np.all(np.isfinite(sim.quat))


def test_resting_contact_no_jitter_or_drift():
    """Car resting on a flat platform settles with negligible jitter and zero horizontal drift."""
    cfg = SimConfig(spawn_pos=(0.0, 0.65, 0.0), max_episode_steps=1000)
    world = WorldGeometry.flat_platform()
    sim = RocketCarSim(num_cars=4, world=world, config=cfg, seed=2, auto_reset=False)
    actions = np.zeros((4, ACT_DIM), dtype=np.float32)

    # Settle for 2 seconds
    for _ in range(60):
        sim.step(actions)

    y_samples = []
    xz_start = sim.pos[:, [0, 2]].copy()
    for _ in range(90):  # 3 more seconds
        sim.step(actions)
        y_samples.append(sim.pos[0, 1].copy())

    y_arr = np.array(y_samples)
    y_ptp = float(np.ptp(y_arr))
    xz_drift = float(np.max(np.abs(sim.pos[:, [0, 2]] - xz_start)))

    assert np.all(sim.wheel_contact == 1.0), "All 4 wheels should be in contact at rest"
    assert y_ptp < 1e-3, f"Vertical jitter too large: {y_ptp:.6f} m"
    assert xz_drift < 1e-3, f"Horizontal drift too large: {xz_drift:.6f} m"
    assert np.max(np.abs(sim.vel)) < 1e-2


def test_thruster_force_and_torque_directions():
    """Every thruster group applies the physically expected force and torque; none point out of roof."""
    # Verify no thruster pushes along -Y (out of roof)
    cfg = SimConfig(
        gravity=0.0,
        linear_drag=0.0,
        angular_drag=0.0,
        spawn_pos=(0.0, 20.0, 0.0),
        fall_y_threshold=-1000.0,
    )
    assert np.all(cfg.thruster_dir[:, 1] >= 0.0), "No thruster may point out of the roof (-Y force)"

    world = WorldGeometry()
    # Test each of the 6 thruster groups individually
    def run_thruster(act_idx: int):
        sim = RocketCarSim(num_cars=1, world=world, config=cfg, seed=0, auto_reset=False)
        a = np.zeros((1, ACT_DIM), dtype=np.float32)
        a[0, act_idx] = 1.0
        sim.step(a)
        return sim.vel[0].copy(), sim.angvel[0].copy()

    # 2: rear -> +Z linear, ~0 torque
    v, w = run_thruster(2)
    assert v[2] > 0.5 and abs(v[0]) < 1e-4 and abs(v[1]) < 1e-4

    # 3: front -> -Z linear
    v, w = run_thruster(3)
    assert v[2] < -0.2

    # 4: left (+X, +Y mount pushing -X) -> -X linear, +Z roll torque (r x F = (0, 0, +y*F))
    v, w = run_thruster(4)
    assert v[0] < -0.2 and w[2] > 0.05

    # 5: right (-X, +Y mount pushing +X) -> +X linear, -Z roll torque
    v, w = run_thruster(5)
    assert v[0] > 0.2 and w[2] < -0.05

    # 6: underbody front (0, -y, +z pushing +Y) -> +Y lift, -X pitch torque (nose up)
    v, w = run_thruster(6)
    assert v[1] > 0.2 and w[0] < -0.1

    # 7: underbody rear (0, -y, -z pushing +Y) -> +Y lift, +X pitch torque (nose down)
    v, w = run_thruster(7)
    assert v[1] > 0.2 and w[0] > 0.1


def test_ceiling_hold_with_suction():
    """Car placed upside-down against a ceiling holds firmly with suction=1 and falls with suction=0."""
    world = WorldGeometry()
    # Ceiling slab with bottom face at y = 10.0
    world.add_box(center=(0.0, 10.5, 0.0), half_extents=(20.0, 0.5, 20.0))

    cfg = SimConfig(spawn_pos=(0.0, 9.45, 0.0), max_episode_steps=1000, fall_y_threshold=-100.0)
    sim = RocketCarSim(num_cars=2, world=world, config=cfg, seed=3, auto_reset=False)

    # Flip both cars upside-down: 180 deg around Z -> quat = (0, 0, 0, 1)
    sim.quat[:, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    actions = np.zeros((2, ACT_DIM), dtype=np.float32)
    actions[0, 8] = 1.0  # car 0: suction ON
    actions[1, 8] = 0.0  # car 1: suction OFF

    for _ in range(90):  # 3 seconds
        sim.step(actions)

    # Car 0 should remain held near the ceiling (y ~ 9.4 m) with active suction
    assert sim.pos[0, 1] > 9.0, f"Car 0 fell from ceiling: y={sim.pos[0, 1]:.3f}"
    assert sim.suction_strength[0] > 0.5, f"Suction strength too low: {sim.suction_strength[0]:.3f}"
    # Car 1 (no suction) should have fallen far below
    assert sim.pos[1, 1] < 0.0, f"Car 1 did not fall without suction: y={sim.pos[1, 1]:.3f}"


def test_no_tunnelling_through_thin_wall():
    """Car launched at 120 m/s directly into a 0.10 m thin wall does not tunnel through."""
    world = WorldGeometry.flat_platform()
    # Paper-thin wall at z = 10.0, thickness 0.10 m (z in [9.95, 10.05])
    world.add_box(center=(0.0, 2.0, 10.0), half_extents=(10.0, 3.0, 0.05))

    cfg = SimConfig(spawn_pos=(0.0, 1.0, 4.0), max_episode_steps=200)
    sim = RocketCarSim(num_cars=1, world=world, config=cfg, seed=5, auto_reset=False)
    sim.vel[0, 2] = 120.0  # 120 m/s -> 1.0 m per 120 Hz substep (10x wall thickness!)

    actions = np.zeros((1, ACT_DIM), dtype=np.float32)
    for _ in range(30):
        sim.step(actions)
        assert sim.pos[0, 2] < 10.0, f"Car tunnelled through thin wall: z={sim.pos[0, 2]:.3f}"


def test_curved_arc_contact():
    """Car rests stably on the inner surface of a cylindrical arc segment."""
    world = WorldGeometry()
    # Bottom trough of a cylinder centered at (0, 10, 0) with radius 10 (bottom inner surface at y ~ 0.2)
    world.add_arc(
        center=(0.0, 10.0, 0.0),
        radius=10.0,
        width=10.0,
        thickness=0.4,
        theta_min=0.75 * math.pi,
        theta_max=1.25 * math.pi,
    )
    cfg = SimConfig(spawn_pos=(0.0, 1.2, 0.0), max_episode_steps=300)
    sim = RocketCarSim(num_cars=1, world=world, config=cfg, seed=9, auto_reset=False)
    actions = np.zeros((1, ACT_DIM), dtype=np.float32)

    for _ in range(90):
        sim.step(actions)

    # Should be resting near y ~ 0.8 (inner surface at y = 0.2 + car ride height ~ 0.6), not fallen through
    assert 0.3 < sim.pos[0, 1] < 2.0, f"Car did not rest on curved arc: y={sim.pos[0, 1]:.3f}"
    assert np.sum(sim.wheel_contact[0]) >= 2.0


def test_determinism_across_thread_counts():
    """Same seed produces bit-identical states and observations at 1, 2, 4, and 8 threads."""
    world = WorldGeometry.standard_arena()
    cfg = SimConfig(spawn_pos_noise=1.0, spawn_yaw_noise=0.5, max_episode_steps=25)
    rng = np.random.default_rng(123)
    act_seq = rng.uniform(-1.0, 1.0, size=(60, 64, ACT_DIM)).astype(np.float32)

    results = {}
    for n_threads in (1, 2, 4, 8):
        numba.set_num_threads(n_threads)
        sim = RocketCarSim(num_cars=64, world=world, config=cfg, seed=777, auto_reset=True)
        for t in range(60):
            sim.step(act_seq[t])
        results[n_threads] = (sim.pos.copy(), sim.quat.copy(), sim.vel.copy(), sim.obs.copy())

    ref_pos, ref_quat, ref_vel, ref_obs = results[1]
    for n_threads in (2, 4, 8):
        pos, quat, vel, obs = results[n_threads]
        assert np.array_equal(pos, ref_pos), f"pos mismatch at {n_threads} threads"
        assert np.array_equal(quat, ref_quat), f"quat mismatch at {n_threads} threads"
        assert np.array_equal(vel, ref_vel), f"vel mismatch at {n_threads} threads"
        assert np.array_equal(obs, ref_obs), f"obs mismatch at {n_threads} threads"


def test_nan_detection_not_broken_by_fastmath():
    """NaN state is detected inside the kernel and triggers termination + auto-reset."""
    sim = RocketCarSim(num_cars=2, world=WorldGeometry.flat_platform(), seed=11, auto_reset=True)
    sim.pos[0, 0] = np.float32(np.nan)
    actions = np.zeros((2, ACT_DIM), dtype=np.float32)
    sim.step(actions)

    assert sim.terminated[0]
    assert sim.done[0]
    assert np.all(np.isfinite(sim.pos[0])), "Auto-reset should recover from NaN state"
    assert not sim.terminated[1]


def test_torch_zero_copy_sharing_and_thread_config():
    """PyTorch tensors share underlying memory with NumPy arrays without copying."""
    applied = configure_threads(ThreadConfig(numba_threads=4, torch_threads=2))
    assert applied.numba_threads == 4
    assert applied.torch_threads == 2

    sim = RocketCarSim(num_cars=16, world=WorldGeometry.flat_platform(), seed=42)
    assert sim.obs_t.data_ptr() == sim.obs.ctypes.data
    assert sim.rew_t.data_ptr() == sim.rew.ctypes.data
    assert sim.terminated_t.data_ptr() == sim.terminated.ctypes.data
    assert sim.truncated_t.data_ptr() == sim.truncated.ctypes.data
    assert sim.obs_t.shape == (16, OBS_DIM)

    actions_t = torch.zeros((16, ACT_DIM), dtype=torch.float32)
    actions_t[:, 0] = 1.0
    obs_t, rew_t, _, _ = sim.step_torch(actions_t)
    assert obs_t.data_ptr() == sim.obs.ctypes.data
    assert torch.all(torch.isfinite(obs_t))
    assert torch.all(torch.isfinite(rew_t))


def test_no_float64_in_compiled_step_kernel():
    """Verify step_kernel has no silent float64 promotion in its Numba IR."""
    sim = RocketCarSim(num_cars=4, world=WorldGeometry.standard_arena(), seed=1)
    sim.step(np.zeros((4, ACT_DIM), dtype=np.float32))

    buf = io.StringIO()
    step_kernel.inspect_types(file=buf)
    ir_text = buf.getvalue()
    assert "float64" not in ir_text, "Found unintended float64 in compiled step_kernel IR!"


def test_hull_and_wheel_collision_detectors():
    """Verify per-side hull sensors (front, back, left, right, top, bottom), master any_hull (excl. wheels), and 4 wheels."""
    zero_a = np.zeros((1, ACT_DIM), dtype=np.float32)

    # 1. Resting upright on floor: all 4 wheels touch, NO hull collision
    cfg_rest = SimConfig(spawn_pos=(0.0, 0.65, 0.0), max_episode_steps=200)
    sim = RocketCarSim(1, WorldGeometry.flat_platform(), config=cfg_rest, seed=0, auto_reset=False)
    for _ in range(40):
        sim.step(zero_a)
    assert np.all(sim.wheel_contact[0] == 1.0)
    assert np.all(sim.hull_collision[0] == 0.0)
    assert np.all(sim.obs[0, 43:50] == 0.0)
    assert sim.hull_collision_t.data_ptr() == sim.hull_collision.ctypes.data

    def hit_case(world: WorldGeometry, pos, vel, quat=(1.0, 0.0, 0.0, 0.0)):
        c = SimConfig(spawn_pos=pos, gravity=0.0, linear_drag=0.0, angular_drag=0.0, fall_y_threshold=-100.0)
        s = RocketCarSim(1, world, config=c, seed=0, auto_reset=False)
        s.quat[0] = np.array(quat, dtype=np.float32)
        s.vel[0] = np.array(vel, dtype=np.float32)
        s.step(zero_a)
        assert np.array_equal(s.obs[0, 43:50], s.hull_collision[0])
        return s.hull_collision[0].copy()

    # 2. Front (+Z) wall hit -> index 0 (front) + index 6 (any_hull)
    w_front = WorldGeometry().add_box((0.0, 0.0, 3.0), (5.0, 5.0, 0.5))  # face at z=2.5
    hc = hit_case(w_front, (0.0, 0.0, 0.25), (0.0, 0.0, 20.0))
    assert hc[0] == 1.0 and hc[6] == 1.0 and hc[1] == 0.0

    # 3. Back (-Z) wall hit -> index 1 (back) + index 6 (any_hull)
    w_back = WorldGeometry().add_box((0.0, 0.0, -3.0), (5.0, 5.0, 0.5))  # face at z=-2.5
    hc = hit_case(w_back, (0.0, 0.0, -0.25), (0.0, 0.0, -20.0))
    assert hc[1] == 1.0 and hc[6] == 1.0 and hc[0] == 0.0

    # 4. Left (+X) wall hit -> index 2 (left) + index 6 (any_hull)
    w_left = WorldGeometry().add_box((1.5, 0.0, 0.0), (0.5, 5.0, 5.0))  # face at x=1.0
    hc = hit_case(w_left, (0.0, 0.0, 0.0), (20.0, 0.0, 0.0))
    assert hc[2] == 1.0 and hc[6] == 1.0 and hc[3] == 0.0

    # 5. Right (-X) wall hit -> index 3 (right) + index 6 (any_hull)
    w_right = WorldGeometry().add_box((-1.5, 0.0, 0.0), (0.5, 5.0, 5.0))  # face at x=-1.0
    hc = hit_case(w_right, (0.0, 0.0, 0.0), (-20.0, 0.0, 0.0))
    assert hc[3] == 1.0 and hc[6] == 1.0 and hc[2] == 0.0

    # 6. Top (+Y roof) ceiling hit -> index 4 (top) + index 6 (any_hull)
    w_top = WorldGeometry().add_box((0.0, 1.3, 0.0), (5.0, 0.5, 5.0))  # bottom face at y=0.8
    hc = hit_case(w_top, (0.0, 0.0, 0.0), (0.0, 20.0, 0.0))
    assert hc[4] == 1.0 and hc[6] == 1.0 and hc[5] == 0.0

    # 7. Bottom (-Y belly) floor slam -> index 5 (bottom) + index 6 (any_hull)
    w_bot = WorldGeometry().add_box((0.0, -0.9, 0.0), (5.0, 0.5, 5.0))  # top face at y=-0.4
    hc = hit_case(w_bot, (0.0, 0.0, 0.0), (0.0, -20.0, 0.0))
    assert hc[5] == 1.0 and hc[6] == 1.0 and hc[4] == 0.0


def test_thin_wall_no_straddling_or_impaling():
    """Exact OBB-vs-OBB SAT guarantees a car CANNOT remain impaled/straddling even a 0.60m thin wall."""
    w = WorldGeometry.flat_platform(width=20.0, length=40.0, thickness=1.0)
    w.add_box(center=(0.0, 2.0, 10.0), half_extents=(8.0, 2.0, 0.30))  # 0.60m wall z in [9.7, 10.3], y in [0, 4]
    # 1. Start car straddling the wall (where zero of the 10 vertices lie inside z=9.7..10.3!)
    sim = RocketCarSim(num_cars=1, world=w, config=SimConfig(spawn_pos=(0.0, 0.72, 10.8)), seed=0, auto_reset=False)
    sim.pos[0] = np.array([0.0, 0.72, 10.8], dtype=np.float32)
    sim.step(np.zeros((1, ACT_DIM), dtype=np.float32))
    # SAT must immediately eject the car's OBB completely outside the wall (along shortest MTV: Z or Y)
    x, y, z = float(sim.pos[0, 0]), float(sim.pos[0, 1]), float(sim.pos[0, 2])
    clear_z = (z - 2.15 >= 10.28) or (z + 2.15 <= 9.72)
    clear_y = (y + 0.72 <= 0.02) or (y - 0.35 >= 3.98)
    assert clear_z or clear_y, f"SAT failed to eject straddling car: pos=({x:.2f}, {y:.2f}, {z:.2f})"
    # 2. 16 cars slamming full-throttle + rocket at various angles into 0.60m thin wall NEVER penetrate
    sim2 = RocketCarSim(num_cars=16, world=w, config=SimConfig(spawn_pos=(0.0, 0.72, 15.0)), seed=0, auto_reset=False)
    sim2.pos[:, 0] = np.linspace(-4.0, 4.0, 16, dtype=np.float32)
    sim2.pos[:, 1] = 0.72
    sim2.pos[:, 2] = 15.0
    yaws = np.linspace(np.pi - 0.5, np.pi + 0.5, 16, dtype=np.float32)
    sim2.quat[:, 0] = np.cos(0.5 * yaws)
    sim2.quat[:, 1] = 0.0
    sim2.quat[:, 2] = np.sin(0.5 * yaws)
    sim2.quat[:, 3] = 0.0
    act = np.zeros((16, ACT_DIM), dtype=np.float32)
    act[:, 0] = 1.0
    act[:, 2] = 1.0
    for _ in range(120):
        sim2.step(act)
        assert np.all(sim2.pos[:, 2] >= 11.20), f"Car impaled/penetrated 0.60m thin wall: min z={sim2.pos[:,2].min():.3f}"


def test_corner_wall_plus_floor_no_sinking():
    """Simultaneous floor + vertical wall contact preserves full wall pushback (no dilution by n_hits)."""
    w = WorldGeometry.flat_platform(width=20.0, length=40.0, thickness=1.0)
    w.add_box(center=(0.0, 2.0, 10.0), half_extents=(8.0, 2.0, 0.50))  # front face at z=9.5
    cfg = SimConfig(spawn_pos=(0.0, 0.72, 7.0), gravity=9.81)
    sim = RocketCarSim(num_cars=1, world=w, config=cfg, seed=0, auto_reset=False)
    act = np.zeros((1, ACT_DIM), dtype=np.float32)
    act[0, 0] = 1.0  # full throttle
    act[0, 2] = 0.6  # rear rocket into wall
    for _ in range(90):
        sim.step(act)
    # Nose (z + 2.15) must not sink deeply past face z=9.5
    assert float(sim.pos[0, 2]) + 2.15 <= 9.65, f"Car sank into wall face: z={sim.pos[0,2]:.3f}"


def test_no_phantom_wheel_grip_inside_wall():
    """A car embedded inside a solid box is immediately ejected cleanly outside by OBB SAT."""
    w = WorldGeometry().add_box(center=(0.0, 0.0, 0.0), half_extents=(5.0, 5.0, 5.0))
    cfg = SimConfig(spawn_pos=(0.0, 0.0, 0.0), gravity=0.0, fall_y_threshold=-100.0)
    sim = RocketCarSim(num_cars=1, world=w, config=cfg, seed=0, auto_reset=False)
    sim.step(np.zeros((1, ACT_DIM), dtype=np.float32))
    # SAT ejects car cleanly outside the [-5, 5]^3 box on the very first step
    assert float(np.max(np.abs(sim.pos[0]))) >= 5.0, f"Car remained trapped inside solid box: {sim.pos[0]}"
