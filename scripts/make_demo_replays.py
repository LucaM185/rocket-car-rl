"""Generate real simulated demo replays for Milestone 2 viewer verification."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from rocket_car import RocketCarSim, SimConfig, WorldGeometry
from rocket_car.config import ACT_DIM
from rocket_car.replay import ReplayRecorder


OUT_DIR = Path("viewer/public/replays")


def make_stage_demo() -> None:
    """50 cars launching across the standard arena with varied thrusters & suction."""
    world = WorldGeometry.standard_arena()
    cfg = SimConfig(spawn_pos=(0.0, 0.72, -10.0), spawn_pos_noise=3.0, spawn_yaw_noise=0.25, goal_pos=(0.0, 0.72, 34.0))
    sim = RocketCarSim(num_cars=50, world=world, config=cfg, seed=10, auto_reset=True)
    # Spread spawn slightly in a grid for visual readability
    for i in range(50):
        col = (i % 10) - 4.5
        row = i // 10
        sim.pos[i, 0] = col * 3.0
        sim.pos[i, 2] = -18.0 + row * 4.5
        sim.pos[i, 1] = 0.72
    rec = ReplayRecorder(sim, max_cars=50, caption="Demo: 50 cars launching", training_time_s=0.0, level_name="standard_arena")
    rng = np.random.default_rng(10)
    actions = np.zeros((50, ACT_DIM), dtype=np.float32)
    for t in range(150):
        actions[:, 0] = 0.9
        actions[:, 1] = 0.15 * np.sin(t * 0.08 + np.arange(50) * 0.4)
        actions[:, 2] = 0.4 + 0.5 * (rng.random(50) > 0.35)  # rear boost
        actions[:, 6] = 0.35 * ((t > 40) & (t < 85) & (np.arange(50) % 3 == 0))
        actions[:, 7] = 0.35 * ((t > 40) & (t < 85) & (np.arange(50) % 3 == 0))
        actions[:, 8] = 0.8 * (np.arange(50) % 4 == 0)
        sim.step(actions)
        rec.capture()
    rec.save(OUT_DIR / "demo_stage")


def make_closeup_demo() -> None:
    """Single car with rear + side thrusters and strong suction on flat floor."""
    world = WorldGeometry.standard_arena()
    cfg = SimConfig(spawn_pos=(0.0, 0.72, 2.0), goal_pos=(0.0, 0.72, 34.0))
    sim = RocketCarSim(num_cars=1, world=world, config=cfg, seed=1, auto_reset=False)
    rec = ReplayRecorder(sim, max_cars=1, caption="Demo: Car close-up", training_time_s=0.0, level_name="standard_arena")
    actions = np.zeros((1, ACT_DIM), dtype=np.float32)
    for t in range(120):
        actions[0, 0] = 0.35
        actions[0, 1] = 0.25 * math.sin(t * 0.08)
        actions[0, 2] = 0.75  # rear thruster
        actions[0, 4] = 0.35 if (t % 60) < 30 else 0.0
        actions[0, 8] = 0.95  # strong suction
        sim.step(actions)
        rec.capture()
    rec.save(OUT_DIR / "demo_closeup")


def make_ceiling_demo() -> None:
    """Single car held upside-down on the ceiling slab with full underbody suction."""
    world = WorldGeometry.standard_arena()
    cfg = SimConfig(spawn_pos=(0.0, 7.42, 20.0), goal_pos=(0.0, 7.42, 36.0), fall_y_threshold=-50.0)
    sim = RocketCarSim(num_cars=1, world=world, config=cfg, seed=2, auto_reset=False)
    sim.quat[0, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)  # upside down
    rec = ReplayRecorder(sim, max_cars=1, caption="Demo: Ceiling suction hold", training_time_s=0.0, level_name="standard_arena")
    actions = np.zeros((1, ACT_DIM), dtype=np.float32)
    for t in range(120):
        actions[0, 0] = 0.35
        actions[0, 2] = 0.45 if t > 15 else 0.0
        actions[0, 8] = 1.0  # full suction
        sim.step(actions)
        rec.capture()
    rec.save(OUT_DIR / "demo_ceiling")


def make_curved_demo() -> None:
    """Single car driving up onto the curved cylindrical arc ramp with boost + suction."""
    world = WorldGeometry()
    # Floor slab leading smoothly into curved ramp (no wall blocking it)
    world.add_box(center=(0.0, -0.5, 20.0), half_extents=(16.0, 0.5, 30.0))
    # Arc centered at (0, 12, 50), radius 12 -> inner bottom touches y=0.2 at z=50, curves UP for theta in [pi, 1.5*pi]
    # Wait: in arc local frame, y = r*cos(theta), z = r*sin(theta).
    # For theta = pi -> (y=-12, z=0) -> world (0, 0, 50).
    # For theta = 0.5*pi -> (y=0, z=+12) -> world (0, 12, 62).
    world.add_arc(
        center=(0.0, 12.2, 50.0),
        radius=12.0,
        width=10.0,
        thickness=0.4,
        theta_min=0.45 * math.pi,
        theta_max=math.pi,
    )
    cfg = SimConfig(spawn_pos=(0.0, 0.72, 32.0), goal_pos=(0.0, 12.2, 62.0), fall_y_threshold=-50.0)
    sim = RocketCarSim(num_cars=1, world=world, config=cfg, seed=3, auto_reset=False)
    rec = ReplayRecorder(sim, max_cars=1, caption="Demo: Curved track ramp", training_time_s=0.0, level_name="curved_track")
    actions = np.zeros((1, ACT_DIM), dtype=np.float32)
    for t in range(120):
        actions[0, 0] = 1.0
        actions[0, 2] = 0.90  # rear boost to climb curve
        actions[0, 8] = 1.0   # suction to stick to curved surface
        sim.step(actions)
        rec.capture()
    rec.save(OUT_DIR / "demo_curved")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_stage_demo()
    make_closeup_demo()
    make_ceiling_demo()
    make_curved_demo()
    files = sorted(OUT_DIR.glob("*"))
    print(f"Wrote {len(files)} demo replay files to {OUT_DIR}:")
    for f in files:
        print(f"  {f.name} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
