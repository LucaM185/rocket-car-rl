"""Local WebSocket server for Manual Flight AND interactive AI Pole Chase mode.

Usage:
  Manual flight:     uv run python -m rocket_car.live_server
  Interactive pole:  uv run python -m rocket_car.live_server --level level9_pole_chase --checkpoint runs/level9_pole_chase/best.pt
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import time
import numpy as np
import torch

from .config import ACT_DIM, SimConfig
from .levels import LEVEL_SPECS
from .ppo import load_checkpoint
from .replay import serialize_world
from .sim import RocketCarSim
from .world import WorldGeometry


async def run_server(
    host: str,
    port: int,
    arena: str,
    level: str | None = None,
    checkpoint: str | None = None,
) -> None:
    try:
        import websockets
    except ImportError as exc:
        raise SystemExit("Install websockets first: `uv add websockets`") from exc

    model = None
    obs_norm = None
    if checkpoint:
        ckpt_path = Path(checkpoint)
        model, obs_norm, ckpt_cfg, _ = load_checkpoint(ckpt_path, torch.device("cpu"))
        model.eval()
        if level is None:
            level = ckpt_cfg.level
        print(f"Loaded policy checkpoint: {ckpt_path} (level={level})")

    if level and level in LEVEL_SPECS:
        world, cfg = LEVEL_SPECS[level].build_world(0.0)
        cfg.max_episode_steps = 999999
    else:
        world = WorldGeometry.flat_platform() if arena == "flat" else WorldGeometry.standard_arena()
        cfg = SimConfig(max_episode_steps=999999)

    async def handler(ws):
        sim = RocketCarSim(num_cars=1, world=world, config=cfg, seed=42, auto_reset=False)
        action = np.zeros((1, ACT_DIM), dtype=np.float32)
        rng = np.random.default_rng()
        mode = "ai" if model is not None else "manual"
        gauntlet_wps = None
        gauntlet_idx = 0
        if level == "level10_gauntlet":
            from .levels import _get_gauntlet_course
            gauntlet_wps = _get_gauntlet_course().waypoints
            sim.car_goals[0, :] = np.array(gauntlet_wps[0].pos, dtype=np.float32)
            sim.sync_pole_obs()

        await ws.send(
            json.dumps(
                {
                    "type": "init",
                    "mode": mode,
                    "level": level or arena,
                    "world": serialize_world(sim),
                    "obs_ray_dirs": sim.config.obs_ray_dirs.tolist(),
                    "obs_ray_max_dist": float(sim.config.obs_ray_max_dist),
                    "thruster_pos": sim.config.thruster_pos.tolist(),
                    "thruster_dir": sim.config.thruster_dir.tolist(),
                    "wheel_mounts": sim.config.wheel_mounts.tolist(),
                }
            )
        )

        async def recv_loop():
            nonlocal action
            async for msg in ws:
                data = json.loads(msg)
                mtype = data.get("type")
                if mtype in ("action", "control"):
                    arr = data.get("action", [])
                    if len(arr) == ACT_DIM and model is None:
                        action[0, :] = np.clip(np.array(arr, dtype=np.float32), -1.0, 1.0)
                    if data.get("reset"):
                        sim.reset()
                        if gauntlet_wps:
                            gauntlet_idx = 0
                            sim.car_goals[0, :] = np.array(gauntlet_wps[0].pos, dtype=np.float32)
                            sim.sync_pole_obs()
                    if data.get("ceiling_test"):
                        sim.reset()
                        sim.pos[0, :] = np.array([0.0, 7.45, 25.0], dtype=np.float32)
                        sim.quat[0, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                elif mtype == "reset":
                    sim.reset()
                elif mtype == "ceiling_test":
                    sim.reset()
                    sim.pos[0, :] = np.array([0.0, 7.45, 25.0], dtype=np.float32)
                    sim.quat[0, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                elif mtype == "set_pole":
                    pos_arr = data.get("pos", [])
                    if len(pos_arr) == 3:
                        px = float(np.clip(pos_arr[0], -28.0, 28.0))
                        py = float(np.clip(pos_arr[1], 0.3, 12.0))
                        pz = float(np.clip(pos_arr[2], -28.0, 28.0))
                        sim.car_goals[0, :] = np.array([px, py, pz], dtype=np.float32)
                        sim.sync_pole_obs()
                elif mtype == "random_pole":
                    if level == "level9_pole_chase" and rng.random() < 0.60:
                        islands = (
                            (-14.0, 14.0, 5.5, 3.42),
                            (14.0, 14.0, 6.0, 5.92),
                            (0.0, -16.0, 5.5, 8.42),
                        )
                        ix, iz, hs, gy = islands[int(rng.integers(0, len(islands)))]
                        gx = float(rng.uniform(ix - hs, ix + hs))
                        gz = float(rng.uniform(iz - hs, iz + hs))
                    else:
                        gx = float(rng.uniform(-22.0, 22.0))
                        gy = 0.72
                        gz = float(rng.uniform(-22.0, 22.0))
                    sim.car_goals[0, :] = np.array([gx, gy, gz], dtype=np.float32)
                    sim.sync_pole_obs()

        recv_task = asyncio.create_task(recv_loop())
        dt_target = 1.0 / cfg.policy_hz
        try:
            while True:
                t0 = time.perf_counter()
                if model is not None and obs_norm is not None:
                    with torch.no_grad():
                        norm_o = obs_norm.normalize(sim.obs)
                        l_t = torch.from_numpy(sim.lidar) if model.use_vision else None
                        p_t = torch.from_numpy(sim.peri_lidar) if model.use_peri else None
                        act_t, _, _ = model.act(torch.from_numpy(norm_o), l_t, deterministic=True, peri=p_t)
                        action[0, :] = act_t.numpy()[0]

                sim.step(action)
                if gauntlet_wps is not None and gauntlet_idx < len(gauntlet_wps) - 1:
                    wp = gauntlet_wps[gauntlet_idx]
                    d_wp = float(np.linalg.norm(sim.pos[0] - np.array(wp.pos, dtype=np.float32)))
                    if d_wp <= wp.radius:
                        gauntlet_idx += 1
                        sim.car_goals[0, :] = np.array(gauntlet_wps[gauntlet_idx].pos, dtype=np.float32)
                        sim.sync_pole_obs()
                pkt = {
                    "type": "state",
                    "pos": sim.pos[0].tolist(),
                    "quat": sim.quat[0].tolist(),
                    "vel": sim.vel[0].tolist(),
                    "angvel": sim.angvel[0].tolist(),
                    "wheel_spin": sim.wheel_spin[0].tolist(),
                    "wheel_steer": sim.wheel_steer[0].tolist(),
                    "wheel_contact": sim.wheel_contact[0].tolist(),
                    "hull_collision": sim.hull_collision[0].tolist(),
                    "thruster_level": sim.thruster_level[0].tolist(),
                    "suction_strength": float(sim.suction_strength[0]),
                    "suction_normal": sim.suction_normal[0].tolist(),
                    "rays": sim.obs[0, 27:43].tolist(),
                    "lidar": [round(float(x), 2) for x in sim.lidar[0]],
                    "peri_lidar": [round(float(x), 2) for x in sim.peri_lidar[0]],
                    "action": sim.prev_action[0].tolist(),
                    "goal": sim.car_goals[0].tolist(),
                    "reward": float(sim.rew[0]),
                    "speed": float(np.linalg.norm(sim.vel[0])),
                }
                await ws.send(json.dumps(pkt))
                sleep_s = dt_target - (time.perf_counter() - t0)
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)
        except Exception:
            pass
        finally:
            recv_task.cancel()

    print(f"Live WebSocket server listening on ws://{host}:{port} (level={level or arena}, mode={'AI' if model else 'manual'})")
    async with websockets.serve(handler, host, port):
        await asyncio.Future()


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual flight / interactive AI pole chase WebSocket server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--arena", choices=["flat", "standard"], default="standard")
    parser.add_argument("--level", choices=list(LEVEL_SPECS), default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained .pt policy checkpoint")
    args = parser.parse_args()
    asyncio.run(run_server(args.host, args.port, args.arena, level=args.level, checkpoint=args.checkpoint))


if __name__ == "__main__":
    main()
