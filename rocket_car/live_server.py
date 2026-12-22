"""Local WebSocket server for manual flight mode (keyboard/gamepad -> RocketCarSim)."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import numpy as np

from .config import ACT_DIM, SimConfig
from .replay import serialize_world
from .sim import RocketCarSim
from .world import WorldGeometry


async def run_server(host: str, port: int, arena: str) -> None:
    try:
        import websockets
    except ImportError as exc:
        raise SystemExit("Install websockets first: `uv add websockets`") from exc

    world = WorldGeometry.flat_platform() if arena == "flat" else WorldGeometry.standard_arena()
    cfg = SimConfig(max_episode_steps=999999)

    async def handler(ws):
        sim = RocketCarSim(num_cars=1, world=world, config=cfg, seed=42, auto_reset=False)
        action = np.zeros((1, ACT_DIM), dtype=np.float32)

        await ws.send(
            json.dumps(
                {
                    "type": "init",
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
                if data.get("type") == "action":
                    arr = data.get("action", [])
                    if len(arr) == ACT_DIM:
                        action[0, :] = np.clip(np.array(arr, dtype=np.float32), -1.0, 1.0)
                elif data.get("type") == "reset":
                    sim.reset()
                elif data.get("type") == "ceiling_test":
                    sim.reset()
                    sim.pos[0, :] = np.array([0.0, 7.45, 25.0], dtype=np.float32)
                    sim.quat[0, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        recv_task = asyncio.create_task(recv_loop())
        dt_target = 1.0 / cfg.policy_hz
        try:
            while True:
                t0 = time.perf_counter()
                sim.step(action)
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
                    "thrusters": sim.thruster_level[0].tolist(),
                    "suction": float(sim.suction_strength[0]),
                    "suction_normal": sim.suction_normal[0].tolist(),
                    "rays": sim.obs[0, 27:43].tolist(),
                    "rew": float(sim.rew[0]),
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

    print(f"Live flight WebSocket server listening on ws://{host}:{port} (arena={arena})")
    async with websockets.serve(handler, host, port):
        await asyncio.Future()


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual flight WebSocket server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--arena", choices=["flat", "standard"], default="standard")
    args = parser.parse_args()
    asyncio.run(run_server(args.host, args.port, args.arena))


if __name__ == "__main__":
    main()
