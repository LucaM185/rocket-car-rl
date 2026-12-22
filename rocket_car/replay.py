"""Compact JSON + binary float32 replay format for the Three.js viewer."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np

from .sim import RocketCarSim


# Per-frame, per-car float32 layout (26 floats = 104 bytes/car/frame):
#  0..2:   pos (x, y, z)
#  3..6:   quat (w, x, y, z)
#  7..10:  wheel_spin (FL, FR, RL, RR)
#  11..12: wheel_steer (FL, FR)
#  13..18: thruster_level (6 groups)
#  19:     suction_strength
#  20..22: suction_normal (nx, ny, nz)
#  23:     flags bitmask (bit0=alive, bit1=success, bit2..5=wheel_contact 0..3)
#  24:     speed (m/s, for jet velocity inheritance / HUD)
#  25:     reward (step reward for debugger HUD)
FLOATS_PER_CAR_FRAME = 26


def serialize_world(sim: RocketCarSim) -> dict[str, Any]:
    """Serialize world OBBs, curved arcs, and goal for the viewer."""
    g = sim._geom
    boxes = []
    for m in range(g["box_center"].shape[0]):
        boxes.append(
            {
                "center": g["box_center"][m].tolist(),
                "half": g["box_half"][m].tolist(),
                "rot": g["box_rot"][m].tolist(),
                "flags": int(g["box_flags"][m]),
            }
        )
    arcs = []
    for k in range(g["arc_center"].shape[0]):
        arcs.append(
            {
                "center": g["arc_center"][k].tolist(),
                "rot": g["arc_rot"][k].tolist(),
                "params": g["arc_params"][k].tolist(),  # [radius, half_w, half_t, th_c, th_h]
                "flags": int(g["arc_flags"][k]),
            }
        )
    return {
        "boxes": boxes,
        "arcs": arcs,
        "goal": list(sim.config.goal_pos),
        "goal_radius": float(sim.config.goal_radius),
    }


@dataclass
class ReplayRecorder:
    """Records a subset of cars from RocketCarSim into JSON header + binary float32 file."""

    sim: RocketCarSim
    max_cars: int = 64
    caption: str = ""
    training_time_s: float = 0.0
    level_name: str = "standard"
    record_debug_car0: bool = True
    _frames: list[np.ndarray] = field(default_factory=list)
    _debug_frames: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.num_recorded = min(self.sim.num_cars, int(self.max_cars))

    def capture(
        self,
        success_mask: np.ndarray | None = None,
        reward_terms: dict[str, float] | None = None,
    ) -> None:
        n = self.num_recorded
        buf = np.empty((n, FLOATS_PER_CAR_FRAME), dtype=np.float32)
        buf[:, 0:3] = self.sim.pos[:n]
        buf[:, 3:7] = self.sim.quat[:n]
        buf[:, 7:11] = self.sim.wheel_spin[:n]
        buf[:, 11:13] = self.sim.wheel_steer[:n]
        buf[:, 13:19] = self.sim.thruster_level[:n]
        buf[:, 19] = self.sim.suction_strength[:n]
        buf[:, 20:23] = self.sim.suction_normal[:n]

        alive = (~self.sim.done[:n]).astype(np.int32)
        succ = (
            success_mask[:n].astype(np.int32)
            if success_mask is not None
            else np.zeros((n,), dtype=np.int32)
        )
        wc = (self.sim.wheel_contact[:n] > 0.5).astype(np.int32)
        flags = (
            alive
            | (succ << 1)
            | (wc[:, 0] << 2)
            | (wc[:, 1] << 3)
            | (wc[:, 2] << 4)
            | (wc[:, 3] << 5)
        )
        buf[:, 23] = flags.astype(np.float32)
        buf[:, 24] = np.linalg.norm(self.sim.vel[:n], axis=1).astype(np.float32)
        buf[:, 25] = self.sim.rew[:n]
        self._frames.append(buf)

        if self.record_debug_car0 and n > 0:
            self._debug_frames.append(
                {
                    "vel": [round(float(x), 3) for x in self.sim.vel[0]],
                    "angvel": [round(float(x), 3) for x in self.sim.angvel[0]],
                    "rays": [round(float(x), 3) for x in self.sim.obs[0, 27:43]],
                    "lidar": [round(float(x), 2) for x in self.sim.lidar[0]],
                    "hull_collision": [float(x) for x in self.sim.hull_collision[0]],
                    "action": [round(float(x), 3) for x in self.sim.prev_action[0]],
                    "rew": round(float(self.sim.rew[0]), 4),
                    "terms": reward_terms or {},
                }
            )

    def save(self, out_stem: str | Path) -> tuple[Path, Path]:
        """Save `<stem>.json` header and `<stem>.bin` float32 payload."""
        stem = Path(out_stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        bin_path = stem.with_suffix(".bin")
        json_path = stem.with_suffix(".json")

        if self._frames:
            data = np.ascontiguousarray(np.stack(self._frames, axis=0), dtype=np.float32)
        else:
            data = np.zeros((0, self.num_recorded, FLOATS_PER_CAR_FRAME), dtype=np.float32)
        data.tofile(bin_path)

        header = {
            "version": 1,
            "bin_file": bin_path.name,
            "fps": float(self.sim.config.policy_hz),
            "num_frames": int(data.shape[0]),
            "num_cars": int(self.num_recorded),
            "floats_per_car": FLOATS_PER_CAR_FRAME,
            "level_name": self.level_name,
            "caption": self.caption,
            "training_time_s": float(self.training_time_s),
            "obs_ray_dirs": self.sim.config.obs_ray_dirs.tolist(),
            "obs_ray_max_dist": float(self.sim.config.obs_ray_max_dist),
            "thruster_pos": self.sim.config.thruster_pos.tolist(),
            "thruster_dir": self.sim.config.thruster_dir.tolist(),
            "wheel_mounts": self.sim.config.wheel_mounts.tolist(),
            "world": serialize_world(self.sim),
            "debug_car0": self._debug_frames,
        }
        json_path.write_text(json.dumps(header), encoding="utf-8")
        return json_path, bin_path
