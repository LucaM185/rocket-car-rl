"""Flat-array world geometry: oriented boxes (OBB) and cylindrical arc segments."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


def _euler_to_rot3x3(rx: float, ry: float, rz: float) -> np.ndarray:
    """Intrinsic Z-Y-X Euler angles (radians) -> 3x3 float32 rotation matrix."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


@dataclass
class WorldGeometry:
    """Builder for flat contiguous float32 arrays of OBBs and cylindrical arcs."""

    _boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = field(default_factory=list)
    _arcs: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = field(default_factory=list)

    def add_box(
        self,
        center: tuple[float, float, float],
        half_extents: tuple[float, float, float],
        euler_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        flags: int = 0,
    ) -> "WorldGeometry":
        c = np.array(center, dtype=np.float32)
        h = np.array(half_extents, dtype=np.float32)
        rot = _euler_to_rot3x3(*euler_xyz).reshape(9)
        self._boxes.append((c, h, rot, int(flags)))
        return self

    def add_arc(
        self,
        center: tuple[float, float, float],
        radius: float,
        width: float,
        thickness: float,
        theta_min: float,
        theta_max: float,
        euler_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        flags: int = 0,
    ) -> "WorldGeometry":
        """Add a cylindrical arc track segment.

        In arc local frame:
          - X is cylinder axis (width [-width/2, +width/2])
          - Y-Z is the circular cross-section: y = r*cos(theta), z = r*sin(theta)
          - Radial slab spans [radius - thickness/2, radius + thickness/2]
          - Angular span [theta_min, theta_max] in radians
        """
        c = np.array(center, dtype=np.float32)
        rot = _euler_to_rot3x3(*euler_xyz).reshape(9)
        theta_center = 0.5 * (theta_min + theta_max)
        theta_half = 0.5 * abs(theta_max - theta_min)
        params = np.array(
            [radius, 0.5 * width, 0.5 * thickness, theta_center, theta_half],
            dtype=np.float32,
        )
        self._arcs.append((c, rot, params, int(flags)))
        return self

    def compile(self) -> dict[str, np.ndarray]:
        """Return contiguous float32/int32 arrays ready for Numba kernels."""
        n_box = len(self._boxes)
        if n_box > 0:
            box_center = np.ascontiguousarray(np.stack([b[0] for b in self._boxes]), dtype=np.float32)
            box_half = np.ascontiguousarray(np.stack([b[1] for b in self._boxes]), dtype=np.float32)
            box_rot = np.ascontiguousarray(np.stack([b[2] for b in self._boxes]), dtype=np.float32)
            box_bsphere = np.empty((n_box, 4), dtype=np.float32)
            box_bsphere[:, :3] = box_center
            box_bsphere[:, 3] = np.sum(box_half * box_half, axis=1)  # r_sq
            box_flags = np.array([b[3] for b in self._boxes], dtype=np.int32)
        else:
            box_center = np.zeros((0, 3), dtype=np.float32)
            box_half = np.zeros((0, 3), dtype=np.float32)
            box_rot = np.zeros((0, 9), dtype=np.float32)
            box_bsphere = np.zeros((0, 4), dtype=np.float32)
            box_flags = np.zeros((0,), dtype=np.int32)

        n_arc = len(self._arcs)
        if n_arc > 0:
            arc_center = np.ascontiguousarray(np.stack([a[0] for a in self._arcs]), dtype=np.float32)
            arc_rot = np.ascontiguousarray(np.stack([a[1] for a in self._arcs]), dtype=np.float32)
            arc_params = np.ascontiguousarray(np.stack([a[2] for a in self._arcs]), dtype=np.float32)
            arc_bsphere = np.empty((n_arc, 4), dtype=np.float32)
            arc_bsphere[:, :3] = arc_center
            r_outer = arc_params[:, 0] + arc_params[:, 2]
            half_w = arc_params[:, 1]
            arc_bsphere[:, 3] = r_outer * r_outer + half_w * half_w  # conservative r_sq
            arc_flags = np.array([a[3] for a in self._arcs], dtype=np.int32)
        else:
            arc_center = np.zeros((0, 3), dtype=np.float32)
            arc_rot = np.zeros((0, 9), dtype=np.float32)
            arc_params = np.zeros((0, 5), dtype=np.float32)
            arc_bsphere = np.zeros((0, 4), dtype=np.float32)
            arc_flags = np.zeros((0,), dtype=np.int32)

        return {
            "box_center": box_center,
            "box_half": box_half,
            "box_rot": box_rot,
            "box_bsphere": box_bsphere,
            "box_flags": box_flags,
            "arc_center": arc_center,
            "arc_rot": arc_rot,
            "arc_params": arc_params,
            "arc_bsphere": arc_bsphere,
            "arc_flags": arc_flags,
        }

    @classmethod
    def flat_platform(cls, width: float = 40.0, length: float = 80.0, thickness: float = 1.0) -> "WorldGeometry":
        """Single flat platform with top surface at y = 0."""
        w = cls()
        w.add_box(center=(0.0, -0.5 * thickness, 20.0), half_extents=(0.5 * width, 0.5 * thickness, 0.5 * length))
        return w

    @classmethod
    def standard_arena(cls) -> "WorldGeometry":
        """Representative arena with floor, ceiling slab, thin wall, and curved track segment."""
        w = cls()
        # Main floor slab: top at y = 0
        w.add_box(center=(0.0, -0.5, 20.0), half_extents=(20.0, 0.5, 45.0))
        # Overhead ceiling slab: bottom at y = 8.0
        w.add_box(center=(0.0, 8.5, 25.0), half_extents=(12.0, 0.5, 15.0))
        # Thin wall obstacle
        w.add_box(center=(0.0, 2.0, 40.0), half_extents=(8.0, 2.0, 0.15))
        # Curved ramp/track segment at z=50
        w.add_arc(
            center=(0.0, 12.0, 50.0),
            radius=12.0,
            width=8.0,
            thickness=0.4,
            theta_min=math.pi,
            theta_max=1.5 * math.pi,
        )
        return w
