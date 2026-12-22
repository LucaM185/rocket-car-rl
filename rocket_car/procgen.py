"""Reusable procedural stunt-course building blocks + Gemma 4 E2B JSON map designer.

Every primitive attaches to a running 3D cursor `(x, y, z, yaw)` and emits:
  - flat OBB / cylindrical arc geometry into `WorldGeometry`
  - ordered 3D waypoints with surface hints ("floor", "air", "wall", "ceiling", "island")

Gemma proposes ONLY schema-validated JSON recipes (module names + bounded numbers, never code),
so maps stay guaranteed valid, connected, and safe for vectorized PPO training.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any
import numpy as np

from .world import WorldGeometry


VALID_MODULES = (
    "flat_run",
    "narrow_slalom",
    "jump_gap",
    "wall_hole",
    "side_wall_bank",
    "ceiling_tunnel",
    "curved_ramp",
    "elevated_finish",
)

MODULE_SPECS: dict[str, str] = {
    "flat_run": "Wide flat runway slab (length 12..24 m)",
    "narrow_slalom": "Tight walled track with alternating offset barrier walls to dodge (length 18..30 m)",
    "jump_gap": "Gap jump up to a floating landing island (gap 4..8 m, rise 0..3.5 m)",
    "wall_hole": "Full blocking wall with a rectangular fly-through aperture (hole_w 3.2..5.5 m, hole_h 2.2..4.0 m)",
    "side_wall_bank": "Vertical suction wall along left or right side of a narrow corridor (length 14..22 m)",
    "ceiling_tunnel": "Overhead suction ceiling slab with floor launch clearance (length 14..24 m, height 6.0..8.2 m)",
    "curved_ramp": "Smooth cylindrical arc quarter-curve lifting the path upward (radius 9..14 m)",
    "elevated_finish": "Floating finish island slab at the end with the final target pole",
}


@dataclass(frozen=True)
class Waypoint:
    pos: tuple[float, float, float]
    kind: str  # "floor" | "air" | "wall" | "ceiling" | "island"
    radius: float = 3.2
    module: str = ""


@dataclass
class GeneratedCourse:
    world: WorldGeometry
    waypoints: list[Waypoint]
    spawn_pos: tuple[float, float, float]
    recipe: list[dict[str, Any]]
    name: str = "gauntlet"


def _rot_pt(x: float, y: float, z: float, ox: float, oy: float, oz: float, yaw: float) -> tuple[float, float, float]:
    """Local (x, y, z) -> world with Y-axis rotation `yaw` and translation `(ox, oy, oz)`."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (ox + cy * x + sy * z, oy + y, oz - sy * x + cy * z)


def _add_local_box(
    w: WorldGeometry,
    ox: float, oy: float, oz: float, yaw: float,
    lx: float, ly: float, lz: float,
    hx: float, hy: float, hz: float,
    flags: int = 0,
) -> None:
    cx, cy, cz = _rot_pt(lx, ly, lz, ox, oy, oz, yaw)
    w.add_box(center=(cx, cy, cz), half_extents=(hx, hy, hz), euler_xyz=(0.0, yaw, 0.0), flags=flags)


def build_procedural_map(recipe: list[dict[str, Any]], name: str = "procedural_gauntlet") -> GeneratedCourse:
    """Compile a validated JSON recipe into connected WorldGeometry + ordered Waypoints."""
    w = WorldGeometry()
    wps: list[Waypoint] = []
    ox, oy, oz = 0.0, 0.0, 0.0  # running cursor at top-surface center
    yaw = 0.0

    # Safe launch pad
    w.add_box(center=(0.0, -0.5, 4.0), half_extents=(10.0, 0.5, 6.0), flags=0)
    spawn = (0.0, 0.72, 2.0)
    ox, oy, oz = 0.0, 0.0, 10.0

    clean_recipe: list[dict[str, Any]] = []
    for raw in recipe:
        mtype = str(raw.get("type", "flat_run"))
        if mtype not in VALID_MODULES:
            continue
        p = dict(raw)
        clean_recipe.append(p)

        if mtype == "flat_run":
            length = float(np.clip(p.get("length", 16.0), 10.0, 26.0))
            width = float(np.clip(p.get("width", 16.0), 10.0, 22.0))
            _add_local_box(w, ox, oy, oz, yaw, 0.0, -0.5, length * 0.5, width * 0.5, 0.5, length * 0.5, flags=0)
            wps.append(Waypoint(_rot_pt(0.0, 0.72, length * 0.8, ox, oy, oz, yaw), "floor", 3.4, mtype))
            ox, oy, oz = _rot_pt(0.0, 0.0, length, ox, oy, oz, yaw)

        elif mtype == "narrow_slalom":
            length = float(np.clip(p.get("length", 24.0), 16.0, 32.0))
            width = float(np.clip(p.get("width", 11.0), 8.5, 14.0))
            _add_local_box(w, ox, oy, oz, yaw, 0.0, -0.5, length * 0.5, width * 0.5, 0.5, length * 0.5, flags=0)
            # Side guard rails so it feels like a tight technical track
            _add_local_box(w, ox, oy, oz, yaw, -width * 0.5 - 0.25, 1.0, length * 0.5, 0.25, 1.0, length * 0.5)
            _add_local_box(w, ox, oy, oz, yaw, +width * 0.5 + 0.25, 1.0, length * 0.5, 0.25, 1.0, length * 0.5)
            # 2 alternating thin barrier walls with clean weave gaps
            b_hw = width * 0.30
            _add_local_box(w, ox, oy, oz, yaw, -width * 0.20, 1.4, length * 0.33, b_hw, 1.4, 0.30)
            wps.append(Waypoint(_rot_pt(+width * 0.28, 0.72, length * 0.33, ox, oy, oz, yaw), "floor", 2.8, mtype))
            _add_local_box(w, ox, oy, oz, yaw, +width * 0.20, 1.4, length * 0.68, b_hw, 1.4, 0.30)
            wps.append(Waypoint(_rot_pt(-width * 0.28, 0.72, length * 0.68, ox, oy, oz, yaw), "floor", 2.8, mtype))
            ox, oy, oz = _rot_pt(0.0, 0.0, length, ox, oy, oz, yaw)

        elif mtype == "jump_gap":
            gap = float(np.clip(p.get("gap", 5.5), 3.5, 9.0))
            rise = float(np.clip(p.get("rise", 2.6), 0.0, 4.0))
            land_len = float(np.clip(p.get("land_len", 14.0), 10.0, 20.0))
            width = float(np.clip(p.get("width", 14.0), 10.0, 18.0))
            # Mid-air apex guide waypoint
            wps.append(Waypoint(_rot_pt(0.0, rise + 1.4, gap * 0.5, ox, oy, oz, yaw), "air", 3.6, mtype))
            # Floating landing island (flags=1 => no support posts)
            _add_local_box(w, ox, oy, oz, yaw, 0.0, rise - 0.5, gap + land_len * 0.5, width * 0.5, 0.5, land_len * 0.5, flags=1)
            wps.append(Waypoint(_rot_pt(0.0, rise + 0.72, gap + land_len * 0.55, ox, oy, oz, yaw), "island", 3.6, mtype))
            ox, oy, oz = _rot_pt(0.0, rise, gap + land_len, ox, oy, oz, yaw)

        elif mtype == "wall_hole":
            length = float(np.clip(p.get("length", 20.0), 16.0, 26.0))
            width = 16.0
            hole_hw = float(np.clip(p.get("hole_w", 4.6), 3.4, 6.0)) * 0.5
            hole_hh = float(np.clip(p.get("hole_h", 3.0), 2.2, 4.2)) * 0.5
            hole_y = float(np.clip(p.get("hole_y", 3.8), 2.6, 5.2))
            wz = length * 0.5
            _add_local_box(w, ox, oy, oz, yaw, 0.0, -0.5, length * 0.5, width * 0.5, 0.5, length * 0.5, flags=0)
            # 4 panels framing the hole cleanly
            side_hw = max(0.8, (width * 0.5 - hole_hw) * 0.5)
            _add_local_box(w, ox, oy, oz, yaw, -(hole_hw + side_hw), 4.5, wz, side_hw, 4.5, 0.40)
            _add_local_box(w, ox, oy, oz, yaw, +(hole_hw + side_hw), 4.5, wz, side_hw, 4.5, 0.40)
            bot_h = max(0.4, hole_y - hole_hh)
            _add_local_box(w, ox, oy, oz, yaw, 0.0, bot_h * 0.5, wz, hole_hw, bot_h * 0.5, 0.40)
            top_y0 = hole_y + hole_hh
            _add_local_box(w, ox, oy, oz, yaw, 0.0, top_y0 + 1.8, wz, hole_hw, 1.8, 0.40)
            wps.append(Waypoint(_rot_pt(0.0, hole_y, wz, ox, oy, oz, yaw), "air", 3.2, mtype))
            wps.append(Waypoint(_rot_pt(0.0, 0.72, length * 0.9, ox, oy, oz, yaw), "floor", 3.5, mtype))
            ox, oy, oz = _rot_pt(0.0, 0.0, length, ox, oy, oz, yaw)

        elif mtype == "side_wall_bank":
            length = float(np.clip(p.get("length", 18.0), 12.0, 24.0))
            side = -1.0 if p.get("side", "left") == "right" else 1.0  # +X left, -X right
            _add_local_box(w, ox, oy, oz, yaw, 0.0, -0.5, length * 0.5, 7.0, 0.5, length * 0.5, flags=0)
            # Tall vertical suction wall along one side
            wx = side * 6.8
            _add_local_box(w, ox, oy, oz, yaw, wx, 4.5, length * 0.5, 0.45, 4.5, length * 0.5, flags=0)
            # Obstacle curb on floor forcing cars up onto the vertical wall!
            _add_local_box(w, ox, oy, oz, yaw, -side * 1.2, 0.85, length * 0.5, 4.2, 0.85, 0.50)
            wps.append(Waypoint(_rot_pt(side * 5.6, 3.8, length * 0.5, ox, oy, oz, yaw), "wall", 3.8, mtype))
            wps.append(Waypoint(_rot_pt(0.0, 0.72, length * 0.92, ox, oy, oz, yaw), "floor", 3.6, mtype))
            ox, oy, oz = _rot_pt(0.0, 0.0, length, ox, oy, oz, yaw)

        elif mtype == "ceiling_tunnel":
            length = float(np.clip(p.get("length", 18.0), 12.0, 26.0))
            ceil_y = float(np.clip(p.get("height", 6.8), 5.6, 8.2))
            _add_local_box(w, ox, oy, oz, yaw, 0.0, -0.5, length * 0.5, 8.0, 0.5, length * 0.5, flags=0)
            # Overhead ceiling slab (with support posts => flags=0)
            _add_local_box(w, ox, oy, oz, yaw, 0.0, ceil_y + 0.5, length * 0.5, 8.0, 0.5, length * 0.5, flags=0)
            # Low barrier midway encouraging ceiling suction traverse
            _add_local_box(w, ox, oy, oz, yaw, 0.0, 1.35, length * 0.5, 6.2, 1.35, 0.45)
            wps.append(Waypoint(_rot_pt(0.0, ceil_y - 0.9, length * 0.5, ox, oy, oz, yaw), "ceiling", 3.8, mtype))
            wps.append(Waypoint(_rot_pt(0.0, 0.72, length * 0.92, ox, oy, oz, yaw), "floor", 3.6, mtype))
            ox, oy, oz = _rot_pt(0.0, 0.0, length, ox, oy, oz, yaw)

        elif mtype == "curved_ramp":
            radius = float(np.clip(p.get("radius", 11.0), 8.0, 14.0))
            width = 12.0
            # Quarter-circle upward ramp (theta in [0.55*pi, pi]) touching y=oy flush at local z=0
            # Local arc center at (0, radius - 0.2, 0) with thickness 0.4 => r_in = radius - 0.2
            c_world = _rot_pt(0.0, radius - 0.2, 0.0, ox, oy, oz, yaw)
            w.add_arc(
                center=c_world,
                radius=radius,
                width=width,
                thickness=0.4,
                theta_min=0.65 * math.pi,
                theta_max=math.pi,
                euler_xyz=(0.0, yaw, 0.0),
            )
            # Exit point at theta = 0.65 * pi (y = r*cos(th), z = r*sin(th) relative to center)
            th_end = 0.65 * math.pi
            rin = radius - 0.2
            ey = (radius - 0.2) + rin * math.cos(th_end)
            ez = rin * math.sin(th_end)
            wps.append(Waypoint(_rot_pt(0.0, ey + 0.9, ez, ox, oy, oz, yaw), "air", 3.6, mtype))
            # Short landing deck flush at top of arc
            deck_len = 12.0
            _add_local_box(w, ox, oy, oz, yaw, 0.0, ey - 0.5, ez + deck_len * 0.5, width * 0.5, 0.5, deck_len * 0.5, flags=1)
            wps.append(Waypoint(_rot_pt(0.0, ey + 0.72, ez + deck_len * 0.6, ox, oy, oz, yaw), "island", 3.6, mtype))
            ox, oy, oz = _rot_pt(0.0, ey, ez + deck_len, ox, oy, oz, yaw)

        elif mtype == "elevated_finish":
            gap = float(np.clip(p.get("gap", 4.5), 3.0, 8.0))
            rise = float(np.clip(p.get("rise", 2.0), 0.5, 3.5))
            _add_local_box(w, ox, oy, oz, yaw, 0.0, rise - 0.5, gap + 8.0, 9.0, 0.5, 8.0, flags=1)
            wps.append(Waypoint(_rot_pt(0.0, rise + 0.72, gap + 8.0, ox, oy, oz, yaw), "island", 3.4, mtype))
            ox, oy, oz = _rot_pt(0.0, rise, gap + 16.0, ox, oy, oz, yaw)

    if not wps:
        wps.append(Waypoint((0.0, 0.72, 16.0), "floor", 3.2, "fallback"))

    return GeneratedCourse(world=w, waypoints=wps, spawn_pos=spawn, recipe=clean_recipe, name=name)


def showcase_gauntlet_recipe() -> list[dict[str, Any]]:
    """Epic hand-seeded multi-step obstacle gauntlet using all reusable building blocks."""
    return [
        {"type": "flat_run", "length": 14.0, "width": 16.0},
        {"type": "narrow_slalom", "length": 24.0, "width": 11.0},
        {"type": "jump_gap", "gap": 5.5, "rise": 2.4, "land_len": 14.0},
        {"type": "wall_hole", "length": 20.0, "hole_w": 4.8, "hole_h": 3.2, "hole_y": 3.6},
        {"type": "side_wall_bank", "length": 18.0, "side": "left"},
        {"type": "ceiling_tunnel", "length": 18.0, "height": 6.6},
        {"type": "curved_ramp", "radius": 11.0},
        {"type": "elevated_finish", "gap": 4.5, "rise": 2.0},
    ]


def sample_random_recipe(rng: np.random.Generator, num_modules: int = 6) -> list[dict[str, Any]]:
    """Randomly assemble a valid procedural stunt course from the reusable module library."""
    pool = ["narrow_slalom", "jump_gap", "wall_hole", "side_wall_bank", "ceiling_tunnel", "curved_ramp"]
    recipe: list[dict[str, Any]] = [{"type": "flat_run", "length": float(rng.uniform(12.0, 18.0))}]
    for _ in range(max(2, num_modules - 2)):
        m = str(rng.choice(pool))
        if m == "narrow_slalom":
            recipe.append({"type": m, "length": float(rng.uniform(18.0, 26.0)), "width": float(rng.uniform(9.5, 13.0))})
        elif m == "jump_gap":
            recipe.append({"type": m, "gap": float(rng.uniform(4.0, 7.0)), "rise": float(rng.uniform(1.0, 3.0)), "land_len": float(rng.uniform(12.0, 16.0))})
        elif m == "wall_hole":
            recipe.append({"type": m, "length": 20.0, "hole_w": float(rng.uniform(3.8, 5.4)), "hole_h": float(rng.uniform(2.6, 3.8)), "hole_y": float(rng.uniform(3.0, 4.4))})
        elif m == "side_wall_bank":
            recipe.append({"type": m, "length": float(rng.uniform(14.0, 20.0)), "side": str(rng.choice(["left", "right"]))})
        elif m == "ceiling_tunnel":
            recipe.append({"type": m, "length": float(rng.uniform(14.0, 22.0)), "height": float(rng.uniform(6.0, 7.6))})
        elif m == "curved_ramp":
            recipe.append({"type": m, "radius": float(rng.uniform(9.0, 13.0))})
    recipe.append({"type": "elevated_finish", "gap": float(rng.uniform(3.5, 6.0)), "rise": float(rng.uniform(1.0, 2.5))})
    return recipe


def propose_gauntlet_recipes_with_gemma(
    num_recipes: int = 4,
    model: str = "gemma4:e2b",
    concurrency: int = 4,
    feedback_summary: str = "",
) -> tuple[list[list[dict[str, Any]]], int]:
    """Use local Ollama Gemma 4 E2B to design procedural obstacle-course JSON recipes.

    Returns `(recipes, valid_count)`. Unloads model RAM right after the batch completes.
    """
    from .tuner import OllamaBackend, extract_json_object

    backend = OllamaBackend(model=model, timeout_s=60.0)
    catalog = "\n".join(f"- {k}: {v}" for k, v in MODULE_SPECS.items())
    prompts = []
    for i in range(num_recipes):
        prompts.append(
            f"Design a thrilling, navigable procedural rocket-car obstacle course (#{i+1}) as JSON ONLY.\n"
            f"Available reusable modules:\n{catalog}\n"
            f"{('Recent car performance: ' + feedback_summary) if feedback_summary else ''}\n"
            f"Reply with JSON object: {{\"name\": \"...\", \"modules\": [{{\"type\": \"...\", ...}}, ...]}} "
            f"with 6 to 8 modules starting with flat_run, including narrow_slalom, jump_gap, wall_hole, "
            f"side_wall_bank, ceiling_tunnel, curved_ramp, and ending with elevated_finish."
        )

    raw_list = backend.propose_batch(prompts, concurrency=concurrency)
    backend.unload()

    rng = np.random.default_rng(42)
    recipes: list[list[dict[str, Any]]] = []
    valid = 0
    for txt in raw_list:
        try:
            obj = extract_json_object(txt)
            mods = obj.get("modules", [])
            if isinstance(mods, list) and len(mods) >= 3:
                filtered = [m for m in mods if isinstance(m, dict) and m.get("type") in VALID_MODULES]
                if len(filtered) >= 3:
                    recipes.append(filtered)
                    valid += 1
                    continue
        except Exception:
            pass
        recipes.append(sample_random_recipe(rng))
    return recipes, valid
