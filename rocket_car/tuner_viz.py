"""Fast zero-dependency diagnostic PNG renderer for multimodal Gemma reward tuning.

Renders a crisp 960x480 two-panel image per evaluation run:
  - Top panel:  Top-Down course map (Z forward ->, X lateral) with boxes, waypoints,
                and color-coded car outcomes (green=success, amber=stuck/stopped, red=fell/inverted).
  - Bottom panel: Side-Elevation profile (Z forward ->, Y height ^) showing deck y=0,
                  obstacles, ceiling/ramps, and vertical outcome positions.
"""

from __future__ import annotations

import base64
from pathlib import Path
import struct
import zlib
from typing import Any
import numpy as np

from .world import WorldGeometry


# Compact 5x7 uppercase/digit/symbol bitmap font for crisp headers & legends
_FONT_5X7: dict[str, list[str]] = {
    "A": [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "C": [".####", "#....", "#....", "#....", "#....", "#....", ".####"],
    "D": ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "F": ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
    "G": [".####", "#....", "#....", "#..##", "#...#", "#...#", ".###."],
    "H": ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "I": [".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "J": ["..###", "...#.", "...#.", "...#.", "#..#.", "#..#.", ".##.."],
    "K": ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "M": ["#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"],
    "N": ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "P": ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    "Q": [".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"],
    "R": ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "U": ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "V": ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."],
    "W": ["#...#", "#...#", "#...#", "#...#", "#.#.#", "##.##", "#...#"],
    "X": ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
    "Y": ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
    "Z": ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"],
    "0": [".###.", "#..##", "#.#.#", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"],
    "3": ["####.", "....#", "....#", ".###.", "....#", "....#", "####."],
    "4": ["#..#.", "#..#.", "#..#.", "#####", "...#.", "...#.", "...#."],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": [".###.", "#....", "####.", "#...#", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
    "-": [".....", ".....", ".....", "#####", ".....", ".....", "....."],
    "+": [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
    ".": [".....", ".....", ".....", ".....", ".....", "..#..", "..#.."],
    ":": [".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."],
    "%": ["##..#", "##.#.", "..#..", "..#..", ".#...", ".#.##", "#..##"],
    "/": ["....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."],
    "=": [".....", ".....", "#####", ".....", "#####", ".....", "....."],
    "(": ["...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."],
    ")": [".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."],
    " ": [".....", ".....", ".....", ".....", ".....", ".....", "....."],
}


def _write_png(path: Path, rgb: np.ndarray) -> None:
    """Write HxWx3 uint8 array to PNG using stdlib zlib/struct only."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _fill_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    h, w, _ = img.shape
    ax0, ax1 = max(0, min(x0, x1)), min(w, max(x0, x1) + 1)
    ay0, ay1 = max(0, min(y0, y1)), min(h, max(y0, y1) + 1)
    if ax1 > ax0 and ay1 > ay0:
        img[ay0:ay1, ax0:ax1] = color


def _stroke_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    _fill_rect(img, x0, y0, x1, y0, color)
    _fill_rect(img, x0, y1, x1, y1, color)
    _fill_rect(img, x0, y0, x0, y1, color)
    _fill_rect(img, x1, y0, x1, y1, color)


def _draw_circle(img: np.ndarray, cx: int, cy: int, r: int, color: tuple[int, int, int]) -> None:
    h, w, _ = img.shape
    x0, x1 = max(0, cx - r), min(w - 1, cx + r)
    y0, y1 = max(0, cy - r), min(h - 1, cy + r)
    if x1 < x0 or y1 < y0:
        return
    yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    img[y0 : y1 + 1, x0 : x1 + 1][mask] = color


def _draw_text(img: np.ndarray, x: int, y: int, text: str, color: tuple[int, int, int], scale: int = 1) -> None:
    h, w, _ = img.shape
    cursor = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit == "#":
                    py = y + ry * scale
                    px = cursor + rx * scale
                    if 0 <= py < h - scale + 1 and 0 <= px < w - scale + 1:
                        img[py : py + scale, px : px + scale] = color
        cursor += 6 * scale


def render_outcome_map_png(
    out_path: Path,
    world: WorldGeometry,
    features: list[dict[str, float]],
    title: str,
    waypoints: list[tuple[float, float, float]] | None = None,
    goal: tuple[float, float, float] | None = None,
) -> Path:
    """Render a crisp 960x480 diagnostic PNG showing where cars finished, stalled, or fell."""
    W, H = 960, 480
    img = np.full((H, W, 3), (8, 12, 20), dtype=np.uint8)

    # Header bar
    _fill_rect(img, 0, 0, W, 34, (14, 21, 34))
    _fill_rect(img, 0, 35, W, 35, (42, 62, 92))
    _draw_text(img, 14, 11, title[:56], (230, 240, 255), scale=2)

    # Legend in header right
    _draw_circle(img, 690, 17, 5, (61, 227, 156))
    _draw_text(img, 700, 14, "OK", (180, 235, 205), scale=1)
    _draw_circle(img, 740, 17, 5, (255, 190, 75))
    _draw_text(img, 750, 14, "STUCK", (255, 215, 140), scale=1)
    _draw_circle(img, 810, 17, 5, (255, 86, 86))
    _draw_text(img, 820, 14, "FELL/INV", (255, 160, 160), scale=1)
    _draw_circle(img, 895, 17, 5, (255, 255, 255))
    _draw_text(img, 905, 14, "WP", (230, 235, 245), scale=1)

    # Compute world bounds
    z_lo, z_hi = -10.0, 35.0
    x_lo, x_hi = -18.0, 18.0
    y_lo, y_hi = -4.0, 14.0
    for c, h, _rot, _fl in world._boxes:
        z_lo = min(z_lo, float(c[2] - h[2]))
        z_hi = max(z_hi, float(c[2] + h[2]))
        x_lo = min(x_lo, float(c[0] - h[0]))
        x_hi = max(x_hi, float(c[0] + h[0]))
        y_lo = min(y_lo, float(c[1] - h[1]))
        y_hi = max(y_hi, float(c[1] + h[1]))
    for f in features:
        z_lo = min(z_lo, float(f.get("final_z", 0.0)))
        z_hi = max(z_hi, float(f.get("final_z", 0.0)))
        x_lo = min(x_lo, float(f.get("final_x", 0.0)))
        x_hi = max(x_hi, float(f.get("final_x", 0.0)))
        y_lo = min(y_lo, float(f.get("final_y", 0.0)))
        y_hi = max(y_hi, float(f.get("max_height", 0.0)))
    z_lo -= 4.0
    z_hi += 4.0
    x_lo -= 4.0
    x_hi += 4.0
    y_lo = min(-4.0, y_lo - 2.0)
    y_hi += 3.0

    def mapv(v: float, a: float, b: float, o0: float, o1: float) -> int:
        return int(round(o0 + ((v - a) / max(1e-4, b - a)) * (o1 - o0)))

    # Panel regions
    top_box = (20, 56, W - 20, 248)
    side_box = (20, 272, W - 20, 464)
    for bx0, by0, bx1, by1 in (top_box, side_box):
        _fill_rect(img, bx0, by0, bx1, by1, (6, 9, 15))
        _stroke_rect(img, bx0, by0, bx1, by1, (45, 62, 88))
    _draw_text(img, 28, 62, "TOP-DOWN (Z FORWARD ->, X LATERAL)", (130, 158, 195), scale=1)
    _draw_text(img, 28, 278, "SIDE ELEVATION (Z FORWARD ->, Y HEIGHT ^)", (130, 158, 195), scale=1)

    # Dashed y=0 deck line in side panel
    y0_px = mapv(0.0, y_lo, y_hi, side_box[3] - 10, side_box[1] + 18)
    for x in range(side_box[0] + 6, side_box[2] - 6, 10):
        _fill_rect(img, x, y0_px, min(x + 5, side_box[2] - 6), y0_px, (72, 92, 122))

    # Draw world boxes in both panels
    for c, h, _rot, _fl in world._boxes:
        cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
        hx, hy, hz = float(h[0]), float(h[1]), float(h[2])
        # Top-down
        tx0 = mapv(cz - hz, z_lo, z_hi, top_box[0] + 12, top_box[2] - 12)
        tx1 = mapv(cz + hz, z_lo, z_hi, top_box[0] + 12, top_box[2] - 12)
        ty0 = mapv(cx + hx, x_lo, x_hi, top_box[1] + 20, top_box[3] - 10)
        ty1 = mapv(cx - hx, x_lo, x_hi, top_box[1] + 20, top_box[3] - 10)
        _fill_rect(img, tx0, ty0, tx1, ty1, (26, 38, 56))
        _stroke_rect(img, tx0, ty0, tx1, ty1, (140, 72, 72))
        # Side
        sx0 = mapv(cz - hz, z_lo, z_hi, side_box[0] + 12, side_box[2] - 12)
        sx1 = mapv(cz + hz, z_lo, z_hi, side_box[0] + 12, side_box[2] - 12)
        sy0 = mapv(cy + hy, y_lo, y_hi, side_box[3] - 10, side_box[1] + 18)
        sy1 = mapv(cy - hy, y_lo, y_hi, side_box[3] - 10, side_box[1] + 18)
        _fill_rect(img, sx0, sy0, sx1, sy1, (34, 48, 70))
        _stroke_rect(img, sx0, sy0, sx1, sy1, (165, 82, 82))

    # Draw waypoints
    wp_pts = list(waypoints or [])
    if not wp_pts and goal is not None:
        wp_pts = [goal]
    for wx, wy, wz in wp_pts:
        _draw_circle(img, mapv(wz, z_lo, z_hi, top_box[0] + 12, top_box[2] - 12), mapv(wx, x_lo, x_hi, top_box[1] + 20, top_box[3] - 10), 4, (240, 245, 255))
        _draw_circle(img, mapv(wz, z_lo, z_hi, side_box[0] + 12, side_box[2] - 12), mapv(wy, y_lo, y_hi, side_box[3] - 10, side_box[1] + 18), 4, (240, 245, 255))

    # Draw final car outcome dots
    for f in features:
        fx, fy, fz = float(f.get("final_x", 0.0)), float(f.get("final_y", 0.0)), float(f.get("final_z", 0.0))
        succ = float(f.get("success", 0.0)) > 0.5
        fell = float(f.get("fell", 0.0)) > 0.5
        inv = float(f.get("up_y", 1.0)) < 0.0 or fy < -0.15
        spd = float(f.get("speed", 0.0))
        if succ:
            col = (61, 227, 156)
        elif fell or inv:
            col = (255, 86, 86)
        elif spd < 2.0:
            col = (255, 190, 75)
        else:
            col = (90, 185, 255)
        _draw_circle(img, mapv(fz, z_lo, z_hi, top_box[0] + 12, top_box[2] - 12), mapv(fx, x_lo, x_hi, top_box[1] + 20, top_box[3] - 10), 4, col)
        _draw_circle(img, mapv(fz, z_lo, z_hi, side_box[0] + 12, side_box[2] - 12), mapv(fy, y_lo, y_hi, side_box[3] - 10, side_box[1] + 18), 4, col)

    _write_png(out_path, img)
    return out_path


def encode_png_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")
