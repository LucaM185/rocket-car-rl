"""Export Rocket Car RL Actor checkpoints to compact INT8 RCN1 binaries + maps.json.

Binary format (`RCN1`, little-endian):
  Header (36 bytes, `<8If`):
    uint32 magic        = 0x314E4352 ("RCN1")
    uint32 flags        = bit0:use_vision | bit1:use_peri | bit2:coord_conv | bit3:use_memory
    uint32 obs_dim      = 53
    uint32 act_dim      = 9
    uint32 hidden_dim
    uint32 vision_dim   (0 if not use_vision)
    uint32 peri_dim     (0 if not use_peri)
    uint32 mem_dim      (0 if not use_memory)
    float32 vision_scale
  Obs norm:
    float32[obs_dim] mean
    float32[obs_dim] inv_std = 1.0 / sqrt(var + 1e-6)
    float32 clip
  Quantized tensor blocks (in exact order, skipping absent optional blocks):
    - use_vision: vision.net[0] (Conv2d), vision.net[2] (Conv2d), vision.net[5] (Linear)
    - use_peri:   peri.conv1 (Conv2d), peri.conv2 (Conv2d), peri.head[1] (Linear)
    - use_memory: mingru.proj (Linear), float32[mem_dim] norm.weight, float32[mem_dim] norm.bias
    - actor:      actor[0] (Linear), actor[2] (Linear), actor[4] (Linear)
  Each quantized tensor block:
    uint32 n_out, uint32 n_in
    float32[n_out] scales   (max_abs / 127.0, or 1.0 if max_abs <= 1e-12)
    int8[n_out * n_in] W_q  (clip(round(W / scales[:, None]), -127, 127))
    float32[n_out] bias
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rocket_car.config import ACT_DIM, LIDAR_DIM, LIDAR_GRID, OBS_DIM, PERI_AZ, PERI_DIM, PERI_EL
from rocket_car.levels import LEVEL_SPECS, LevelEnv, _get_gauntlet_course
from rocket_car.ppo import ActorCritic, RunningObsNorm, load_checkpoint

MAGIC_RCN1 = 0x314E4352  # "RCN1" little-endian
HEADER_FMT = "<8If"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 36

MODELS_TO_EXPORT = [
    {
        "id": "omni_v7",
        "label": "Omni v7 (MinGRU)",
        "ckpt": "runs/level15_omni_proc_v7_1hr/best.pt",
        "out": "omni_v7.bin",
        "eval_level": "level15_omni_proc",
    },
    {
        "id": "vision_holes_v6",
        "label": "Vision Holes v6",
        "ckpt": "runs/level11_vision_holes_v6_explore/best.pt",
        "out": "vision_holes_v6.bin",
        "eval_level": "level11_vision_holes",
    },
    {
        "id": "gauntlet_v5",
        "label": "Gauntlet v5",
        "ckpt": "runs/level10_gauntlet_master_v5/best.pt",
        "out": "gauntlet_v5.bin",
        "eval_level": "level10_gauntlet",
    },
]

MAPS_TO_EXPORT = [
    {
        "id": "level15_omni_proc",
        "label": "Omni Arena",
        "defaultModel": "omni_v7",
        "camera": {"pos": [34.0, 22.0, -24.0], "target": [10.0, 2.5, 4.0]},
    },
    {
        "id": "level14_vertical_nav",
        "label": "Vertical Decks",
        "defaultModel": "omni_v7",
        "camera": {"pos": [-34.0, 26.0, -34.0], "target": [0.0, 4.0, 0.0]},
    },
    {
        "id": "level13_suction_lab",
        "label": "Suction Lab",
        "defaultModel": "omni_v7",
        "camera": {"pos": [-28.0, 22.0, -28.0], "target": [0.0, 4.0, 0.0]},
    },
    {
        "id": "level11_vision_holes",
        "label": "Vision Holes",
        "defaultModel": "vision_holes_v6",
        "camera": {"pos": [-28.0, 22.0, -16.0], "target": [0.0, 4.0, 52.0]},
    },
    {
        "id": "level10_gauntlet",
        "label": "Stunt Gauntlet",
        "defaultModel": "gauntlet_v5",
        "camera": {"pos": [-46.0, 38.0, -28.0], "target": [0.0, 4.0, 62.0]},
    },
    {
        "id": "level9_pole_chase",
        "label": "Floating Islands",
        "defaultModel": "omni_v7",
        "camera": {"pos": [-30.0, 20.0, -28.0], "target": [0.0, 3.0, 2.0]},
    },
]


def write_qtensor(f, weight_np: np.ndarray, bias_np: np.ndarray) -> None:
    w = np.asarray(weight_np, dtype=np.float32)
    if w.ndim == 4:
        w = w.reshape(w.shape[0], -1)
    elif w.ndim != 2:
        raise ValueError(f"Expected 2D or 4D weight tensor, got shape {w.shape}")
    b = np.asarray(bias_np, dtype=np.float32).reshape(-1)
    n_out, n_in = int(w.shape[0]), int(w.shape[1])
    if b.shape[0] != n_out:
        raise ValueError(f"Bias length {b.shape[0]} != n_out {n_out}")

    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    w_q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)

    f.write(struct.pack("<2I", n_out, n_in))
    f.write(np.ascontiguousarray(scales, dtype=np.float32).tobytes())
    f.write(np.ascontiguousarray(w_q, dtype=np.int8).tobytes())
    f.write(np.ascontiguousarray(b, dtype=np.float32).tobytes())


def read_qtensor(buf: bytes, off: int) -> tuple[np.ndarray, np.ndarray, int]:
    n_out, n_in = struct.unpack_from("<2I", buf, off)
    off += 8
    scales = np.frombuffer(buf, dtype=np.float32, count=n_out, offset=off).copy()
    off += n_out * 4
    w_q = np.frombuffer(buf, dtype=np.int8, count=n_out * n_in, offset=off).reshape(n_out, n_in)
    off += n_out * n_in
    bias = np.frombuffer(buf, dtype=np.float32, count=n_out, offset=off).copy()
    off += n_out * 4
    w_deq = (w_q.astype(np.float32) * scales[:, None]).astype(np.float32)
    return w_deq, bias, off


def export_model_bin(model: ActorCritic, obs_norm: RunningObsNorm, hidden_dim: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flags = (
        (1 if model.use_vision else 0)
        | ((1 if model.use_peri else 0) << 1)
        | ((1 if model.coord_conv else 0) << 2)
        | ((1 if model.use_memory else 0) << 3)
    )
    mean = obs_norm.mean.astype(np.float32)
    inv_std = (1.0 / np.sqrt(obs_norm.var.astype(np.float64) + 1e-6)).astype(np.float32)
    clip = np.float32(obs_norm.clip)

    with out_path.open("wb") as f:
        f.write(
            struct.pack(
                HEADER_FMT,
                MAGIC_RCN1,
                flags,
                OBS_DIM,
                ACT_DIM,
                int(hidden_dim),
                int(model.vision_dim),
                int(model.peri_dim),
                int(model.mem_dim),
                float(model.vision_scale),
            )
        )
        f.write(np.ascontiguousarray(mean, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(inv_std, dtype=np.float32).tobytes())
        f.write(struct.pack("<f", float(clip)))

        if model.use_vision and model.vision is not None:
            for idx in (0, 2, 5):
                layer = model.vision.net[idx]
                write_qtensor(f, layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy())

        if model.use_peri and model.peri is not None:
            for layer in (model.peri.conv1, model.peri.conv2, model.peri.head[1]):
                write_qtensor(f, layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy())

        if model.use_memory and model.mingru is not None:
            write_qtensor(f, model.mingru.proj.weight.detach().cpu().numpy(), model.mingru.proj.bias.detach().cpu().numpy())
            f.write(np.ascontiguousarray(model.mingru.norm.weight.detach().cpu().numpy(), dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(model.mingru.norm.bias.detach().cpu().numpy(), dtype=np.float32).tobytes())

        for idx in (0, 2, 4):
            layer = model.actor[idx]
            write_qtensor(f, layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy())


class DequantizedRCN1:
    """Pure-NumPy interpreter reading directly from an exported RCN1 .bin file."""

    def __init__(self, path: Path) -> None:
        buf = path.read_bytes()
        magic, flags, obs_dim, act_dim, hidden_dim, vision_dim, peri_dim, mem_dim, vision_scale = struct.unpack_from(
            HEADER_FMT, buf, 0
        )
        if magic != MAGIC_RCN1:
            raise ValueError(f"Bad magic 0x{magic:08X} in {path}")
        self.use_vision = bool(flags & 1)
        self.use_peri = bool(flags & 2)
        self.coord_conv = bool(flags & 4)
        self.use_memory = bool(flags & 8)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.vision_dim = vision_dim
        self.peri_dim = peri_dim
        self.mem_dim = mem_dim
        self.vision_scale = float(vision_scale)

        off = HEADER_SIZE
        self.mean = np.frombuffer(buf, dtype=np.float32, count=obs_dim, offset=off).copy()
        off += obs_dim * 4
        self.inv_std = np.frombuffer(buf, dtype=np.float32, count=obs_dim, offset=off).copy()
        off += obs_dim * 4
        (self.clip,) = struct.unpack_from("<f", buf, off)
        off += 4

        if self.use_vision:
            v_c1 = 16 if self.coord_conv else 8
            v_c2 = 32 if self.coord_conv else 16
            v_in = 3 if self.coord_conv else 1
            w0, b0, off = read_qtensor(buf, off)
            w1, b1, off = read_qtensor(buf, off)
            w2, b2, off = read_qtensor(buf, off)
            self.v_conv1 = (w0.reshape(v_c1, v_in, 3, 3), b0)
            self.v_conv2 = (w1.reshape(v_c2, v_c1, 3, 3), b1)
            self.v_fc = (w2, b2)
            if self.coord_conv:
                lin = np.linspace(-1.0, 1.0, LIDAR_GRID, dtype=np.float32)
                yy, xx = np.meshgrid(lin, lin, indexing="ij")
                self.uv_grid = np.stack([xx, yy], axis=0)[None, ...]

        if self.use_peri:
            w0, b0, off = read_qtensor(buf, off)
            w1, b1, off = read_qtensor(buf, off)
            w2, b2, off = read_qtensor(buf, off)
            self.p_conv1 = (w0.reshape(8, 1, 3, 3), b0)
            self.p_conv2 = (w1.reshape(16, 8, 3, 3), b1)
            self.p_fc = (w2, b2)

        if self.use_memory:
            w, b, off = read_qtensor(buf, off)
            self.mg_proj = (w, b)
            self.mg_gamma = np.frombuffer(buf, dtype=np.float32, count=mem_dim, offset=off).copy()
            off += mem_dim * 4
            self.mg_beta = np.frombuffer(buf, dtype=np.float32, count=mem_dim, offset=off).copy()
            off += mem_dim * 4

        a0, ab0, off = read_qtensor(buf, off)
        a1, ab1, off = read_qtensor(buf, off)
        a2, ab2, off = read_qtensor(buf, off)
        self.actor = [(a0, ab0), (a1, ab1), (a2, ab2)]

        if off != len(buf):
            raise ValueError(f"Byte offset mismatch in {path}: parsed {off} / {len(buf)} bytes")

    @staticmethod
    def _conv2d_k3_s2_p0(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
        """Simple exact conv2d with kernel=3, stride=2, padding=0 on NCHW float32."""
        b, c_in, h, w = x.shape
        c_out = weight.shape[0]
        h_out = (h - 3) // 2 + 1
        w_out = (w - 3) // 2 + 1
        # im2col for 3x3 stride 2
        cols = np.empty((b, c_in, 3, 3, h_out, w_out), dtype=np.float32)
        for ky in range(3):
            for kx in range(3):
                cols[:, :, ky, kx, :, :] = x[:, :, ky : ky + h_out * 2 : 2, kx : kx + w_out * 2 : 2]
        cols = cols.reshape(b, c_in * 9, h_out * w_out)
        w_mat = weight.reshape(c_out, c_in * 9)
        out = np.einsum("oi,bis->bos", w_mat, cols) + bias[None, :, None]
        return out.reshape(b, c_out, h_out, w_out)

    @staticmethod
    def _adaptive_avg_pool2d(x: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        b, c, h, w = x.shape
        out = np.empty((b, c, out_h, out_w), dtype=np.float32)
        for i in range(out_h):
            hs = (i * h) // out_h
            he = ((i + 1) * h + out_h - 1) // out_h
            for j in range(out_w):
                ws = (j * w) // out_w
                we = ((j + 1) * w + out_w - 1) // out_w
                out[:, :, i, j] = x[:, :, hs:he, ws:we].mean(axis=(2, 3))
        return out

    @staticmethod
    def _peri_pad(x: np.ndarray) -> np.ndarray:
        # Circular horizontal wrap (width), constant 1.0 vertical pad (height)
        x = np.concatenate([x[:, :, :, -1:], x, x[:, :, :, :1]], axis=3)
        pad_top = np.ones((x.shape[0], x.shape[1], 1, x.shape[3]), dtype=np.float32)
        return np.concatenate([pad_top, x, pad_top], axis=2)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def init_hidden(self, batch_size: int) -> np.ndarray | None:
        if not self.use_memory:
            return None
        return np.zeros((batch_size, self.mem_dim), dtype=np.float32)

    def forward(
        self,
        obs_raw: np.ndarray,
        lidar: np.ndarray | None,
        peri: np.ndarray | None,
        h_state: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        obs_n = np.clip((obs_raw.astype(np.float32) - self.mean) * self.inv_std, -self.clip, self.clip)
        parts = [obs_n]

        if self.use_vision:
            x = lidar.astype(np.float32).reshape(-1, 1, LIDAR_GRID, LIDAR_GRID)
            if self.coord_conv:
                uv = np.broadcast_to(self.uv_grid, (x.shape[0], 2, LIDAR_GRID, LIDAR_GRID))
                x = np.concatenate([x, uv], axis=1)
            x = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
            x = np.maximum(0.0, self._conv2d_k3_s2_p0(x, *self.v_conv1))
            x = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
            x = np.maximum(0.0, self._conv2d_k3_s2_p0(x, *self.v_conv2))
            x = x.reshape(x.shape[0], -1)
            vf = np.tanh(x @ self.v_fc[0].T + self.v_fc[1])
            parts.append(vf * self.vision_scale if self.vision_scale != 1.0 else vf)

        if self.use_peri:
            x = peri.astype(np.float32).reshape(-1, 1, PERI_EL, PERI_AZ)
            x = self._peri_pad(x)
            x = np.maximum(0.0, self._conv2d_k3_s2_p0(x, *self.p_conv1))
            x = self._peri_pad(x)
            x = np.maximum(0.0, self._conv2d_k3_s2_p0(x, *self.p_conv2))
            x = self._adaptive_avg_pool2d(x, 2, 4).reshape(x.shape[0], -1)
            pf = np.tanh(x @ self.p_fc[0].T + self.p_fc[1])
            parts.append(pf * self.vision_scale if self.vision_scale != 1.0 else pf)

        base = np.concatenate(parts, axis=-1) if len(parts) > 1 else obs_n

        h_next = None
        if self.use_memory:
            if h_state is None:
                h_state = np.zeros((base.shape[0], self.mem_dim), dtype=np.float32)
            zh = base @ self.mg_proj[0].T + self.mg_proj[1]
            z = self._sigmoid(zh[:, : self.mem_dim])
            h_tilde = np.tanh(zh[:, self.mem_dim :])
            h_next = ((1.0 - z) * h_state + z * h_tilde).astype(np.float32)
            mu = h_next.mean(axis=-1, keepdims=True)
            var = h_next.var(axis=-1, keepdims=True)
            h_out = ((h_next - mu) / np.sqrt(var + 1e-5)) * self.mg_gamma + self.mg_beta
            x_in = np.concatenate([base, h_out.astype(np.float32)], axis=-1)
        else:
            x_in = base

        h = np.tanh(x_in @ self.actor[0][0].T + self.actor[0][1])
        h = np.tanh(h @ self.actor[1][0].T + self.actor[1][1])
        act = np.clip(h @ self.actor[2][0].T + self.actor[2][1], -1.0, 1.0).astype(np.float32)
        return act, h_next


@torch.no_grad()
def check_random_parity(
    model: ActorCritic,
    obs_norm: RunningObsNorm,
    qmodel: DequantizedRCN1,
    n_samples: int = 100,
    mem_steps: int = 10,
) -> tuple[float, float]:
    rng = np.random.default_rng(12345)
    # Generate realistic random raw obs around normalizer mean/std
    std = np.sqrt(obs_norm.var + 1e-6).astype(np.float32)
    mean = obs_norm.mean.astype(np.float32)
    steps = mem_steps if model.use_memory else 1
    h_pt = model.init_hidden(n_samples, torch.device("cpu"))
    h_q = qmodel.init_hidden(n_samples)
    act_pt = None
    act_q = None
    for _ in range(steps):
        obs_raw = (mean[None, :] + rng.standard_normal((n_samples, OBS_DIM)).astype(np.float32) * std[None, :]).astype(np.float32)
        lidar = rng.uniform(0.0, 1.0, size=(n_samples, LIDAR_DIM)).astype(np.float32)
        peri = rng.uniform(0.0, 1.0, size=(n_samples, PERI_DIM)).astype(np.float32)

        obs_n = obs_norm.normalize(obs_raw)
        o_t = torch.from_numpy(obs_n)
        l_t = torch.from_numpy(lidar) if model.use_vision else None
        p_t = torch.from_numpy(peri) if model.use_peri else None
        a_t, _, _, h_pt = model.act(o_t, l_t, deterministic=True, peri=p_t, h_state=h_pt, return_h=True)
        act_pt = a_t.numpy()
        act_q, h_q = qmodel.forward(obs_raw, lidar, peri, h_state=h_q)

    diff = np.abs(act_pt - act_q)
    return float(diff.max()), float(diff.mean())


@torch.no_grad()
def eval_sr_comparison(
    level_name: str,
    model: ActorCritic,
    obs_norm: RunningObsNorm,
    qmodel: DequantizedRCN1,
    num_cars: int = 64,
    seed: int = 9999,
) -> tuple[float, float]:
    # FP32 eval
    env_fp = LevelEnv(level_name=level_name, num_cars=num_cars, seed=seed, difficulty=0.0, dynamic_pole=False)
    max_steps = env_fp.config.max_episode_steps
    done_fp = np.zeros(num_cars, dtype=np.bool_)
    succ_fp = np.zeros(num_cars, dtype=np.bool_)
    obs = env_fp.reset(seed=seed)
    h_pt = model.init_hidden(num_cars, torch.device("cpu"))
    for _ in range(max_steps):
        o_t = torch.from_numpy(obs_norm.normalize(obs))
        l_t = torch.from_numpy(env_fp.sim.lidar) if model.use_vision else None
        p_t = torch.from_numpy(env_fp.sim.peri_lidar) if model.use_peri else None
        act_t, _, _, h_pt = model.act(o_t, l_t, deterministic=True, peri=p_t, h_state=h_pt, return_h=True)
        obs, _, term, trunc, info = env_fp.step(act_t.numpy().astype(np.float32))
        done_m = term | trunc
        if h_pt is not None and np.any(done_m):
            h_pt[torch.from_numpy(done_m)] = 0.0
        newly = done_m & (~done_fp)
        if np.any(newly):
            succ_fp[newly] = info["success"][newly]
            done_fp[newly] = True
        if np.all(done_fp):
            break

    # Dequantized INT8 eval
    env_q = LevelEnv(level_name=level_name, num_cars=num_cars, seed=seed, difficulty=0.0, dynamic_pole=False)
    done_q = np.zeros(num_cars, dtype=np.bool_)
    succ_q = np.zeros(num_cars, dtype=np.bool_)
    obs = env_q.reset(seed=seed)
    h_q = qmodel.init_hidden(num_cars)
    for _ in range(max_steps):
        act_q, h_q = qmodel.forward(obs, env_q.sim.lidar, env_q.sim.peri_lidar, h_state=h_q)
        obs, _, term, trunc, info = env_q.step(act_q)
        done_m = term | trunc
        if h_q is not None and np.any(done_m):
            h_q[done_m] = 0.0
        newly = done_m & (~done_q)
        if np.any(newly):
            succ_q[newly] = info["success"][newly]
            done_q[newly] = True
        if np.all(done_q):
            break

    return float(np.mean(succ_fp)), float(np.mean(succ_q))


def serialize_world_geometry(world, goal: list[float], goal_radius: float) -> dict[str, Any]:
    g = world.compile()
    boxes = [
        {
            "center": [round(float(x), 5) for x in g["box_center"][m]],
            "half": [round(float(x), 5) for x in g["box_half"][m]],
            "rot": [round(float(x), 6) for x in g["box_rot"][m]],
            "flags": int(g["box_flags"][m]),
        }
        for m in range(g["box_center"].shape[0])
    ]
    arcs = [
        {
            "center": [round(float(x), 5) for x in g["arc_center"][k]],
            "rot": [round(float(x), 6) for x in g["arc_rot"][k]],
            "params": [round(float(x), 6) for x in g["arc_params"][k]],
            "flags": int(g["arc_flags"][k]),
        }
        for k in range(g["arc_center"].shape[0])
    ]
    return {
        "boxes": boxes,
        "arcs": arcs,
        "goal": [round(float(x), 5) for x in goal],
        "goal_radius": round(float(goal_radius), 5),
    }


def compute_bounds(world) -> list[float]:
    g = world.compile()
    lo = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
    hi = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32)
    if g["box_center"].shape[0] > 0:
        bc, bh = g["box_center"], g["box_half"]
        # Rotate half-extents into world AABB conservatively
        rot_abs = np.abs(g["box_rot"].reshape(-1, 3, 3))
        ext = np.einsum("mij,mj->mi", rot_abs, bh)
        lo = np.minimum(lo, (bc - ext).min(axis=0))
        hi = np.maximum(hi, (bc + ext).max(axis=0))
    if g["arc_center"].shape[0] > 0:
        for k in range(g["arc_center"].shape[0]):
            c = g["arc_center"][k]
            r = float(g["arc_params"][k, 0] + g["arc_params"][k, 2])
            hw = float(g["arc_params"][k, 1])
            ext = np.array([max(r, hw), max(r, hw), max(r, hw)], dtype=np.float32)
            lo = np.minimum(lo, c - ext)
            hi = np.maximum(hi, c + ext)
    return [
        round(float(lo[0]), 2),
        round(float(hi[0]), 2),
        round(float(lo[1]), 2),
        round(float(hi[1]), 2),
        round(float(lo[2]), 2),
        round(float(hi[2]), 2),
    ]


def export_maps_json(out_path: Path) -> None:
    maps_out = []
    for m_info in MAPS_TO_EXPORT:
        lvl_id = m_info["id"]
        world, cfg = LEVEL_SPECS[lvl_id].build_world(0.0)
        goal = [float(x) for x in cfg.goal_pos]
        goal_radius = float(cfg.goal_radius)
        spawn_pos = [float(x) for x in cfg.spawn_pos]
        if lvl_id == "level15_omni_proc":
            # Default cfg.spawn_pos [0, 0.72, -12] overlaps generated walls; use wide-open clear spot.
            spawn_pos = [22.0, 0.72, -4.0]
        if lvl_id == "level10_gauntlet":
            course = _get_gauntlet_course()
            if course.waypoints:
                goal = [float(x) for x in course.waypoints[0].pos]

        maps_out.append(
            {
                "id": lvl_id,
                "label": m_info["label"],
                "defaultModel": m_info["defaultModel"],
                "spawnPos": [round(float(x), 5) for x in spawn_pos],
                "spawnPosNoise": round(float(cfg.spawn_pos_noise), 5),
                "spawnYawNoise": round(float(cfg.spawn_yaw_noise), 5),
                "goal": [round(float(x), 5) for x in goal],
                "goalRadius": round(float(goal_radius), 5),
                "camera": m_info["camera"],
                "bounds": compute_bounds(world),
                "world": serialize_world_geometry(world, goal, goal_radius),
            }
        )

    payload = {
        "maps": maps_out,
        "models": [
            {"id": m["id"], "label": m["label"], "file": f"./models/{m['out']}"}
            for m in MODELS_TO_EXPORT
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    raw_bytes = out_path.stat().st_size
    gz_bytes = len(gzip.compress(out_path.read_bytes(), compresslevel=9))
    print(f"Exported {out_path.relative_to(REPO_ROOT)}: {len(maps_out)} maps, {raw_bytes / 1024:.2f} KB raw ({gz_bytes / 1024:.2f} KB gzip)")


def main() -> None:
    models_dir = REPO_ROOT / "web-wasm" / "public" / "models"
    maps_path = REPO_ROOT / "web-wasm" / "public" / "maps.json"

    print("=== Exporting INT8 RCN1 Models ===")
    for spec in MODELS_TO_EXPORT:
        ckpt_path = REPO_ROOT / spec["ckpt"]
        out_path = models_dir / spec["out"]
        model, obs_norm, cfg, _ = load_checkpoint(ckpt_path, device=torch.device("cpu"))
        model.eval()
        export_model_bin(model, obs_norm, cfg.hidden_dim, out_path)

        raw_bytes = out_path.read_bytes()
        gz_bytes = gzip.compress(raw_bytes, compresslevel=9)

        # Reload exported .bin and verify exact parity
        qmodel = DequantizedRCN1(out_path)
        max_diff, mean_diff = check_random_parity(model, obs_norm, qmodel, n_samples=100, mem_steps=10)
        sr_fp, sr_q = eval_sr_comparison(spec["eval_level"], model, obs_norm, qmodel, num_cars=64, seed=9999)

        flags_str = (
            f"vis={int(qmodel.use_vision)}({qmodel.vision_dim}) "
            f"peri={int(qmodel.use_peri)}({qmodel.peri_dim}) "
            f"coord={int(qmodel.coord_conv)} "
            f"mem={int(qmodel.use_memory)}({qmodel.mem_dim}) "
            f"vscale={qmodel.vision_scale:.2f}"
        )
        print(
            f"[{spec['id']}] {out_path.relative_to(REPO_ROOT)}\n"
            f"  size: {len(raw_bytes) / 1024:.2f} KB raw | {len(gz_bytes) / 1024:.2f} KB gzip | {flags_str}\n"
            f"  random parity (100 samples{' x 10 MinGRU steps' if qmodel.use_memory else ''}): "
            f"max_diff={max_diff:.5f}, mean_diff={mean_diff:.5f}\n"
            f"  64-car eval SR on {spec['eval_level']}: FP32={sr_fp * 100:.1f}% vs INT8={sr_q * 100:.1f}% (delta={(sr_q - sr_fp) * 100:+.1f}%)"
        )

    print("\n=== Exporting Curated Maps ===")
    export_maps_json(maps_path)


if __name__ == "__main__":
    main()
