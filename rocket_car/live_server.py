"""Shared Multi-Client WebSocket Server for:
  - Pure 3D Playground (`index.html?live=1`) — 50 live cars, Move Pole, Reset Car, Manual Flight
  - Dedicated Training Studio (`train.html`) — full PPO control, live swarm maps, curves & sliders

Single shared session architecture guarantees:
  - ONE active simulation loop OR ONE active training thread at a time
  - Zero concurrent Numba `workqueue` calls across multiple open browser tabs
  - Both tabs stay synchronized in real time

Usage:
  uv run python -m rocket_car.live_server --level level10_gauntlet --checkpoint runs/level10_gauntlet_master/best.pt --num-cars 50
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import threading
import time
from typing import Any
import numpy as np
import torch

from .config import ACT_DIM, SimConfig
from .levels import LEVEL_SPECS
from .ppo import PPOConfig, load_checkpoint, train_ppo
from .replay import serialize_world
from .sim import RocketCarSim
from .world import WorldGeometry

# Numba's default `workqueue` threading layer is NOT threadsafe across concurrent Python threads.
_NUMBA_LOCK = threading.Lock()


def _compute_world_bounds(world: WorldGeometry) -> list[float]:
    bx_lo, bx_hi = -35.0, 35.0
    by_lo, by_hi = -2.0, 20.0
    bz_lo, bz_hi = -35.0, 35.0
    if world._boxes:
        for c, h, _rot, _flags in world._boxes:
            cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
            hx, hy, hz = float(h[0]), float(h[1]), float(h[2])
            bx_lo = min(bx_lo, cx - hx)
            bx_hi = max(bx_hi, cx + hx)
            by_lo = min(by_lo, cy - hy)
            by_hi = max(by_hi, cy + hy)
            bz_lo = min(bz_lo, cz - hz)
            bz_hi = max(bz_hi, cz + hz)
    if world._arcs:
        for c, _rot, params, _flags in world._arcs:
            cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
            r = float(params[0]) + float(params[2])
            bx_lo = min(bx_lo, cx - r)
            bx_hi = max(bx_hi, cx + r)
            by_lo = min(by_lo, cy - r)
            by_hi = max(by_hi, cy + r)
            bz_lo = min(bz_lo, cz - r)
            bz_hi = max(bz_hi, cz + r)
    return [bx_lo - 40.0, bx_hi + 40.0, max(-10.0, by_lo - 2.0), by_hi + 20.0, bz_lo - 40.0, bz_hi + 40.0]


def _list_checkpoints() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    runs_dir = Path("runs")
    if not runs_dir.exists():
        return out
    sr_cache: dict[Path, tuple[float, str]] = {}
    for p in runs_dir.glob("*/*.pt"):
        run_dir = p.parent
        if run_dir not in sr_cache:
            sr = -1.0
            lvl = ""
            mp = run_dir / "metrics.json"
            if mp.exists():
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    sr = float(m.get("best_eval_sr", -1.0))
                    lvl = str(m.get("level", ""))
                except Exception:
                    pass
            sr_cache[run_dir] = (sr, lvl)
        sr, lvl = sr_cache[run_dir]
        sr_tag = f" ({sr * 100:.0f}%)" if sr >= 0.0 else ""
        out.append(
            {
                "path": str(p),
                "label": f"{run_dir.name}/{p.name}{sr_tag}",
                "run": run_dir.name,
                "name": p.name,
                "level": lvl,
                "eval_sr": sr,
                "_mtime": p.stat().st_mtime,
            }
        )
    # Sort by NEWEST run first (grouping best.pt above final.pt within the same 60s window), then eval_sr
    out.sort(key=lambda x: (int(x["_mtime"] // 60), 1 if x["name"] == "best.pt" else 0, x["eval_sr"]), reverse=True)
    if out:
        out[0]["label"] = f"[Latest] {out[0]['label']}"
    for item in out:
        item.pop("_mtime", None)
    return out


def _find_latest_checkpoint(level_name: str | None = None) -> str | None:
    ckpts = _list_checkpoints()
    if not ckpts:
        return None
    if level_name:
        for c in ckpts:
            if (c.get("level") == level_name or c["run"].startswith(level_name)) and c["name"] == "best.pt":
                return c["path"]
        for c in ckpts:
            if c.get("level") == level_name or c["run"].startswith(level_name):
                return c["path"]
    for c in ckpts:
        if c["name"] == "best.pt":
            return c["path"]
    return ckpts[0]["path"]


def _build_catalog() -> dict[str, Any]:
    levels: dict[str, Any] = {}
    for name, spec in LEVEL_SPECS.items():
        levels[name] = {
            "name": name,
            "objective": spec.objective_text,
            "weights": {
                k: {
                    "low": float(wb.low),
                    "high": float(wb.high),
                    "default": float(wb.default),
                    "description": wb.description,
                }
                for k, wb in spec.weight_bounds.items()
            },
        }
    return {
        "levels": levels,
        "checkpoints": _list_checkpoints(),
    }


class _LiveRewardTracker:
    """Lightweight LevelEnv-compatible shim so live_server computes exact per-car & per-category rewards."""

    def __init__(self, sim: RocketCarSim, level_name: str, difficulty: float = 0.0) -> None:
        from .levels import LevelState
        self.sim = sim
        self.level_name = level_name
        self.config = sim.config
        self.difficulty = float(difficulty)
        self.spec = LEVEL_SPECS.get(level_name)
        self.reward_weights = self.spec.default_weights() if self.spec is not None else {}
        self.state = LevelState(sim.num_cars)
        self.vision_holes: np.ndarray | None = None
        self.proc_waypoints: np.ndarray | None = None
        self.tick_rew = np.zeros(sim.num_cars, dtype=np.float32)
        self.cum_rew = np.zeros(sim.num_cars, dtype=np.float32)
        self.tick_terms: dict[str, np.ndarray] = {}
        self.cum_terms: dict[str, np.ndarray] = {}
        self.freeze_delay_ticks = int(round(3.0 * float(self.config.policy_hz)))
        self.post_hit_ticks = np.full(sim.num_cars, -1, dtype=np.int32)
        self.frozen = np.zeros(sim.num_cars, dtype=np.bool_)
        self.frozen_pos = np.zeros((sim.num_cars, 3), dtype=np.float32)
        self.frozen_quat = np.zeros((sim.num_cars, 4), dtype=np.float32)
        self.reset_all()

    def reset_all(self) -> None:
        n = self.sim.num_cars
        mask = np.ones(n, dtype=np.bool_)
        self.state.reset_mask(mask, self.sim.pos, self.sim.car_goals[0])
        self.state.prev_dist[:] = np.linalg.norm(self.sim.car_goals - self.sim.pos, axis=1).astype(np.float32)
        self.state.prev_vert_err[:] = np.abs(self.sim.car_goals[:, 1] - self.sim.pos[:, 1]).astype(np.float32)
        self.state.prev_h_cap[:] = np.maximum(10.0, self.state.prev_dist)
        self.tick_rew.fill(0.0)
        self.cum_rew.fill(0.0)
        self.tick_terms.clear()
        self.cum_terms.clear()
        self.post_hit_ticks.fill(-1)
        self.frozen.fill(False)

    def unfreeze_all(self) -> None:
        """Wake up all frozen cars when the user moves the pole to a new target."""
        self.post_hit_ticks.fill(-1)
        self.frozen.fill(False)
        self.state.prev_dist[:] = np.linalg.norm(self.sim.car_goals - self.sim.pos, axis=1).astype(np.float32)
        self.state.prev_vert_err[:] = np.abs(self.sim.car_goals[:, 1] - self.sim.pos[:, 1]).astype(np.float32)

    def reset_car(self, ci: int) -> None:
        m = np.zeros(self.sim.num_cars, dtype=np.bool_)
        m[ci] = True
        self.state.reset_mask(m, self.sim.pos, self.sim.car_goals[ci])
        self.state.prev_dist[ci] = float(np.linalg.norm(self.sim.car_goals[ci] - self.sim.pos[ci]))
        self.state.prev_vert_err[ci] = abs(float(self.sim.car_goals[ci, 1] - self.sim.pos[ci, 1]))
        self.state.prev_h_cap[ci] = max(10.0, float(self.state.prev_dist[ci]))
        self.tick_rew[ci] = 0.0
        self.cum_rew[ci] = 0.0
        self.post_hit_ticks[ci] = -1
        self.frozen[ci] = False
        for arr in self.tick_terms.values():
            arr[ci] = 0.0
        for arr in self.cum_terms.values():
            arr[ci] = 0.0

    def step_eval(self, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, actions) -> None:
        active = ~self.frozen
        if self.spec is None:
            self.tick_rew[:] = np.where(active, self.sim.rew, 0.0)
            self.cum_rew += self.tick_rew
            return
        try:
            self.state.sim_time += np.where(active, np.float32(1.0 / float(self.config.policy_hz)), np.float32(0.0))
            fell = (self.sim.pos[:, 1] < -8.0) | (~np.all(np.isfinite(self.sim.pos), axis=1))
            rew, terms, succ, _fail = self.spec.compute_reward_and_success(
                self, pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, fell, actions
            )
            rew = np.nan_to_num(rew, nan=0.0, posinf=50.0, neginf=-50.0).astype(np.float32)
            # Detect target hit (level success OR within goal_radius of the target pole)
            dists = np.linalg.norm(self.sim.car_goals - self.sim.pos, axis=1)
            hit_now = (succ | (dists <= float(self.config.goal_radius))) & (self.post_hit_ticks < 0)
            self.post_hit_ticks[hit_now] = 0
            counting = (self.post_hit_ticks >= 0) & (~self.frozen)
            self.post_hit_ticks[counting] += 1
            newly_frozen = (self.post_hit_ticks >= self.freeze_delay_ticks) & (~self.frozen)
            if np.any(newly_frozen):
                self.frozen[newly_frozen] = True
                self.frozen_pos[newly_frozen] = self.sim.pos[newly_frozen]
                self.frozen_quat[newly_frozen] = self.sim.quat[newly_frozen]

            active = ~self.frozen
            self.tick_rew[:] = np.where(active, rew, 0.0)
            self.cum_rew += self.tick_rew
            for k, arr in terms.items():
                a = np.nan_to_num(arr, nan=0.0, posinf=50.0, neginf=-50.0).astype(np.float32)
                a_act = np.where(active, a, 0.0).astype(np.float32)
                self.tick_terms[k] = a_act
                if k not in self.cum_terms:
                    self.cum_terms[k] = np.zeros(self.sim.num_cars, dtype=np.float32)
                self.cum_terms[k] += a_act

            # Enforce freeze on physics state for all frozen cars
            if np.any(self.frozen):
                f = self.frozen
                self.sim.pos[f] = self.frozen_pos[f]
                self.sim.quat[f] = self.frozen_quat[f]
                self.sim.vel[f] = 0.0
                self.sim.angvel[f] = 0.0
                self.sim.thruster_level[f] = 0.0
                self.sim.suction_strength[f] = 0.0
        except Exception:
            self.tick_rew[:] = np.where(active, self.sim.rew, 0.0)
            self.cum_rew += self.tick_rew


def _pack_state(
    sim: RocketCarSim,
    show_n: int,
    mode_tag: str = "sim",
    display_goal: list[float] | None = None,
    selected_car: int = 0,
    rew_tracker: _LiveRewardTracker | None = None,
) -> dict[str, Any]:
    n = min(show_n, sim.num_cars)
    sel = max(0, min(selected_car, n - 1))
    sel_terms: dict[str, float] = {}
    sel_cum_terms: dict[str, float] = {}
    if rew_tracker is not None:
        sel_rew = float(rew_tracker.tick_rew[sel])
        sel_cum = float(rew_tracker.cum_rew[sel])
        cars_rew = np.round(rew_tracker.tick_rew[:n], 3).tolist()
        cars_cum_rew = np.round(rew_tracker.cum_rew[:n], 1).tolist()
        for k, arr in rew_tracker.tick_terms.items():
            sel_terms[k] = round(float(arr[sel]), 4)
        for k, arr in rew_tracker.cum_terms.items():
            sel_cum_terms[k] = round(float(arr[sel]), 2)
    else:
        sel_rew = float(sim.rew[sel])
        sel_cum = sel_rew
        cars_rew = np.round(sim.rew[:n], 3).tolist()
        cars_cum_rew = cars_rew
    return {
        "type": "state",
        "source": mode_tag,
        "num_cars": n,
        "selected_car": sel,
        "pos": sim.pos[sel].tolist(),
        "quat": sim.quat[sel].tolist(),
        "vel": sim.vel[sel].tolist(),
        "angvel": sim.angvel[sel].tolist(),
        "wheel_spin": sim.wheel_spin[sel].tolist(),
        "wheel_steer": sim.wheel_steer[sel].tolist(),
        "wheel_contact": sim.wheel_contact[sel].tolist(),
        "hull_collision": sim.hull_collision[sel].tolist(),
        "thruster_level": sim.thruster_level[sel].tolist(),
        "suction_strength": float(sim.suction_strength[sel]),
        "suction_normal": sim.suction_normal[sel].tolist(),
        "rays": sim.obs[sel, 27:43].tolist(),
        "lidar": [round(float(x), 2) for x in sim.lidar[sel]],
        "peri_lidar": [round(float(x), 2) for x in sim.peri_lidar[sel]],
        "action": sim.prev_action[sel].tolist(),
        "goal": display_goal if display_goal is not None else sim.car_goals[sel].tolist(),
        "reward": sel_rew,
        "cum_reward": sel_cum,
        "terms": sel_terms,
        "cum_terms": sel_cum_terms,
        "speed": float(np.linalg.norm(sim.vel[sel])),
        "cars_pos": np.round(sim.pos[:n], 3).reshape(-1).tolist(),
        "cars_quat": np.round(sim.quat[:n], 4).reshape(-1).tolist(),
        "cars_wspin": np.round(sim.wheel_spin[:n], 2).reshape(-1).tolist(),
        "cars_wsteer": np.round(sim.wheel_steer[:n], 3).reshape(-1).tolist(),
        "cars_wc": sim.wheel_contact[:n].astype(np.uint8).reshape(-1).tolist(),
        "cars_thr": np.round(sim.thruster_level[:n], 2).reshape(-1).tolist(),
        "cars_suc": np.round(sim.suction_strength[:n], 2).tolist(),
        "cars_snorm": np.round(sim.suction_normal[:n], 2).reshape(-1).tolist(),
        "cars_rew": cars_rew,
        "cars_cum_rew": cars_cum_rew,
    }


def _make_init_packet(
    sim: RocketCarSim,
    mode: str,
    level_name: str,
    show_n: int,
    bounds: list[float],
    checkpoint_path: str = "",
) -> dict[str, Any]:
    waypoints: list[dict[str, Any]] = []
    if level_name == "level10_gauntlet":
        from .levels import _get_gauntlet_course
        for i, wp in enumerate(_get_gauntlet_course().waypoints):
            waypoints.append({"idx": i, "pos": list(wp.pos), "kind": wp.kind, "radius": wp.radius, "module": wp.module})
    return {
        "type": "init",
        "mode": mode,
        "level": level_name,
        "checkpoint": checkpoint_path,
        "num_cars": show_n,
        "world": serialize_world(sim),
        "waypoints": waypoints,
        "obs_ray_dirs": sim.config.obs_ray_dirs.tolist(),
        "obs_ray_max_dist": float(sim.config.obs_ray_max_dist),
        "thruster_pos": sim.config.thruster_pos.tolist(),
        "thruster_dir": sim.config.thruster_dir.tolist(),
        "wheel_mounts": sim.config.wheel_mounts.tolist(),
        "bounds": bounds,
        "catalog": _build_catalog(),
    }


def _pack_swarm(env: Any, max_cars: int = 128) -> dict[str, Any]:
    sim = env.sim
    n = min(max_cars, sim.num_cars)
    pos = sim.pos[:n]
    qx = sim.quat[:n, 1]
    qz = sim.quat[:n, 3]
    up_y = 1.0 - 2.0 * (qx * qx + qz * qz)
    return {
        "type": "train_swarm",
        "n": n,
        "x": np.round(pos[:, 0], 2).tolist(),
        "y": np.round(pos[:, 1], 2).tolist(),
        "z": np.round(pos[:, 2], 2).tolist(),
        "up_y": np.round(up_y, 2).tolist(),
        "suc": np.round(sim.suction_strength[:n], 2).tolist(),
        "hit": sim.hull_collision[:n, 6].astype(np.uint8).tolist(),
        "wp": env.state.wp_idx[:n].tolist(),
        "below_pct": round(100.0 * float(np.mean(sim.pos[:, 1] < -0.15)), 1),
        "mean_up_y": round(float(np.mean(1.0 - 2.0 * (sim.quat[:, 1] ** 2 + sim.quat[:, 3] ** 2))), 3),
        "mean_spd": round(float(np.mean(np.linalg.norm(sim.vel, axis=1))), 2),
        "mean_z": round(float(np.mean(sim.pos[:, 2])), 1),
    }


async def run_server(
    host: str,
    port: int,
    arena: str,
    level: str | None = None,
    checkpoint: str | None = None,
    num_cars: int | None = None,
) -> None:
    try:
        import websockets
    except ImportError as exc:
        raise SystemExit("Install websockets first: `uv add websockets`") from exc

    init_model = None
    init_obs_norm = None
    init_level = level
    init_ckpt_path = ""
    if checkpoint == "auto" or (checkpoint is None and level is None):
        auto_ckpt = _find_latest_checkpoint(level)
        if auto_ckpt:
            checkpoint = auto_ckpt
    if checkpoint:
        ckpt_path = Path(checkpoint)
        init_ckpt_path = str(ckpt_path)
        init_model, init_obs_norm, ckpt_cfg, _ = load_checkpoint(ckpt_path, torch.device("cpu"))
        init_model.eval()
        if init_level is None:
            init_level = ckpt_cfg.level
        print(f"Loaded policy checkpoint: {ckpt_path} (level={init_level})")

    default_sim_cars = max(1, int(num_cars)) if num_cars is not None else (50 if init_model is not None else 1)
    loop = asyncio.get_running_loop()
    rng = np.random.default_rng()

    # Connected WebSocket client queues (shared broadcast hub!)
    clients: dict[Any, asyncio.Queue[str]] = {}

    def broadcast_threadsafe(payload: dict[str, Any]) -> None:
        if not clients:
            return
        txt = json.dumps(payload)

        def _fanout() -> None:
            for q in list(clients.values()):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(txt)
                except asyncio.QueueFull:
                    pass

        loop.call_soon_threadsafe(_fanout)

    def send_one(q: asyncio.Queue[str], payload: dict[str, Any]) -> None:
        txt = json.dumps(payload)
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(txt)
        except asyncio.QueueFull:
            pass

    # SINGLETON shared session state (zero concurrent Numba calls!)
    state: dict[str, Any] = {
        "active_mode": "ai" if init_model is not None else "manual",  # ai | manual | train | transition
        "level": init_level or ("level10_gauntlet" if arena == "standard" else "level1_drive"),
        "checkpoint": init_ckpt_path,
        "model": init_model,
        "obs_norm": init_obs_norm,
        "sim_cars": default_sim_cars,
        "preview_mode": "fast",  # watch | fast | max
        "train_state": "idle",   # idle | training | paused | done | error
        "train_thread": None,
        "stop_event": None,
        "pause_event": None,
        "save_event": None,
        "live_weights": {},
        "train_history": [],
        "train_run_dir": "",
        "last_train_status": {"type": "train_status", "state": "idle", "history": []},
        "last_init_pkt": None,
        "manual_pole_active": False,
        "manual_pole_pos": None,
        "manual_target_wi": 0,
        "sim": None,
        "action": None,
        "bounds": [-35, 35, -2, 20, -35, 35],
        "gauntlet_wps": None,
        "gauntlet_idx": None,
        "proc_wps": None,
        "proc_wp_idx": 0,
        "proc_wp_cooldown": 0,
        "stuck_ticks": None,
        "h_state": None,
        "selected_car": 0,
        "rew_tracker": None,
        "sim_dt": 1.0 / 30.0,
    }

    def _assign_manual_pole(px: float, py: float, pz: float) -> None:
        sim = state["sim"]
        if sim is None:
            return
        pole = np.array([px, py, pz], dtype=np.float32)
        state["manual_pole_active"] = True
        state["manual_pole_pos"] = pole
        gwps = state["gauntlet_wps"]
        if gwps is not None:
            # Find waypoint closest in Z to the clicked pole
            target_wi = min(range(len(gwps)), key=lambda k: abs(gwps[k].pos[2] - pz))
            state["manual_target_wi"] = target_wi
            gidx = state["gauntlet_idx"]
            for i in range(sim.num_cars):
                cz = float(sim.pos[i, 2])
                # Find closest waypoint to car's current Z
                cur_wi = min(range(len(gwps)), key=lambda k: abs(gwps[k].pos[2] - cz))
                if cur_wi == target_wi or abs(cz - pz) < 10.0:
                    gidx[i] = target_wi
                    sim.car_goals[i, :] = pole
                else:
                    # Step one waypoint toward target_wi so the car routes cleanly through holes/walls
                    nxt = cur_wi + (1 if target_wi > cur_wi else -1)
                    gidx[i] = nxt
                    sim.car_goals[i, :] = np.array(gwps[nxt].pos, dtype=np.float32)
        else:
            sim.car_goals[:, :] = pole[None, :]
        sim.sync_pole_obs()
        if state.get("rew_tracker") is not None:
            state["rew_tracker"].unfreeze_all()

    def setup_sim(
        lvl: str,
        n_cars: int,
        model_obj: Any,
        obs_norm_obj: Any,
        broadcast_init: bool = True,
        checkpoint_path: str = "",
    ) -> None:
        with _NUMBA_LOCK:
            if lvl in LEVEL_SPECS:
                world, cfg = LEVEL_SPECS[lvl].build_world(0.0)
                cfg.max_episode_steps = 999999
            else:
                world = WorldGeometry.flat_platform() if arena == "flat" else WorldGeometry.standard_arena()
                cfg = SimConfig(max_episode_steps=999999)
            sim = RocketCarSim(num_cars=n_cars, world=world, config=cfg, seed=int(rng.integers(0, 1_000_000)), auto_reset=False)
            bounds = _compute_world_bounds(world)
            gauntlet_wps = None
            gauntlet_idx = np.zeros(n_cars, dtype=np.int32)
            proc_wps = None
            if lvl == "level10_gauntlet":
                from .levels import _get_gauntlet_course
                gauntlet_wps = _get_gauntlet_course().waypoints
                wp0 = np.array(gauntlet_wps[0].pos, dtype=np.float32)
                sim.car_goals[:, :] = wp0[None, :]
                sim.sync_pole_obs()
            elif lvl == "level12_proc_arena":
                from .levels import _get_proc_arena_islands, sample_proc_arena_target
                islands = _get_proc_arena_islands(world)
                pt, _ = sample_proc_arena_target(islands, sim.pos[0], rng, suction_spots=None)
                sim.car_goals[:, :] = pt[None, :]
                sim.sync_pole_obs()
            init_pkt = _make_init_packet(sim, "ai" if model_obj is not None else "manual", lvl, n_cars, bounds, checkpoint_path=checkpoint_path)
        state["level"] = lvl
        state["checkpoint"] = checkpoint_path
        state["sim_cars"] = n_cars
        state["model"] = model_obj
        state["obs_norm"] = obs_norm_obj
        state["sim"] = sim
        state["action"] = np.zeros((n_cars, ACT_DIM), dtype=np.float32)
        state["bounds"] = bounds
        state["gauntlet_wps"] = gauntlet_wps
        state["gauntlet_idx"] = gauntlet_idx
        state["proc_wps"] = proc_wps
        state["proc_wp_idx"] = 0
        state["proc_wp_cooldown"] = 0
        state["stuck_ticks"] = np.zeros(n_cars, dtype=np.int32)
        state["h_state"] = model_obj.init_hidden(n_cars, torch.device("cpu")) if model_obj is not None else None
        state["selected_car"] = 0
        state["rew_tracker"] = _LiveRewardTracker(sim, lvl, difficulty=0.0)
        state["manual_pole_active"] = False
        state["manual_pole_pos"] = None
        state["sim_dt"] = 1.0 / cfg.policy_hz
        state["last_init_pkt"] = init_pkt
        state["active_mode"] = "ai" if model_obj is not None else "manual"
        if broadcast_init:
            broadcast_threadsafe(init_pkt)

    def reset_all_cars() -> None:
        if state["active_mode"] not in ("ai", "manual") or state["sim"] is None:
            return
        with _NUMBA_LOCK:
            sim = state["sim"]
            state["manual_pole_active"] = False
            state["manual_pole_pos"] = None
            if state["level"] == "level11_vision_holes":
                from .levels import randomize_vision_holes
                randomize_vision_holes(sim.world, sim._geom, rng, 0.0)
                init_pkt = _make_init_packet(sim, state["active_mode"], state["level"], sim.num_cars, state["bounds"])
                state["last_init_pkt"] = init_pkt
                broadcast_threadsafe(init_pkt)
            elif state["level"] in ("level13_suction_lab", "level14_vertical_nav", "level15_omni_proc"):
                from .levels import randomize_omni_proc, randomize_suction_lab, randomize_vertical_nav
                if state["level"] == "level13_suction_lab":
                    randomize_suction_lab(sim.world, sim._geom, rng, 0.0)
                elif state["level"] == "level14_vertical_nav":
                    randomize_vertical_nav(sim.world, sim._geom, rng, 0.0)
                else:
                    randomize_omni_proc(sim.world, sim._geom, rng, 0.0)
                init_pkt = _make_init_packet(sim, state["active_mode"], state["level"], sim.num_cars, state["bounds"])
                state["last_init_pkt"] = init_pkt
                broadcast_threadsafe(init_pkt)
            elif state["level"] == "level12_proc_arena":
                from .levels import _get_proc_arena_islands, randomize_proc_arena, sample_proc_arena_target
                randomize_proc_arena(sim.world, sim._geom, rng, 0.0)
                islands = _get_proc_arena_islands(sim.world)
                pt, _ = sample_proc_arena_target(islands, sim.pos[0], rng, suction_spots=None)
                sim.car_goals[:, :] = pt[None, :]
                state["proc_wp_cooldown"] = 0
                init_pkt = _make_init_packet(sim, state["active_mode"], state["level"], sim.num_cars, state["bounds"])
                state["last_init_pkt"] = init_pkt
                broadcast_threadsafe(init_pkt)
            sim.reset(seed=int(rng.integers(0, 1_000_000)))
            if state["h_state"] is not None:
                state["h_state"].zero_()
            if state["rew_tracker"] is not None:
                state["rew_tracker"].reset_all()
            if state["stuck_ticks"] is not None:
                state["stuck_ticks"].fill(0)
            gwps = state["gauntlet_wps"]
            if gwps is not None:
                state["gauntlet_idx"].fill(0)
                sim.car_goals[:, :] = np.array(gwps[0].pos, dtype=np.float32)[None, :]
                sim.sync_pole_obs()

    def stop_training_sync() -> None:
        prev_mode = state["active_mode"]
        state["active_mode"] = "transition"
        ev = state.get("stop_event")
        if ev is not None:
            ev.set()
        pv = state.get("pause_event")
        if pv is not None:
            pv.clear()
        th = state.get("train_thread")
        if th is not None and th.is_alive():
            th.join(timeout=15.0)
        state["train_thread"] = None
        if prev_mode in ("ai", "manual"):
            state["active_mode"] = prev_mode

    def publish_train_status(pkt: dict[str, Any]) -> None:
        state["last_train_status"] = pkt
        broadcast_threadsafe(pkt)

    def start_training(cfg_msg: dict[str, Any]) -> None:
        # Stop sim loop cleanly and wait for any in-flight Numba call BEFORE starting training thread!
        state["active_mode"] = "transition"
        stop_training_sync()
        with _NUMBA_LOCK:
            pass  # barrier: ensures any previous sim.step() has fully exited

        lvl = str(cfg_msg.get("level", state["level"]))
        if lvl not in LEVEL_SPECS:
            lvl = "level10_gauntlet"
        t_cars = max(64, min(2048, int(cfg_msg.get("num_cars", 512))))
        rollout_steps = max(16, min(256, int(cfg_msg.get("rollout_steps", 64))))
        total_steps = max(65536, int(cfg_msg.get("total_steps", 5_242_880)))
        lr = float(cfg_msg.get("lr", 3e-4))
        gamma = float(cfg_msg.get("gamma", 0.99))
        gae_lambda = float(cfg_msg.get("gae_lambda", 0.95))
        clip_eps = float(cfg_msg.get("clip_eps", 0.2))
        ent_coef = float(cfg_msg.get("ent_coef", 0.005))
        vf_coef = float(cfg_msg.get("vf_coef", 0.5))
        epochs = max(1, min(12, int(cfg_msg.get("epochs", 4))))
        minibatch_size = max(256, min(16384, int(cfg_msg.get("minibatch_size", 2048))))
        target_kl = float(cfg_msg.get("target_kl", 0.03))
        hidden_dim = max(64, min(512, int(cfg_msg.get("hidden_dim", 256))))
        device = str(cfg_msg.get("device", "mps"))
        if device not in ("mps", "cpu", "auto"):
            device = "mps"
        curriculum = bool(cfg_msg.get("curriculum", False))
        recovery_spawns = bool(cfg_msg.get("recovery_spawns", lvl == "level10_gauntlet"))
        seed = int(cfg_msg.get("seed", int(rng.integers(0, 9999))))
        preview_mode = str(cfg_msg.get("preview_mode", state["preview_mode"]))
        if preview_mode not in ("watch", "fast", "max"):
            preview_mode = "fast"
        state["preview_mode"] = preview_mode

        raw_weights = cfg_msg.get("reward_weights") or {}
        live_weights = {k: float(v) for k, v in raw_weights.items() if k in LEVEL_SPECS[lvl].weight_bounds}
        state["live_weights"] = live_weights
        state["train_history"] = []
        state["train_state"] = "training"
        state["active_mode"] = "train"
        state["level"] = lvl

        stamp = time.strftime("%H%M%S")
        run_dir = Path("runs") / f"ui_{lvl}_{stamp}"
        state["train_run_dir"] = str(run_dir)

        stop_ev = threading.Event()
        pause_ev = threading.Event()
        save_ev = threading.Event()
        state["stop_event"] = stop_ev
        state["pause_event"] = pause_ev
        state["save_event"] = save_ev

        # Preview world init packet computed under lock BEFORE spawning worker thread
        with _NUMBA_LOCK:
            world_preview, cfg_preview = LEVEL_SPECS[lvl].build_world(0.0)
            tmp_sim = RocketCarSim(num_cars=50, world=world_preview, config=cfg_preview, seed=seed, auto_reset=False)
            bounds = _compute_world_bounds(world_preview)
            init_pkt = _make_init_packet(tmp_sim, "ai", lvl, 50, bounds)
        state["bounds"] = bounds
        state["last_init_pkt"] = init_pkt
        broadcast_threadsafe(init_pkt)

        num_updates = max(1, total_steps // (t_cars * rollout_steps))
        publish_train_status(
            {
                "type": "train_status",
                "state": "training",
                "level": lvl,
                "run_dir": str(run_dir),
                "update": 0,
                "num_updates": num_updates,
                "steps": 0,
                "target_steps": total_steps,
                "sps": 0,
                "mean_return": 0,
                "eval_sr": 0,
                "train_sr": 0,
                "best_eval_sr": 0,
                "difficulty": 0,
                "t_sim_s": 0,
                "t_inf_s": 0,
                "t_upd_s": 0,
                "wp_funnel": [],
                "history": [],
                "reward_terms": {},
                "catalog": _build_catalog(),
            }
        )

        last_frame_ts = [0.0]

        def on_step(env: Any, upd: int, num_upd: int, t_i: int, t_max: int) -> None:
            pm = state["preview_mode"]
            now = time.perf_counter()
            if pm == "max":
                if t_i != t_max - 1:
                    return
            elif pm == "fast":
                if t_i % 4 != 0 or now - last_frame_ts[0] < 0.05:
                    return
            else:  # watch
                if now - last_frame_ts[0] < 0.045:
                    return
                time.sleep(0.012)
            last_frame_ts[0] = now
            broadcast_threadsafe(_pack_swarm(env, max_cars=128))

        def on_update(info: dict[str, Any]) -> None:
            state["train_history"].append(info)
            if len(state["train_history"]) > 250:
                state["train_history"] = state["train_history"][-250:]
            publish_train_status(
                {
                    "type": "train_status",
                    "state": "paused" if pause_ev.is_set() else "training",
                    "level": lvl,
                    "run_dir": str(run_dir),
                    "update": info["update"],
                    "num_updates": info["num_updates"],
                    "steps": info["steps"],
                    "target_steps": info["target_steps"],
                    "sps": info["sps"],
                    "mean_return": info["mean_return"],
                    "eval_sr": info["eval_sr"],
                    "train_sr": info["train_sr"],
                    "best_eval_sr": info["best_eval_sr"],
                    "difficulty": info["difficulty"],
                    "kl": info["kl"],
                    "entropy": info["entropy"],
                    "pg_loss": info["pg_loss"],
                    "vf_loss": info["vf_loss"],
                    "t_sim_s": info.get("t_sim_s", 0),
                    "t_inf_s": info.get("t_inf_s", 0),
                    "t_upd_s": info.get("t_upd_s", 0),
                    "wp_funnel": info.get("wp_funnel", []),
                    "reward_terms": info["reward_terms"],
                    "history": state["train_history"],
                }
            )

        def worker() -> None:
            try:
                ppo_cfg = PPOConfig(
                    level=lvl,
                    seed=seed,
                    num_cars=t_cars,
                    rollout_steps=rollout_steps,
                    total_steps=total_steps,
                    lr=lr,
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                    clip_eps=clip_eps,
                    ent_coef=ent_coef,
                    vf_coef=vf_coef,
                    epochs=epochs,
                    minibatch_size=minibatch_size,
                    target_kl=target_kl,
                    hidden_dim=hidden_dim,
                    device=device,
                    curriculum=curriculum,
                    eval_interval=max(4, min(10, num_updates // 6 or 4)),
                    replay_interval=999999,
                )
                # Hold _NUMBA_LOCK for the entire training worker so no other thread can touch Numba!
                with _NUMBA_LOCK:
                    summary = train_ppo(
                        ppo_cfg,
                        run_dir=run_dir,
                        reward_weights=dict(live_weights),
                        verbose=True,
                        record_replays=False,
                        stop_event=stop_ev,
                        pause_event=pause_ev,
                        save_event=save_ev,
                        on_step=on_step,
                        on_update=on_update,
                        live_weights=live_weights,
                        recovery_spawns=recovery_spawns,
                    )
                fin_path = run_dir / "final.pt"
                best_path = run_dir / "best.pt"
                load_p = best_path if best_path.exists() and summary.get("best_eval_sr", 0) > 0 else fin_path
                if load_p.exists() and not stop_ev.is_set():
                    m, on, _, _ = load_checkpoint(load_p, torch.device("cpu"))
                    m.eval()
                    setup_sim(lvl, 50, m, on, broadcast_init=True)
                elif state["sim"] is not None:
                    state["active_mode"] = "ai" if state["model"] is not None else "manual"
                state["train_state"] = "done" if not stop_ev.is_set() else "idle"
                publish_train_status(
                    {
                        "type": "train_status",
                        "state": state["train_state"],
                        "level": lvl,
                        "run_dir": str(run_dir),
                        "best_eval_sr": summary.get("best_eval_sr", 0.0),
                        "history": state["train_history"],
                        "catalog": _build_catalog(),
                    }
                )
            except Exception as exc:
                state["train_state"] = "error"
                if state["sim"] is not None:
                    state["active_mode"] = "ai" if state["model"] is not None else "manual"
                publish_train_status(
                    {
                        "type": "train_status",
                        "state": "error",
                        "level": lvl,
                        "error": str(exc),
                        "history": state["train_history"],
                        "catalog": _build_catalog(),
                    }
                )

        th = threading.Thread(target=worker, daemon=True)
        state["train_thread"] = th
        th.start()

    # Initialize the single shared 50-car simulation immediately
    setup_sim(state["level"], default_sim_cars, init_model, init_obs_norm, broadcast_init=False, checkpoint_path=init_ckpt_path)

    # Single shared background simulation loop (offloads CPU work to thread so WS event loop never stalls!)
    def _step_and_pack() -> dict[str, Any] | None:
        if state["active_mode"] not in ("ai", "manual") or state["sim"] is None or not clients:
            return None
        sim = state["sim"]
        act_arr = state["action"]
        m = state["model"]
        on = state["obs_norm"]
        with _NUMBA_LOCK:
            if state["active_mode"] not in ("ai", "manual") or state["sim"] is not sim:
                return None
            if m is not None and on is not None:
                with torch.no_grad():
                    norm_o = on.normalize(sim.obs)
                    l_t = torch.from_numpy(sim.lidar) if m.use_vision else None
                    p_t = torch.from_numpy(sim.peri_lidar) if m.use_peri else None
                    act_t, _, _, h_next = m.act(
                        torch.from_numpy(norm_o), l_t, deterministic=True, peri=p_t,
                        h_state=state.get("h_state"), return_h=True,
                    )
                    state["h_state"] = h_next
                    act_arr[:, :] = act_t.numpy()
            pre_pos = sim.pos.copy()
            pre_vel = sim.vel.copy()
            pre_quat = sim.quat.copy()
            pre_ang = sim.angvel.copy()
            pre_wc = sim.wheel_contact.copy()
            pre_suc = sim.suction_strength.copy()
            sim.step(act_arr)
            rt = state.get("rew_tracker")
            if rt is not None:
                rt.step_eval(pre_pos, pre_vel, pre_quat, pre_ang, pre_wc, pre_suc, act_arr)
            gwps = state["gauntlet_wps"]
            changed = False
            if gwps is not None:
                max_wi = len(gwps) - 1
                gidx = state["gauntlet_idx"]
                m_active = bool(state["manual_pole_active"])
                m_pole = state["manual_pole_pos"]
                t_wi = int(state["manual_target_wi"]) if m_active else max_wi
                for i in range(sim.num_cars):
                    wi = int(gidx[i])
                    if wi != t_wi:
                        wp = gwps[wi]
                        dx = float(sim.pos[i, 0]) - wp.pos[0]
                        dy = float(sim.pos[i, 1]) - wp.pos[1]
                        dz = float(sim.pos[i, 2]) - wp.pos[2]
                        if dx * dx + dy * dy + dz * dz <= wp.radius * wp.radius:
                            wi = wi + (1 if t_wi > wi else -1)
                            gidx[i] = wi
                            if m_active and wi == t_wi and m_pole is not None:
                                sim.car_goals[i, :] = m_pole
                            else:
                                sim.car_goals[i, :] = np.array(gwps[wi].pos, dtype=np.float32)
                            changed = True
                    elif m_active and m_pole is not None:
                        if float(np.sum((sim.car_goals[i] - m_pole) ** 2)) > 1e-4:
                            sim.car_goals[i, :] = m_pole
                            changed = True

            # Shared visible target pole in live 3D Playground for level12_proc_arena
            # (training still uses 1,024 independent per-car targets; in 3D live view all 50 cars race to the visible blue pole!)
            if state["level"] == "level12_proc_arena" and not state["manual_pole_active"]:
                state["proc_wp_cooldown"] = int(state.get("proc_wp_cooldown", 0)) + 1
                cur_goal = sim.car_goals[0]
                dists_sq = np.sum((sim.pos - cur_goal[None, :]) ** 2, axis=1)
                n_hit = int(np.sum(dists_sq <= 3.8 * 3.8))
                # Relocate once a wave of cars reaches the pole (or after 10s) so you see all 50 cars swarm & pivot together!
                if (n_hit >= min(5, sim.num_cars) and state["proc_wp_cooldown"] >= 45) or state["proc_wp_cooldown"] >= 300:
                    from .levels import _get_proc_arena_islands, sample_proc_arena_target
                    islands = _get_proc_arena_islands(sim.world)
                    pt, _ = sample_proc_arena_target(islands, cur_goal, rng, suction_spots=None)
                    sim.car_goals[:, :] = pt[None, :]
                    state["proc_wp_cooldown"] = 0
                    changed = True

            # Watchdog in live AI mode: respawn cars that fall deep into the void or stay wedged >5s
            if state["active_mode"] == "ai" and state["stuck_ticks"] is not None:
                st = state["stuck_ticks"]
                spd = np.linalg.norm(sim.vel, axis=1)
                d_goal = np.linalg.norm(sim.pos - sim.car_goals, axis=1)
                wedged = (spd < 0.85) & (sim.hull_collision[:, 6] > 0.5) & (d_goal > 4.0)
                st[wedged] += 1
                st[~wedged] = 0
                respawn_mask = (sim.pos[:, 1] < -6.5) | (st >= 150)
                if state.get("rew_tracker") is not None:
                    respawn_mask = respawn_mask & (~state["rew_tracker"].frozen)
                if np.any(respawn_mask):
                    idxs = np.nonzero(respawn_mask)[0]
                    for ci in idxs:
                        ci_i = int(ci)
                        st[ci_i] = 0
                        sim.pos[ci_i, 0] = float(rng.uniform(-2.0, 2.0))
                        sim.pos[ci_i, 1] = 0.72
                        sim.pos[ci_i, 2] = float(rng.uniform(-2.0, 2.0))
                        sim.vel[ci_i, :] = 0.0
                        sim.angvel[ci_i, :] = 0.0
                        sim.quat[ci_i, :] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                        sim.suction_strength[ci_i] = 0.0
                        if state.get("h_state") is not None:
                            state["h_state"][ci_i].zero_()
                        if state.get("rew_tracker") is not None:
                            state["rew_tracker"].reset_car(ci_i)
                        if gwps is not None:
                            state["gauntlet_idx"][ci_i] = 0
                            sim.car_goals[ci_i, :] = np.array(gwps[0].pos, dtype=np.float32)
                    changed = True

            if changed:
                sim.sync_pole_obs()
            disp_goal = (
                state["manual_pole_pos"].tolist()
                if (state["manual_pole_active"] and state["manual_pole_pos"] is not None)
                else None
            )
            return _pack_state(
                sim,
                sim.num_cars,
                mode_tag=state["active_mode"],
                display_goal=disp_goal,
                selected_car=int(state.get("selected_car", 0)),
                rew_tracker=state.get("rew_tracker"),
            )

    async def sim_loop() -> None:
        while True:
            t0 = time.perf_counter()
            try:
                if state["active_mode"] in ("ai", "manual") and state["sim"] is not None and clients:
                    pkt = await asyncio.to_thread(_step_and_pack)
                    if pkt is not None:
                        broadcast_threadsafe(pkt)
                    sleep_s = state["sim_dt"] - (time.perf_counter() - t0)
                    await asyncio.sleep(max(0.005, sleep_s))
                else:
                    await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[live_server] sim_loop recovered from error: {exc}")
                await asyncio.sleep(0.1)

    async def handler(ws: Any) -> None:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=4)
        clients[ws] = q
        # Send current shared init + train status immediately (never spawns a duplicate sim!)
        if state["last_init_pkt"] is not None:
            send_one(q, state["last_init_pkt"])
        send_one(q, {**state["last_train_status"], "catalog": _build_catalog()})

        async def sender() -> None:
            while True:
                txt = await q.get()
                await ws.send(txt)

        async def receiver() -> None:
            async for msg in ws:
                data = json.loads(msg)
                mtype = data.get("type")
                if mtype in ("action", "control"):
                    if state["active_mode"] == "manual" and state["action"] is not None:
                        arr = data.get("action", [])
                        if len(arr) == ACT_DIM:
                            state["action"][:, :] = np.clip(np.array(arr, dtype=np.float32), -1.0, 1.0)[None, :]
                    if data.get("reset"):
                        reset_all_cars()
                    if data.get("ceiling_test") and state["active_mode"] in ("ai", "manual"):
                        with _NUMBA_LOCK:
                            sim = state["sim"]
                            sim.reset()
                            sim.pos[:, :] = np.array([0.0, 7.45, 25.0], dtype=np.float32)[None, :]
                            sim.quat[:, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)[None, :]
                elif mtype == "reset":
                    reset_all_cars()
                elif mtype == "select_car":
                    sim = state["sim"]
                    if sim is not None:
                        idx = int(data.get("idx", 0))
                        state["selected_car"] = max(0, min(idx, sim.num_cars - 1))
                elif mtype == "set_pole" and state["active_mode"] in ("ai", "manual") and state["sim"] is not None:
                    pos_arr = data.get("pos", [])
                    if len(pos_arr) == 3:
                        bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi = state["bounds"]
                        px = float(np.clip(pos_arr[0], bx_lo, bx_hi))
                        py = float(np.clip(pos_arr[1], by_lo, by_hi))
                        pz = float(np.clip(pos_arr[2], bz_lo, bz_hi))
                        with _NUMBA_LOCK:
                            _assign_manual_pole(px, py, pz)
                elif mtype == "random_pole" and state["active_mode"] in ("ai", "manual") and state["sim"] is not None:
                    with _NUMBA_LOCK:
                        lvl = state["level"]
                        gwps = state["gauntlet_wps"]
                        if lvl == "level11_vision_holes":
                            from .levels import randomize_vision_holes
                            randomize_vision_holes(state["sim"].world, state["sim"]._geom, rng, 0.0)
                            state["sim"].reset(seed=int(rng.integers(0, 1_000_000)))
                            init_pkt = _make_init_packet(state["sim"], state["active_mode"], lvl, state["sim"].num_cars, state["bounds"])
                            state["last_init_pkt"] = init_pkt
                            broadcast_threadsafe(init_pkt)
                            continue
                        if lvl in ("level13_suction_lab", "level14_vertical_nav", "level15_omni_proc"):
                            from .levels import randomize_omni_proc, randomize_suction_lab, randomize_vertical_nav
                            if lvl == "level13_suction_lab":
                                randomize_suction_lab(state["sim"].world, state["sim"]._geom, rng, 0.0)
                            elif lvl == "level14_vertical_nav":
                                randomize_vertical_nav(state["sim"].world, state["sim"]._geom, rng, 0.0)
                            else:
                                randomize_omni_proc(state["sim"].world, state["sim"]._geom, rng, 0.0)
                            state["manual_pole_active"] = False
                            state["sim"].reset(seed=int(rng.integers(0, 1_000_000)))
                            init_pkt = _make_init_packet(state["sim"], state["active_mode"], lvl, state["sim"].num_cars, state["bounds"])
                            state["last_init_pkt"] = init_pkt
                            broadcast_threadsafe(init_pkt)
                            continue
                        if lvl == "level12_proc_arena":
                            from .levels import _get_proc_arena_islands, randomize_proc_arena, sample_proc_arena_target
                            randomize_proc_arena(state["sim"].world, state["sim"]._geom, rng, 0.0)
                            state["manual_pole_active"] = False
                            state["proc_wp_cooldown"] = 0
                            state["sim"].reset(seed=int(rng.integers(0, 1_000_000)))
                            islands = _get_proc_arena_islands(state["sim"].world)
                            pt, _ = sample_proc_arena_target(islands, state["sim"].pos[0], rng, suction_spots=None)
                            state["sim"].car_goals[:, :] = pt[None, :]
                            state["sim"].sync_pole_obs()
                            init_pkt = _make_init_packet(state["sim"], state["active_mode"], lvl, state["sim"].num_cars, state["bounds"])
                            state["last_init_pkt"] = init_pkt
                            broadcast_threadsafe(init_pkt)
                            continue
                        if lvl == "level10_gauntlet" and gwps is not None:
                            wp = gwps[int(rng.integers(0, len(gwps)))]
                            gx, gy, gz = wp.pos
                        elif lvl == "level9_pole_chase" and rng.random() < 0.60:
                            islands = ((-14.0, 14.0, 5.5, 3.42), (14.0, 14.0, 6.0, 5.92), (0.0, -16.0, 5.5, 8.42))
                            ix, iz, hs, gy = islands[int(rng.integers(0, len(islands)))]
                            gx = float(rng.uniform(ix - hs, ix + hs))
                            gz = float(rng.uniform(iz - hs, iz + hs))
                        else:
                            gx = float(rng.uniform(-22.0, 22.0))
                            gy = 0.72
                            gz = float(rng.uniform(-22.0, 22.0))
                        _assign_manual_pole(gx, gy, gz)
                elif mtype == "start_train":
                    start_training(data)
                elif mtype == "stop_train":
                    stop_training_sync()
                    state["train_state"] = "idle"
                    if state["sim"] is not None:
                        state["active_mode"] = "ai" if state["model"] is not None else "manual"
                    publish_train_status({"type": "train_status", "state": "idle", "level": state["level"], "history": state["train_history"], "catalog": _build_catalog()})
                elif mtype == "pause_train":
                    pv = state.get("pause_event")
                    if pv is not None:
                        pv.set()
                        state["train_state"] = "paused"
                        publish_train_status({**state["last_train_status"], "state": "paused"})
                elif mtype == "resume_train":
                    pv = state.get("pause_event")
                    if pv is not None:
                        pv.clear()
                        state["train_state"] = "training"
                        publish_train_status({**state["last_train_status"], "state": "training"})
                elif mtype == "save_checkpoint":
                    sv = state.get("save_event")
                    if sv is not None:
                        sv.set()
                elif mtype == "set_weights":
                    weights = data.get("weights") or {}
                    for k, v in weights.items():
                        state["live_weights"][k] = float(v)
                elif mtype == "set_preview_mode":
                    pm = str(data.get("preview_mode", "fast"))
                    if pm in ("watch", "fast", "max"):
                        state["preview_mode"] = pm
                elif mtype == "start_sim":
                    stop_training_sync()
                    state["train_state"] = "idle"
                    lvl = str(data.get("level", state["level"]))
                    ckpt = str(data.get("checkpoint") or "")
                    if ckpt == "auto":
                        ckpt = _find_latest_checkpoint(lvl) or ""
                    n_c = max(1, min(100, int(data.get("num_cars", 50))))
                    if ckpt:
                        m, on, ck_cfg, _ = load_checkpoint(Path(ckpt), torch.device("cpu"))
                        m.eval()
                        if not data.get("level"):
                            lvl = ck_cfg.level
                        setup_sim(lvl, n_c, m, on, broadcast_init=True, checkpoint_path=ckpt)
                    else:
                        setup_sim(lvl, n_c, None, None, broadcast_init=True, checkpoint_path="")
                    publish_train_status({"type": "train_status", "state": "idle", "level": lvl, "history": state["train_history"], "catalog": _build_catalog()})
                elif mtype == "list_catalog":
                    send_one(q, {"type": "catalog", "catalog": _build_catalog()})

        send_task = asyncio.create_task(sender())
        recv_task = asyncio.create_task(receiver())
        try:
            await asyncio.gather(send_task, recv_task)
        except Exception:
            pass
        finally:
            clients.pop(ws, None)
            send_task.cancel()
            recv_task.cancel()

    sim_task = asyncio.create_task(sim_loop())
    print(
        f"Shared Live Server listening on ws://{host}:{port} "
        f"(level={init_level or arena}, mode={'AI' if init_model else 'manual'}, cars={default_sim_cars})"
    )
    try:
        async with websockets.serve(handler, host, port, ping_interval=None, max_queue=8):
            await asyncio.Future()
    finally:
        stop_training_sync()
        sim_task.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared Live Simulation & Training Studio WebSocket server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--arena", choices=["flat", "standard"], default="standard")
    parser.add_argument("--level", choices=list(LEVEL_SPECS), default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained .pt policy checkpoint")
    parser.add_argument("--num-cars", type=int, default=None, help="Number of live cars (default: 50 AI / 1 manual)")
    args = parser.parse_args()
    asyncio.run(run_server(args.host, args.port, args.arena, level=args.level, checkpoint=args.checkpoint, num_cars=args.num_cars))


if __name__ == "__main__":
    main()
