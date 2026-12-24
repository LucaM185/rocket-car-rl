"""Compact single-file PyTorch PPO trainer + CPU/MPS benchmark + checkpointing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from .config import (
    ACT_DIM,
    LIDAR_DIM,
    LIDAR_GRID,
    OBS_DIM,
    PERI_AZ,
    PERI_DIM,
    PERI_EL,
    PERI_FEAT_DIM,
    VISION_FEAT_DIM,
    ThreadConfig,
    configure_threads,
)
import torch.nn.functional as F
from .levels import LevelEnv
from .replay import ReplayRecorder


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def _ortho_init(module: nn.Module, gain: float = 1.41421356) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.zeros_(module.bias)


class RunningObsNorm:
    """Welford running mean/variance normalizer for observations."""

    def __init__(self, dim: int, clip: float = 10.0) -> None:
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4
        self.clip = clip

    def update(self, x: np.ndarray) -> None:
        x64 = x.astype(np.float64)
        batch_mean = x64.mean(axis=0)
        batch_var = x64.var(axis=0)
        batch_count = float(x64.shape[0])
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        self.mean += delta * (batch_count / tot)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta * delta * (self.count * batch_count / tot)
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        out = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-6)
        return np.clip(out, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count, "clip": self.clip}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.mean = np.array(d["mean"], dtype=np.float64)
        self.var = np.array(d["var"], dtype=np.float64)
        self.count = float(d["count"])
        self.clip = float(d.get("clip", 10.0))


class VisionEncoder(nn.Module):
    """2D CNN encoding the 16x16 forward long-range laser grid into compact spatial features.

    When `coord_conv=True`, appends normalized (u, v) pixel coordinates [-1, 1] so filters
    directly know WHERE (left/right, up/down) every wall hole opening sits in the 16x16 fovea!
    """

    def __init__(self, feat_dim: int = VISION_FEAT_DIM, coord_conv: bool = False) -> None:
        super().__init__()
        self.coord_conv = bool(coord_conv)
        in_ch = 3 if self.coord_conv else 1
        c1, c2 = (16, 32) if self.coord_conv else (8, 16)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, stride=2, padding=1),   # -> [B, c1, 8, 8]
            nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),      # -> [B, c2, 4, 4]
            nn.ReLU(),
            nn.Flatten(),                                                # -> [B, c2*16]
            nn.Linear(c2 * 4 * 4, feat_dim),
            nn.Tanh(),
        )
        if self.coord_conv:
            ys = torch.linspace(-1.0, 1.0, LIDAR_GRID)
            xs = torch.linspace(-1.0, 1.0, LIDAR_GRID)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("uv_grid", torch.stack([xx, yy], dim=0).unsqueeze(0), persistent=False)
        for m in self.net.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=1.41421356)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.8 if self.coord_conv else 0.5)
                nn.init.zeros_(m.bias)

    def forward(self, lidar: torch.Tensor) -> torch.Tensor:
        x = lidar.view(-1, 1, LIDAR_GRID, LIDAR_GRID)
        if self.coord_conv:
            uv = self.uv_grid.expand(x.shape[0], -1, -1, -1).to(dtype=x.dtype, device=x.device)
            x = torch.cat([x, uv], dim=1)
        return self.net(x)


class PeriVisionEncoder(nn.Module):
    """Circular-padded 2D CNN encoding 360-deg peripheral lidar (48x12) into 16 compact features."""

    def __init__(self, feat_dim: int = PERI_FEAT_DIM) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=0)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=0)
        self.pool = nn.AdaptiveAvgPool2d((2, 4))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 2 * 4, feat_dim),
            nn.Tanh(),
        )
        for m in (self.conv1, self.conv2):
            nn.init.orthogonal_(m.weight, gain=1.41421356)
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.head[1].weight, gain=0.5)
        nn.init.zeros_(self.head[1].bias)

    def forward(self, peri: torch.Tensor) -> torch.Tensor:
        x = peri.view(-1, 1, PERI_EL, PERI_AZ)
        # Circular horizontal wrap (360-deg azimuth) + zero vertical padding
        x = F.pad(x, (1, 1, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, 1, 1), mode="constant", value=1.0)
        x = F.relu(self.conv1(x))
        x = F.pad(x, (1, 1, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, 1, 1), mode="constant", value=1.0)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        return self.head(x)


class ActorCritic(nn.Module):
    """Separate 2x256 tanh MLPs fed by state + fovea CNN (16) + 360-deg peripheral CNN (16)."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        hidden: int = 256,
        use_vision: bool = True,
        vision_dim: int = VISION_FEAT_DIM,
        use_peri: bool = True,
        peri_dim: int = PERI_FEAT_DIM,
        coord_conv: bool = False,
        vision_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.use_vision = bool(use_vision)
        self.use_peri = bool(use_peri)
        self.vision_dim = int(vision_dim) if self.use_vision else 0
        self.peri_dim = int(peri_dim) if self.use_peri else 0
        self.coord_conv = bool(coord_conv)
        self.vision_scale = float(vision_scale)
        self.vision = VisionEncoder(vision_dim, coord_conv=self.coord_conv) if self.use_vision else None
        self.peri = PeriVisionEncoder(peri_dim) if self.use_peri else None
        in_dim = obs_dim + self.vision_dim + self.peri_dim

        self.actor = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

        for m in self.actor.modules():
            _ortho_init(m, gain=1.41421356)
        _ortho_init(self.actor[-1], gain=0.01)
        for m in self.critic.modules():
            _ortho_init(m, gain=1.41421356)
        _ortho_init(self.critic[-1], gain=1.0)

    def _fuse(
        self,
        obs: torch.Tensor,
        lidar: torch.Tensor | None = None,
        peri: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [obs]
        if self.use_vision and self.vision is not None:
            if lidar is None:
                parts.append(torch.zeros(obs.shape[0], self.vision_dim, device=obs.device, dtype=obs.dtype))
            else:
                vf = self.vision(lidar)
                parts.append(vf * self.vision_scale if self.vision_scale != 1.0 else vf)
        if self.use_peri and self.peri is not None:
            if peri is None:
                parts.append(torch.zeros(obs.shape[0], self.peri_dim, device=obs.device, dtype=obs.dtype))
            else:
                pf = self.peri(peri)
                parts.append(pf * self.vision_scale if self.vision_scale != 1.0 else pf)
        return torch.cat(parts, dim=-1) if len(parts) > 1 else obs

    def value(self, obs: torch.Tensor, lidar: torch.Tensor | None = None, peri: torch.Tensor | None = None) -> torch.Tensor:
        return self.critic(self._fuse(obs, lidar, peri)).squeeze(-1)

    def act(
        self,
        obs: torch.Tensor,
        lidar: torch.Tensor | None = None,
        deterministic: bool = False,
        peri: torch.Tensor | None = None,
    ):
        x = self._fuse(obs, lidar, peri)
        mean = self.actor(x)
        std = torch.exp(self.log_std.clamp(-4.0, 1.0))
        if deterministic:
            return mean.clamp(-1.0, 1.0), None, self.critic(x).squeeze(-1)
        dist = Normal(mean, std)
        raw_act = dist.sample()
        logp = dist.log_prob(raw_act).sum(dim=-1)
        val = self.critic(x).squeeze(-1)
        return raw_act, logp, val

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        raw_act: torch.Tensor,
        lidar: torch.Tensor | None = None,
        peri: torch.Tensor | None = None,
    ):
        x = self._fuse(obs, lidar, peri)
        mean = self.actor(x)
        std = torch.exp(self.log_std.clamp(-4.0, 1.0))
        dist = Normal(mean, std)
        logp = dist.log_prob(raw_act).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        val = self.critic(x).squeeze(-1)
        return logp, ent, val


@dataclass
class PPOConfig:
    level: str = "level1_drive"
    seed: int = 0
    num_cars: int = 512
    rollout_steps: int = 64
    total_steps: int = 1_500_000
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.0015
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    epochs: int = 4
    minibatch_size: int = 2048
    hidden_dim: int = 256
    eval_interval: int = 8  # every N updates
    eval_cars: int = 128
    eval_seed: int = 9999
    replay_interval: int = 16
    curriculum: bool = True
    difficulty: float = 0.0
    numba_threads: int = 4
    torch_threads: int = 2
    device: str = "auto"  # "auto" benchmarks CPU vs MPS
    use_vision: bool = True
    use_peri: bool = True
    vision_dim: int = VISION_FEAT_DIM
    peri_dim: int = PERI_FEAT_DIM
    coord_conv: bool = False
    vision_scale: float = 1.0
    mixed_levels: tuple[str, ...] = ()


def benchmark_devices(obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, batch_inf: int = 512, batch_upd: int = 2048) -> dict[str, Any]:
    """Benchmark CPU vs MPS for inference and PPO update steps."""
    results: dict[str, Any] = {}
    candidates = ["cpu"]
    if torch.backends.mps.is_available():
        candidates.append("mps")

    for dev_name in candidates:
        dev = torch.device(dev_name)
        net = ActorCritic(obs_dim, act_dim, 256).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        obs_inf = torch.randn(batch_inf, obs_dim, device=dev)
        obs_upd = torch.randn(batch_upd, obs_dim, device=dev)
        act_upd = torch.randn(batch_upd, act_dim, device=dev)
        ret_upd = torch.randn(batch_upd, device=dev)

        # Warmup
        for _ in range(5):
            with torch.no_grad():
                net.act(obs_inf)
            lp, ent, v = net.evaluate_actions(obs_upd, act_upd)
            loss = -lp.mean() + 0.5 * ((v - ret_upd) ** 2).mean() - 0.005 * ent.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if dev_name == "mps":
            torch.mps.synchronize()

        t0 = time.perf_counter()
        for _ in range(50):
            with torch.no_grad():
                net.act(obs_inf)
        if dev_name == "mps":
            torch.mps.synchronize()
        inf_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

        t0 = time.perf_counter()
        for _ in range(20):
            lp, ent, v = net.evaluate_actions(obs_upd, act_upd)
            loss = -lp.mean() + 0.5 * ((v - ret_upd) ** 2).mean() - 0.005 * ent.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if dev_name == "mps":
            torch.mps.synchronize()
        upd_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

        results[dev_name] = {"inf_ms": round(inf_ms, 3), "upd_ms": round(upd_ms, 3)}

    best_inf = min(results, key=lambda k: results[k]["inf_ms"])
    best_upd = min(results, key=lambda k: results[k]["upd_ms"])
    results["best_inf"] = best_inf
    results["best_upd"] = best_upd
    return results


@torch.no_grad()
def evaluate_policy(
    level_name: str,
    model: ActorCritic,
    obs_norm: RunningObsNorm,
    device: torch.device,
    num_cars: int = 128,
    seed: int = 9999,
    difficulty: float = 0.0,
    record_path: Path | None = None,
    caption: str = "",
    training_time_s: float = 0.0,
) -> dict[str, Any]:
    """Evaluate deterministically on fixed evaluation seeds and return success rate + outcome features."""
    env = LevelEnv(level_name=level_name, num_cars=num_cars, seed=seed, difficulty=difficulty, dynamic_pole=False)
    max_steps = env.config.max_episode_steps
    done_ever = np.zeros(num_cars, dtype=np.bool_)
    succeeded = np.zeros(num_cars, dtype=np.bool_)
    features: list[dict[str, float]] = []

    rec = None
    if record_path is not None:
        rec = ReplayRecorder(
            env.sim,
            max_cars=min(num_cars, 50),
            caption=caption or f"{level_name} eval",
            training_time_s=training_time_s,
            level_name=level_name,
        )

    obs = env.reset(seed=seed)
    for t in range(max_steps):
        norm_o = obs_norm.normalize(obs)
        o_t = torch.from_numpy(norm_o).to(device)
        l_t = torch.from_numpy(env.sim.lidar).to(device) if model.use_vision else None
        p_t = torch.from_numpy(env.sim.peri_lidar).to(device) if model.use_peri else None
        act_t, _, _ = model.act(o_t, l_t, deterministic=True, peri=p_t)
        act_np = act_t.cpu().numpy().astype(np.float32)
        obs, rew, term, trunc, info = env.step(act_np)
        if rec is not None and t < max_steps:
            rec.capture(success_mask=info["success"], reward_terms=info["reward_terms"])

        newly_done = (term | trunc) & (~done_ever)
        if np.any(newly_done):
            succeeded[newly_done] = info["success"][newly_done]
            done_ever[newly_done] = True
        for f in info["finished_features"]:
            features.append(f)
        if np.all(done_ever):
            break

    # Any still-running cars count as non-success unless already marked
    if rec is not None:
        rec.save(record_path)

    sr = float(np.mean(succeeded))
    mean_ret = float(np.mean(env.ep_returns)) if env.ep_returns else 0.0
    return {
        "success_rate": sr,
        "mean_return": mean_ret,
        "num_eval": num_cars,
        "features": features[:num_cars],
        "difficulty": float(difficulty),
    }


def save_checkpoint(
    path: Path,
    model: ActorCritic,
    obs_norm: RunningObsNorm,
    cfg: PPOConfig,
    reward_weights: dict[str, float],
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "obs_norm": obs_norm.state_dict(),
            "config": asdict(cfg),
            "reward_weights": reward_weights,
            "metrics": metrics,
            "git_hash": git_hash(),
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device = torch.device("cpu")):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw_cfg = dict(ckpt["config"])
    sd = ckpt["model_state"]
    has_vision = any(k.startswith("vision.") for k in sd.keys())
    has_peri = any(k.startswith("peri.") for k in sd.keys())
    raw_cfg["use_vision"] = has_vision
    raw_cfg["use_peri"] = has_peri
    if has_vision and "vision.net.0.weight" in sd:
        raw_cfg["coord_conv"] = int(sd["vision.net.0.weight"].shape[1]) == 3
    if has_vision and "vision.net.5.weight" in sd:
        raw_cfg["vision_dim"] = int(sd["vision.net.5.weight"].shape[0])
    if has_peri and "peri.head.1.weight" in sd:
        raw_cfg["peri_dim"] = int(sd["peri.head.1.weight"].shape[0])
    cfg = PPOConfig(**raw_cfg)
    model = ActorCritic(
        OBS_DIM,
        ACT_DIM,
        cfg.hidden_dim,
        use_vision=has_vision,
        vision_dim=cfg.vision_dim,
        use_peri=has_peri,
        peri_dim=cfg.peri_dim,
        coord_conv=cfg.coord_conv,
        vision_scale=cfg.vision_scale,
    ).to(device)
    model.load_state_dict(sd)
    obs_norm = RunningObsNorm(OBS_DIM)
    obs_norm.load_state_dict(ckpt["obs_norm"])
    return model, obs_norm, cfg, ckpt


class _RunningReturnScale:
    """Tracks running variance of discounted returns per environment for balanced multi-env reward scaling."""

    def __init__(self, n_cars: int, gamma: float = 0.99) -> None:
        self.ret = np.zeros(n_cars, dtype=np.float64)
        self.gamma = float(gamma)
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def normalize(self, rew: np.ndarray, done: np.ndarray) -> np.ndarray:
        self.ret = self.ret * self.gamma + rew.astype(np.float64)
        bm = float(self.ret.mean())
        bv = float(self.ret.var())
        bc = float(self.ret.size)
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m_a = self.var * self.count
        m_b = bv * bc
        self.var = (m_a + m_b + delta * delta * self.count * bc / tot) / tot
        self.count = tot
        self.ret[done] = 0.0
        std = float(np.sqrt(max(self.var, 1e-4)))
        return np.clip(rew / std, -10.0, 10.0).astype(np.float32)


class _SimProxy:
    """Lightweight concatenated lidar/peri_lidar buffer proxy for SimultaneousMixedEnv."""

    def __init__(self, total_cars: int) -> None:
        self.num_cars = total_cars
        self.lidar = np.zeros((total_cars, LIDAR_DIM), dtype=np.float32)
        self.peri_lidar = np.zeros((total_cars, PERI_DIM), dtype=np.float32)


class SimultaneousMixedEnv:
    """Runs K LevelEnvs in parallel inside EVERY rollout step with per-env reward normalization.

    Eliminates sequential catastrophic forgetting and cross-env reward-scale mismatch!
    """

    def __init__(
        self,
        level_names: tuple[str, ...],
        total_cars: int,
        seed: int = 0,
        difficulty: float = 0.0,
        gamma: float = 0.99,
        recovery_spawns: bool | None = None,
    ) -> None:
        self.level_names = level_names
        self.level_name = "mixed_all"
        self.num_cars = int(total_cars)
        self.difficulty = float(difficulty)
        self.reward_weights: dict[str, float] = {}
        k = len(level_names)
        base = total_cars // k
        rem = total_cars - base * k
        self.envs: list[LevelEnv] = []
        self.slices: list[tuple[int, int]] = []
        self.scales: list[_RunningReturnScale] = []
        cursor = 0
        for i, lvl in enumerate(level_names):
            n_i = base + (1 if i < rem else 0)
            e = LevelEnv(
                level_name=lvl,
                num_cars=n_i,
                seed=seed + i * 101,
                difficulty=difficulty,
                recovery_spawns=(lvl == "level10_gauntlet") if recovery_spawns is None else bool(recovery_spawns),
            )
            self.envs.append(e)
            self.slices.append((cursor, cursor + n_i))
            self.scales.append(_RunningReturnScale(n_i, gamma=gamma))
            cursor += n_i
        self.sim = _SimProxy(self.num_cars)
        self._obs = np.zeros((self.num_cars, OBS_DIM), dtype=np.float32)
        self._rew = np.zeros(self.num_cars, dtype=np.float32)
        self._term = np.zeros(self.num_cars, dtype=np.bool_)
        self._trunc = np.zeros(self.num_cars, dtype=np.bool_)
        self.ep_successes: list[float] = []
        self.ep_returns: list[float] = []

    def reset(self, seed: int | None = None) -> np.ndarray:
        for i, (e, (s, end)) in enumerate(zip(self.envs, self.slices)):
            o = e.reset(seed=(seed + i * 101) if seed is not None else None)
            self._obs[s:end] = o
            self.sim.lidar[s:end] = e.sim.lidar
            self.sim.peri_lidar[s:end] = e.sim.peri_lidar
        return self._obs.copy()

    def randomize_procedural(self) -> np.ndarray:
        """Randomize any procedural sub-environments (level11..level15) in-place."""
        for e, (s, end) in zip(self.envs, self.slices):
            if e.level_name in ("level11_vision_holes", "level12_proc_arena", "level13_suction_lab", "level14_vertical_nav", "level15_omni_proc"):
                o = e.randomize_layout()
                if o is not None:
                    self._obs[s:end] = o
                    self.sim.lidar[s:end] = e.sim.lidar
                    self.sim.peri_lidar[s:end] = e.sim.peri_lidar
        return self._obs.copy()

    def step(self, actions: np.ndarray):
        terms_accum: dict[str, list[float]] = {}
        for e, (s, end), sc in zip(self.envs, self.slices, self.scales):
            o, r_raw, term, trunc, info = e.step(actions[s:end])
            done = term | trunc
            self._obs[s:end] = o
            self._rew[s:end] = sc.normalize(r_raw, done)
            self._term[s:end] = term
            self._trunc[s:end] = trunc
            self.sim.lidar[s:end] = e.sim.lidar
            self.sim.peri_lidar[s:end] = e.sim.peri_lidar
            for tk, tv in info.get("reward_terms", {}).items():
                terms_accum.setdefault(tk, []).append(float(tv))
        self.ep_successes = [float(np.mean(e.ep_successes[-64:])) for e in self.envs if e.ep_successes]
        self.ep_returns = [float(np.mean(e.ep_returns[-64:])) for e in self.envs if e.ep_returns]
        mean_terms = {k: float(np.mean(v)) for k, v in terms_accum.items()}
        return self._obs.copy(), self._rew.copy(), self._term.copy(), self._trunc.copy(), {"reward_terms": mean_terms}


def train_ppo(
    cfg: PPOConfig,
    run_dir: Path,
    reward_weights: dict[str, float] | None = None,
    verbose: bool = True,
    record_replays: bool = True,
    stop_event: Any = None,
    pause_event: Any = None,
    save_event: Any = None,
    on_step: Any = None,
    on_update: Any = None,
    live_weights: dict[str, float] | None = None,
    recovery_spawns: bool | None = None,
    resume_from: Path | None = None,
) -> dict[str, Any]:
    """Run PPO training and return full history + final eval summary."""
    configure_threads(ThreadConfig(numba_threads=cfg.numba_threads, torch_threads=cfg.torch_threads))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # Device selection: benchmark CPU vs MPS once if auto
    if cfg.device == "auto":
        dev_bench = benchmark_devices(OBS_DIM, ACT_DIM, batch_inf=cfg.num_cars, batch_upd=cfg.minibatch_size)
        dev_choice = dev_bench
        cpu_est = dev_bench["cpu"]["inf_ms"] * cfg.rollout_steps + dev_bench["cpu"]["upd_ms"] * 8
        if "mps" in dev_bench:
            mps_est = dev_bench["mps"]["inf_ms"] * cfg.rollout_steps + dev_bench["mps"]["upd_ms"] * 8
            device = torch.device("mps" if mps_est < cpu_est else "cpu")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(cfg.device)
        dev_choice = {"forced": cfg.device}

    run_dir.mkdir(parents=True, exist_ok=True)
    replays_dir = run_dir / "replays"

    mixed_list = tuple(cfg.mixed_levels) if cfg.mixed_levels else ()
    mixed_env: SimultaneousMixedEnv | None = None
    if mixed_list:
        mixed_env = SimultaneousMixedEnv(
            level_names=mixed_list,
            total_cars=cfg.num_cars,
            seed=cfg.seed,
            difficulty=cfg.difficulty,
            gamma=cfg.gamma,
            recovery_spawns=recovery_spawns,
        )
        env: Any = mixed_env
    else:
        env = LevelEnv(
            level_name=cfg.level,
            num_cars=cfg.num_cars,
            seed=cfg.seed,
            difficulty=cfg.difficulty,
            reward_weights=reward_weights,
            recovery_spawns=(cfg.level == "level10_gauntlet") if recovery_spawns is None else bool(recovery_spawns),
        )
    # Auto-enable CoordConv + heavy vision weighting for procedural/mixed vision runs when training fresh
    if (cfg.level in ("level11_vision_holes", "level12_proc_arena", "level13_suction_lab", "level14_vertical_nav", "level15_omni_proc") or bool(mixed_list)) and resume_from is None and not cfg.coord_conv:
        cfg.coord_conv = True
        cfg.vision_dim = 32
        cfg.peri_dim = 24
        cfg.vision_scale = 2.2
    model = ActorCritic(
        OBS_DIM,
        ACT_DIM,
        cfg.hidden_dim,
        use_vision=cfg.use_vision,
        vision_dim=cfg.vision_dim,
        use_peri=cfg.use_peri,
        peri_dim=cfg.peri_dim,
        coord_conv=cfg.coord_conv,
        vision_scale=cfg.vision_scale,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    obs_norm = RunningObsNorm(OBS_DIM)
    if resume_from is not None and resume_from.exists():
        res_model, res_norm, res_cfg, _res_meta = load_checkpoint(resume_from, device)
        cfg.coord_conv = res_cfg.coord_conv
        cfg.vision_dim = res_cfg.vision_dim
        cfg.peri_dim = res_cfg.peri_dim
        cfg.vision_scale = res_cfg.vision_scale
        model = res_model
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
        obs_norm = res_norm
        if verbose:
            print(f"[PPO] Resumed weights & obs_norm from {resume_from} (coord_conv={cfg.coord_conv}, vision={cfg.vision_dim}+{cfg.peri_dim})")

    T = cfg.rollout_steps
    N = cfg.num_cars
    # Per-env return scaling for single-level runs too (prevents huge vf_loss from drowning out CoordConv CNN gradients!)
    single_ret_scale = _RunningReturnScale(N, gamma=cfg.gamma) if mixed_env is None else None
    # Preallocated rollout buffers (NEVER alias sim arrays!)
    buf_obs = np.empty((T, N, OBS_DIM), dtype=np.float32)
    buf_lidar = np.empty((T, N, LIDAR_DIM), dtype=np.float16) if cfg.use_vision else None
    buf_peri = np.empty((T, N, PERI_DIM), dtype=np.float16) if cfg.use_peri else None
    buf_act = np.empty((T, N, ACT_DIM), dtype=np.float32)
    buf_logp = np.empty((T, N), dtype=np.float32)
    buf_rew = np.empty((T, N), dtype=np.float32)
    buf_val = np.empty((T, N), dtype=np.float32)
    buf_term = np.empty((T, N), dtype=np.bool_)
    buf_trunc = np.empty((T, N), dtype=np.bool_)
    buf_boot = np.empty((T, N), dtype=np.float32)

    num_updates = max(1, cfg.total_steps // (T * N))
    obs = env.reset(seed=cfg.seed)
    obs_norm.update(obs)

    t_start = time.perf_counter()
    tot_sim_s = 0.0
    tot_inf_s = 0.0
    tot_upd_s = 0.0
    tot_steps = 0

    history: list[dict[str, Any]] = []
    best_sr = -1.0
    best_eval: dict[str, Any] = {"success_rate": 0.0, "mean_return": 0.0, "features": []}
    replay_files: list[str] = []

    if verbose:
        print(
            f"[PPO] level={cfg.level} seed={cfg.seed} N={N} T={T} updates={num_updates} "
            f"device={device.type} numba_th={cfg.numba_threads} torch_th={cfg.torch_threads}"
        )
        if "cpu" in dev_choice:
            print(f"[DeviceBench] {dev_choice}")

    # Pre-serialize static world + waypoints once for live real-time Train Studio viewing (CLI & UI!)
    from .replay import serialize_world as _serialize_world
    _disp_env = mixed_env.envs[0] if mixed_env is not None else env
    _live_world = _serialize_world(_disp_env.sim)
    _live_wps: list[dict[str, Any]] = []
    if cfg.level == "level10_gauntlet" and mixed_env is None:
        from .levels import _get_gauntlet_course
        for _wi, _wp in enumerate(_get_gauntlet_course().waypoints):
            _live_wps.append({"idx": _wi, "pos": list(_wp.pos), "kind": _wp.kind, "radius": _wp.radius, "module": _wp.module})
    _active_ptr = Path("runs") / ".active_train.json"

    def _write_live_snapshot(state_str: str, upd_i: int, hist_list: list[dict[str, Any]], terms_d: dict[str, float], funnel: list[dict[str, Any]]) -> None:
        try:
            view_env = mixed_env.envs[upd_i % len(mixed_env.envs)] if mixed_env is not None else env
            sim_s = view_env.sim
            sn = min(128, sim_s.num_cars)
            pos_s = sim_s.pos[:sn]
            up_s = 1.0 - 2.0 * (sim_s.quat[:sn, 1] ** 2 + sim_s.quat[:sn, 3] ** 2)
            all_up = 1.0 - 2.0 * (sim_s.quat[:, 1] ** 2 + sim_s.quat[:, 3] ** 2)
            cur_world = _serialize_world(sim_s) if (mixed_env is not None or view_env.level_name in ("level11_vision_holes", "level12_proc_arena", "level13_suction_lab", "level14_vertical_nav", "level15_omni_proc")) else _live_world
            cur_wps = _live_wps
            if view_env.level_name == "level12_proc_arena" and view_env.proc_waypoints is not None:
                cur_wps = [{"idx": i, "pos": wp.tolist(), "kind": "island", "radius": 3.5, "module": f"wp{i}"} for i, wp in enumerate(view_env.proc_waypoints)]
            elif view_env.level_name == "level10_gauntlet":
                from .levels import _get_gauntlet_course
                cur_wps = [{"idx": i, "pos": list(wp.pos), "kind": wp.kind, "radius": wp.radius, "module": wp.module} for i, wp in enumerate(_get_gauntlet_course().waypoints)]
            elif mixed_env is not None:
                cur_wps = []
            payload = {
                "state": state_str,
                "source": "cli",
                "level": f"mixed:{view_env.level_name}" if mixed_env is not None else view_env.level_name,
                "run_dir": str(run_dir),
                "updated_at": time.time(),
                "update": upd_i,
                "num_updates": num_updates,
                "steps": tot_steps,
                "target_steps": num_updates * T * N,
                "sps": round(tot_steps / max(time.perf_counter() - t_start, 1e-6), 1),
                "mean_return": round(float(np.mean(env.ep_returns[-1024:])) if env.ep_returns else 0.0, 2),
                "eval_sr": hist_list[-1]["eval_sr"] if hist_list else None,
                "train_sr": hist_list[-1]["train_sr"] if hist_list else 0.0,
                "best_eval_sr": round(max(0.0, best_sr), 4),
                "difficulty": round(env.difficulty, 3),
                "t_sim_s": round(tot_sim_s, 1),
                "t_inf_s": round(tot_inf_s, 1),
                "t_upd_s": round(tot_upd_s, 1),
                "reward_terms": {k: round(v, 4) for k, v in terms_d.items()},
                "wp_funnel": funnel,
                "history": hist_list[-180:],
                "world": cur_world,
                "waypoints": cur_wps,
                "swarm": {
                    "type": "train_swarm",
                    "n": sn,
                    "x": np.round(pos_s[:, 0], 2).tolist(),
                    "y": np.round(pos_s[:, 1], 2).tolist(),
                    "z": np.round(pos_s[:, 2], 2).tolist(),
                    "up_y": np.round(up_s, 2).tolist(),
                    "suc": np.round(sim_s.suction_strength[:sn], 2).tolist(),
                    "hit": sim_s.hull_collision[:sn, 6].astype(np.uint8).tolist(),
                    "wp": view_env.state.wp_idx[:sn].tolist(),
                    "below_pct": round(100.0 * float(np.mean(sim_s.pos[:, 1] < -0.15)), 1),
                    "mean_up_y": round(float(np.mean(all_up)), 3),
                    "mean_spd": round(float(np.mean(np.linalg.norm(sim_s.vel, axis=1))), 2),
                    "mean_z": round(float(np.mean(sim_s.pos[:, 2])), 1),
                },
            }
            tmp_p = _active_ptr.with_suffix(".tmp")
            tmp_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p.write_text(json.dumps(payload), encoding="utf-8")
            tmp_p.replace(_active_ptr)
        except Exception:
            pass

    _write_live_snapshot("training", 0, [], {}, [])

    stopped_early = False
    for upd in range(1, num_updates + 1):
        if stop_event is not None and stop_event.is_set():
            stopped_early = True
            break
        # Domain-randomize procedural worlds every 3 updates (works in both simultaneous mixed & single-level runs!)
        if mixed_env is not None and upd > 1 and (upd - 1) % 3 == 0:
            obs = mixed_env.randomize_procedural()
        elif mixed_env is None and cfg.level in ("level11_vision_holes", "level12_proc_arena", "level13_suction_lab", "level14_vertical_nav", "level15_omni_proc") and upd > 1 and (upd - 1) % 3 == 0:
            new_obs = env.randomize_layout()
            if new_obs is not None:
                obs = new_obs
        if live_weights:
            for wk, wv in list(live_weights.items()):
                if wk in env.reward_weights:
                    env.reward_weights[wk] = float(wv)
        term_accum: dict[str, list[float]] = {}

        # --- Rollout collection ---
        for t in range(T):
            while pause_event is not None and pause_event.is_set():
                if stop_event is not None and stop_event.is_set():
                    stopped_early = True
                    break
                time.sleep(0.05)
            if stopped_early:
                break
            if stop_event is not None and stop_event.is_set():
                stopped_early = True
                break
            if live_weights:
                for wk, wv in list(live_weights.items()):
                    if wk in env.reward_weights:
                        env.reward_weights[wk] = float(wv)
            ti0 = time.perf_counter()
            norm_obs = obs_norm.normalize(obs)
            buf_obs[t] = norm_obs
            if buf_lidar is not None:
                buf_lidar[t] = env.sim.lidar.astype(np.float16)
            if buf_peri is not None:
                buf_peri[t] = env.sim.peri_lidar.astype(np.float16)
            o_t = torch.from_numpy(norm_obs).to(device)
            l_t = torch.from_numpy(env.sim.lidar).to(device) if cfg.use_vision else None
            p_t = torch.from_numpy(env.sim.peri_lidar).to(device) if cfg.use_peri else None
            with torch.no_grad():
                raw_act_t, logp_t, val_t = model.act(o_t, l_t, peri=p_t)
            raw_act_np = raw_act_t.cpu().numpy().astype(np.float32)
            clipped_act_np = np.clip(raw_act_np, -1.0, 1.0)
            buf_act[t] = raw_act_np
            buf_logp[t] = logp_t.cpu().numpy().astype(np.float32)
            buf_val[t] = val_t.cpu().numpy().astype(np.float32)
            tot_inf_s += time.perf_counter() - ti0

            ts0 = time.perf_counter()
            obs, rew, term, trunc, info = env.step(clipped_act_np)
            tot_sim_s += time.perf_counter() - ts0

            # Copy reward & flags into rollout buffer (normalized by running return std so vf_loss stays ~0.2!)
            buf_rew[t] = single_ret_scale.normalize(rew, term | trunc) if single_ret_scale is not None else rew
            buf_term[t] = term
            buf_trunc[t] = trunc

            # Value bootstrapping for time-limit truncation
            if np.any(trunc):
                trunc_idx = np.nonzero(trunc)[0]
                with torch.no_grad():
                    trunc_o = torch.from_numpy(obs_norm.normalize(obs[trunc_idx])).to(device)
                    trunc_l = torch.from_numpy(env.sim.lidar[trunc_idx]).to(device) if cfg.use_vision else None
                    trunc_p = torch.from_numpy(env.sim.peri_lidar[trunc_idx]).to(device) if cfg.use_peri else None
                    trunc_v = model.value(trunc_o, trunc_l, trunc_p).cpu().numpy().astype(np.float32)
                buf_boot[t] = 0.0
                buf_boot[t, trunc_idx] = trunc_v
            else:
                buf_boot[t] = 0.0

            obs_norm.update(obs)
            for k, v in info["reward_terms"].items():
                term_accum.setdefault(k, []).append(v)
            if on_step is not None:
                on_step(env, upd, num_updates, t, T)

        if stopped_early:
            break
        tot_steps += T * N

        # --- GAE with proper termination vs truncation bootstrapping ---
        tu0 = time.perf_counter()
        with torch.no_grad():
            last_o = torch.from_numpy(obs_norm.normalize(obs)).to(device)
            last_l = torch.from_numpy(env.sim.lidar).to(device) if cfg.use_vision else None
            last_p = torch.from_numpy(env.sim.peri_lidar).to(device) if cfg.use_peri else None
            last_val = model.value(last_o, last_l, last_p).cpu().numpy().astype(np.float32)

        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros((N,), dtype=np.float32)
        for t in reversed(range(T)):
            next_v = last_val if t == T - 1 else buf_val[t + 1]
            # On truncation, bootstrap from next state value; on real termination, 0
            effective_next_v = np.where(buf_trunc[t], buf_boot[t], np.where(buf_term[t], 0.0, next_v))
            non_done = (~(buf_term[t] | buf_trunc[t])).astype(np.float32)
            delta = buf_rew[t] + cfg.gamma * effective_next_v - buf_val[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * non_done * last_gae
            adv[t] = last_gae

        ret = adv + buf_val

        # Flatten
        f_obs = torch.from_numpy(buf_obs.reshape(T * N, OBS_DIM)).to(device)
        f_lidar_np = buf_lidar.reshape(T * N, LIDAR_DIM) if buf_lidar is not None else None
        f_peri_np = buf_peri.reshape(T * N, PERI_DIM) if buf_peri is not None else None
        f_act = torch.from_numpy(buf_act.reshape(T * N, ACT_DIM)).to(device)
        f_logp = torch.from_numpy(buf_logp.reshape(T * N)).to(device)
        f_adv = torch.from_numpy(adv.reshape(T * N)).to(device)
        f_ret = torch.from_numpy(ret.reshape(T * N)).to(device)

        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        batch_n = T * N
        mb = min(cfg.minibatch_size, batch_n)
        pg_losses, vf_losses, ent_vals, kl_vals = [], [], [], []
        early_stop = False

        for _ in range(cfg.epochs):
            perm = torch.randperm(batch_n, device=device)
            for start in range(0, batch_n, mb):
                idx = perm[start : start + mb]
                idx_np = idx.cpu().numpy() if (f_lidar_np is not None or f_peri_np is not None) else None
                mb_lidar = torch.from_numpy(f_lidar_np[idx_np].astype(np.float32)).to(device) if f_lidar_np is not None else None
                mb_peri = torch.from_numpy(f_peri_np[idx_np].astype(np.float32)).to(device) if f_peri_np is not None else None
                new_lp, ent, new_v = model.evaluate_actions(f_obs[idx], f_act[idx], mb_lidar, mb_peri)
                log_ratio = new_lp - f_logp[idx]
                ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                if approx_kl > 1.5 * cfg.target_kl:
                    early_stop = True
                    break

                surr1 = ratio * f_adv[idx]
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * f_adv[idx]
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = 0.5 * ((new_v - f_ret[idx]) ** 2).mean()
                ent_loss = ent.mean()
                loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ent_vals.append(float(ent_loss.item()))
                kl_vals.append(float(approx_kl))
            if early_stop:
                break
        tot_upd_s += time.perf_counter() - tu0

        # --- Logging & evaluation ---
        elapsed = time.perf_counter() - t_start
        sps = tot_steps / max(elapsed, 1e-6)
        train_sr = float(np.mean(env.ep_successes[-1024:])) if env.ep_successes else 0.0
        mean_ret = float(np.mean(env.ep_returns[-1024:])) if env.ep_returns else 0.0
        mean_terms = {k: float(np.mean(v)) for k, v in term_accum.items()}

        eval_sr = None
        if upd % cfg.eval_interval == 0 or upd == num_updates:
            rec_path = None
            if record_replays and (upd % cfg.replay_interval == 0 or upd == num_updates):
                stem = f"upd_{upd:04d}"
                rec_path = replays_dir / stem
                replay_files.append(f"replays/{stem}.json")
            if mixed_env is not None:
                per_env_sr: dict[str, float] = {}
                per_env_ret: list[float] = []
                last_ev: dict[str, Any] = {"success_rate": 0.0, "mean_return": 0.0, "features": []}
                for e_sub in mixed_env.envs:
                    mlvl = e_sub.level_name
                    ev_m = evaluate_policy(
                        level_name=mlvl,
                        model=model,
                        obs_norm=obs_norm,
                        device=device,
                        num_cars=max(32, cfg.eval_cars // len(mixed_env.envs)),
                        seed=cfg.eval_seed,
                        difficulty=e_sub.difficulty,
                        record_path=rec_path if mlvl == cfg.level else None,
                        caption=f"mixed({mlvl}) | upd {upd}/{num_updates}",
                        training_time_s=elapsed,
                    )
                    per_env_sr[mlvl] = float(ev_m["success_rate"])
                    per_env_ret.append(float(ev_m["mean_return"]))
                    if mlvl == cfg.level:
                        last_ev = ev_m
                ev = {
                    "success_rate": float(np.mean(list(per_env_sr.values()))),
                    "mean_return": float(np.mean(per_env_ret)),
                    "features": last_ev.get("features", []),
                    "per_env_sr": per_env_sr,
                }
            else:
                ev = evaluate_policy(
                    level_name=cfg.level,
                    model=model,
                    obs_norm=obs_norm,
                    device=device,
                    num_cars=cfg.eval_cars,
                    seed=cfg.eval_seed,
                    difficulty=env.difficulty,
                    record_path=rec_path,
                    caption=f"{cfg.level} | upd {upd}/{num_updates} | diff={env.difficulty:.2f}",
                    training_time_s=elapsed,
                )
            eval_sr = ev["success_rate"]
            if eval_sr >= best_sr:
                best_sr = eval_sr
                best_eval = ev
                save_checkpoint(
                    run_dir / "best.pt",
                    model,
                    obs_norm,
                    cfg,
                    env.reward_weights,
                    {"update": upd, "eval_sr": eval_sr, "difficulty": env.difficulty, "elapsed_s": elapsed},
                )

            # Curriculum difficulty progression when success rate stays high
            if cfg.curriculum and eval_sr >= 0.80 and env.difficulty < 1.0:
                env.set_difficulty(min(1.0, env.difficulty + 0.25))

            if verbose:
                print(
                    f"  upd {upd:3d}/{num_updates} | steps={tot_steps:>9,} | "
                    f"sps={sps:>7,.0f} | eval_sr={eval_sr*100:5.1f}% | train_sr={train_sr*100:5.1f}% | "
                    f"ret={mean_ret:6.2f} | diff={env.difficulty:.2f} | "
                    f"t_sim={tot_sim_s:.1f}s t_inf={tot_inf_s:.1f}s t_upd={tot_upd_s:.1f}s"
                )

        hist_entry = {
            "update": upd,
            "steps": tot_steps,
            "elapsed_s": round(elapsed, 2),
            "sps": round(sps, 1),
            "train_sr": round(train_sr, 4),
            "eval_sr": None if eval_sr is None else round(eval_sr, 4),
            "mean_return": round(mean_ret, 3),
            "pg_loss": round(float(np.mean(pg_losses)) if pg_losses else 0.0, 5),
            "vf_loss": round(float(np.mean(vf_losses)) if vf_losses else 0.0, 5),
            "entropy": round(float(np.mean(ent_vals)) if ent_vals else 0.0, 4),
            "kl": round(float(np.mean(kl_vals)) if kl_vals else 0.0, 5),
            "difficulty": round(env.difficulty, 3),
            "reward_terms": {k: round(v, 5) for k, v in mean_terms.items()},
        }
        history.append(hist_entry)
        if save_event is not None and save_event.is_set():
            save_event.clear()
            save_checkpoint(
                run_dir / "manual_save.pt",
                model,
                obs_norm,
                cfg,
                env.reward_weights,
                {"update": upd, "eval_sr": best_sr if best_sr >= 0 else 0.0, "difficulty": env.difficulty, "elapsed_s": elapsed},
            )
        wp_funnel: list[dict[str, Any]] = []
        if cfg.level == "level10_gauntlet":
            from .levels import _get_gauntlet_course
            wps = _get_gauntlet_course().waypoints
            mx = env.state.max_wp_idx
            for wi, wp in enumerate(wps):
                wp_funnel.append(
                    {
                        "idx": wi,
                        "module": wp.module,
                        "kind": wp.kind,
                        "pct": round(100.0 * float(np.mean(mx >= wi)), 1),
                    }
                )
        _write_live_snapshot("training", upd, history, mean_terms, wp_funnel)
        if on_update is not None:
            on_update(
                {
                    **hist_entry,
                    "num_updates": num_updates,
                    "target_steps": num_updates * T * N,
                    "best_eval_sr": round(max(0.0, best_sr), 4),
                    "t_sim_s": round(tot_sim_s, 1),
                    "t_inf_s": round(tot_inf_s, 1),
                    "t_upd_s": round(tot_upd_s, 1),
                    "wp_funnel": wp_funnel,
                    "run_dir": str(run_dir),
                }
            )

    elapsed = time.perf_counter() - t_start
    _write_live_snapshot("done", len(history), history, history[-1]["reward_terms"] if history else {}, [])
    save_checkpoint(
        run_dir / "final.pt",
        model,
        obs_norm,
        cfg,
        env.reward_weights,
        {"eval_sr": best_eval["success_rate"], "elapsed_s": elapsed, "final_difficulty": env.difficulty},
    )

    summary = {
        "level": cfg.level,
        "seed": cfg.seed,
        "device": device.type,
        "device_bench": dev_choice,
        "git_hash": git_hash(),
        "total_steps": tot_steps,
        "elapsed_s": round(elapsed, 2),
        "sps": round(tot_steps / max(elapsed, 1e-6), 1),
        "time_sim_s": round(tot_sim_s, 2),
        "time_inf_s": round(tot_inf_s, 2),
        "time_upd_s": round(tot_upd_s, 2),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "final_difficulty": round(env.difficulty, 3),
        "best_eval_sr": round(best_sr, 4),
        "final_eval_sr": round(float(history[-1]["eval_sr"] or best_sr), 4),
        "reward_weights": env.reward_weights,
        "replay_files": replay_files,
        "history": history,
        "eval_features": best_eval.get("features", []),
    }
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Generate standalone simulation HTML + diagnostic HTML report
    from .report import write_simulation_html, write_training_report

    if replay_files:
        latest_replay = run_dir / replay_files[-1]
        if latest_replay.exists():
            write_simulation_html(
                run_dir / "simulation.html",
                latest_replay,
                title=f"Simulation — {cfg.level} (seed {cfg.seed})",
            )
            summary["simulation_html"] = "simulation.html"
            (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_training_report(run_dir / "report.html", summary)
    return summary
