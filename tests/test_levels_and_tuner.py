"""Unit tests for Milestones 3, 4, and 5: levels, curriculum, PPO, report, and tuner."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rocket_car.config import ACT_DIM, OBS_DIM
from rocket_car.levels import LEVEL_SPECS, LevelEnv
from rocket_car.ppo import ActorCritic, RunningObsNorm, benchmark_devices
from rocket_car.tuner import (
    cluster_outcomes,
    extract_json_object,
    validate_and_clamp_weights,
)


@pytest.mark.parametrize("level_name", list(LEVEL_SPECS.keys()))
def test_all_levels_step_and_curriculum(level_name: str):
    """Every level initializes, steps cleanly with finite outputs, and scales difficulty."""
    env = LevelEnv(level_name=level_name, num_cars=8, seed=123, difficulty=0.0)
    rng = np.random.default_rng(123)
    for _ in range(10):
        a = rng.uniform(-1.0, 1.0, size=(8, ACT_DIM)).astype(np.float32)
        obs, rew, term, trunc, info = env.step(a)
        assert obs.shape == (8, OBS_DIM)
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(rew))
        assert info["success"].shape == (8,)
        assert isinstance(info["reward_terms"], dict) and len(info["reward_terms"]) > 0

    env.set_difficulty(0.75)
    assert abs(env.difficulty - 0.75) < 0.05
    obs, rew, _, _, _ = env.step(np.zeros((8, ACT_DIM), dtype=np.float32))
    assert np.all(np.isfinite(obs))
    assert np.all(np.isfinite(rew))


def test_level1_delta_distance_no_shuffling_farm():
    """Moving away cancels moving closer so shuffling back and forth cannot farm reward."""
    env = LevelEnv("level1_drive", num_cars=1, seed=0, difficulty=0.0)
    env.reward_weights = {"w_progress": 1.0, "w_success": 0.0, "w_fall": 0.0, "w_time": 0.0, "w_ctrl": 0.0}
    zero_a = np.zeros((1, ACT_DIM), dtype=np.float32)

    # Push forward 5m, then back 5m directly on sim state
    env.sim.pos[0, 2] = 5.0
    env.state.prev_dist[0] = float(np.linalg.norm(env.sim.pos[0] - env.goal_np))
    # Step forward slightly then back
    fwd = zero_a.copy(); fwd[0, 2] = 0.5
    _, r1, _, _, _ = env.step(fwd)
    pos_after = env.sim.pos[0].copy()
    env.sim.pos[0, 2] = 5.0
    dist_end = float(np.linalg.norm(env.sim.pos[0] - env.goal_np))
    # Moving back should yield negative delta-distance reward equal to what moving forward earned
    r_back = float(env.state.prev_dist[0] - dist_end)
    assert abs(float(r1[0]) + r_back) < 0.05


def test_actor_critic_and_obs_norm():
    net = ActorCritic(OBS_DIM, ACT_DIM, hidden=256)
    obs = torch.randn(16, OBS_DIM)
    act, lp, val = net.act(obs)
    assert act.shape == (16, ACT_DIM)
    assert lp.shape == (16,)
    assert val.shape == (16,)
    lp2, ent, val2 = net.evaluate_actions(obs, act)
    assert torch.allclose(lp, lp2, atol=1e-5)
    assert torch.allclose(val, val2, atol=1e-5)
    assert torch.all(ent > 0)

    norm = RunningObsNorm(OBS_DIM)
    x = np.random.randn(64, OBS_DIM).astype(np.float32) * 5.0 + 3.0
    norm.update(x)
    y = norm.normalize(x)
    assert abs(float(y.mean())) < 0.2


def test_tuner_json_validation_and_clustering():
    bounds = LEVEL_SPECS["level3_flip"].weight_bounds
    raw = extract_json_object('```json\n{"w_height": 99.0, "w_rot": 4.2, "w_upright": 1.5, "w_dist": 0.4, "w_success": 30.0, "w_fall": 12.0, "w_time": 0.005, "w_ctrl": 0.002}\n```')
    clean = validate_and_clamp_weights(raw, bounds)
    assert clean["w_height"] == bounds["w_height"].high  # clamped strictly
    assert clean["w_rot"] == pytest.approx(4.2)

    with pytest.raises(ValueError):
        validate_and_clamp_weights({"w_height": "bad"}, bounds)
    with pytest.raises(ValueError):
        validate_and_clamp_weights({k: float("nan") for k in bounds}, bounds)

    feats = [
        {"dist_goal": 1.0, "dist_start": 1.2, "max_height": 5.0, "pitch_deg": 355.0, "roll_deg": 10.0, "up_y": 0.98, "speed": 0.5, "ceiling_s": 0.0, "success": 1.0, "fell": 0.0},
        {"dist_goal": 5.0, "dist_start": 4.8, "max_height": 4.2, "pitch_deg": 340.0, "roll_deg": 20.0, "up_y": -0.95, "speed": 0.2, "ceiling_s": 0.0, "success": 0.0, "fell": 0.0},
        {"dist_goal": 12.0, "dist_start": 12.0, "max_height": 1.0, "pitch_deg": 12.0, "roll_deg": 3.0, "up_y": 0.99, "speed": 8.0, "ceiling_s": 0.0, "success": 0.0, "fell": 0.0},
    ]
    clusters = cluster_outcomes(feats, max_clusters=2)
    assert len(clusters) == 2
    assert sum(c["count"] for c in clusters) == 3
    assert "pitch" in clusters[0]["summary"]


def test_pole_chase_dynamic_relocation_and_obs():
    """level9_pole_chase exposes pole XYZ in obs[50:53], relocates dynamically during training, and freezes on eval."""
    # Dynamic training mode
    env = LevelEnv("level9_pole_chase", num_cars=16, seed=7, dynamic_pole=True)
    obs0 = env.sim.obs.copy()
    goals0 = env.sim.car_goals.copy()
    assert obs0.shape == (16, OBS_DIM)
    assert np.allclose(obs0[:, 50], goals0[:, 0] / 30.0, atol=1e-4)
    assert np.allclose(obs0[:, 51], goals0[:, 1] / 20.0, atol=1e-4)
    assert np.allclose(obs0[:, 52], goals0[:, 2] / 30.0, atol=1e-4)

    zero_a = np.zeros((16, ACT_DIM), dtype=np.float32)
    relocated = False
    for _ in range(210):
        env.step(zero_a)
        if not np.allclose(env.sim.car_goals, goals0):
            relocated = True
            break
    assert relocated, "Expected at least one pole to relocate dynamically mid-chase"
    assert np.allclose(env.sim.obs[:, 50], env.sim.car_goals[:, 0] / 30.0, atol=1e-4)

    # Fixed eval mode keeps pole static and succeeds once car stops at pole for 15 ticks
    env_ev = LevelEnv("level9_pole_chase", num_cars=1, seed=99, dynamic_pole=False)
    env_ev.sim.car_goals[0] = np.array([0.0, 0.72, 10.0], dtype=np.float32)
    env_ev.sim.pos[0] = np.array([0.0, 0.72, 10.0], dtype=np.float32)
    env_ev.sim.vel[0] = 0.0
    env_ev.sim.sync_pole_obs()
    succ = False
    for _ in range(20):
        _, _, _, _, info = env_ev.step(np.zeros((1, ACT_DIM), dtype=np.float32))
        if info["success"][0]:
            succ = True
            break
    assert succ, "Expected static eval success after holding stopped at pole"
