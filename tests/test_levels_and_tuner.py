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


def test_forward_lidar_grid_and_cnn_vision_encoder():
    """Verify 16x16 forward lidar detects floating island ahead and CNN outputs compact 16-dim features."""
    from rocket_car.config import LIDAR_DIM, VISION_FEAT_DIM
    from rocket_car.ppo import VisionEncoder

    env = LevelEnv("level9_pole_chase", num_cars=2, seed=5, dynamic_pole=False)
    # Place car 0 looking straight toward the floating island (14, 4.7, 14) from (0, 2.0, 14)
    env.sim.pos[0] = np.array([0.0, 2.0, 14.0], dtype=np.float32)
    # Yaw +90 deg so body +Z points along +X
    env.sim.quat[0] = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0], dtype=np.float32)
    lidar = env.sim.compute_lidar()
    assert lidar.shape == (2, LIDAR_DIM)
    assert env.sim.lidar_t.data_ptr() == env.sim.lidar.ctypes.data
    assert np.all((lidar >= 0.0) & (lidar <= 1.0))
    # Should see the floating island edge ~5 m away (much closer than 120 m)
    assert float(lidar[0].min()) < 0.25, f"Expected lidar to hit floating island ahead, min={lidar[0].min()}"

    # Vision encoder compresses 256 raw depths into 16 compact features feeding ActorCritic
    enc = VisionEncoder(VISION_FEAT_DIM)
    feat = enc(torch.from_numpy(lidar))
    assert feat.shape == (2, VISION_FEAT_DIM)
    assert torch.all(torch.isfinite(feat))

    net = ActorCritic(OBS_DIM, ACT_DIM, hidden=256, use_vision=True, use_peri=True)
    obs = torch.randn(2, OBS_DIM)
    peri = env.sim.peri_lidar
    assert peri.shape == (2, 48 * 12)
    assert env.sim.peri_lidar_t.data_ptr() == env.sim.peri_lidar.ctypes.data
    assert np.all((peri >= 0.0) & (peri <= 1.0))
    act, lp, val = net.act(obs, torch.from_numpy(lidar), peri=torch.from_numpy(peri))
    assert act.shape == (2, ACT_DIM) and lp.shape == (2,) and val.shape == (2,)


def test_mingru_equivalence_and_checkpoint(tmp_path):
    """Verify MinGRU single-step rollout matches chunked sequence PPO update with done resets + checkpoint round-trip."""
    from rocket_car.config import LIDAR_DIM, PERI_DIM
    from rocket_car.ppo import PPOConfig, RunningObsNorm, load_checkpoint, save_checkpoint

    torch.manual_seed(7)
    B, L = 4, 8
    model = ActorCritic(
        OBS_DIM, ACT_DIM, hidden=128, use_vision=True, vision_dim=32,
        use_peri=True, peri_dim=24, coord_conv=True, vision_scale=2.2,
        use_memory=True, mem_dim=64,
    )
    model.eval()
    obs_seq = torch.randn(B, L, OBS_DIM)
    lid_seq = torch.rand(B, L, LIDAR_DIM)
    per_seq = torch.rand(B, L, PERI_DIM)
    act_seq = torch.randn(B, L, ACT_DIM)
    done_seq = torch.zeros(B, L)
    done_seq[0, 3] = 1.0
    done_seq[2, 1] = 1.0
    done_seq[2, 5] = 1.0
    h0 = torch.randn(B, 64)

    # 1. Step-by-step rollout values & log-probs
    h = h0.clone()
    step_vals, step_lps = [], []
    with torch.no_grad():
        for t in range(L):
            x_t, h_next = model._step_features(obs_seq[:, t], lid_seq[:, t], per_seq[:, t], h)
            mean = model.actor(x_t)
            std = torch.exp(model.log_std.clamp(-4.0, 1.0))
            lp = torch.distributions.Normal(mean, std).log_prob(act_seq[:, t]).sum(dim=-1)
            v = model.critic(x_t).squeeze(-1)
            step_lps.append(lp)
            step_vals.append(v)
            h = h_next * (1.0 - done_seq[:, t : t + 1])
        step_lps_t = torch.stack(step_lps, dim=1)
        step_vals_t = torch.stack(step_vals, dim=1)

        # 2. Chunked sequence evaluate_actions
        seq_lps_t, seq_ent_t, seq_vals_t = model.evaluate_actions(
            obs_seq, act_seq, lid_seq, per_seq, h0=h0, done_seq=done_seq
        )

    assert torch.max(torch.abs(step_lps_t - seq_lps_t)).item() < 1e-5
    assert torch.max(torch.abs(step_vals_t - seq_vals_t)).item() < 1e-5
    assert seq_ent_t.shape == (B, L)

    # 3. Checkpoint save & auto-detect load
    ckpt_p = tmp_path / "mingru.pt"
    cfg = PPOConfig(hidden_dim=128, coord_conv=True, vision_dim=32, peri_dim=24, vision_scale=2.2, use_memory=True, mem_dim=64)
    save_checkpoint(ckpt_p, model, RunningObsNorm(OBS_DIM), cfg, {}, {"eval_sr": 0.5})
    loaded, _, loaded_cfg, _ = load_checkpoint(ckpt_p)
    assert loaded.use_memory is True and loaded.mem_dim == 64
    assert loaded_cfg.use_memory is True and loaded_cfg.mem_dim == 64


def test_prioritized_map_bank_and_failure_weights():
    """Verify harder maps (lower SR) get sampled more often and receive higher gradient weight."""
    from rocket_car.ppo import SimultaneousMixedEnv, _PrioritizedMapBank

    bank = _PrioritizedMapBank(seed=0, max_size=8, replay_prob=1.0)
    # Insert 1 hard map (SR=0.05) and 3 easy maps (SR=0.95)
    for sd, sr in [(101, 0.05), (102, 0.95), (103, 0.95), (104, 0.95)]:
        bank.active_seed = sd
        bank.record(sr)
    draws = [bank.sample_next_seed() for _ in range(400)]
    hard_frac = draws.count(101) / len(draws)
    assert hard_frac > 0.65, f"Expected hard map (SR=5%) to be sampled >65% of the time, got {hard_frac:.2f}"

    mixed = SimultaneousMixedEnv(("level1_drive", "level11_vision_holes"), total_cars=8, seed=0)
    mixed.envs[0].ep_successes = [1.0] * 16  # easy (100% SR)
    mixed.envs[1].ep_successes = [0.0] * 16  # hard (0% SR)
    car_w, w_map = mixed.env_sample_weights()
    assert abs(float(car_w.mean()) - 1.0) < 1e-4
    assert w_map["level11_vision_holes"] > 2.5 * w_map["level1_drive"]
