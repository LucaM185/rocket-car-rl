# Rocket Car RL — Engineering Notes

## Machine
- Apple M1 Pro: 10 CPU cores (8 Performance + 2 Efficiency), unified memory (~200 GB/s DRAM, 12 MiB L2 per P-core cluster). No CUDA.
- Python 3.12 (`uv`), NumPy 2.5.5, Numba 0.68.1 (`workqueue` threading), PyTorch 2.16.0.

## Design Decisions & Requirements Log
- **Coordinate frame:** Right-handed, metres, `+Y` up, `+Z` forward, `+X` left (matches glTF/Three.js directly).
- **Actuation (9 continuous actions in `[-1, 1]`):** `throttle`, `steer`, 6 thruster groups (`rear`, `front`, `left`, `right`, `under_front`, `under_rear`; none point out of the roof), `suction`.
- **Visualizations (Milestone 2+):** Must be informative to the debugger — surface everything needed to assess whether cars have what they need to learn (rays, contacts, suction vector, velocity, goal, per-term rewards).
- **HTML Reports (Milestone 3 & 5):** Include all diagnostic metrics/curves needed to evaluate training runs and provide clickable `file://` links directly in chat so they can be viewed in the IDE.
- **Overnight Tuning (Milestone 5):** Gemma 4 E2B steers the learning/reward function (proposing bounded reward weights only, never editing the fixed objective/success function), called only at the end of a run with 16 examples, short context, and 16 concurrency.

---

## Milestone 1: Vectorized Numba Rigid-Body Simulator

### Architecture
- Single `@njit(parallel=True, cache=True, fastmath={'contract', 'reassoc', 'arcp', 'nsz'})` kernel (`step_kernel`) running all 4 physics substeps (120 Hz physics / 30 Hz policy) per car inside one `prange(N)` iteration in scalar `float32` registers.
- Preallocated C-contiguous `float32` SoA arrays shared zero-copy with PyTorch via `torch.from_numpy`.
- Per-car `xoshiro128+` (`uint32[N, 4]`) RNG seeded via SplitMix64 from `(base_seed, car_idx)` for bit-identical determinism across 1, 2, 4, and 8 threads.
- **Zero `float64` promotion:** verified via `step_kernel.inspect_types()` in unit tests.
- **Anti-tunnelling:** 10 hull contact points use swept segment raycasts when moving >2 cm/substep with full projected pushback, plus static OBB/arc penetration resolution with zero-restitution resting contact.

### Verification
- `uv run pytest -v`: **11/11 passed** (analytic free fall, quaternion norm under multi-axis spin, resting contact without jitter/drift, all 6 thruster force/torque directions, ceiling hold with suction, 120 m/s into 0.10 m thin wall with zero tunnelling, curved cylindrical arc contact, bit-identical determinism across 1/2/4/8 threads, NaN detection under restricted `fastmath`, zero-copy PyTorch tensor sharing, zero `float64` in compiled IR).

### Optimization & Bottleneck Study (M1 Pro)
Initial unoptimized baseline (`N=2048`, 8 threads):
- Empty void: 1.45M car-steps/s (1,414 µs/step)
- Flat (1 OBB): 1.38M car-steps/s (1,485 µs/step)
- Standard (3 OBBs + 1 curved arc): 1.06M car-steps/s (1,939 µs/step)

Profile revealed three bottlenecks:
1. Non-inlined `_raycast_world` / `_point_world_penetration` passed 6 NumPy array descriptors on the stack up to 72×/car-step.
2. Swept hull checks ran for all 10 points × 4 substeps even when the car's swept sphere did not overlap any obstacle.
3. `_ray_arc` ran `sqrt` + `arctan2` on every ray even when missing the arc's bounding sphere.

After inlining helpers, adding car-level swept OBB/sphere broadphase, and adding ray-vs-sphere culling on arcs:
- **Flat arena (1 OBB, 0 arcs), 4 substeps/car-step:**
  - Peak: **3,520,457 car-steps/sec** (14.08M physics-substeps/sec) at 7 threads, `N=8192`
  - `N=1024`, 8 threads: **2,734,363 car-steps/sec** (**2,670 policy ticks/s/car**, 10,681 physics Hz/car)
  - `N=2048`, 8 threads: **3,227,136 car-steps/sec** (**1,576 policy ticks/s/car**, 6,303 physics Hz/car)
- **Standard arena (3 OBBs + 1 curved arc), 4 substeps/car-step:**
  - Peak: **1,967,117 car-steps/sec** (7.87M physics-substeps/sec) at 8 threads, `N=4096`
  - `N=1024`, 7 threads: **1,508,646 car-steps/sec** (**1,473 policy ticks/s/car**, 5,893 physics Hz/car)
  - `N=2048`, 8 threads: **1,891,637 car-steps/sec** (**924 policy ticks/s/car**, 3,695 physics Hz/car)

### Hardware Limit Analysis
- **RAM:** **383 bytes/car** (`N=1024`: 0.374 MiB, `N=2048`: 0.748 MiB, `N=8192`: 2.992 MiB) — fits entirely inside M1 Pro's 12 MiB L2 cache. Process peak RSS: **283.6 MiB** (mostly PyTorch + LLVM runtime).
- **Memory bandwidth:** **1.5–2.7 GB/s** at peak vs ~200 GB/s DRAM (~1% utilization) → **not bandwidth-bound**.
- **Core topology:** Peak occurs at **7–8 threads** (the 8 P-cores); 9–10 threads drop throughput ~15–20% because static `prange` stalls P-cores waiting for the 2 slower E-cores. Default `numba_threads` updated to `4` per user preference (4 P-cores: ~2.0M car-steps/s flat, ~1.04M standard at `N=2048`, leaving 4 P-cores + 2 E-cores free).
- **Dispatch overhead:** ~124 µs/call (`workqueue` wakeup on 8 threads) — ~11% of step time at `N=2048` on standard arena, ~6% at `N=4096`.
- **Primary limit:** Pure scalar FP32 compute in ray-vs-geometry and hull contact loops (1.97M–3.52M car-steps/s, well above the 1M target).

---

## Milestone 2: Viewer, Asset Pipeline & Manual Flight
- **Asset pipeline (`scripts/assets.mjs`, `npm run assets`):** Uses `@gltf-transform/core`, `@gltf-transform/functions`, and `meshoptimizer`. Cleanly falls back to placeholder white wedge with black glass + `RoomEnvironment` when `assets/raw/car.glb` is absent (exit `0`). Single config value `carModelPath` in `viewer/src/config.ts`. Wrote `CREDITS.md` and surfaced CC-BY attribution in viewer.
- **Viewer (`viewer/`):** Built cleanly with `tsc --noEmit && vite build` (820 ms). Features:
  - Matte dark slate-blue platforms with procedural roughness variation, glowing red outer edges + faint pale inner lines, white corner light fixtures casting pools across both floors and ceilings.
  - Pale grey curved track ribbon with dashed center line, continuous red edge tubes + tangential crimson marker bars, dark steel truss, and thin vertical posts.
  - White clearcoat cars (`emissive: 0x000000`), black glass, dark lower trim, glowing red rear light bar, 4 separate spinning/steering wheels via `InstancedMesh` + 3 LODs.
  - `ACESFilmicToneMapping`, selective `UnrealBloomPass` (threshold `1.85` so white paint never blooms), SMAA, soft shadows.
  - GPU-instanced white thruster jets (velocity inheritance) + GPU-instanced vertex-shader **inward suction** particles/streaks/ring pulse in the `suction_normal` plane (works identically on floors, walls, curves, and ceilings).
  - Toggleable Debugger HUD (16 colored obs rays, wheel contact dots, suction/velocity/goal arrows, live telemetry & per-term rewards), Orbit/Follow/Cinematic cameras, Play/Pause/scrub/slow-mo, 1/50/all cars, PNG & 1080p60 WebM export, and WebSocket Manual Flight mode (`rocket_car/live_server.py`).
- **Playwright verification (`scripts/verify_viewer.py`):** 0 console/page errors; inspected all 4 screenshots (`stage.png`, `car_closeup.png`, `ceiling_suction.png`, `curved_track.png`).
- **Debugger catch:** Viewer faithfully exposed a 40 cm vertical lip in `scripts/make_demo_replays.py` (`curved_track` arc `center=(0, 12.2, 50)` vs `r_in=11.8`). Fixed to `(0, 11.8, 50)` and regenerated `demo_curved`.

---

## Milestone 3: Single-File PPO & Level 1
- **Implementation:** `rocket_car/ppo.py`, `rocket_car/levels.py`, `rocket_car/report.py`, `train.py`, `evaluate.py`. Separate 2×256 tanh Actor/Critic MLPs, orthogonal init, running obs norm, advantage norm, clipped PPO + KL early stop, value bootstrapping on time-limit truncation (vs real termination), non-aliasing rollout buffers.
- **CPU vs MPS benchmark (`numba_threads=4`, `torch_threads=2`):**
  - `N=512, mb=2048`: CPU `inf=1.506 ms, upd=8.090 ms` | MPS `inf=3.104 ms, upd=4.034 ms`
  - `N=1024, mb=4096`: CPU `inf=2.900 ms, upd=17.887 ms` | MPS `inf=1.951 ms, upd=5.444 ms` (auto-selected **MPS**)
- **Level 1 (`level1_drive`, 1,048,576 steps, 16 updates, 3 seeds):**
  - Seed 0: **100.0%** eval SR (`45,109 sps`, `t_sim=1.2s, t_inf=4.1s, t_upd=13.7s`)
  - Seed 1: **100.0%** eval SR (`52,598 sps`, `t_sim=1.2s, t_inf=3.8s, t_upd=13.0s`)
  - Seed 2: **100.0%** eval SR (`52,947 sps`, `t_sim=1.2s, t_inf=3.9s, t_upd=13.2s`)

---

## Milestone 4: Harder Curriculum Levels (1–7)
All 8 levels (`level1_drive`..`level8_overtake`) have fixed separate `check_success()` functions and automatic curriculum difficulty scaling. Measured single-seed runs (`N=1024, T=64`):
- **`level2_wall_jump`:** `14.1%` eval SR (v1, 2.62M steps) / `12.5%` eval SR (v2 anti-farming potential height + upright, 3.28M steps, `64,116 sps`).
- **`level3_flip`:** v1 farmed height to 16.9 m (`0.0%` eval SR). After switching to strict potential-based `d_rot` (capped at `2π`) and capped potential-based `d_h`: **v2 reached `20.5%` train SR / `10.9%` eval SR** at 3.93M steps (`52,266 sps`, return rising sharply `2.18 -> 45.59`).
- **`level4_hole`:** `0.0%` eval SR in 2.62M steps (cars parked below the hole at `z=17.5 m`, sparse aperture exploration).
- **`level5_slit`:** `0.0%` eval SR in 2.62M steps (v1 farmed `r_roll` on the ground; fixed to require `y > 2.2 m & z > 10.0 m`).
- **`level6_ceiling`:** `0.0%` eval SR in 2.62M steps (return climbed `-4.27 -> 55.28`, needs longer budget/exploration to chain ceiling hold -> detach -> upright landing).
- **`level7_parking`:** **100.0% eval SR** at upd 8 (`65,961 sps`), curriculum advanced `0.00 -> 0.25 -> 0.50 -> 0.75` (plateaued at `0.75` due to `r_slot` farming; fixed in `levels.py` to stop paying `r_slot` once parked).
- **`level8_overtake`:** **100.0% eval SR** (`64,401 sps`), curriculum advanced `0.00 -> 0.25 -> 0.50`.

---

## Milestone 5: Overnight Reward Tuning (`gemma4:e2b` vs Random Search)
- **Implementation:** `rocket_car/tuner.py` + `tune.py`. Swappable `LLMBackend` defaulting to local Ollama `gemma4:e2b` with `keep_alive: 0` unload immediately after each proposal batch, 16 concurrent short-context requests, schema-validated bounded JSON weights only (never code; fixed `check_success()` untouched), trajectory-feature outcome clustering, resumable `state.json`, and matched-budget Random Search baseline.
- **Gemma 4 fix discovered via smoke test:** Gemma 4 defaults to thinking mode in Ollama (`think: true`), exhausting `num_predict: 220` in hidden reasoning tokens and returning an empty `response`. Setting `"think": false` + `num_predict: 320` dropped single-call latency from `24.8s (empty)` to **`2.2s (valid JSON)`**.
- **Measured run (`runs/tune_level3_flip`, `level3_flip`, 2 rounds × 16 candidates, successive halving `131k -> 262k -> 524k`, 384.1 s total):**
  - LLM proposal batch times: **29.8s** (Round 1, 16/16 valid JSON, 0 fallback), **33.5s** (Round 2, 16/16 valid JSON, 0 fallback). Unloaded cleanly before PPO.
  - **Result:** **Tie with Random Search — Gemma `0.0%` vs Random `0.0%`** (7.34M total steps per search).
  - **Why:** As shown by Milestone 4 (`level3_flip_v2`), PPO needed ~3.9M steps on a single policy to reach `10.9%` eval SR; with `final_steps = 524k`, neither Gemma nor Random candidates had enough steps per candidate to exit the upright/grounded local optimum (clusters: `128/128` cars stayed at `0° pitch / 0° roll, max_h 0.7 m, 5.5–7.0 m from start`). Overnight runs should raise `short_steps / mid_steps / final_steps` (e.g., `1M -> 2M -> 4M`) now that the pipeline, JSON parsing (`32/32`), unloading, clustering, and reporting are verified end-to-end.
  - **Morning report:** `runs/tune_level3_flip/morning_report.html`.

---

## Post-Milestone Extensions & Measured Results

### Collision Detectors & Thruster Layout (`53147a0`, `b558d85`, `9b74c47`)
- **Obs layout (`OBS_DIM = 53`):** added 6 per-side hull collision flags (`43..48`: `front, back, left, right, top, bottom`) + master non-wheel hull flag (`49`: `any_hull`) alongside the 4 wheel contacts (`13..16`), plus world pole XYZ (`50..52`). Exposed in `sim.hull_collision`, `sim.hull_collision_t`, replays, live server, and HUD badges.
- **14-nozzle thruster layout:** `4 back`, `2 front`, `4 lateral (FL/FR/RL/RR at z=±1.78)`, `4 bottom` (`24 kN` front pair + `24 kN` rear pair = `48 kN` ≈ `4.0g` lift). None point out of the roof.
- **Side-thruster firing check (`runs/level9_pole_chase_jump/best.pt`):** lateral thrusters actively fire — `left (FL/RL)` mean `0.178`, `right (FR/RR)` mean `0.161` (max `1.000`), firing more than rear boost (`0.124`). Boosted visual plume scaling (`visLv = level^0.62`, side length `0.80 -> 1.35`, radius `0.46 -> 0.62`) in `viewer/src/effects/thrusters.ts` so side firings read clearly in replays and live mode.

### Multi-Height Floating Islands (`level9_pole_chase`)
- 3 floating islands (`LOW 2.7 m`, `MID 5.2 m`, `HIGH 7.7 m` deck tops; goal heights `3.42 / 5.92 / 8.42 m`, floor `0.72 m`), dynamic pole relocations, terminal belly-up fail (`up_y < -0.25` for 25 ticks, `-18.0`), roof contact penalty (`-2.0`), `16×16` forward Fovea Lidar CNN (`40°` FOV, `+10°` pitch up, `120 m` range → `16` features).
- **Measured runs (`N=1024, T=64`, MPS):**
  - `level9_pole_chase` (3.93M steps, `27,364 sps`): `best_eval_sr = 2.3%`, `final = 1.6%`, `ret 0.00 -> 101.25`.
  - `level9_pole_chase_vision` (3.93M steps, `30,463 sps`): `best_eval_sr = 0.0%`, `ret 0.00 -> 98.99`.
  - `level9_pole_chase_multi` (5.24M steps, `31,240 sps`, parked underneath islands): `best_eval_sr = 18.0%`, `ret 0.00 -> 139.50`.
  - `level9_pole_chase_jump` (5.24M steps, `29,886 sps`; `4.0g` bottom lift, zero `r_speed` when `|Δy| >= 1.5 m`, `r_vert = 2.8 * delta_vert`, `r_jump` balanced lift shaping, `+20.0` island bonus, 75% island mix): **`best_eval_sr = 87.5%`**, `final = 79.7%`, `ret -77.47 -> +209.16`.

### Procedural Mega-Gauntlet & Dual-CNN Vision (`level10_gauntlet`)
- `rocket_car/procgen.py`: 8 composable primitives (`flat_run`, `narrow_slalom`, `jump_gap`, `wall_hole`, `side_wall_bank`, `ceiling_tunnel`, `curved_ramp`, `elevated_finish`). Gemma 4 E2B produced 4 recipes saved to `runs/gauntlet/gemma_recipes.json` (2/4 valid JSON, 2 random fallbacks); index `0` is an 8-module mega-gauntlet (`14` waypoints, `21` boxes, `1` curved arc).
- **360° peripheral lidar (`48×12 = 576` rays, `~1/3` fovea angular res, `40 m` range):** separate `@njit(parallel=True)` `peri_lidar_kernel` + circular-pad `PeriVisionEncoder` CNN (`16` features). Fused policy input: `53 + 16 + 16 = 85`.
- **Measured comparison (`level10_gauntlet`, deterministic 64-car eval, `seed=9999`, tracking per-episode peak before auto-reset):**
  - `runs/level10_gauntlet` (fovea-only, auto-picked `cpu`, `5,242,880` steps / `80` upd, `436.0s`, `669.5 MB` RSS): `12,025 sps` (`t_sim = 87.9s` [`1.10s/upd`], `t_inf = 36.4s`, `t_upd = 287.3s` [`3.59s/upd`]); `ret = +142.36` at upd 60 / `+192.44` at upd 80; **`peak_wp mean = 4.61/13`, `max = 13/13`** (`peak_z mean = 65.7 m`, `max = 155.4 m`; `WP0: 100%, WP1-3: 95.3%, WP4: 59.4%, WP5: 53.1%, WP6: 45.3%, WP7: 6.2%, WP8: 3.1%, WP9-13: 1.6%`).
  - `runs/level10_gauntlet_peri` (fovea + 360° peripheral dual-CNN, forced `mps`, `3,932,160` steps / `60` upd, `359.6s`, `700.9 MB` RSS): `10,936 sps` (`t_sim = 165.5s` [`2.76s/upd`], `t_inf = 33.3s`, `t_upd = 118.1s` [`1.97s/upd`]); `ret = +112.84` at upd 60; **`peak_wp mean = 4.02/13`, `max = 6/13`** (`peak_z mean = 59.9 m`, `max = 79.4 m`; `WP0-2: 100%, WP3: 98.4%, WP4: 71.9%, WP5: 26.6%, WP6: 4.7%`).
  - **Eval note:** reading `env.state.max_wp_idx` after the loop had missed peaks because finished cars auto-reset to `0` (`end_z ≈ 2.0–3.2 m`); tracking `np.maximum` per step captured true peak progress.
  - **Profile & accuracy takeaway:** `peri_lidar_kernel` (576 extra rays × 21 boxes + 1 arc) made simulation **2.5× slower per update**, while forcing `--device mps` cut PPO update time **1.8×** (`3.59s -> 1.97s/upd`) even with the second CNN. Dual-CNN **outperformed** fovea-only through the early tight sections (`narrow_slalom` `100%` vs `95.3%`, `jump_gap` island `71.9%` vs `59.4%`), but trailed past `wall_hole` (`26.6%` vs `53.1%`) with 25% fewer training steps (`3.93M` vs `5.24M`).
- **Live viewer check (`viewer/screenshots/gauntlet_dual_lidar.png`):** Playwright verified `http://127.0.0.1:5173/?live=1` with `0` console/page errors — 8-module mega-gauntlet, both `16×16` Fovea and `48×12` 360° Peripheral heatmaps, collision badges, and active lateral thruster bars (`Right: 0.38`) rendered cleanly.

### Live 50-Car Viewer, Far-Click Bounds, Reset & Upright/Recovery (`level10_gauntlet_upright`)
- **Viewer & live server upgrades:**
  - `live_server.py` defaults to `--num-cars 50` in AI mode (compact pose/wheel/thruster/suction arrays for all 50 cars + full lidar/ray/collision telemetry for car 0). `1 / 50 / All` buttons control live display count.
  - Added `Reset Car` button (`#reset-car-btn` + `sendReset()`), fixing `nonlocal` reset of `gauntlet_idx` and `manual_pole_active`.
  - Removed hard `[-28, 28]` click clamp in both viewer and server; bounds are now computed dynamically from `world._boxes` / `world._arcs` (+ margin), so clicking anywhere along the 165 m+ gauntlet works.
  - Added unified **Web UI Training & Simulation Control Center** (`viewer/src/controlPanel.ts`, `Train UI` toggle, auto-open on `?live=1`): start/pause/resume/stop/save training, level/cars/steps/LR/device/curriculum/recovery toggles, `Watch / Fast / Max Speed` preview mode, dynamic live reward-weight sliders, checkpoint loader (37+ checkpoints), 3 live SVG curves (`Mean Return`, `Success Rate`, `SPS`), and reward-term breakdown. Playwright verified end-to-end (`web_ui_control_idle.png`, `web_ui_training.png`, `0` errors).
- **Upright + under-platform recovery (`runs/level10_gauntlet_upright`, MPS, `5,242,880` steps / `80` upd, `13m8s`, `6,801 sps`):**
  - Added `r_straight` (heading alignment × speed), stronger anti-tilt (`up_y < 0.78`), hull-scrape (`-0.15`) & roof-hit (`-2.0`) penalties, terminal belly-up fail (`25` ticks, `-18.0`), continuous negative reward below deck (`y < -0.15`), balanced lift recovery shaping, and 15% under-platform recovery training spawns.
  - **Measured eval (`64` cars, `seed=9999`, peak before reset):** `mean up_y = 0.999`, `time below deck = 0.00%`, **`WP0–2: 100.0%`**, **`peak_wp mean = 2.00/13, max = 2/13`** (`peak_z = 39.5 m`), `ret -221.81 → +53.13 (upd 60) / +40.98 (upd 80)`.
  - **Under-platform recovery test (`32` cars spawned at `y = -1.8 m` off platform edge):** **`32/32 (100.0%)`** climbed back above `y > 0.3 m` within 5 s.
  - **Trade-off note:** strong tilt/scrape penalties eliminated flipping and wedging completely (`up_y = 0.999`), but made the policy overly cautious at `jump_gap` (vs `max 6/13` for `peri` and `max 13/13` for fovea-only). Live reward-weight sliders in the Web UI let you relax `w_flip`/`w_scrape` or boost `w_progress`/`w_stage` mid-run to push past `WP2`.

### Separated Training Studio & Multi-Stage Curriculum Breakthrough (`15ab9ff`, `level10_gauntlet_master`)
- **Two-page split:** pure 3D Playground (`index.html?live=1`, with `Train UI ↗` link) completely separated from dedicated full-screen **Training Studio** (`train.html`: Top-Down + Side-Elevation `<canvas>` live swarm maps, all 15 PPO hyperparameters, live reward-weight sliders, 5 SVG curves, reward terms, `WP 0..13` funnel, checkpoints table with `Open in 3D ↗`). Both pages Playwright-verified with `0` errors (`split_playground.png`, `split_train_studio.png`).
- **Numba concurrency guard (`86fd74d`):** added `_NUMBA_LOCK` in `live_server.py` after catching `workqueue` concurrent access.
- **`runs/level10_gauntlet_master` (MPS, `7,864,320` steps / `120` upd, `18m22s`, `7,261 sps`):**
  - Balanced anti-stall rewards (`r_stall = -0.06` when `speed < 1.8`, `w_time = 0.015`, `w_progress = 2.5`, `w_stage = 35`, `w_success = 100`, `w_flip = 0.45` @ `up_y < 0.55`, `w_scrape = 0.03`, `w_below = 0.35`, `r_lift` balanced discovery) + **multi-stage curriculum spawns** (`40%` start `WP0`, `50%` safe anchors across all 8 modules, `10%` under-platform recovery; eval 100% from `WP0`).
  - **Training curve:** `train_sr 0.0% -> 0.5% (u30) -> 2.0% (u40) -> 7.5% (u50) -> 13.0% (u70) -> 17.0% (u90) -> 29.5% (u120)` · `eval_sr 0.0% -> 1.6% (u110) -> 6.2% (u120)` · `ret -175.46 -> +403.87`.
  - **64-car deterministic eval from `WP0` (peak before reset):** `FULL FINISH: 3/64 (4.7%)` · `peak_z mean = 88.1 m, max = 167.4 m` · `peak_wp mean = 6.69/13, max = 13/13` · `mean up_y = 0.887` · `time below deck = 0.00%`:
    - `WP 0–5 (flat_run, narrow_slalom, jump_gap, wall_hole air)`: **`100.0%`**
    - `WP 6 (wall_hole floor)`: **`95.3%`**
    - `WP 7 (side_wall_bank wall)`: **`14.1%`** · `WP 8`: **`12.5%`**
    - `WP 9–13 (ceiling_tunnel, curved_ramp, elevated_finish)`: **`9.4%`** (6/64 reached final island — **6× baseline's 1.6%!**)
  - **Under-platform recovery test (`32` cars at `y = -1.8 m`):** `13/32 (40.6%)` climbed above `y > 0.3 m` within 5 s.
  - **Main remaining bottleneck:** `WP 6 -> WP 7` (`95.3% -> 14.1%`, transitioning from `wall_hole` floor up onto the vertical `side_wall_bank` suction wall). Return and SR were still climbing steeply at `upd 120`.

### Full Mega-Gauntlet Solved (`2639b7c`, `level10_gauntlet_master_v2` — **97.7% eval SR!**)
- **Key changes:** added impact-based crash penalty **`w_crash = 2.5`** (penalizes hard collisions with `speed_drop > 3.5 m/s` + `0.25 * speed_drop * any_hull` + `1.6 * hard_crash` on non-stunt sections), raised `w_scrape` (`0.03 -> 0.10`), `roof_hit` (`-1.2 -> -2.5`), `belly_fail` (`-12 -> -16`), and added `--resume` to `ppo.py`/`train.py`.
- **Viewer fixes:** fixed camera pulling (`zoomToCursor`, `screenSpacePanning`, snappy damping `0.14`, yield `Follow`/`Cinematic` immediately on user drag, frame gauntlet midpoint once per level load). Added **Runs & Gemma Explorer** (`runs.html`, `7d2a947`) + multimodal Gemma 4 E2B `outcome_map.png` vision feedback (`8a3982d`; `tune_level9_vision` tied Random `1.6% vs 1.6%`, fixed missing `s1` PNG bug for Round 2+).
- **`runs/level10_gauntlet_master_v2` (resumed from `master/best.pt`, MPS, `+6.55M` steps / `100` upd, `lr=1.5e-4`, `25m58s`, `4,297 sps`):**
  - **Eval SR curve (128-car fixed eval):** `6.2% (start) -> 46.9% (u10) -> 65.6% (u40) -> 89.1% (u50) ->` **`97.7% (u70)`** `-> 96.1% (u100)`.
  - **64-car deterministic eval from `WP 0` (peak before reset):**
    - `best.pt`: **`FULL FINISH: 60/64 (93.8%)`**, `peak_wp mean = 12.89/13, max = 13/13`, `peak_z mean = 160.0 m, max = 167.8 m`, `mean up_y = 0.910`, `below deck = 0.00%`, `hard crashes = 410`.
    - `final.pt`: **`FULL FINISH: 62/64 (96.9%)`**, `peak_wp mean = 12.89/13`, `peak_z mean = 160.2 m, max = 168.1 m`, `mean up_y = 0.892`, `below deck = 0.00%`.
    - **Waypoint funnel:** `WP 0–6 (flat_run, narrow_slalom, jump_gap, wall_hole)`: **`100.0%`** · `WP 7–13 (side_wall_bank, ceiling_tunnel, curved_ramp, elevated_finish)`: **`98.4%`**.
  - **Under-platform recovery test (`32` cars at `y = -1.8 m`):** **`26/32 (81.2%)`** climbed above `y > 0.3 m` within 5 s (doubled from `40.6%`!).

### Exact 3D OBB SAT Physics, Wall-Hit Penalty, Viewer Optimization & Live CLI Streaming (`8742157`, `0b5b6b3`, `5e8f439`, `level10_gauntlet_master_v3`)
- **Exact 15-axis 3D Car-OBB vs Box-OBB SAT (`rocket_car/kernels.py`):** replaced sparse-vertex-only box collisions (which allowed `0.60–0.80 m` thin walls to sit between the `z = ±2.15 m` hull points) with exact `_car_obb_vs_box_sat` (pure `float32`, zero `float64` in compiled IR, `30/30` pytest passed in `2.22 s`).
  - Zero throughput overhead on 4 P-cores (`N=2048` standard arena: `127,744 car-steps/s` vs `126,983` before).
  - Zero CoM-inside-box ticks across full 64-car gauntlet eval.
- **Explicit wall-hit penalty (`rocket_car/levels.py`):** added `w_wall_hit = 0.50` on lateral/front/back hull sensors (`F/B/L/R`) during non-stunt sections alongside `w_crash = 2.5`.
- **Viewer CPU/GPU optimization (`viewer/src/debugger.ts`, `viewer/src/main.ts`):** replaced 60 Hz 832-node `innerHTML` lidar grids with two `<canvas>` `putImageData` buffers (`16×16` & `48×12`), throttled telemetry DOM updates to 10 Hz, capped `pixelRatio <= 1.25`, dropped full-screen `SMAAPass`, halved bloom resolution, set `1024` shadow maps and `preserveDrawingBuffer: false`, and paused `requestAnimationFrame` when `document.hidden`.
- **Real-time CLI training visibility (`5e8f439`):** `rocket_car/ppo.py` atomically writes `runs/.active_train.json` every PPO update; `viewer/vite.config.ts` serves `GET /api/live_train`; `viewer/src/trainApp.ts` polls every `1.5 s` (paused when hidden or WS-active) to render live swarm maps, KPIs, curves, reward terms, and waypoint funnel for any CLI `train.py` run.
- **`runs/level10_gauntlet_master_v3` (resumed from `master_v2/best.pt`, MPS, `+3.93M` steps / `60` upd, `lr=1e-4`, `7m18s`, `9,422 sps`):**
  - **64-car deterministic eval from `WP 0` (exact OBB SAT physics, before vs after):**
    - `v2_before`: `FINISH = 62/64 (96.9%)` · `peak_wp = 12.94/13` · `wall_ticks = 3,992` · `crashes = 480` · `up_y = 0.826` · `below = 0.00%` · under-platform recovery (SAT): `4/32 (12.5%)`
    - `v3_best (u10)`: `FINISH = 61/64 (95.3%)` · `peak_wp = 13.00/13` · `wall_ticks = 3,195` · `crashes = 467` · `up_y = 0.855` · `below = 0.00%` · recovery: `12/32 (37.5%)`
    - **`v3_final (u60)`:** **`FINISH = 62/64 (96.9%)`** · `peak_wp = 12.94/13` · **`wall_ticks = 2,022 (-49.3%!)`** · **`crashes = 391 (-18.5%)`** · **`up_y = 0.883`** · `below = 0.00%` · **under-platform recovery: `23/32 (71.9%)` (+5.75× over `v2` on SAT!)**
  - Live 50-car 3D Playground swapped onto `runs/level10_gauntlet_master_v3/final.pt`.
- **`runs/level10_gauntlet_master_v4` (`eedc3b5`, resumed from `master_v3/final.pt` with hard collision penalties `w_wall_hit = 1.50, w_crash = 6.0 [speed_drop > 2.5 m/s], w_scrape = 0.30, roof_hit = -4.0`, MPS, `+3.93M` steps / `60` upd, `lr=1e-4`, `15m5s`, `4,515 sps`):**
  - **128-car fixed eval SR:** **`99.2%`** (`upd 50/60`, 127/128 — all-time record).
  - **64-car deterministic eval from `WP 0` (exact OBB SAT physics):**
    - `v3_before`: `FINISH = 62/64 (96.9%)` · `peak_wp = 12.94/13` · `wall_ticks = 2,022` · `crashes = 457` · `up_y = 0.883` · `below = 0.00%` · recovery: `23/32 (71.9%)`
    - **`v4_best (u50)`:** **`FINISH = 63/64 (98.4%)`** · **`peak_wp = 13.00/13`** · **`wall_ticks = 1,638 (-19.0% vs v3, -59.0% vs v2)`** · **`crashes = 409 (-10.5%)`** · `up_y = 0.881` · `below = 0.00%` · **under-platform recovery: `32/32 (100.0%!)`**
    - `v4_final (u60)`: `FINISH = 63/64 (98.4%)` · `peak_wp = 13.00/13` · `wall_ticks = 3,098` · `crashes = 389` · `up_y = 0.902` · `below = 0.00%` · recovery: `31/32 (96.9%)`
  - Live 50-car 3D Playground swapped onto `runs/level10_gauntlet_master_v4/best.pt` (with waypoint-routed manual pole clicks, stuck/fallen watchdog, offloaded `sim_loop`, WS keepalive fix, and auto-reconnect `3e4327d`/`95e19f3`).
- **`runs/level10_gauntlet_master_v5` (`94b4649`, resumed from `master_v4/best.pt` with ultra-hard collision penalties `w_wall_hit = 4.0, w_crash = 14.0 [Δv > 1.8 m/s], w_scrape = 0.80, roof_hit = -8.0` + `+80.0` spotless-run bonus, MPS, `+5.24M` steps / `80` upd, `lr=8e-5`, `10m33s`, `8,537 sps`):**
  - **128-car fixed eval SR:** **`100.0%`** (128/128 at both `upd 70` and `upd 80`, return `741.15`).
  - **64-car deterministic eval from `WP 0` (exact OBB SAT physics):**
    - `v4_before`: `FINISH = 63/64 (98.4%)` · `spotless = 0/64` · `wall = 1,638 (wp2=331, wp6=1,078)` · `crashes = 462` · `up_y = 0.881` · `rec = 32/32 (100.0%)`
    - **`v5_best` & `v5_final`:** **`FINISH = 64/64 (100.0%)`** · **`spotless = 63/64 (98.4%!)`** · **`wall = 6 (wp2=0, wp6=0; -99.6% vs v4, -99.85% vs v2!)`** · **`crashes = 2 (-99.6%)`** · **`up_y = 0.960`** · **`rec = 29/32 (90.6%)`**
  - Live 50-car 3D Playground swapped onto `runs/level10_gauntlet_master_v5/best.pt`.
- **Procedural Random Wall-Hole Vision Course (`level11_vision_holes`, `76e47ab`, `b584590`, `b46dc66`, `d1482ce`):** enclosed `24 m × 11 m × 156 m` corridor with 6 procedural walls (`z = 22..132 m`) whose random `(hole_x, hole_y)` openings regenerate in-place every 6 PPO updates (zero Numba recompilation); goal stays fixed on centerline `(0, 2.5, 142)` so navigation relies 100% on `16×16` Fovea + `48×12` 360° Lidar CNN vision (`31/31` pytest passed). Added toggleable **Glass Walls** (`d1482ce`) in 3D Playground for transparent ceiling & outer side walls.
  - Added **speed reward** (`w_speed = 0.14` approach velocity + up to `+100` time-remaining finish bonus + `w_time = 0.05`) and **physics-based thrust-vs-acceleration stuck penalty** (`w_stuck = 1.8` escalating when `total_thrust > 0.35`, `speed < 2.2 m/s`, `accel < 3.5 m/s²`) to both `level10_gauntlet` and `level11_vision_holes`.
  - **Measured runs (`level11_vision_holes`, 4 unseen random layouts `seeds 1001..4004`, 64 cars each):**
    - `v1` (resumed from `master_v5`, no privileged shaping, hard wall penalty from upd 0, `6.55M` steps): `eval_sr = 0.0%`, 4-unseen zero-shot `0.0%`, `mean_walls = 1.80/6`, `wall_ticks = 7,680`.
    - **`v3`** (from scratch, privileged-reward / pure-vision-obs shaping + speed + thrust-stuck, `7.86M` steps / `120` upd, `21m25s`, `6,270 sps`): peaked at **`train_sr = 97.0%` (`ret = 1,093.5`)**, **`eval_sr = 13.3%`** on unseen held-out layout (`seed 55555`); 4-unseen-layouts zero-shot **`v3_final = 5.1%`** (`[0.0%, 6.2%, 3.1%, 10.9%]`), **`mean_walls = 3.05/6`**, `mean_spd = 7.0 m/s`, **`wall_ticks = 1,132` (`-85.3%` vs `v1`!)**.
    - **`v4`** (`42f70d3`, resumed from `v3/best.pt`, 3-update wall randomization, `7.86M` steps / `120` upd, `15m41s`, `8,749 sps`): **`best_eval_sr = 77.3%`** on unseen held-out layout (`seed 55555`); 4-unseen-layouts zero-shot **`v4_best = 38.7%`** (`[21.9%, 87.5%, 6.2%, 39.1%]` — **9× jump over `v3`!**), **`mean_walls = 4.41/6`**, **`mean_spd = 10.4 m/s`**, `wall_ticks = 758` (`-31%`). Live 3D Playground serving `v4/best.pt`.
    - `v5_coordconv` (`9e0de3f`, from scratch with **CoordConv `32+24` + `2.2×` vision weighting** + big full-path speed rewards, `5.24M` steps / `80` upd, `7,401 sps`): climbed `ret 36.1 → 451.8 (u60) / 387.8 (u80)`, `mean_walls = 2.02/6`, 4-unseen zero-shot `2.0%` (needs ~150+ updates from scratch like `v3 → v4`).
- **Procedural 3D World + Random Waypoints (`level12_proc_arena`, `0edf515`):** `72×72 m` arena regenerating 6 random floating islands + 10 random obstacle walls + 4 random bridges + 6 random 3D waypoints every `3` updates, speed-focused (`w_speed = 0.30`, `w_stage = 50 + speed bonus`, `w_success = 250 + 300*time_rem`, `w_stuck = 2.0`), using **CoordConv `32+24` + `2.2×` vision weighting** (`32/32` pytest passed).
  - **`runs/level12_proc_arena_v1`** (from scratch, `6.55M` steps / `100` upd, `4,484 sps`): climbed `ret 11.6 → 395.6 (u70) / 313.9 (u100)`; 4-unseen-worlds zero-shot `0.0%` full 6-waypoint completion, **`mean_wps = 1.30/6`**, `mean_spd = 6.4 m/s`, `wall_ticks = 1,595`.
  - **`runs/level12_proc_arena_v3_1step`** (`978b0b1`, resumed from `v1/final.pt` after switching to short `180`-step **1-target exercises** with distance-normalized `[16, 26] m` sampling and `eff_speed = init_dist / elapsed_s` speed bonus, `6.55M` steps / `100` upd, `20m33s`, `5,404 sps`):
    - Held-out `eval_sr` climbed monotonically `53.9% → 57.0% → 58.6% → 60.2% → 60.9% →` **`61.7%`** (`train_sr` peaked at **`98.0%`**, `ret = 500.5`).
    - 4-unseen-worlds zero-shot 1-step SR: **`63.3%`** (`[59.4%, 57.8%, 70.3%, 65.6%]`, up from `v1_before = 60.9%`), `mean_spd = 6.9 m/s` (up from `6.5 m/s`).
  - **`runs/level12_proc_arena_v5_generalist`** (`5c0ff64`, resumed from `v3_1step/best.pt` with vertical delta `w_vert = 3.5`, `r_lift`, `r_vert_park = -1.2`, 25% random wall/bridge suction exercises, `w_speed = 0.45`, and thruster fuel penalty `w_fuel = 0.12`, `7.86M` steps / `120` upd, `26m36s`, `4,993 sps`):
    - 4-unseen-worlds multi-skill breakdown (`v3_before` → `v5_best` / `v5_final`):
      - **Overall SR (incl. 25% suction):** `53.1% →` **`56.2%`** (`v5_best`) · `train_sr` peaked at `99.0%` (`ret = 563.9`).
      - **`UP` (`Δy > +1.5 m`):** `74.4% →` **`80.5%` (`v5_best`) / `81.5%` (`v5_final`)** (+7.1%).
      - **`DOWN` (`Δy < -1.5 m`):** `59.6% →` **`76.2%` (`v5_best`)** (+16.6%!).
      - **`FLAT`:** `73.4% → 71.3%` · **Speed:** `6.7 → 6.9 / 7.0 m/s`.
      - **Honest gaps:** **`SUCTION = 0.0%`** (ceiling/wall suction requires rolling/inverting flush `< 0.55 m` against a surface while 75% of exercises penalize tilting, and `obs` has no suction-target cue) and **`thr = 0.247 → 0.249`** (`w_fuel = 0.12` was too mild relative to `~500` return). Live 3D Playground swapped onto `runs/level12_proc_arena_v5_generalist/best.pt`.
- **2D XZ Look-Where-You-Move Reward (`41ce985`) & Anti-Idle / Multi-Env Mixed Run (`00d8cff`, `runs/mixed_all_v1`):**
  - Added `_heading_vel_align_xz(quat, vel)` (`w_look = 0.12`, 2D XZ dot product of body `+Z` forward vs horizontal velocity, ignoring `Y`), stronger crash (`w_crash = 10, w_wall_hit = 2`), and escalating anti-sitting-still penalty (`-1.2 * (1 + 0.12 * stuck_steps)` for `speed < 2.5 m/s`).
  - Added 1-click Live Environment & Model switcher (`97f955d`) sorted by highest `eval_sr` (`232d8eb`) to 3D Playground HUD.
  - **`runs/mixed_all_v1`** (sequential 2-update rotation across all 9 environments, `11.8M` steps / `180` upd, `21m5s`, `9,641 sps`, resumed from `level12_v5_generalist/best.pt`):
    - **Result (honest negative result):** `mixed_best = 11.6%` mean across 9 envs (`level8_overtake = 100.0%`, `level12_proc_arena = 4.7%`, others `0.0%`); `mixed_final = 0.3%`.
    - **Root cause:** sequential single-env rotation caused catastrophic forgetting + huge cross-env reward-scale mismatch (`level1_drive` `+20` vs `level11_vision_holes` `-1,500` from `24k` wall/stuck ticks), destabilizing the shared Critic. True multi-env PPO needs **simultaneous mixed minibatches** (`N/K` cars per env inside *every* update) plus normalized per-env reward scales.
  - **`runs/mixed_all_v2_simul`** (`3b21636`, `SimultaneousMixedEnv` running all 9 envs simultaneously inside every rollout step & minibatch + `_RunningReturnScale` per-env return normalization + capped anti-idle escalation, `9.83M` steps / `150` upd = `~1.09M` steps/env, `16m36s`, `10,256 sps`):
    - **Result:** zero catastrophic forgetting — mean 9-env eval SR climbed smoothly `13.9% → 18.8% → 24.7% → 29.9% →` **`31.2%`** (`v2_final` 64-car eval: **`27.3%`**, up from `0.3%` in `v1_final`!).
    - Single unified model solved `level1_drive = 100.0%` (`11.6 m/s`, `look_xz = +0.90`), `level8_overtake = 100.0%` (`14.0–17.3 m/s`, `look_xz = +0.74`), `level12_proc_arena = 45.3%` (`6.4 m/s`), with **positive 2D XZ `look_xz` alignment across all 9/9 environments** (`+0.15..+0.90`) and `-50%` fewer wall hits on `level11` (`24,546 → 12,285`) and `-94%` on `level6` (`1,088 → 64`).
- **Procedural Suction Lab (`level13_suction_lab`), Vertical Nav (`level14_vertical_nav`), & Ultimate Omni-Arena (`level15_omni_proc`) (`29527ef`, `3f7c178`):**
  - Added 3 procedural worlds (`35/35` pytest passed) regenerating in-place across thousands of random worlds: `level13_suction_lab` (3 random ceilings + 4 vertical walls + curved arc ramp), `level14_vertical_nav` (9 staggered decks across 3 height tiers for UP/DOWN overhang nav), and `level15_omni_proc` (all obstacle types combined in one `76×76 m` arena).
  - **Stage 1 (`runs/skills_suction_vert_v1`, simultaneous mixed `level13 + level14`, `7.86M` steps / `120` upd, `10,984 sps`):** broke through on both skills — **`level13_suction_lab = 40.6%` SR (`suc = 0.33`, up from `0.0%`!)**, **`level14_vertical_nav = 64.1%` SR (`8.0 m/s`)**.
  - **Stage 2 (`runs/level15_omni_proc_v1`, resumed from Stage 1, `7.86M` steps / `120` upd, `8,365 sps`):** `best_eval_sr = 44.5%`, 4-unseen omni SR = `53.5%` (`UP 54.9%`, `DOWN 71.4%`, **`SUCTION 42.7%`**, `7.0 m/s`, `look_xz = +0.33`).
  - **PPO curve fix (`3f7c178`) + `runs/level15_omni_proc_v2_clean`** (`_RunningReturnScale` on single-level PPO fixing `vf_loss = 653` drowning out CoordConv CNN gradients, `1024`-episode smoothing removing sawtooth, `ent_coef = 0.0015`, `7.86M` steps / `120` upd, `14m43s`, `9,089 sps`):
    - Held-out `eval_sr` climbed smoothly `10.9% → 28.1% → 36.7% → 39.1% → 46.9% →` **`52.3%`** (still climbing at `upd 120`!).
    - **4-unseen-omni-worlds zero-shot (`v2_best` & `v2_final`):** **`56.2%` overall** (`UP = 59.7%`, `DOWN = 77.1%`, `SUCTION = 37.4%`, **`7.8 m/s`**, **`look_xz = +0.35`**). Live 3D Playground swapped onto `runs/level15_omni_proc_v2_clean/best.pt`.
- **Fast Lidar AABB Culling + MPS On-Device Rollout Buffers/FP16 + `MinGRU` Recurrent Memory Head:**
  - **Lidar fast-path (`rocket_car/kernels.py`):** replaced per-ray `_raycast_world` with `_lidar_batch_kernel` (per-car AABB/arc distance cull + relative AABB bounds precomputed once per car + precomputed `1/dir` + branchless AABB slabs, OBB fallback, zero `float64` in IR). Exact `float32` equivalence across 53,248 rays (`max_abs_diff = 1.19e-7` fovea, `2.38e-7` peri). On `level15_omni_proc` (`N=1024`, 27 boxes + 1 arc, 832 rays/car):
    - `4` P-cores: Lidar `48.98 ms → 30.92 ms` (`1.58×`), full `env.step()` `51.28 ms → 35.50 ms` (`19,970 → 28,842` car-steps/s, `1.44×`).
    - `8` P-cores: Lidar `16.81 ms`, full `env.step()` `29.29 ms → 21.37 ms` (`34,962 → 47,910` car-steps/s, `2.40×` vs old 4-core).
  - **MPS PPO speedup (`rocket_car/ppo.py`):** moved `float16` lidar/peri rollout buffers onto MPS once per update (eliminating 128× CPU gathers & GPU sync stalls/update) + `minibatch_size = 4096` + `torch.autocast("mps", dtype=torch.float16)` (`3.153 s → 2.330 s/update`, `1.35×` faster, `nan=False`).
  - **`MinGRU` recurrent memory head (`rocket_car/ppo.py`, `train.py`, `rocket_car/live_server.py`):** added `MinGRUBlock` (`z_t = sigmoid(W_z x_t), h̃_t = tanh(W_h x_t), h_t = (1-z_t)h_{t-1} + z_t h̃_t`, `mem_dim=128`, negative gate-bias init `-1.5`, residual `[x_t, LayerNorm(h_t)]` into Actor & Critic, sequence-chunked `seq_len=16` PPO updates with exact per-step `done` resets, 100% backward-compatible checkpoint auto-detection, `--memory` CLI flag, live 3D Playground support).
  - **Measured end-to-end 4-update `level15_omni_proc` benchmark (`N=1024`, `T=64`, MPS, `rss=554 MB`, `36/36` pytest passed):**
    - `fast_mlp_4th`: `9,813` sps incl. eval (`11,165` train-only sps, `sim 39.7% / inf 13.4% / upd 46.9%`) vs old `9,089` sps.
    - `fast_mingru_4th`: `9,336` sps incl. eval (`10,013` train-only sps, only `~5%` overhead for full 128-dim recurrent memory!).
    - `fast_mingru_8th`: **`11,645` sps** incl. eval (**`12,447` train-only sps**, `sim 28.6% / inf 14.4% / upd 57.0%`).
- **Anti-Spin + Anti-Orbit Reward Fix (`30f8fdd`) & `runs/level15_omni_proc_v3_mingru` (from scratch, `MinGRU-128`, `7.86M` steps / `120` upd, `10m58s`, `12,030 sps`):**
  - Added quadratic spin damping `r_spin = -0.22 * max(0, |angvel| - 1.2)^2 * non_suc`, closed the under-island orbiting loophole in `r_vert_park` (penalizing `vert_blocked & no_vert_climb` regardless of horizontal speed), and gated `r_look` off when `vert_blocked`.
  - **4-unseen-omni-worlds (`seeds 701..704`, `v2_mlp_old` vs `v3_mingru_best`):**
    - **Spin rate:** `mean |angvel| = 1.30 → 0.63 rad/s` (**`-51.5%`**), high-spin ticks (`> 2.0 rad/s`) **`21.7% → 2.0%`** (**`-90.8%`**, 11× reduction!), wall hits **`1,831 → 1,286`** (**`-29.8%`**).
    - **Navigation (already beats `v2_mlp` from scratch in half the steps!):** `UP = 40.7% → 44.3%`, `DOWN = 72.2% → 76.0%`, `FLAT = 28.2% → 33.4%`.
    - **Honest gap:** `SUCTION = 0.0%` from scratch (vs `50.3%` in `v2_mlp` which had Stage 1 `level13_suction_lab` pre-training), giving `37.9%` overall unseen SR (`39.8%` held-out eval SR, still climbing at `upd 120`). Live 3D Playground updated onto `v3_mingru/best.pt`.
- **Viewer 60fps Fix (`4f181f1`) + Behind-Wall Evasion (`eae4267`) & `runs/level15_omni_proc_v4_mingru` (resumed from `v3_mingru/best.pt`, simultaneous mixed `level13_suction_lab + level15_omni_proc`, `7.86M` steps / `120` upd, `12.5k sps` active):**
  - Capped real `THREE.PointLight`s at 4 per world (`39 → 4` on 27-box omni-arena) + added shortest-arc quaternion `nlerp` & position `lerp` interpolation for 30 Hz → 60/120 Hz live WebSocket updates (`live_server` profiled at `3.89 ms/tick`).
  - Added `wall_wedged` penalty (`-2.5 * esc`) + `front_blocked` hop-over shaping (`+0.12 * vy` when center fovea `< 7 m`).
  - **4-unseen-omni-worlds (`seeds 701..704`, `v2_mlp_old` → `v4_mingru_best`):**
    - **Overall SR:** `48.4% →` **`54.3%`** (`+5.9%`, new best!)
    - **`UP`:** `40.7% →` **`57.0%`** (`+16.3%`!), **`DOWN`:** `72.2% →` **`76.9%`** (`v4_final`: `79.4%`), **`FLAT`:** `28.2% →` **`36.0%`** (`+7.8%`), **`SUCTION`:** `0.0% (v3) →` **`47.7%`**.
    - **Spin (`> 2.0 rad/s`):** `21.7% →` **`4.0%`** (`-81.6%`), **Wall hits:** `1,831 →` **`1,330`** (`-27.4%`). Live 3D Playground swapped onto `v4_mingru/best.pt`.
- **Near-Target Orbit/Hover Penalties (`5de5d1f`) + Direct `llama.cpp` Gemma 4 E2B Backend (`1d3551c`):**
  - Added tunable `r_orbit` (`w_orbit = 0.22`) and `r_hover` (`w_hover = 0.75`) near-target penalties (`dist < 10 m`) in `rocket_car/levels.py` and exposed `w_spin`, `w_orbit`, `w_hover` to Gemma 4 E2B with human-like path `style_goal` + `--resume` fine-tuning support.
  - Built `LlamaCppBackend` directly on `/opt/homebrew/bin/llama-server` (`ggml-org/gemma-4-E2B-it-GGUF:Q4_0` `2.6 GB` + `mmproj-gemma-4-E2B-it-Q8_0.gguf` `532 MB` cached in `~/Library/Caches/llama.cpp/`):
    - `--mmap` + `-ot "per_layer_token_embd\.weight=CPU,token_embd\.weight=CPU"` → **`1,668.00 MiB` (`CPU_Mapped`)** streamed from SSD via OS mmap instead of Metal VRAM.
    - `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 65536 -np 16 --cache-reuse 256 --reasoning-budget 0` → **64K Q8_0 KV cache (`16 × 4,096` slots)** takes only **`306.00 MiB`** (`204 + 102 MiB`) on Metal!
    - **Measured live 16-concurrent structured JSON-schema batch:** `9.97 s` startup, `81.79 s` for 16 concurrent proposals (**`16/16` valid**, `0` fallbacks), auto-terminated via `unload()` before PPO starts.
- **Gemma 4 E2B (`llama.cpp`) vs Random Search Human-Behavior Tuning (`runs/tune_omni_human_v1`, `21m18s`, 2 rounds × 8 candidates, resuming `v4_mingru/best.pt`):**
  - Both Round 1 (`65.8 s`, `vision=off`) and Round 2 (`119.1 s`, `vision=ON` reading `outcome_map.png` via `mmproj`) achieved **`16/16` (100%) valid** JSON-schema proposals with zero fallbacks.
  - **Fixed eval seed (tuning metric):** tie at **`52.3%` vs `52.3%`** (`ret = 785.1` Gemma vs `300.8` Random).
  - **4-unseen-omni-worlds (`seeds 701..704`, 256 cars):**
    - **`gemma_best` (`gemma_r1_s3_c03`, promoted to `runs/level15_omni_proc_v5_gemma/best.pt`):** **`56.6%` overall SR** (NEW ALL-TIME BEST! vs `v4_mingru_base = 54.3%`, `random_best = 53.9%`), **`UP = 73.1%`** (`+16.1%` over `v4` and `+14.0%` over Random!), `DOWN = 75.2%`, `FLAT = 34.0%`, `SUCTION = 47.7%`, `spd = 7.4 m/s`, `air<8m = 85.8%` (vs `87.2%` base / `90.7%` Random).
    - Gemma winning human-behavior weights: `w_look=0.5, w_spin=1.0, w_hover=1.5, w_fuel=0.5, w_wall_hit=5.0, w_crash=25.0, w_flip=3.0, w_suction=6.0`. Live 3D Playground auto-detected `v5_gemma/best.pt`.
- **Land-and-Park Objective Fix (`b3a93f9`) & `runs/level15_omni_proc_v6_land_and_park` (`13m3s`, `10,129 sps`, `7.86M` steps / `120` upd, resumed from `v5_gemma/best.pt`):**
  - Fixed two structural bugs causing the floating swarm around the pole: (1) required `wheels >= 2`, `up_y > 0.80`, `speed < 3.0 m/s` held for `12` ticks (`0.4 s`) at `dist <= 3.5 m` (or `suction >= 0.25` held `10` ticks on suction targets), and (2) gated `idle_stall` to `dist > 4.5 m` so slowing down at the pole is rewarded instead of punished, plus flat-ground airborne/thruster penalties.
  - **4-unseen-omni-worlds (`seeds 701..704`, `v5_gemma_before` → `v6_land_and_park`):**
    - **Strict Land-and-Park SR:** `6.6% →` **`19.1%`** (**`2.9×`**, `UP 0% → 5.9%`, `DOWN 0% → 18.6%`, `SUCTION 26.1% → 47.7%`, climbing steeply at `upd 120`!).
    - **Near-pole speed (`< 6 m`):** `8.1 →` **`4.8 m/s`** (`-40.7%`), **near-pole thrusters:** `0.284 →` **`0.201`** (`-29.2%`), **airborne `< 6 m`:** `95.7% →` **`81.8%`** (`-13.9%`).
    - **High-spin (`> 2 rad/s`):** `6.2% →` **`2.8%`** (`-54.8%`), **wall hits:** `2,398 →` **`1,398`** (`-41.7%`). Live 3D Playground auto-loaded `v6_land_and_park/best.pt`.
- **`level11_vision_holes_v6_explore` (`1cb93a6`, `16m39s`, `11,913 sps`, `11.8M` steps / `180` upd, resumed from `v5_coordconv/best.pt`) + 3D Playground Reward Inspector:**
  - Upgraded `level11_vision_holes`: `5×` stronger `w_look = 0.65`, `2×+` stronger `w_wall_hit = 4.5` / `w_crash = 20.0`, `4×` harsher `idle_stall = -2.20 * esc` (`speed < 3.5 m/s` before goal), frontier exploration bonus `r_explore = +1.2 * delta_max_z * (1 - wall_hit)`, and `--ent-coef 0.004`.
  - **4-unseen-corridors zero-shot (`seeds 801..804`, `v5_coordconv` → `v6_explore`):**
    - **Zero-shot SR:** `0.0% →` **`63.3%`** (`[57.8%, 65.6%, 67.2%, 62.5%]` — beats previous record `v4`'s `38.7%` by `+24.6%`!).
    - **Nose-velocity alignment (`look_xz`):** `+0.23 →` **`+0.69`** (`3×`), **Speed:** `5.1 →` **`10.2 m/s`** (`2×`), **Wall hits:** `5,385 →` **`514`** (**`-90.5%`**, `10.5×` cleaner!).
  - Added 3D Playground live reward overlays (`Rewards` toggle), car count buttons (`1 · 5 · 10 · 30 · 50 · All`), click-on-car tracking (`select_car`), and a live color-coded per-category reward breakdown table (`Category | Tick | Total`) computed directly from `LEVEL_SPECS[level]` in `live_server.py`.
- **3s Post-Target Freeze (`fd9d3b7`) + Failure-Weighted Map Replay (`ec9677e`) & `runs/mixed_hard_v1_weighted` (`21m30s`, `9,237 sps`, `11.8M` steps / `180` upd, resumed from `v7_1hr/best.pt`):**
  - Added `_PrioritizedMapBank` (replays lowest-SR procedural seeds `65%` of the time + `35%` fresh maps) and `SimultaneousMixedEnv.env_sample_weights()` (`w_k ∝ (1 - SR_k)^1.5 + 0.12`).
  - **4-arena unseen-world eval (`seed 901`, `64` cars/arena):**
    - `v7_1hr_omni` (`300` upd on `level15` land-and-park): **MEAN `40.2%`** — `level11 = 0.0% (spd 4.1, look +0.07)`, `level13 = 34.4% (+0.21)`, **`level14 = 76.6% (+0.33)`**, **`level15 = 50.0% strict ParkSR (+0.23)`** (7.6× over `v5_gemma`!).
    - `mixed_hard_v1_weighted` (`180` upd across all 4 arenas): **MEAN `35.5%`** — improved **`look_xz` across all 4/4 arenas** (`+0.52`, `+0.32`, `+0.36`, `+0.31`), `level11` speed `4.1 → 10.8 m/s`, `level13` `34.4% → 35.9%`; `level11` stayed `0%` because `2.9M` steps on `level11` wasn't enough to clear the 6-wall corridor (`v6_explore` needed `~11M` steps), pulling gradient away from `level14/15` (`64.1%` / `42.2%`).
- **`2×`-Parameter `MinGRU-192` + `384×384` Scaling Test (`72ff1bd`, `runs/level15_omni_proc_v8_2x_params`, `636,835` params, `27m39s`, `9,509 sps`, `15.7M` steps / `240` upd from scratch):**
  - MPS micro-benchmark: `2.05×` params (`310k → 637k`) has identical inference (`6.91 → 6.74 ms`), `+17%` update (`51.4 → 60.4 ms`), and only `-5.8%` end-to-end throughput (`10,129 → 9,509 sps`)!
  - **4-unseen-omni-worlds (`seeds 701..704`, strict Land-and-Park `v7_1hr [1×, 540u]` vs `v8_2x [2×, 240u from scratch]`):**
    - `v7_1hr (1×, 540u)`: **`ParkSR = 48.0%`** (`UP 60.7%`, `DN 56.4%`, `FL 29.2%`, `SUC 47.7%`), `air<6m = 49.7%`, `near_spd = 4.9 m/s`, `thr<6m = 0.206`, `look = +0.26`, `spin>2 = 2.1%`, `walls = 1,214`.
    - `v8_2x (2×, 240u scratch)`: `ParkSR = 23.0%` (`UP 18.9%`, **`DN 60.3%`**, `FL 12.0%`, `SUC 0.0%` — no suction pre-train yet), **`air<6m = 48.8%`**, **`near_spd = 3.3 m/s`**, **`thr<6m = 0.173`**, **`look = +0.32`**, **`spin>2 = 0.8%`** (cleanest ever!), **`walls = 1,021`** (fewest ever!).
- **`3.52M`-Parameter Non-Vision Brain (`1024×1024` MLP + `MinGRU-512`, compact `25.8k` vision) + Pure-`fp16` L2 Mirror & Sync-Free MPS (`36beb11`, `31c46aa`):**
  - `N = 2048` concurrency (`12.79 ms` = `160,181` car-infs/s on MPS `fp16` `7.0 MB` weights vs `35.89 ms` CPU), sync-once-per-epoch MPS updates (`mb = 8192`).
  - **`runs/all15_3_5M_dynamic_2hr`** (clean from scratch across **all 15 environments simultaneously**, dynamic failure-weighted loss + `_PrioritizedMapBank`, `57.7M` steps / `440` upd, **`1h 38m 05s`**, sustained **`9,832 sps`**!): climbed `0.6% → 28.7% → 37.5% → 40.6% →` **`43.5%` mean eval SR across all 15 environments** (`ret = 150.92`, still climbing). Chained directly into 4-hour continuation `runs/all15_3_5M_dynamic_6hr` (`141.6M` additional steps).
  - **`runs/all15_3_5M_dynamic_6hr`** (resumed from `2hr/best.pt`, `141.6M` steps / `1,080` upd → **`199.2M` cumulative steps**, **`3h 21m 34s`**, sustained **`11,724 sps`**! Fixed `load_checkpoint` & `resume_from` to auto-detect `hidden_dim` from `actor.0.weight`):
    - **Peak 15-Env Mean Eval SR:** **`63.3%`** (`64`-car deterministic eval across all 15 envs: **`59.8%` mean SR**!):
      - **`100.0%` SR on 6 arenas:** `level1_drive`, `level2_wall_jump`, **`level4_hole`** (`17.8 m/s`, `look +0.92`), **`level5_slit`** (`14.5 m/s`), `level7_parking`, `level8_overtake` (`27.7 m/s`, `look +0.94`).
      - **Complex 3D worlds:** **`level9_pole_chase = 96.9%`**, **`level14_vertical_nav = 85.9%`** (new record!), `level12_proc_arena = 45.3%`, `level10_gauntlet = 34.4%`, `level15_omni_proc = 34.4%` (`look +0.32`, `spin>2 = 3.2%`).
      - **Honest 0% gaps:** `level3_flip`, `level6_ceiling`, `level13_suction_lab` (inverted stunts conflicting with anti-flip penalties on the other 12 arenas) and `level11_vision_holes` (`look +0.82`, `7.7 m/s`). Live 3D Playground auto-loaded `all15_3_5M_dynamic_6hr/best.pt`.
  - **`runs/level15_3_5M_recovery_master`** (`94edf78`, resumed from `all15_3_5M_dynamic_6hr/best.pt`, `31.46M` steps / `240` upd, **`1h 09m 58s`**, `7,506 sps`, cosine LR `2.5e-4 → 3.75e-5`, `_PrioritizedMapBank`, 25% random mid-air/tilted/moving recovery spawns, fixed floor `mode==2` wall-hole target, `240`-tick episodes, suction deprioritized on `level15`):
    - **Peak Fixed Eval SR:** **`61.7%`** (`upd 225`, `train_sr = 99.1%`, `ret = 468.54` at `upd 240`).
    - **4-unseen-omni-worlds (`seeds 701..704`, 256 cars, `all15_dynamic_6hr` → `level15_recovery_master`):**
      - **Overall Strict `ParkSR`:** `50.4% →` **`63.3%`** (**`+12.9%`**, NEW ALL-TIME RECORD!)
      - **Per-mode SR:** **`UP` `43.8% → 54.7%`** (`+10.9%`), **`DOWN` `54.7% → 65.6%`** (`+10.9%`), **`HOLE` `51.6% → 64.1%`** (`+12.5%`), **`RECOVERY` `51.6% → 68.8%`** (`+17.2%`!).
      - **Driving & landing quality:** **`air<6m` `51.2% → 40.3%`** (`-10.9%`, cleanest ever), **`near_spd` `4.55 → 4.08 m/s`** (`-10.3%`), `look_xz = +0.35`, **`spin>2` `5.5% → 4.7%`** (`-14.5%`), **wall collisions `3,475 → 2,280`** (**`-34.4%`**).
      - Fixed `_find_latest_checkpoint` in `rocket_car/live_server.py` to match `metrics.json["level"]` as well as run prefix so `--checkpoint auto` loads `runs/level15_3_5M_recovery_master/best.pt`.
- **Static WebAssembly Demo (`web-wasm/`, GitHub-Pages-ready, zero backend):**
  - **Architecture:** Custom C++17 → Emscripten (`em++ 7.0.5`) WASM engine (`sim_engine.cpp` 120 Hz rigid-body/SAT/Lidar + `nn_infer.cpp` Actor-only `RCN1` per-channel INT8 inference), Vite + Three.js mobile-first frontend (`base: "./"`, no `SharedArrayBuffer`/COOP-COEP required).
  - **HUD & controls:** Click/tap floor to move target, Orbit/Follow toggle (world-up yaw-projected Follow camera with instant snap on switch), `1`/`15` cars toggle (default `15`), desktop-only reset icon `↻` (`R`), strictly **2 floating glass pills** on mobile (top-left map picker, top-right Orbit/Follow + `1`/`15` cars).
  - **Exported INT8 `RCN1` models (`web-wasm/scripts/export_int8.py`):**
    - `omni_v7.bin` (`level15_omni_proc_v7_1hr/best.pt`): `190,944 B` raw / `179,279 B` gz (`max_diff=0.02936`, 64-car SR **45.3% FP32 → 53.1% INT8**)
    - `vision_holes_v6.bin` (`level11_vision_holes_v6_explore/best.pt`): `127,192 B` raw / `119,135 B` gz (`max_diff=0.01323`, 64-car SR **57.8% FP32 → 54.7% INT8**)
    - `gauntlet_v5.bin` (`level10_gauntlet_master_v5/best.pt`): `103,536 B` raw / `97,729 B` gz (`max_diff=0.02260`, 64-car SR **100.0% FP32 → 100.0% INT8**)
  - **Measured `web-wasm/dist/` sizes:** `engine.wasm` `74,935 B` raw / `34,160 B` gz; `engine.js` `11,451 B` raw / `3,832 B` gz; `maps.json` (6 maps) `14,639 B` raw / `2,537 B` gz; `index-*.js` `623,979 B` raw / `158,062 B` gz; `index-*.css` `4,380 B` raw / `1,643 B` gz; `index.html` `3,128 B` raw / `1,285 B` gz. **Initial load (with `omni_v7.bin`):** **`380,798 B` (`371.9 KiB`) gzipped** (all dist files including lazy models: `1,154,184 B` raw / `597,662 B` gz).
  - **C++/WASM parity & benchmarks (`web-wasm/scripts/bench_wasm.mjs`):**
    - Native C++ vs Python/PyTorch (`N=8`): reset `pos=0, obs=5.96e-8, lidar=5.59e-9`; 40 random steps `pos=9.54e-7, wc=0, col=0`; INT8 NN (`5` steps) `omni_v7=1.01e-6`, `vision_holes_v6=7.15e-7`, `gauntlet_v5=7.75e-7`.
    - Free fall `0.50 s`: `drop=1.2297m` (ideal `1.2263m`, `err=0.0034m`); resting `2.0 s`: `y=0.7299m`, `4/4` wheels.
    - `N=1`: `0.117 ms` physics+lidar + `0.113 ms` INT8 NN = **`0.229 ms/tick`**
    - `N=15`: `1.868 ms` physics+lidar + `1.564 ms` INT8 NN = **`3.432 ms/tick`** (**10.3%** of 33.3 ms budget)
    - `N=50`: `5.668 ms` physics+lidar + `4.954 ms` INT8 NN = **`10.622 ms/tick`** (**31.9%** of 33.3 ms budget)
  - **Playwright verification fixes:** Fixed `level15_omni_proc` spawn overlap (`[0, 0.72, -12]` → `[22.0, 0.72, -4.0]`, 0 overlaps across all 6 maps incl. `spawnPosNoise`) & Orbit camera (`[34.0, 22.0, -24.0] → [10.0, 2.5, 4.0]`), added inline SVG favicon (eliminated 404), switched default car count `1 → 15`, and projected Follow camera onto XZ plane with instant snap. Re-verified **0 HTTP/console/page errors**, `car0Pos[1] > 0.7` on all 6 maps, canvas click goal move (`17.363 m`), and visually checked desktop + mobile screenshots.
  - **GitHub Pages deploy:** Build with `npm --prefix web-wasm run build` and publish `web-wasm/dist/` directly (e.g., `gh-pages` branch or GitHub Actions `actions/upload-pages-artifact` pointing to `web-wasm/dist`).
