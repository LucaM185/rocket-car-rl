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
