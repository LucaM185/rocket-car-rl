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
- **Core topology:** Peak occurs at **7–8 threads** (the 8 P-cores); 9–10 threads drop throughput ~15–20% because static `prange` stalls P-cores waiting for the 2 slower E-cores. Default `numba_threads=8`.
- **Dispatch overhead:** ~124 µs/call (`workqueue` wakeup on 8 threads) — ~11% of step time at `N=2048` on standard arena, ~6% at `N=4096`.
- **Primary limit:** Pure scalar FP32 compute in ray-vs-geometry and hull contact loops (1.97M–3.52M car-steps/s, well above the 1M target).
