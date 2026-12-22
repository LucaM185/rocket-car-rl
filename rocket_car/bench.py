"""Benchmark & bottleneck profiler for the vectorized Numba rocket car simulator."""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
import numba
import numpy as np

from rocket_car import RocketCarSim, SimConfig, WorldGeometry
from rocket_car.config import ACT_DIM


def sim_array_bytes(sim: RocketCarSim) -> int:
    """Exact NumPy buffer bytes allocated per RocketCarSim instance."""
    arrays = [
        sim.pos, sim.quat, sim.vel, sim.angvel,
        sim.wheel_comp, sim.wheel_contact, sim.wheel_spin, sim.wheel_steer,
        sim.suction_strength, sim.suction_normal, sim.thruster_level,
        sim.hull_collision,
        sim.prev_action, sim.step_count, sim.rng_state,
        sim.obs, sim.rew, sim.terminated, sim.truncated, sim.done,
    ]
    return sum(a.nbytes for a in arrays)


def process_rss_mb() -> float:
    """Process peak RSS in MiB (macOS ru_maxrss is in bytes, Linux in KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def bench_once(
    num_cars: int,
    n_threads: int,
    world: WorldGeometry,
    cfg: SimConfig,
    n_steps: int = 120,
) -> tuple[float, float, int]:
    """Returns (total_car_steps_per_sec, ticks_per_sec_per_car, array_bytes)."""
    numba.set_num_threads(n_threads)
    sim = RocketCarSim(num_cars=num_cars, world=world, config=cfg, seed=42, auto_reset=True)
    rng = np.random.default_rng(42)
    actions = rng.uniform(-1.0, 1.0, size=(num_cars, ACT_DIM)).astype(np.float32)

    # Warmup JIT + thread pool
    for _ in range(5):
        sim.step(actions)

    t0 = time.perf_counter()
    for _ in range(n_steps):
        sim.step(actions)
    elapsed = time.perf_counter() - t0
    total_sps = (num_cars * n_steps) / elapsed
    per_car_tps = n_steps / elapsed
    return total_sps, per_car_tps, sim_array_bytes(sim)


def run_benchmark(arena: str, steps: int) -> None:
    cfg = SimConfig()
    world = WorldGeometry.flat_platform() if arena == "flat" else WorldGeometry.standard_arena()
    max_threads = os.cpu_count() or 1
    car_counts = [256, 1024, 2048, 4096, 8192]
    thread_counts = list(range(1, max_threads + 1))

    # Warmup JIT before timing and threading_layer query
    _ = bench_once(256, 1, world, cfg, n_steps=5)

    print(
        f"\n=== RocketCarSim Benchmark | arena={arena} "
        f"(boxes={len(world._boxes)}, arcs={len(world._arcs)}) ==="
    )
    print(
        f"policy_hz={cfg.policy_hz:.0f} | physics_hz={cfg.physics_hz:.0f} | "
        f"substeps/car-step={cfg.substeps} | max_threads={max_threads} | "
        f"numba_threading={numba.threading_layer()}"
    )

    print("\nTotal throughput (car-steps / sec):")
    header = f"{'Threads':>7} |" + "".join(f" {'N=' + str(n):>12}" for n in car_counts)
    print(header)
    print("-" * len(header))

    best_sps = 0.0
    best_cfg = (0, 0)
    per_car_table: dict[int, list[float]] = {}
    mem_by_n: dict[int, int] = {}

    for th in thread_counts:
        row = f"{th:>7} |"
        per_car_table[th] = []
        for n in car_counts:
            sps, tps_car, nbytes = bench_once(n, th, world, cfg, n_steps=steps)
            mem_by_n[n] = nbytes
            per_car_table[th].append(tps_car)
            if sps > best_sps:
                best_sps = sps
                best_cfg = (th, n)
            row += f" {sps:>12,.0f}"
        print(row)

    print("-" * len(header))
    print(
        f"Peak: {best_sps:,.0f} car-steps/sec "
        f"({best_sps * cfg.substeps:,.0f} physics-substeps/sec) "
        f"at threads={best_cfg[0]}, N={best_cfg[1]}"
    )

    print("\nPer-car rate (policy ticks/sec per car; multiply by 4 for physics Hz/car):")
    print(header)
    print("-" * len(header))
    for th in thread_counts:
        row = f"{th:>7} |" + "".join(f" {tps:>12,.1f}" for tps in per_car_table[th])
        print(row)

    print("\nMemory footprint (contiguous float32 SoA buffers):")
    for n in car_counts:
        b = mem_by_n[n]
        print(f"  N={n:>4}: {b / (1024 * 1024):6.3f} MiB ({b / n:.1f} bytes/car)")
    print(f"  Process peak RSS: {process_rss_mb():.1f} MiB")

    # Effective DRAM bandwidth estimate at peak
    bytes_per_car_step = (mem_by_n[best_cfg[1]] / best_cfg[1]) * 2.0  # read + write once per policy step
    bw_gb_s = (best_sps * bytes_per_car_step) / 1e9
    print(f"  Est. state/obs memory traffic at peak: {bw_gb_s:.2f} GB/s (M1 Pro DRAM ~200 GB/s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RocketCarSim throughput and RAM.")
    parser.add_argument(
        "--arena",
        choices=["flat", "standard", "both"],
        default="both",
        help="World geometry to benchmark (default: both).",
    )
    parser.add_argument("--steps", type=int, default=120, help="Policy steps per measurement.")
    args = parser.parse_args()

    if args.arena == "both":
        run_benchmark("flat", args.steps)
        run_benchmark("standard", args.steps)
    else:
        run_benchmark(args.arena, args.steps)


if __name__ == "__main__":
    main()
