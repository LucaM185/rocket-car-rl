"""Rocket car vectorized Numba rigid-body simulator and RL stack."""

from .config import SimConfig, ThreadConfig, configure_threads
from .world import WorldGeometry
from .sim import RocketCarSim, OBS_DIM, ACT_DIM

__all__ = [
    "SimConfig",
    "ThreadConfig",
    "configure_threads",
    "WorldGeometry",
    "RocketCarSim",
    "OBS_DIM",
    "ACT_DIM",
]
