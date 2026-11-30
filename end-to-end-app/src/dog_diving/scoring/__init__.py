"""Versioned scoring package for ``end-to-end-app``."""
from . import calibrate_output, contract, registry, single_view, two_view
from .arc_2d import arc_2d
from .arc_2d_centerline import arc_2d_centerline
from .traj_1_2 import traj_1_2

registry.register("arc_2d", arc_2d)
registry.register("arc_2d_centerline", arc_2d_centerline)
registry.register("traj_1_2", traj_1_2)

__all__ = [
    "calibrate_output",
    "contract",
    "registry",
    "single_view",
    "two_view",
    "arc_2d",
    "arc_2d_centerline",
    "traj_1_2",
]
