"""The scoring package — the standardized, pluggable scoring-method registry.

The bench's one extension point: a scoring method is a single function
conforming to :func:`contract.validate`, registered here.  ``arc_2d`` is the v1
method; ``arc_2d_centerline`` scores against the pool centerline; ``traj_centerline_1_1``
is the centerline entry on the always-open-down 1.1 trajectory; ``traj_1_2`` is the
centerline entry on the unconstrained 1.0 trajectory that refuses concave-up fits;
``arc_3d`` and ``pc_route`` are reserved slots for later.
"""
from . import calibrate_output, contract, registry, two_view
from .arc_2d import arc_2d
from .arc_2d_centerline import arc_2d_centerline
from .traj_centerline_1_1 import traj_centerline_1_1
from .traj_1_2 import traj_1_2
from .traj_time_2d import traj_time_2d

registry.register("arc_2d", arc_2d)
registry.register("arc_2d_centerline", arc_2d_centerline)
registry.register("traj_centerline_1_1", traj_centerline_1_1)
registry.register("traj_1_2", traj_1_2)
registry.register("traj_time_2d", traj_time_2d)

__all__ = ["calibrate_output", "contract", "registry", "two_view", "arc_2d",
           "arc_2d_centerline", "traj_centerline_1_1", "traj_1_2", "traj_time_2d"]
