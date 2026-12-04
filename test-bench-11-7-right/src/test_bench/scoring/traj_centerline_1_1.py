"""``traj_centerline_1_1`` — the 1.1 trajectory, scored against the pool centerline.

The 1.1 fit guarantees the drawn parabola always opens toward the bottom edge of the canvas
(see :mod:`dog_diving.traj_centerline_1_1`).  The entry point is where that fitted parabola
crosses the *image of the pool centerline*, taking the in-pool landing root — the same crossing
rule as :mod:`arc_2d_centerline`, but pinned to the ``traj_centerline_1.1`` fit so the numbers
stay on 1.1 whatever the default becomes.

The v1 ``arc_2d`` entry rule (the fitted curve's terminal point) flings the entry out past the
pool's extent on a long extrapolation, where the homography diverges; pinning the entry to the
pool centerline is the physically meaningful landing and generalises across clips.

Thin by design: it delegates to :func:`arc_2d_centerline.arc_2d_centerline` with
``traj_version`` pinned to 1.1, then relabels the ``method``/``route`` fields so the results
table and the registry see this key rather than ``arc_2d_centerline``.  No crossing logic lives
here, so the two can never drift apart.
"""
from __future__ import annotations

from typing import Any, Sequence

from dog_diving import traj_centerline_1_1 as _v11

from . import contract
from .arc_2d_centerline import arc_2d_centerline

METHOD = "traj_centerline_1_1"


def traj_centerline_1_1(points: Sequence[dict], plane_doc: dict | None,
                        config: dict[str, Any]) -> dict[str, Any]:
    """Score ``points`` with the 1.1 fit and the centerline-intersection entry."""
    res = arc_2d_centerline(points, plane_doc, {**dict(config), "traj_version": _v11.VERSION})
    res["method"] = METHOD
    res["route"] = METHOD
    return res


# The registry validates ``res["method"] in contract.METHODS`` on the way out; keep the two in
# agreement here so a renamed key cannot silently pass validation.
assert METHOD in contract.METHODS
