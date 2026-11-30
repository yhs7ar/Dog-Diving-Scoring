"""Pixel ↔ water-plane geometry for the pre-bake stage (features F1–F5).

The plane document's ``homography`` maps **world feet** to **undistorted pixels**
(``H`` is fitted downstream of the lens model), so the pixel → world direction
undistorts first and then applies ``H⁻¹`` — the same order ``arc_2d_centerline``
uses when it maps a crossing back to feet.  Every rule in
``PLAN-autodeselection.md`` §4 is stated in world feet for exactly this reason:
feet are camera-independent, pixels are not.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from dog_diving.pool import calib as _calib
from dog_diving.pool import homography as _homography
from dog_diving.pool import lens as _lens

#: Extent fallbacks when a plane document carries no ``extent`` block.
DEFAULT_LENGTH_FT = 50.0


@dataclass(frozen=True)
class PlaneFrame:
    """A clip's water-plane mapping plus the frame it lives in."""

    H: np.ndarray
    Hi: np.ndarray
    lens: Any
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    width: int
    height: int

    @property
    def yc(self) -> float:
        """Pool centreline in world feet: ``(y_min + y_max) / 2``."""
        return 0.5 * (self.y_min + self.y_max)

    def as_dict(self) -> dict[str, Any]:
        return {"x_min": self.x_min, "x_max": self.x_max, "y_min": self.y_min,
                "y_max": self.y_max, "yc": self.yc, "width": self.width,
                "height": self.height}


def _extent_bounds(plane_doc: dict) -> tuple[float, float, float, float] | None:
    """``(x_min, x_max, y_min, y_max)`` in world feet, extent first, corners second."""
    ext = plane_doc.get("extent") or {}
    block = plane_doc.get("plane") or {}
    x_min = ext.get("x_min")
    x_max = ext.get("x_max")
    y_min = ext.get("y_min")
    y_max = ext.get("y_max")
    if x_max is None:
        x_max = block.get("length_ft")
    if y_min is None or y_max is None:
        from dog_diving.pool import plane as _plane
        corners = block.get("corners") or {}
        length = block.get("length_ft")
        width = block.get("width_ft")
        if corners and length is not None and width is not None:
            ys = [float(_plane.corner_world(tag, float(length), float(width))[1])
                  for tag in corners]
            y_min, y_max = float(min(ys)), float(max(ys))
        elif width is not None:
            y_min, y_max = 0.0, float(width)
    if x_min is None:
        x_min = 0.0
    if x_max is None:
        x_max = DEFAULT_LENGTH_FT
    return float(x_min), float(x_max), float(y_min), float(y_max)


def plane_frame(plane_doc: dict | None, frame_size: Sequence[int] | None) -> PlaneFrame | None:
    """Build a :class:`PlaneFrame`, or ``None`` when the document cannot support one.

    A clip with no plane has no world-frame feature; callers then fall back to the
    pixel-only rules (A2/A4) rather than inventing a homography.
    """
    if not plane_doc or not (plane_doc.get("plane") or plane_doc.get("homography")):
        return None
    if not plane_doc.get("homography"):
        return None
    bounds = _extent_bounds(plane_doc)
    if bounds is None:
        return None
    if not frame_size or len(frame_size) != 2:
        size = plane_doc.get("image_size") or (plane_doc.get("plane") or {}).get("frame_shape")
        if not size or len(size) != 2:
            return None
        frame_size = size
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    try:
        lens = _calib.lens_from_document(plane_doc)
    except Exception:                                        # pragma: no cover - defensive
        lens = None
    x_min, x_max, y_min, y_max = bounds
    return PlaneFrame(H=H, Hi=Hi, lens=lens, x_min=x_min, x_max=x_max,
                      y_min=y_min, y_max=y_max,
                      width=int(frame_size[0]), height=int(frame_size[1]))


def px_to_world(pf: PlaneFrame, px: float, py: float) -> tuple[float, float] | None:
    """Raw pixel → world feet on the water plane (undistort, then ``H⁻¹``)."""
    pt = np.asarray([[float(px), float(py)]], dtype=float)
    if pf.lens is not None:
        pt = _lens.undistort_points(pt, pf.lens)
    world = _homography.apply_homography_inv(pf.H, pt)
    X, Y = float(world[0, 0]), float(world[0, 1])
    if not (np.isfinite(X) and np.isfinite(Y)):
        return None
    return X, Y


def world_to_px(pf: PlaneFrame, X: float, Y: float) -> tuple[float, float] | None:
    """World feet → raw pixel (``H``, then the lens's forward distortion)."""
    px = _homography.apply_homography(pf.H, np.asarray([[float(X), float(Y)]], dtype=float))
    if pf.lens is not None:
        px = _lens.distort_points(px, pf.lens)
    u, v = float(px[0, 0]), float(px[0, 1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return u, v


def edge_px(pf: PlaneFrame, px: float, py: float) -> float:
    """Distance in pixels to the nearest frame border (``min(x, W-1-x, y, H-1-y)``)."""
    return float(min(px, pf.width - 1 - px, py, pf.height - 1 - py))


def edge_frac(pf: PlaneFrame, px: float, py: float) -> float:
    """Edge distance normalised by the shorter frame side."""
    return edge_px(pf, px, py) / float(min(pf.width, pf.height))


def in_pool(pf: PlaneFrame, X: float, Y: float) -> bool:
    """Inside the water rectangle (``y`` with half a foot of slack, ``x`` from the dock)."""
    return (pf.y_min - 0.5) <= Y <= (pf.y_max + 0.5) and pf.x_min <= X <= pf.x_max


def region(pf: PlaneFrame, Y: float) -> str:
    """``water`` when ``Y`` is past the pool centreline, else ``dock``."""
    return "water" if Y > pf.yc else "dock"


def d_center_ft(pf: PlaneFrame, Y: float) -> float:
    """``|y_ft − yc|`` — the railing / centreline / lane-line signature (F2)."""
    return abs(float(Y) - pf.yc)


def behind_dock_ft(X: float) -> float:
    """``max(0, −x_ft)`` — how far behind the dock edge a keypoint projects (F3)."""
    return max(0.0, -float(X))
