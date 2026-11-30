"""traj_centerline_1.1 — the trajectory centerline, always opening toward the bottom edge.

Version 1.0 (``dog_diving.trajectory.fit_parabolic_trajectory``) is the fork's
unconstrained ``np.polyfit(y ~ x, deg=2)``.  1.1 mirrors concave-up fits (``a < 0``)
about their apex so both branches descend toward the water, while keeping ``raw_coeffs``
for honest residual/RMS reporting.  1.0 remains selectable via ``fit_centerline(version=...)``.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Sequence

import numpy as np

from . import trajectory as _trajectory

VERSION = "traj_centerline_1.1"
VERSION_1_0 = "traj_centerline_1.0"

_ALIASES = {
    "1.0": VERSION_1_0, "v1.0": VERSION_1_0, VERSION_1_0: VERSION_1_0,
    "traj_centerline_1_0": VERSION_1_0,
    "1.1": VERSION, "v1.1": VERSION, VERSION: VERSION,
    "traj_centerline_1_1": VERSION,
}

OPEN_TOWARD = "bottom"
_FAIL = {"curve": None, "contact": None, "coeffs": None, "linear_fallback": False}


def canonical_version(version: str | None) -> str:
    """``version`` -> the canonical string; raises on an unknown one."""
    if version is None:
        return VERSION
    key = str(version).strip()
    try:
        return _ALIASES[key]
    except KeyError:
        raise ValueError(
            f"unknown trajectory centerline version {version!r}; "
            f"known: {VERSION_1_0}, {VERSION}"
        ) from None


def apex(coeffs: Mapping[str, float]) -> tuple[float, float]:
    """``(x_v, y_v)`` of ``y = a x^2 + b x + c``."""
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    if a == 0.0:
        return 0.0, c
    xv = -b / (2.0 * a)
    return xv, c - b * b / (4.0 * a)


def opens_toward(coeffs: Mapping[str, float] | None) -> str | None:
    """``"bottom"`` / ``"top"`` / ``None`` — which edge the open ends face."""
    if not coeffs:
        return None
    a = float(coeffs["a"])
    if a > 0:
        return "bottom"
    if a < 0:
        return "top"
    return None


def open_down(coeffs: Mapping[str, float]) -> dict[str, float]:
    """Mirror ``y = a x^2 + b x + c`` about its apex when ``a < 0``."""
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    if a >= 0.0:
        return {"a": a, "b": b, "c": c}
    return {"a": -a, "b": -b, "c": c - (b * b) / (2.0 * a)}


def _walk(coeffs: Mapping[str, float], x_first: float, frame_width: int, frame_height: int,
          step: int, x_end: float | None) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    """1.0's ±3 px walk, with start column clamped into the frame."""
    curve: list[tuple[int, int]] = []
    contact: tuple[int, int] | None = None
    curr_x = min(max(int(x_first), 0), max(int(frame_width) - 1, 0))
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    while 0 <= curr_x < int(frame_width):
        curr_y = a * curr_x * curr_x + b * curr_x + c
        if curr_y >= float(frame_height) - 1.0:
            contact = (int(curr_x), int(frame_height) - 1)
            curve.append(contact)
            break
        if curr_y >= 0.0:
            curve.append((int(curr_x), int(curr_y)))
        curr_x += step
        if x_end is not None and ((step > 0 and curr_x > int(x_end)) or
                                  (step < 0 and curr_x < int(x_end))):
            ex = int(x_end)
            curve.append((ex, int(a * ex * ex + b * ex + c)))
            break
    return curve, contact


def _weighted_parabola(x: np.ndarray, y: np.ndarray, weights: Sequence[float]) -> dict[str, float]:
    """Weighted least-squares parabola ``y = a x^2 + b x + c``."""
    a_mat = np.vstack([x * x, x, np.ones_like(x)]).T
    w_sqrt = np.sqrt(np.asarray(weights, dtype=float))
    coef, *_ = np.linalg.lstsq(a_mat * w_sqrt[:, None], y * w_sqrt, rcond=None)
    return {"a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2])}


def _weighted_fit(points: Sequence[Any], weights: Sequence[float],
                  frame_width: int, frame_height: int, *,
                  min_points: int, x_span_min_px: float,
                  x_end: float | None) -> tuple[list[tuple[int, int]] | None,
                                                tuple[int, int] | None,
                                                dict[str, float] | None]:
    pts = list(points)
    if len(pts) < int(min_points):
        return None, None, None
    if len(weights) != len(pts):
        raise ValueError(f"weights length {len(weights)} != points length {len(pts)}")
    if isinstance(pts[0], Mapping):
        x = np.asarray([float(p["x"]) for p in pts], dtype=np.float64)
        y = np.asarray([float(p["y"]) for p in pts], dtype=np.float64)
    else:
        x = np.asarray([float(p[0]) for p in pts], dtype=np.float64)
        y = np.asarray([float(p[1]) for p in pts], dtype=np.float64)
    if float(np.max(x) - np.min(x)) < float(x_span_min_px):
        return None, None, None
    try:
        coeffs = _weighted_parabola(x, y, weights)
    except Exception:  # noqa: BLE001
        return None, None, None
    dx = float(x[-1] - x[0])
    step = _trajectory.EXTRAPOLATE_STEP_PX if dx >= 0 else -_trajectory.EXTRAPOLATE_STEP_PX
    curve, contact = _walk(coeffs, float(x[0]), int(frame_width), int(frame_height), step, x_end)
    return curve, contact, coeffs


def fit_centerline(
    points: Sequence[Any],
    frame_width: int,
    frame_height: int,
    *,
    version: str | None = VERSION,
    min_points: int = _trajectory.PARABOLA_MIN_POINTS,
    x_span_min_px: float = _trajectory.X_SPAN_MIN_PX,
    x_end: float | None = None,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Fit the centerline and, on 1.1, guarantee the open ends point at the bottom edge."""
    ver = canonical_version(version)
    pts = list(points)
    if weights is None:
        raw_curve, raw_contact, raw_coeffs = _trajectory.fit_parabolic_trajectory(
            pts, int(frame_width), int(frame_height),
            min_points=min_points, x_span_min_px=x_span_min_px, x_end=x_end)
    else:
        raw_curve, raw_contact, raw_coeffs = _weighted_fit(
            pts, weights, int(frame_width), int(frame_height),
            min_points=min_points, x_span_min_px=x_span_min_px, x_end=x_end)

    if raw_coeffs is None:
        why = (f"the fit's gates rejected {len(pts)} point(s) (needs >= {min_points} points and "
               f"an x-span of >= {float(x_span_min_px):g} px)")
        return {**_FAIL, "raw_coeffs": None, "flipped": False, "opens_toward": None,
                "version": ver, "note": why}

    if ver == VERSION_1_0:
        return {"version": ver, "curve": raw_curve, "contact": raw_contact,
                "coeffs": dict(raw_coeffs), "raw_coeffs": dict(raw_coeffs),
                "flipped": False, "linear_fallback": False,
                "opens_toward": opens_toward(raw_coeffs), "note": ""}

    drawn = open_down(raw_coeffs)
    flipped = bool(float(raw_coeffs["a"]) < 0.0)
    if not pts:
        return {**_FAIL, "raw_coeffs": dict(raw_coeffs), "flipped": flipped,
                "opens_toward": OPEN_TOWARD, "version": ver, "note": "no points to walk"}
    x = np.asarray([float(p["x"]) if isinstance(p, Mapping) else float(p[0]) for p in pts])
    dx = float(x[-1] - x[0])
    step = _trajectory.EXTRAPOLATE_STEP_PX if dx >= 0 else -_trajectory.EXTRAPOLATE_STEP_PX

    if not flipped and len(raw_curve or ()) >= 2:
        return {"version": ver, "curve": raw_curve, "contact": raw_contact,
                "coeffs": drawn, "raw_coeffs": dict(raw_coeffs),
                "flipped": False, "linear_fallback": False,
                "opens_toward": opens_toward(drawn), "note": ""}

    curve, contact = _walk(drawn, float(x[0]), int(frame_width), int(frame_height), step, x_end)
    if len(curve) <= 1 and len(raw_curve or ()) > 1:
        y = np.asarray([float(p["y"]) if isinstance(p, Mapping) else float(p[1]) for p in pts])
        slope, intercept = np.polyfit(x, y, 1)
        flat = {"a": 0.0, "b": float(slope), "c": float(intercept)}
        curve, contact = _walk(flat, float(x[0]), int(frame_width), int(frame_height), step, x_end)
        return {"version": ver, "curve": curve, "contact": contact, "coeffs": flat,
                "raw_coeffs": dict(raw_coeffs), "flipped": flipped, "linear_fallback": True,
                "opens_toward": opens_toward(flat),
                "note": "mirrored arc left bottom edge at first sample — drew linear fit"}
    return {"version": ver, "curve": curve, "contact": contact, "coeffs": drawn,
            "raw_coeffs": dict(raw_coeffs), "flipped": flipped, "linear_fallback": False,
            "opens_toward": opens_toward(drawn), "note": ""}
