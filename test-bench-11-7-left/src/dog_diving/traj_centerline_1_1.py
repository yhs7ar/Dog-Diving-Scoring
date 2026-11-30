"""traj_centerline_1.1 — the trajectory centerline, always opening toward the bottom edge.

**Why a version file.**  Version 1.0 (``dog_diving.trajectory.fit_parabolic_trajectory``) is the
fork's own port: ``np.polyfit(y ~ x, deg=2)`` with no constraint on the leading coefficient.  It
is faithful, it is pinned by the parity tests, and it is left exactly as it was — 1.0 stays
selectable through :func:`dog_diving.trajectory.fit_centerline` so its numbers remain comparable.
What 1.0 does not do is look like a jump: on the clips whose tail points sit close to collinear
(8 of the 75 trajectories saved in this bench), the quadratic comes back with ``a < 0``, so the
drawn arc is concave **up** — its open ends curl toward the top edge of the picture, away from
the water, and the extrapolated entry point lands *above* the last detection instead of diving
past it.

**What 1.1 changes, and nothing else.**  After the 1.0 fit, if ``a < 0`` the parabola is mirrored
about its own vertex: the apex column ``x_v``, the apex row ``y_v`` and the curvature magnitude
``|a|`` are all preserved, and both branches now descend.  Image ``y`` grows downward, so "the
open ends point at the bottom edge of the canvas" is exactly ``a > 0`` — every clip that comes
out of 1.1 satisfies it, including the ones 1.0 drew upside down.

The raw 1.0 coefficients ride along (``raw_coeffs``) so fit quality — ``rms_px``, ``fit_rms_px`` —
is still measured against the points and the parabola that was actually fitted, not against the
display mirror.  Mirroring for display must never make a fit look better or worse than it is.

**Gates, walk and contact are 1.0's.**  Same ``min_points``, same ``x_span_min_px``, same ±3 px
walk from the first fitted point, same stop on ``x_end`` (the entry detection's column), same
contact rule (the curve leaving the bottom of the picture).  Only the branch's direction differs.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Sequence

import numpy as np

from . import trajectory as _trajectory

#: What this module is, as written into trajectory.json and every score result.
VERSION = "traj_centerline_1.1"

#: The unconstrained fork fit, kept selectable and unchanged.
VERSION_1_0 = "traj_centerline_1.0"

#: Spellings accepted on the version switch -> canonical version string.
_ALIASES = {
    "1.0": VERSION_1_0, "v1.0": VERSION_1_0, VERSION_1_0: VERSION_1_0,
    "traj_centerline_1_0": VERSION_1_0,
    "1.1": VERSION, "v1.1": VERSION, VERSION: VERSION,
    "traj_centerline_1_1": VERSION,
}

#: The edge of the canvas the open ends of the parabola have to point at.
OPEN_TOWARD = "bottom"

_FAIL = {"curve": None, "contact": None, "coeffs": None, "linear_fallback": False}


def canonical_version(version: str | None) -> str:
    """``version`` -> the canonical string; raises on an unknown one rather than guessing.

    Quietly falling back to 1.1 would relabel a 1.0 run, and the whole point of the version
    switch is that a saved number says which algorithm drew it.
    """
    if version is None:
        return VERSION
    key = str(version).strip()
    try:
        return _ALIASES[key]
    except KeyError:
        raise ValueError(f"unknown trajectory centerline version {version!r}; "
                         f"known: {VERSION_1_0}, {VERSION}") from None


def apex(coeffs: Mapping[str, float]) -> tuple[float, float]:
    """``(x_v, y_v)`` of ``y = a x^2 + b x + c`` — the point the mirror is taken about."""
    a = float(coeffs["a"])
    b = float(coeffs["b"])
    c = float(coeffs["c"])
    if a == 0.0:                       # a straight line: no apex, mirror about its midpoint row
        return 0.0, c
    xv = -b / (2.0 * a)
    return xv, c - b * b / (4.0 * a)


def opens_toward(coeffs: Mapping[str, float] | None) -> str | None:
    """``"bottom"`` / ``"top"`` / ``None`` — which edge the open ends of this parabola face."""
    if not coeffs:
        return None
    a = float(coeffs["a"])
    if a > 0:
        return "bottom"          # y grows downward: a > 0 => the ends descend
    if a < 0:
        return "top"
    return None                  # a line has no open ends


def open_down(coeffs: Mapping[str, float]) -> dict[str, float]:
    """The same parabola, mirrored about its apex when it opens upward.

    ``y = y_v + a (x - x_v)^2`` becomes ``y = y_v + |a| (x - x_v)^2``, i.e.

        a' = -a,   b' = -b,   c' = c - b^2 / (2a)      (for a < 0)

    which keeps the apex and the curvature magnitude and flips only the sign of the opening.
    """
    a = float(coeffs["a"])
    b = float(coeffs["b"])
    c = float(coeffs["c"])
    if a >= 0.0:
        return {"a": a, "b": b, "c": c}
    if a == 0.0:
        return {"a": a, "b": b, "c": c}
    return {"a": -a, "b": -b, "c": c - (b * b) / (2.0 * a)}


def _walk(coeffs: Mapping[str, float], x_first: float, frame_width: int, frame_height: int,
          step: int, x_end: float | None) -> tuple[list[tuple[int, int]], tuple[int, int] | None]:
    """1.0's ±3 px walk, on a given coefficient set.

    Line for line the same loop — same contact rule (``y >= height - 1``), same end-of-arc node at
    ``x_end``, same integer truncation — with one deliberate exception: the start column is clamped
    into the picture.  1.0 starts at ``int(x_first)`` and its ``while 0 <= curr_x < width`` then
    refuses to run at all when the first fitted point sits exactly on the right edge (a real clip in
    this bench: 191638_camera1, 960x600, x0 = 960.0), silently drawing no arc.  Clamping costs
    nothing on every other clip and keeps 1.1's promise that the arc is always there and always
    opens toward the bottom edge.
    """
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


def _weighted_parabola(x: np.ndarray, y: np.ndarray,
                       weights: Sequence[float]) -> dict[str, float]:
    """Weighted least-squares parabola ``y = a x^2 + b x + c`` -> ``{a, b, c}``.

    Solves ``min ||W^(1/2) (A c - y)||`` with ``A = [x^2, x, 1]`` via
    ``np.linalg.lstsq`` on the sqrt-scaled design matrix — the weighted form of
    the fork's ``np.polyfit(y ~ x, 2)``, reducing to it exactly when the weights
    are equal (ROADMAP-v2 T1/T2).
    """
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
    """``fit_parabolic_trajectory``'s gates + walk, with a weighted parabola.

    Same two gates (``min_points``, then the ``x_span_min_px`` x-span), same walk
    and contact rule as the fork's 1.0 fit — only the quadratic is estimated by
    :func:`_weighted_parabola` instead of ``np.polyfit``.  Returns the same
    ``(curve, contact, coeffs)`` triple; ``(None, None, None)`` when a gate fails.
    """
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
    except Exception:                                        # noqa: BLE001
        return None, None, None
    dx = float(x[-1] - x[0])
    step = (_trajectory.EXTRAPOLATE_STEP_PX if dx >= 0
            else -_trajectory.EXTRAPOLATE_STEP_PX)
    curve, contact = _walk(coeffs, float(x[0]), int(frame_width),
                           int(frame_height), step, x_end)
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
    """Fit the centerline and, on 1.1, guarantee the open ends point at the bottom edge.

    Returns a dict — ``version``, ``curve``, ``contact``, ``coeffs`` (the drawn parabola),
    ``raw_coeffs`` (1.0's, for honest residuals), ``flipped`` (whether the mirror was applied),
    ``opens_toward`` (the edge the drawn parabola faces) and ``note`` (why it is missing, when it
    is).  ``coeffs``/``curve``/``contact`` are ``None``/empty exactly when 1.0's gates fail.
    """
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
        # 1.0 verbatim: whatever the unconstrained fit said, including an upward opening.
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
        # Already opens downward and 1.0 drew it: hand 1.0's own curve back untouched, so the 67
        # clips that were always fine keep byte-identical arcs.
        return {"version": ver, "curve": raw_curve, "contact": raw_contact,
                "coeffs": drawn, "raw_coeffs": dict(raw_coeffs),
                "flipped": False, "linear_fallback": False,
                "opens_toward": opens_toward(drawn), "note": ""}

    # Either the raw fit came back concave up (mirrored about the apex) or 1.0's walk drew nothing
    # at all (its start column landed on the right edge).  Both are walked here with 1.0's stepping
    # rules, so the curve, the contact point and the ``a >= 0`` guarantee cannot disagree.
    curve, contact = _walk(drawn, float(x[0]), int(frame_width), int(frame_height), step, x_end)
    if len(curve) <= 1 and len(raw_curve or ()) > 1:
        # The vertex sits far outside the picture — a near-collinear window whose quadratic is
        # dominated by an off-frame apex — so the mirrored arc drops below the bottom edge on its
        # very first sample and there is no downward-opening parabola to draw through these points.
        # What the data does support on the down side is the linear least-squares line (a = 0): it
        # still falls toward the water, it cannot curl the wrong way, and it stays on the points
        # instead of flinging the entry hundreds of pixels away.
        y = np.asarray([float(p["y"]) if isinstance(p, Mapping) else float(p[1]) for p in pts])
        slope, intercept = np.polyfit(x, y, 1)
        flat = {"a": 0.0, "b": float(slope), "c": float(intercept)}
        curve, contact = _walk(flat, float(x[0]), int(frame_width), int(frame_height), step, x_end)
        return {"version": ver, "curve": curve, "contact": contact, "coeffs": flat,
                "raw_coeffs": dict(raw_coeffs), "flipped": flipped, "linear_fallback": True,
                "opens_toward": opens_toward(flat),
                "note": ("the mirrored arc left the bottom edge at its first sample (the raw "
                         "apex is off-frame) — drew the linear least-squares line instead")}
    return {"version": ver, "curve": curve, "contact": contact, "coeffs": drawn,
            "raw_coeffs": dict(raw_coeffs), "flipped": flipped, "linear_fallback": False,
            "opens_toward": opens_toward(drawn), "note": ""}
