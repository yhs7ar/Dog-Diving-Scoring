"""``traj_time_2d`` — the time-domain 2-D trajectory, scored against the pool centerline.

The ``y(x)`` parabola every other method fits is **multi-valued on vertical jumps**:
image x is not monotonic (18-07 runs x 1579→1127 while y 885→383), so ``y = f(x)``
cannot be fitted there at all.  Frames are uniformly spaced, so this method instead
fits the flight as a pair of quadratics in centred time,

    x(t) = cx2·tc² + cx1·tc + cx0
    y(t) = cy2·tc² + cy1·tc + cy0          tc = t − mean(t)

each of which is single-valued.  This is the same ``x(t), y(t)`` quadratic form the
3-D route already uses in :func:`dog_diving.trajectory.robust_parabola`, but here as a
plain unweighted least-squares fit (matching the other methods' ``np.polyfit``, not
RANSAC — M1 showed RANSAC strips points the centerline crossing needs).

The entry is where that parametric curve crosses the *image of the pool centerline*
(the identical centerline-intersection rule as :mod:`arc_2d_centerline`): substituting
``x(tc), y(tc)`` into the centerline image line's equation gives a quadratic in ``tc``
whose real roots are candidate crossing frames; the landing is the root with the
**largest world X that still lies within the pool** (far edge + splash margin).  This
removes the ``y(x)`` multi-valued failure mode (ROADMAP-v2 T3 / M6) and yields the
waterline-crossing *frame* for free.

The ``traj_1_2`` concave-up gate (``coeffs["a"] < 0``) is a property of the ``y(x)``
parametrisation and does not port: a time-domain fit has two quadratics and no single
``a``.  No arch gate is applied here — the multi-valued failure the gate was guarding
against is gone by construction.  (Measured in M6; add a time-domain arch gate only if
the A/B shows it is needed.)
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from dog_diving.pool import calib as _calib
from dog_diving.pool import homography as _homography
from dog_diving.pool import intersection as _inter
from dog_diving.pool import lens as _lens

from . import contract
from .arc_2d import DEFAULT_N_POINTS, DEFAULT_SELECTION, MIN_POINTS, _select
from .arc_2d_centerline import SPLASH_MARGIN_FT, _centerline_ft, _real_roots

METHOD = "traj_time_2d"

#: How many sample points the Compare overlay curve draws across the fitted span.
CURVE_SAMPLES = 64


def traj_time_2d(points: Sequence[dict], plane_doc: dict | None,
                 config: dict[str, Any]) -> dict[str, Any]:
    selection = config.get("selection", DEFAULT_SELECTION)
    n_points = config.get("n_points", DEFAULT_N_POINTS)
    frame_size = config.get("frame_size")
    result = contract.new_result(METHOD, {
        "n_points": n_points, "selection": selection, "frame_size": frame_size})

    if not plane_doc or not (plane_doc.get("plane") or {}):
        result["status"] = "no_calibration"
        result["warnings"].append("no plane document — the distance needs the plane homography")
        return result
    if not frame_size or len(frame_size) != 2:
        result["status"] = "error"
        result["warnings"].append("config['frame_size'] must be [width, height]")
        return result
    w, h = int(frame_size[0]), int(frame_size[1])

    lens = _calib.lens_from_document(plane_doc)
    pose = _calib.pose_from_document(plane_doc)
    water = _calib.water_from_document(plane_doc)
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)

    cl = _centerline_ft(plane_doc)
    if cl is None:
        result["status"] = "error"
        result["warnings"].append(
            "no pool centerline — extent has no y_min/y_max and the plane has no corners/width")
        return result
    _y_min, _y_max, yc = cl
    result["fit"]["centerline_yc_ft"] = yc

    sel = _select(list(points), selection, n_points)
    result["fit"]["n_selected"] = len(sel)
    if len(sel) < MIN_POINTS:
        result["status"] = "few_points"
        result["warnings"].append(f"selected {len(sel)} points; {METHOD} needs >= {MIN_POINTS}")
        return result

    t = np.asarray([float(p["frame"]) for p in sel], dtype=float)
    xs = np.asarray([float(p["x"]) for p in sel], dtype=float)
    ys = np.asarray([float(p["y"]) for p in sel], dtype=float)

    # A quadratic in centred time has three unknowns per axis, so it needs >= 3
    # DISTINCT frames (a repeated frame makes the design rank-deficient).
    if len(set(t.tolist())) < 3:
        result["status"] = "no_fit"
        result["warnings"].append(
            "fewer than 3 distinct frames — a time-domain quadratic is undetermined")
        return result

    t_ref = float(t.mean())
    tc = t - t_ref
    try:
        cx = np.polyfit(tc, xs, 2)
        cy = np.polyfit(tc, ys, 2)
    except Exception:                                            # noqa: BLE001
        result["status"] = "no_fit"
        result["warnings"].append("time-domain fit failed")
        return result

    # 2-D residual distance (px), the time-domain analogue of rms_px.
    resid = np.hypot(xs - np.polyval(cx, tc), ys - np.polyval(cy, tc))

    # Sample the fitted curve across the selected flight's frame span, in frame
    # order, for the Compare overlay (curve_space="px").
    t_grid = np.linspace(float(t.min()), float(t.max()), CURVE_SAMPLES)
    tc_grid = t_grid - t_ref
    curve = [[float(np.polyval(cx, tc_grid[i])), float(np.polyval(cy, tc_grid[i]))]
             for i in range(CURVE_SAMPLES)]

    result["fit"].update({
        "coeffs": {"t_ref": t_ref,
                   "x": [float(v) for v in cx], "y": [float(v) for v in cy]},
        "curve_space": "px",
        "n_points_used": len(sel),
        "n_curve_points": CURVE_SAMPLES,
        "curve": curve,
        "selected_px": [[float(p["x"]), float(p["y"])] for p in sel],
        "selected_frames": [int(p["frame"]) for p in sel],
        "rms_px": float(np.sqrt(np.mean(resid * resid))),
        "last_point_frame": int(sel[-1]["frame"]),
    })

    # --- the centerline image line, in the raw pixel space the fit lives in ---
    # (identical construction to arc_2d_centerline, so the two crossing rules can
    # never drift apart).
    extent = plane_doc.get("extent") or {}
    x0 = float(extent.get("x_min", 0.0))
    plane_block = plane_doc.get("plane") or {}
    x1 = float(extent.get("x_max") or plane_block.get("length_ft") or 50.0)
    px_und = _homography.apply_homography(
        H, np.array([[x0, yc], [x1, yc]], dtype=float))
    px_raw = _lens.distort_points(px_und, lens)
    p0, p1 = px_raw[0], px_raw[1]
    line = np.cross(np.array([p0[0], p0[1], 1.0]), np.array([p1[0], p1[1], 1.0]))
    result["fit"]["centerline_line_px"] = [
        [float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]]

    # --- substitute x(tc), y(tc) into line·[x, y, 1] = 0 -> a quadratic in tc ---
    A = line[0] * cx[0] + line[1] * cy[0]
    B = line[0] * cx[1] + line[1] * cy[1]
    C = line[0] * cx[2] + line[1] * cy[2] + line[2]
    roots_tc = _real_roots(float(A), float(B), float(C))
    if not roots_tc:
        result["status"] = "no_crossing"
        result["warnings"].append("the fitted trajectory does not reach the pool centerline")
        return result

    # entry = the down-pool crossing (largest world X) *within the pool* — the same
    # landing-side rule as arc_2d_centerline: the pool extent, not a detection,
    # identifies the landing side; the other root is a far extrapolation.
    margin = SPLASH_MARGIN_FT
    entry_px: tuple[float, float] | None = None
    best_x = float("-inf")
    n_crossings = 0
    for tc_root in roots_tc:
        xr = float(np.polyval(cx, tc_root))
        yr = float(np.polyval(cy, tc_root))
        pxu = _lens.undistort_points(np.array([[xr, yr]], dtype=float), lens)[0]
        XY = _homography.apply_homography_inv(
            H, np.array([[pxu[0], pxu[1]]], dtype=float))
        Xw = float(XY[0, 0])
        if (x0 - margin) <= Xw <= (x1 + margin):
            n_crossings += 1
            if Xw > best_x:
                best_x = Xw
                entry_px = (xr, yr)

    if entry_px is None:
        result["status"] = "no_crossing"
        result["warnings"].append(
            "no centerline crossing within the pool extent "
            f"[{x0:.1f}, {x1:.1f}] ft — the fitted trajectory reaches the centerline "
            "only outside the pool")
        return result

    result["fit"].update({
        "crossing_x_px": float(entry_px[0]),
        "crossing_y_px": float(entry_px[1]),
        "crossing_side": "down_pool",
        "n_crossings": n_crossings,
    })

    entry = _inter.entry_coordinate(pose, water, entry_px, homography=H,
                                    extent=plane_doc.get("extent"), lens=lens)
    if entry.get("X_ft") is None:
        result["status"] = "no_crossing"
        result["warnings"].extend(entry.get("notes") or ["the entry point could not be mapped"])
        return result

    result["entry_px"] = [float(entry_px[0]), float(entry_px[1])]
    result["x_px"] = float(entry["x_px"])
    result["y_px"] = float(entry["y_px"])
    result["distance_in"] = float(entry["distance_in"])
    result["distance_ft"] = float(entry["X_ft"])
    result["entry_frame"] = None  # the entry is an extrapolated crossing, not a real frame
    if entry.get("flags", {}).get("outside_extent"):
        result["warnings"].append("entry maps OUTSIDE the plane's extent")
    if entry_px[0] < 0 or entry_px[0] > w:
        result["warnings"].append("centerline crossing extrapolated outside the frame")
    return result


# The registry validates ``res["method"] in contract.METHODS`` on the way out; keep the two in
# agreement here so a renamed key cannot silently pass validation.
assert METHOD in contract.METHODS
