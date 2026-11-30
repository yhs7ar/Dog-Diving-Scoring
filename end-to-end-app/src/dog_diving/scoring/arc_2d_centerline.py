"""``arc_2d_centerline`` — centerline-pinned 2-D image-space parabola."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from dog_diving import trajectory as _trajectory
from dog_diving.pool import calib as _calib
from dog_diving.pool import homography as _homography
from dog_diving.pool import intersection as _inter
from dog_diving.pool import lens as _lens
from dog_diving.pool import plane as _plane

from . import contract
from .arc_2d import DEFAULT_N_POINTS, DEFAULT_SELECTION, MIN_POINTS, _select

METHOD = "arc_2d_centerline"
SPLASH_MARGIN_FT = 5.0
FIT_WEIGHT_SCHEMES = ("uniform", "recency_linear", "recency_exp",
                      "recency_hard", "conf", "conf_recency")
FIT_WEIGHT_EPS = 1e-9


def _centerline_ft(plane_doc: dict) -> tuple[float, float, float] | None:
    """``(y_min, y_max, yc)`` world feet from extent, else plane corners, else ``None``."""
    extent = plane_doc.get("extent") or {}
    y_min = extent.get("y_min")
    y_max = extent.get("y_max")
    if y_min is None or y_max is None:
        plane_block = plane_doc.get("plane") or {}
        corners = plane_block.get("corners") or {}
        length_ft = plane_block.get("length_ft")
        width_ft = plane_block.get("width_ft")
        if corners and length_ft is not None and width_ft is not None:
            ys = [float(_plane.corner_world(tag, float(length_ft), float(width_ft))[1])
                  for tag in corners]
            y_min, y_max = float(min(ys)), float(max(ys))
        else:
            return None
    y_min, y_max = float(y_min), float(y_max)
    return y_min, y_max, (y_min + y_max) / 2.0


def _real_roots(a: float, b: float, c: float) -> list[float]:
    """Real roots of ``a*x^2 + b*x + c = 0``."""
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return []
        return [float(-c / b)]
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return []
    sq = float(np.sqrt(disc))
    return [float((-b + sq) / (2.0 * a)), float((-b - sq) / (2.0 * a))]


def _fit_weights(sel: Sequence[dict], scheme: str | None,
                 param: float | int | None = None) -> list[float] | None:
    """Per-point fit weights for ``sel`` (frame order); ``None`` = unweighted."""
    if scheme in (None, "uniform"):
        return None
    if scheme not in FIT_WEIGHT_SCHEMES:
        raise ValueError(f"unknown fit_weight scheme {scheme!r}; known: {FIT_WEIGHT_SCHEMES}")
    n = len(sel)
    rank = np.arange(n, dtype=float)
    if scheme == "recency_linear":
        w = rank + 1.0
    elif scheme == "recency_exp":
        lam = float(param) if param is not None else 1.0
        w = np.exp(lam * (rank - (n - 1)))
    elif scheme == "recency_hard":
        k = int(param) if param is not None else max(1, n // 2)
        w = np.where(rank >= n - k, 1.0, FIT_WEIGHT_EPS)
    elif scheme == "conf":
        w = np.asarray([float(p.get("kp_conf") or 1.0) for p in sel], dtype=float)
    else:
        conf = np.asarray([float(p.get("kp_conf") or 1.0) for p in sel], dtype=float)
        w = conf * (rank + 1.0)
    return np.maximum(w, FIT_WEIGHT_EPS).tolist()


def arc_2d_centerline(points: Sequence[dict], plane_doc: dict | None,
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
        result["warnings"].append("no pool centerline in plane_doc")
        return result
    _y_min, _y_max, yc = cl
    result["fit"]["centerline_yc_ft"] = yc

    sel = _select(list(points), selection, n_points)
    result["fit"]["n_selected"] = len(sel)
    if len(sel) < MIN_POINTS:
        result["status"] = "few_points"
        result["warnings"].append(f"selected {len(sel)} points; {METHOD} needs >= {MIN_POINTS}")
        return result

    last_x = float(sel[-1]["x"])
    traj_version = config.get("traj_version")
    fit_weight = config.get("fit_weight")
    weights = _fit_weights(sel, fit_weight, config.get("fit_weight_param"))
    fit = _trajectory.fit_centerline(sel, w, h, min_points=MIN_POINTS, x_end=last_x,
                                     version=traj_version, weights=weights)
    curve, contact, coeffs = fit["curve"], fit["contact"], fit["coeffs"]
    if coeffs is None:
        result["status"] = "no_fit"
        result["warnings"].append("parabola fit rejected (insufficient x-span or fit failure)")
        return result

    xs = np.asarray([float(p["x"]) for p in sel])
    ys = np.asarray([float(p["y"]) for p in sel])
    raw = fit["raw_coeffs"]
    resid = raw["a"] * xs * xs + raw["b"] * xs + raw["c"] - ys
    result["fit"].update({
        "coeffs": coeffs,
        "traj_version": fit["version"],
        "parabola_flipped": bool(fit["flipped"]),
        "parabola_linear": bool(fit["linear_fallback"]),
        "n_points_used": len(sel),
        "n_curve_points": len(curve),
        "curve": [[float(px), float(py)] for px, py in curve],
        "selected_px": [[float(p["x"]), float(p["y"])] for p in sel],
        "selected_frames": [int(p["frame"]) for p in sel],
        "curve_space": "px",
        "rms_px": float(np.sqrt(np.mean(resid * resid))),
        "contact_px": list(contact) if contact else None,
        "last_point_frame": int(sel[-1]["frame"]),
        "fit_weight": fit_weight,
    })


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

    A = coeffs["a"] * line[1]
    B = coeffs["b"] * line[1] + line[0]
    C = coeffs["c"] * line[1] + line[2]
    roots = _real_roots(A, B, C)
    if not roots:
        result["status"] = "no_crossing"
        result["warnings"].append("the fitted parabola does not reach the pool centerline")
        return result

    margin = SPLASH_MARGIN_FT
    entry_px: tuple[float, float] | None = None
    best_x = float("-inf")
    for xr in roots:
        yr = coeffs["a"] * xr * xr + coeffs["b"] * xr + coeffs["c"]
        pxu = _lens.undistort_points(np.array([[xr, yr]], dtype=float), lens)[0]
        XY = _homography.apply_homography_inv(
            H, np.array([[pxu[0], pxu[1]]], dtype=float))
        Xw = float(XY[0, 0])
        if (x0 - margin) <= Xw <= (x1 + margin) and Xw > best_x:
            best_x = Xw
            entry_px = (float(xr), float(yr))

    if entry_px is None:
        result["status"] = "no_crossing"
        result["warnings"].append(
            f"no centerline crossing within the pool extent [{x0:.1f}, {x1:.1f}] ft")
        return result

    result["fit"].update({
        "crossing_x_px": float(entry_px[0]),
        "crossing_y_px": float(entry_px[1]),
        "crossing_side": "down_pool",
        "n_crossings": len(roots),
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
    result["entry_frame"] = None
    if entry.get("flags", {}).get("outside_extent"):
        result["warnings"].append("entry maps OUTSIDE the plane's extent")
    if entry_px[0] < 0 or entry_px[0] > w:
        result["warnings"].append("centerline crossing extrapolated outside the frame")
    return result
