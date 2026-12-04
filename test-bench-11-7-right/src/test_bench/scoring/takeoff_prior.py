"""M1 (NOSE-PHYSICS): Pool-parallel takeoff angle & launch-speed ballistic prior.

Opt-in regularizer for ``traj_1_2`` (enabled via ``config["takeoff_prior"] = True``).
Off by default so baseline ``traj_1_2`` and legacy ``last_n`` are bit-identical.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from dog_diving.pool import calib as Cmod
from dog_diving.pool import homography as Hmod
from dog_diving.pool import intersection as Imod
from dog_diving.pool import lens as Lmod

from . import contract
from .arc_2d import DEFAULT_N_POINTS, DEFAULT_SELECTION, _select
from .arc_2d_centerline import SPLASH_MARGIN_FT, _centerline_ft, _real_roots


def pool_basis(plane_doc: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return unit ``(u_pool, v_up)`` image-space basis vectors from ``plane_doc``."""
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
    lens = Cmod.lens_from_document(plane_doc)
    pts_u = Hmod.apply_homography(H, np.array([[0.0, 10.5], [35.0, 10.5]], dtype=float))
    pts_r = Lmod.distort_points(pts_u, lens) if lens is not None else pts_u
    u = pts_r[1] - pts_r[0]
    u = u / np.linalg.norm(u)
    v = np.array([-u[1], u[0]], dtype=float)
    if v[1] > 0:
        v = -v
    return u, v


def slope_from_theta(theta_rad: float, u_pool: np.ndarray, v_up: np.ndarray) -> float | None:
    """Convert pool-parallel pitch angle ``theta_rad`` to image-space slope ``dy/dx``."""
    d = math.cos(theta_rad) * u_pool + math.sin(theta_rad) * v_up
    if abs(float(d[0])) < 1e-6:
        return None
    return float(d[1] / d[0])


def fit_prior_parabola(
    sel: Sequence[dict[str, Any]],
    s0: float | None = None,
    lam_slope: float = 0.0,
    a_prior: float | None = None,
    lam_a: float = 0.0,
) -> tuple[float, float, float] | None:
    """Fit ``y(x) = a*x^2 + b*x + c`` with optional takeoff-slope and curvature priors."""
    if len(sel) < 3:
        return None
    x = np.asarray([float(p["x"]) for p in sel], dtype=float)
    y = np.asarray([float(p["y"]) for p in sel], dtype=float)
    if float(np.max(x) - np.min(x)) < 40.0:
        return None
    x0 = float(x[0])
    dx = x - x0
    rows = [np.column_stack([dx * dx, dx, np.ones_like(dx)])]
    rhs = [y]
    if s0 is not None and lam_slope > 0.0:
        w = math.sqrt(lam_slope)
        rows.append(np.array([[0.0, w, 0.0]]))
        rhs.append(np.array([w * s0]))
    if a_prior is not None and lam_a > 0.0:
        w_a = math.sqrt(lam_a) * 1e4
        rows.append(np.array([[w_a, 0.0, 0.0]]))
        rhs.append(np.array([w_a * a_prior]))
    try:
        ap, bp, cp = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    except Exception:
        return None
    return float(ap), float(bp - 2.0 * ap * x0), float(ap * x0 * x0 - bp * x0 + cp)


def _estimate_priors(sel: Sequence[dict[str, Any]], plane_doc: dict[str, Any], config: dict[str, Any]) -> tuple[float | None, float | None]:
    """Estimate ``(s0, a_prior)`` from the first <=3 selected points without gt_in."""
    u_pool, v_up = pool_basis(plane_doc)
    thetas: list[float] = []
    for p in sel[:3]:
        nx, ny = p.get("nose_x"), p.get("nose_y")
        if nx is not None and ny is not None:
            vec = np.array([float(nx) - float(p["x"]), float(ny) - float(p["y"])], dtype=float)
            if float(np.linalg.norm(vec)) > 1e-3:
                thetas.append(math.atan2(float(np.dot(vec, v_up)), float(np.dot(vec, u_pool))))
    s0 = None
    if thetas:
        theta0 = float(np.median(thetas)) + float(config.get("takeoff_theta_offset_rad", 0.0))
        s0 = slope_from_theta(theta0, u_pool, v_up)
    a_prior = None
    g_eff = config.get("takeoff_g_eff")
    if g_eff is not None and len(sel) >= 2:
        k = min(2, len(sel) - 1)
        dt = float(sel[k]["frame"]) - float(sel[0]["frame"])
        if dt > 0:
            v0x = abs(float(sel[k]["x"]) - float(sel[0]["x"])) / dt
            if v0x > 1.0:
                a_prior = float(g_eff) / (v0x * v0x)
    return s0, a_prior


def apply_takeoff_prior(
    points: Sequence[dict[str, Any]],
    plane_doc: dict[str, Any] | None,
    config: dict[str, Any],
    base_res: dict[str, Any],
) -> dict[str, Any]:
    """Apply M1 takeoff-angle & curvature prior on sparse/short/failed ``traj_1_2`` fits."""
    if plane_doc is None or "homography" not in plane_doc:
        return base_res
    sel = _select(list(points), config.get("selection", DEFAULT_SELECTION),
                  config.get("n_points", DEFAULT_N_POINTS))
    if len(sel) < 3:
        return base_res
    xs = [float(p["x"]) for p in sel]
    x_span = max(xs) - min(xs)
    if not (len(sel) <= 10 or x_span < 180.0 or base_res.get("status") != "ok"):
        return base_res
    s0, a_prior = _estimate_priors(sel, plane_doc, config)
    coeffs = fit_prior_parabola(
        sel, s0=s0, lam_slope=float(config.get("takeoff_lam_slope", 200.0)),
        a_prior=a_prior, lam_a=float(config.get("takeoff_lam_a", 1.0)),
    )
    if coeffs is None or coeffs[0] < 0.0:
        return base_res
    a, b, c = coeffs
    lens, pose, water = Cmod.lens_from_document(plane_doc), Cmod.pose_from_document(plane_doc), Cmod.water_from_document(plane_doc)
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
    _, _, yc = _centerline_ft(plane_doc)
    ext = plane_doc.get("extent") or {}
    x0, x1 = float(ext.get("x_min", 0.0)), float(ext.get("x_max") or (plane_doc.get("plane") or {}).get("length_ft") or 50.0)
    px_r = Lmod.distort_points(Hmod.apply_homography(H, np.array([[x0, yc], [x1, yc]])), lens)
    line = np.cross(np.array([px_r[0][0], px_r[0][1], 1.0]), np.array([px_r[1][0], px_r[1][1], 1.0]))
    entry_px, best_x = None, float("-inf")
    for xr in _real_roots(a * line[1], b * line[1] + line[0], c * line[1] + line[2]):
        yr = a * xr * xr + b * xr + c
        pxu = Lmod.undistort_points(np.array([[xr, yr]]), lens)[0]
        Xw = float(Hmod.apply_homography_inv(H, np.array([[pxu[0], pxu[1]]]))[0, 0])
        if (x0 - SPLASH_MARGIN_FT) <= Xw <= (x1 + SPLASH_MARGIN_FT) and Xw > best_x:
            best_x, entry_px = Xw, (float(xr), float(yr))
    if entry_px is None:
        return base_res
    entry = Imod.entry_coordinate(pose, water, entry_px, homography=H, extent=ext, lens=lens)
    if entry.get("X_ft") is None:
        return base_res
    res = contract.new_result("traj_1_2", dict(config))
    res["distance_in"], res["distance_ft"] = float(entry["distance_in"]), float(entry["X_ft"])
    res["entry_px"] = [float(entry_px[0]), float(entry_px[1])]
    res["x_px"], res["y_px"] = float(entry_px[0]), float(entry_px[1])
    res["fit"] = {"n_selected": len(sel), "selected_frames": [int(p["frame"]) for p in sel],
                  "coeffs": {"a": a, "b": b, "c": c}, "takeoff_prior": True}
    return res
