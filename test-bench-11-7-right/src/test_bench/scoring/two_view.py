"""Two-view jump selection (I7) and sync-free landing-Y triangulation (I1).

Implements the adopted ``prefer_cam0`` camera handoff (use ``camera0`` when
``ok``, fall back to ``camera1`` only when ``camera0`` is absent or non-``ok``,
never ``naive_avg`` or ``min_rms``) plus opt-in ``X_0(Y) = X_1(Y)`` parabola
intersection across water-plane ``Y`` to recover off-center landing coordinates.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np

from dog_diving.pool import calib as _calib
from dog_diving.pool import homography as _homography
from dog_diving.pool import lens as _lens

from . import contract
from .arc_2d_centerline import SPLASH_MARGIN_FT, _real_roots

DEFAULT_POLICY = "prefer_cam0"
POLICIES = (
    "prefer_cam0",
    "prefer_cam0_or_i1_cam1",
    "i1_prefer_cam0",
    "camera0_only",
    "camera1_only",
)
REJECTED_POLICIES = ("naive_avg", "min_rms", "min_dof_rms", "max_x_span", "prefer_cam1")

DEFAULT_Y_BOUNDS = (-5.0, 26.0)
POOL_Y_BOUNDS = (0.0, 21.0)
CENTERLINE_Y_FT = 10.5


def jump_id_of(clip_id: str) -> str:
    """Return the jump identifier shared by camera views (strip ``_<camera>``)."""
    return clip_id.rsplit("_", 1)[0]


def camera_of(clip_id: str) -> str:
    """Return canonical camera name from a clip identifier."""
    if clip_id.endswith("_camera0"):
        return "camera0"
    if clip_id.endswith("_camera1"):
        return "camera1"
    return clip_id.rsplit("_", 1)[-1] if "_" in clip_id else "camera0"


def _plane_params(plane_doc: dict[str, Any] | np.ndarray) -> tuple[np.ndarray, float, float, Any]:
    """Extract ``(H, x_min, x_max, lens_or_None)`` from a plane doc or 3x3 array."""
    if isinstance(plane_doc, dict):
        H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
        extent = plane_doc.get("extent") or {}
        plane_block = plane_doc.get("plane") or {}
        x0 = float(extent.get("x_min", 0.0))
        x1 = float(extent.get("x_max") or plane_block.get("length_ft") or 35.0)
        lens_block = plane_doc.get("lens") or {}
        has_dist = any(float(v) != 0.0 for v in (lens_block.get("dist") or ()))
        lens = _calib.lens_from_document(plane_doc) if has_dist else None
        return H, x0, x1, lens
    H = np.asarray(plane_doc, dtype=float).reshape(3, 3)
    return H, 0.0, 35.0, None


def cross_at_y(plane_doc: dict[str, Any] | np.ndarray, coeffs: dict[str, Any],
               y_ft: float) -> float | None:
    """Return down-pool crossing distance (in) of a pixel parabola at world ``Y = y_ft``."""
    H, x0, x1, lens = _plane_params(plane_doc)
    px_und = _homography.apply_homography(
        H, np.array([[x0, float(y_ft)], [x1, float(y_ft)]], dtype=float)
    )
    px_raw = _lens.distort_points(px_und, lens) if lens is not None else px_und
    p0, p1 = px_raw[0], px_raw[1]
    line = np.cross(np.array([p0[0], p0[1], 1.0]), np.array([p1[0], p1[1], 1.0]))
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    roots = _real_roots(a * line[1], b * line[1] + line[0], c * line[1] + line[2])
    best_x: float | None = None
    for xr in roots:
        yr = a * xr * xr + b * xr + c
        pxu = (_lens.undistort_points(np.array([[xr, yr]], dtype=float), lens)[0]
               if lens is not None else np.array([xr, yr], dtype=float))
        Xw = float(_homography.apply_homography_inv(H, np.array([[pxu[0], pxu[1]]], dtype=float))[0, 0])
        if (x0 - SPLASH_MARGIN_FT) <= Xw <= (x1 + SPLASH_MARGIN_FT):
            if best_x is None or Xw > best_x:
                best_x = Xw
    return None if best_x is None else best_x * 12.0


def _bisect_y(fn0: Any, fn1: Any, lo: float, hi: float, flo: float) -> float:
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        d0m, d1m = fn0(mid), fn1(mid)
        if d0m is None or d1m is None:
            break
        fm = d0m - d1m
        if flo * fm <= 0.0:
            hi = mid
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def triangulate_landing_y(
    cam0_res: dict[str, Any] | None,
    plane0: dict[str, Any] | np.ndarray | None,
    cam1_res: dict[str, Any] | None,
    plane1: dict[str, Any] | np.ndarray | None,
    *,
    y_bounds: tuple[float, float] = DEFAULT_Y_BOUNDS,
    n_grid: int = 621,
) -> dict[str, Any] | None:
    """Solve sync-free ``X_0(Y) = X_1(Y)`` across water-plane ``Y`` via bisection."""
    if not cam0_res or not cam1_res or plane0 is None or plane1 is None:
        return None
    if cam0_res.get("status", "ok") != "ok" or cam1_res.get("status", "ok") != "ok":
        return None
    c0 = (cam0_res.get("fit") or {}).get("coeffs") or cam0_res.get("coeffs")
    c1 = (cam1_res.get("fit") or {}).get("coeffs") or cam1_res.get("coeffs")
    if not c0 or not c1 or not all(k in c0 and k in c1 for k in ("a", "b", "c")):
        return None
    fn0 = lambda y: cross_at_y(plane0, c0, y)
    fn1 = lambda y: cross_at_y(plane1, c1, y)
    ys = np.linspace(float(y_bounds[0]), float(y_bounds[1]), int(n_grid))
    diffs = [None if (d0 is None or d1 is None) else (d0 - d1)
             for d0, d1 in ((fn0(float(y)), fn1(float(y))) for y in ys)]
    roots: list[float] = []
    for k in range(len(ys) - 1):
        dk, dk1 = diffs[k], diffs[k + 1]
        if dk is None:
            continue
        if dk == 0.0:
            roots.append(float(ys[k]))
        elif dk1 is not None and dk * dk1 < 0.0:
            roots.append(_bisect_y(fn0, fn1, float(ys[k]), float(ys[k + 1]), float(dk)))
    if diffs and diffs[-1] == 0.0:
        roots.append(float(ys[-1]))
    if not roots:
        return None
    in_pool = [y for y in roots if POOL_Y_BOUNDS[0] <= y <= POOL_Y_BOUNDS[1]]
    y_star = min(in_pool or roots, key=lambda y: abs(y - CENTERLINE_Y_FT))
    d_in = fn0(float(y_star))
    if d_in is None:
        return None
    return {
        "y_ft": float(y_star),
        "distance_in": float(d_in),
        "distance_ft": float(d_in) / 12.0,
        "n_roots": int(len(roots)),
    }


def _is_ok(res: dict[str, Any] | None) -> bool:
    return bool(res and res.get("status") == "ok" and res.get("distance_in") is not None)


def _with_view_meta(
    res: dict[str, Any],
    camera: str,
    resolved_by: str,
    policy: str,
    *,
    triangulation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = copy.deepcopy(res)
    out["selected_camera"] = camera
    out["resolved_by"] = resolved_by
    out["policy"] = policy
    out["triangulation"] = copy.deepcopy(triangulation) if triangulation is not None else None
    return out


def _fail_closed_result(
    cam0_res: dict[str, Any] | None,
    cam1_res: dict[str, Any] | None,
    policy: str,
) -> dict[str, Any]:
    template = cam0_res if cam0_res is not None else cam1_res
    out = copy.deepcopy(template) if template is not None else contract.new_result("traj_1_2", {})
    if out.get("status") == "ok":
        out["status"] = "few_points"
    for key in ("entry_px", "entry_frame", "distance_in", "distance_ft", "x_px", "y_px"):
        out[key] = None
    out["selected_camera"] = None
    out["resolved_by"] = "fail_closed"
    out["policy"] = policy
    out["triangulation"] = None
    failure = (
        (cam0_res or {}).get("failure")
        or (cam1_res or {}).get("failure")
        or contract.failure_info(
            "both_views_failed",
            "both_views_failed: neither camera produced a valid score",
            "Inspect both camera clips or re-detect",
        )
    )
    out["failure"] = copy.deepcopy(failure)
    out.setdefault("fit", {})["failure"] = copy.deepcopy(failure)
    return out


def select_jump_view(
    cam0_res: dict[str, Any] | None,
    cam1_res: dict[str, Any] | None,
    *,
    policy: str = DEFAULT_POLICY,
    plane0: dict[str, Any] | np.ndarray | None = None,
    plane1: dict[str, Any] | np.ndarray | None = None,
    triangulate_y: bool = False,
    y_bounds: tuple[float, float] = DEFAULT_Y_BOUNDS,
) -> dict[str, Any]:
    """Resolve a jump's score from ``camera0`` and/or ``camera1`` ScoreResults."""
    if policy in REJECTED_POLICIES or policy not in POLICIES:
        raise ValueError(f"Unsupported or rejected two-view policy {policy!r}; allowed: {POLICIES}")
    ok0, ok1 = _is_ok(cam0_res), _is_ok(cam1_res)
    if policy == "camera0_only":
        return (_with_view_meta(cam0_res, "camera0", "camera0_only", policy) if ok0
                else _fail_closed_result(cam0_res, None, policy))
    if policy == "camera1_only":
        return (_with_view_meta(cam1_res, "camera1", "camera1_only", policy) if ok1
                else _fail_closed_result(None, cam1_res, policy))

    use_i1 = bool(triangulate_y or policy in ("prefer_cam0_or_i1_cam1", "i1_prefer_cam0"))
    if ok0 and ok1:
        if use_i1 and plane0 is not None and plane1 is not None:
            tri = triangulate_landing_y(cam0_res, plane0, cam1_res, plane1, y_bounds=y_bounds)
            if tri is not None:
                out = _with_view_meta(cam0_res, "camera0", "i1_triangulation", policy, triangulation=tri)
                out["distance_in"] = float(tri["distance_in"])
                out["distance_ft"] = float(tri["distance_in"]) / 12.0
                fit = out.setdefault("fit", {})
                fit["triangulation"] = copy.deepcopy(tri)
                fit["landing_y_ft"] = float(tri["y_ft"])
                return out
        return _with_view_meta(cam0_res, "camera0", "prefer_cam0", policy)
    if ok0:
        return _with_view_meta(cam0_res, "camera0", "prefer_cam0", policy)
    if ok1:
        return _with_view_meta(cam1_res, "camera1", "camera1_fallback", policy)
    return _fail_closed_result(cam0_res, cam1_res, policy)
