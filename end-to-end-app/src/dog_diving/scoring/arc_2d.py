"""``arc_2d`` scoring method and point-selection selectors (including ``all``)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from dog_diving import trajectory as _trajectory
from dog_diving.pool import calib as _calib
from dog_diving.pool import intersection as _inter

from . import contract

METHOD = "arc_2d"
SELECTIONS = (
    "all",
    "last_n",
    "top_kp_conf_n",
    "flight_run_only",
    "ransac_inliers",
    "linear_flight_inliers",
    "poly_t_inliers",
)
DEFAULT_SELECTION = "all"
DEFAULT_N_POINTS = 20
MIN_POINTS = 3
RANSAC_THR_PX = 20.0
_FLIGHT_RUN_SELECTIONS = ("flight_run_only",)


def _cap(n_points: Any, length: int) -> int:
    return length if n_points in ("all", None) else min(int(n_points), length)


def _ransac_inliers(points: list[dict]) -> list[dict]:
    t = np.asarray([float(p["frame"]) for p in points], dtype=float)
    x = np.asarray([float(p["x"]) for p in points], dtype=float)
    y = np.asarray([float(p["y"]) for p in points], dtype=float)
    fit = _trajectory.robust_parabola(t, x, y, RANSAC_THR_PX)
    if fit is None or fit.get("inliers") is None:
        return points
    return [p for p, keep in zip(points, fit["inliers"]) if keep]


def _run_dy(pts: list[dict], r: tuple[int, int]) -> float:
    """Net image-y displacement of run ``r`` (``y_last - y_first``; + = downward)."""
    return float(pts[r[1] - 1]["y"]) - float(pts[r[0]]["y"])


def _flight_run(pts: list[dict], heuristic: str) -> tuple[int, int]:
    """Pick a temporal run by ``heuristic``; fall back to all points when undecided."""
    runs = _trajectory.temporal_runs(pts)
    if not runs:
        return (0, len(pts))
    if heuristic == "flight_run_only":
        return max(runs, key=lambda r: r[1] - r[0])
    if heuristic == "flight_run_drop":
        cand = [r for r in runs if r[1] - r[0] >= MIN_POINTS]
        return max(cand, key=lambda r: _run_dy(pts, r)) if cand else (0, len(pts))
    raise ValueError(f"flight-run heuristic {heuristic!r} not recognised")


def _filter_stationary_points(
    points: list[dict], radius_px: float = 5.0, min_cluster: int = 3
) -> list[dict]:
    """Drop stationary background clusters within ``radius_px`` before fitting."""
    if len(points) < min_cluster:
        return points
    coords = np.asarray([[float(p["x"]), float(p["y"])] for p in points], dtype=float)
    dists = np.hypot(coords[:, 0:1] - coords[:, 0:1].T, coords[:, 1:2] - coords[:, 1:2].T)
    counts = np.sum(dists <= radius_px, axis=1)
    return [p for p, c in zip(points, counts) if int(c) < min_cluster]


def _linear_flight_inliers(points: list[dict]) -> list[dict]:
    """Linear-regression selector in (t, x, y) with asymmetric downward gating."""
    pts = _filter_stationary_points(points)
    if len(pts) < MIN_POINTS:
        return pts
    t = np.asarray([float(p["frame"]) for p in pts], dtype=float)
    x = np.asarray([float(p["x"]) for p in pts], dtype=float)
    y = np.asarray([float(p["y"]) for p in pts], dtype=float)
    if np.ptp(t) < 1e-6 or len(np.unique(t)) < 2:
        return pts
    mx, cx = np.polyfit(t, x, 1)
    my, cy = np.polyfit(t, y, 1)
    dx = np.abs(x - (mx * t + cx))
    dy = y - (my * t + cy)
    thr_x = max(RANSAC_THR_PX, 2.0 * float(np.median(dx)))
    thr_y_up = max(RANSAC_THR_PX, 2.0 * float(np.median(np.abs(dy))))
    thr_y_down = max(2.5 * RANSAC_THR_PX, 3.5 * float(np.median(np.abs(dy))))
    keep = (dx <= thr_x) & (dy >= -thr_y_up) & (dy <= thr_y_down)
    if int(np.sum(keep)) >= MIN_POINTS and len(np.unique(t[keep])) >= 2:
        mx, cx = np.polyfit(t[keep], x[keep], 1)
        my, cy = np.polyfit(t[keep], y[keep], 1)
        dx = np.abs(x - (mx * t + cx))
        dy = y - (my * t + cy)
        thr_x = max(RANSAC_THR_PX, 2.0 * float(np.median(dx[keep])))
        thr_y_up = max(RANSAC_THR_PX, 2.0 * float(np.median(np.abs(dy[keep]))))
        thr_y_down = max(2.5 * RANSAC_THR_PX, 3.5 * float(np.median(np.abs(dy[keep]))))
        keep = (dx <= thr_x) & (dy >= -thr_y_up) & (dy <= thr_y_down)
    sel = [p for p, k in zip(pts, keep) if k]
    return sel if len(sel) >= MIN_POINTS else pts


def _poly_t_inliers(points: list[dict]) -> list[dict]:
    """Polynomial linear-regression selector: x(t) linear, y(t) quadratic."""
    if len(points) < MIN_POINTS:
        return points
    t = np.asarray([float(p["frame"]) for p in points], dtype=float)
    x = np.asarray([float(p["x"]) for p in points], dtype=float)
    y = np.asarray([float(p["y"]) for p in points], dtype=float)
    if np.ptp(t) < 1e-6 or len(np.unique(t)) < 3:
        return points
    mx, cx = np.polyfit(t, x, 1)
    ay, by, cy = np.polyfit(t, y, 2)
    resid = np.hypot(x - (mx * t + cx), y - (ay * t * t + by * t + cy))
    thr = max(RANSAC_THR_PX, 2.0 * float(np.median(resid)))
    keep = resid <= thr
    if int(np.sum(keep)) >= MIN_POINTS and len(np.unique(t[keep])) >= 3:
        mx, cx = np.polyfit(t[keep], x[keep], 1)
        ay, by, cy = np.polyfit(t[keep], y[keep], 2)
        resid = np.hypot(x - (mx * t + cx), y - (ay * t * t + by * t + cy))
        keep = resid <= max(RANSAC_THR_PX, 2.0 * float(np.median(resid[keep])))
    sel = [p for p, k in zip(points, keep) if k]
    return sel if len(sel) >= MIN_POINTS else points


def _select(points: list[dict], selection: str, n_points: Any) -> list[dict]:
    pts = list(points)
    if not pts:
        return pts
    if selection == "all":
        sel = pts
    elif selection == "all":
        return pts[-_cap(n_points, len(pts)):]
    elif selection == "top_kp_conf_n":
        k = _cap(n_points, len(pts))
        sel = sorted(pts, key=lambda p: -float(p.get("kp_conf", 0.0)))[:k]
        sel.sort(key=lambda p: p["frame"])
    elif selection in _FLIGHT_RUN_SELECTIONS:
        i0, i1 = _flight_run(pts, selection)
        sel = pts[i0:i1]
    elif selection == "ransac_inliers":
        sel = _ransac_inliers(pts)
    elif selection == "linear_flight_inliers":
        sel = _linear_flight_inliers(pts)
    elif selection == "poly_t_inliers":
        sel = _poly_t_inliers(pts)
    else:
        raise ValueError(f"selection {selection!r} not in {SELECTIONS}")
    if n_points not in ("all", None):
        sel = sel[-_cap(n_points, len(sel)):]
    return sel


def arc_2d(points: Sequence[dict], plane_doc: dict | None, config: dict[str, Any]) -> dict[str, Any]:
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

    sel = _select(list(points), selection, n_points)
    result["fit"]["n_selected"] = len(sel)
    if len(sel) < MIN_POINTS:
        result["status"] = "few_points"
        result["warnings"].append(f"selected {len(sel)} points; arc_2d needs >= {MIN_POINTS}")
        return result

    last_x = float(sel[-1]["x"])
    traj_version = config.get("traj_version")
    fit = _trajectory.fit_centerline(sel, w, h, min_points=MIN_POINTS, x_end=last_x,
                                     version=traj_version)
    curve, contact, coeffs = fit["curve"], fit["contact"], fit["coeffs"]
    if coeffs is None:
        result["status"] = "no_fit"
        result["warnings"].append("parabola fit rejected (insufficient x-span or fit failure)")
        return result

    entry_px = curve[-1] if curve else None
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
    })
    if entry_px is None:
        result["status"] = "no_crossing"
        result["warnings"].append("no fitted curve produced an entry point")
        return result

    lens = _calib.lens_from_document(plane_doc)
    pose = _calib.pose_from_document(plane_doc)
    water = _calib.water_from_document(plane_doc)
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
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
    return result
