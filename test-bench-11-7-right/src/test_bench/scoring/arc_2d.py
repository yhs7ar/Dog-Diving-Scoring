"""``arc_2d`` — the v1 scoring method: a 2-D image-space parabola.

The bench's first conforming method.  It fits the fork's pixel-space parabola
(``trajectory.fit_parabolic_trajectory``, y = A·x² + B·x + C) over the *selected*
accepted detections, takes the fitted curve's **terminal point** as the entry,
and maps that pixel to a world distance through the plane document's own
homography (``pool.intersection.entry_coordinate`` — the same primitive the
parent's ``measure.plane_distance`` uses).

v1 crossing rule (ROADMAP §9.1, resolved at build time): the entry is the fitted
curve evaluated at the **last selected detection's x** — a trajectory-smoothed
final point.  The 2-D fit carries no Z, so it cannot itself locate the water
plane; extrapolating the fitted curve to the waterline is a follow-up option the
contract is deliberately agnostic to (add a ``crossing`` config key + a new fit
without touching the registry or the metrics).

The three axes (ROADMAP §6.6) live in ``config``:
  * ``selection``: ``all | last_n | top_kp_conf_n | flight_run_only | flight_run_drop | ransac_inliers``
  * ``n_points``: an int cap, or ``"all"``
  * ``frame_size``: ``[width, height]`` in px (from the manifest ``meta``)
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from dog_diving import trajectory as _trajectory
from dog_diving.pool import calib as _calib
from dog_diving.pool import intersection as _inter

from . import contract

METHOD = "arc_2d"
SELECTIONS = ("all", "last_n", "top_kp_conf_n", "flight_run_only",
              "flight_run_drop", "ransac_inliers", "flight_arc_ransac",
              "linear_flight_inliers", "poly_t_inliers")
DEFAULT_SELECTION = "poly_t_inliers"
DEFAULT_N_POINTS = 20
#: Degree-2 fit needs >= 3 points.  Deliberately lower than the fork's 6-point
#: gate because the bench's ``n_points`` axis sweeps down to 4.
MIN_POINTS = 3
RANSAC_THR_PX = 20.0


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


#: Flight-run selectors are distinct ``selection`` values that differ only in WHICH
#: temporal run of accepted points they feed the fit.  Image ``y`` grows DOWNWARD
#: (the water is at larger ``y`` than the dock), so the jump — the one sustained
#: monotonic move toward the water — is the run with the LARGEST ``y`` increase.
_FLIGHT_RUN_SELECTIONS = ("flight_run_only", "flight_run_drop")


def _run_dy(pts: list[dict], r: tuple[int, int]) -> float:
    """Net image-y displacement of run ``r`` (``y_last - y_first``; + = downward)."""
    return float(pts[r[1] - 1]["y"]) - float(pts[r[0]]["y"])


def _flight_run(pts: list[dict], heuristic: str) -> tuple[int, int]:
    """Pick a temporal run by ``heuristic``; ``(0, len(pts))`` (all points) when
    the heuristic cannot decide, so a flight selector never drops a clip that the
    plain ``all``/``last_n`` selection would score."""
    runs = _trajectory.temporal_runs(pts)
    if not runs:
        return (0, len(pts))
    if heuristic == "flight_run_only":
        # longest run — the fork's rule ("most points").
        return max(runs, key=lambda r: r[1] - r[0])
    if heuristic == "flight_run_drop":
        # largest sustained downward displacement, among runs fittable on their own
        # (>= MIN_POINTS) so the selection always yields a fittable window; fall back
        # to all points when no run is long enough (== last_n, never drops a clip).
        cand = [r for r in runs if r[1] - r[0] >= MIN_POINTS]
        return max(cand, key=lambda r: _run_dy(pts, r)) if cand else (0, len(pts))
    raise ValueError(f"flight-run heuristic {heuristic!r} not recognised")


def _flight_arc_ransac(points: list[dict]) -> list[dict]:
    """Select flight-arc points across frame gaps while rejecting dock/splash outliers."""
    if len(points) < MIN_POINTS:
        return points
    t = np.asarray([float(p["frame"]) for p in points], dtype=float)
    x = np.asarray([float(p["x"]) for p in points], dtype=float)
    y = np.asarray([float(p["y"]) for p in points], dtype=float)
    fit = _trajectory.robust_parabola(t, x, y, RANSAC_THR_PX)
    if fit is None or fit.get("inliers") is None:
        return points
    inliers = [p for p, keep in zip(points, fit["inliers"]) if keep]
    if len(inliers) < MIN_POINTS:
        return points
    # Reject trailing post-splash reversals where y moves back upward significantly.
    peak_y = float(inliers[0]["y"])
    cleaned: list[dict] = []
    for p in inliers:
        py = float(p["y"])
        if cleaned and py < peak_y - RANSAC_THR_PX:
            continue
        if py > peak_y:
            peak_y = py
        cleaned.append(p)
    return cleaned if len(cleaned) >= MIN_POINTS else inliers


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
    points = _filter_stationary_points(points)
    if len(points) < MIN_POINTS:
        return points
    t = np.asarray([float(p["frame"]) for p in points], dtype=float)
    x = np.asarray([float(p["x"]) for p in points], dtype=float)
    y = np.asarray([float(p["y"]) for p in points], dtype=float)
    if np.ptp(t) < 1e-6 or len(np.unique(t)) < 2:
        return points
    mx, cx = np.polyfit(t, x, 1)
    my, cy = np.polyfit(t, y, 1)
    dx = np.abs(x - (mx * t + cx))
    dy = y - (my * t + cy)  # positive = below line (downward curve)
    thr_x = max(RANSAC_THR_PX, 2.0 * float(np.median(dx)))
    thr_y_up = max(RANSAC_THR_PX, 2.0 * float(np.median(np.abs(dy))))
    thr_y_down = max(2.5 * RANSAC_THR_PX, 3.5 * float(np.median(np.abs(dy))))
    keep = (dx <= thr_x) & (dy >= -thr_y_up) & (dy <= thr_y_down)
    if int(np.sum(keep)) >= MIN_POINTS:
        mx, cx = np.polyfit(t[keep], x[keep], 1)
        my, cy = np.polyfit(t[keep], y[keep], 1)
        dx = np.abs(x - (mx * t + cx))
        dy = y - (my * t + cy)
        thr_x = max(RANSAC_THR_PX, 2.0 * float(np.median(dx[keep])))
        thr_y_up = max(RANSAC_THR_PX, 2.0 * float(np.median(np.abs(dy[keep]))))
        thr_y_down = max(2.5 * RANSAC_THR_PX, 3.5 * float(np.median(np.abs(dy[keep]))))
        keep = (dx <= thr_x) & (dy >= -thr_y_up) & (dy <= thr_y_down)
    sel = [p for p, k in zip(points, keep) if k]
    return sel if len(sel) >= MIN_POINTS else points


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
    elif selection == "last_n":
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
    elif selection == "flight_arc_ransac":
        sel = _flight_arc_ransac(pts)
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
    # Which centerline algorithm draws/fits the arc: ``None`` -> the default (traj_centerline_1.1,
    # the always-open-down fit).  A method that wants to pin an older one passes ``traj_version``.
    traj_version = config.get("traj_version")
    fit = _trajectory.fit_centerline(sel, w, h, min_points=MIN_POINTS, x_end=last_x,
                                     version=traj_version)
    curve, contact, coeffs = fit["curve"], fit["contact"], fit["coeffs"]
    if coeffs is None:
        result["status"] = "no_fit"
        result["warnings"].append("parabola fit rejected (insufficient x-span or fit failure)")
        return result

    # v1 entry = the fitted curve's terminal point (see module docstring).
    entry_px = curve[-1] if curve else None
    xs = np.asarray([float(p["x"]) for p in sel])
    ys = np.asarray([float(p["y"]) for p in sel])
    # Residuals against the RAW fit — the drawn parabola may be mirrored for display
    # (traj_centerline_1.1 opens toward the bottom edge), and that must not change rms_px.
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
    result["entry_frame"] = None  # the entry is an extrapolated point, not a real frame
    if entry.get("flags", {}).get("outside_extent"):
        result["warnings"].append("entry maps OUTSIDE the plane's extent")
    return result
