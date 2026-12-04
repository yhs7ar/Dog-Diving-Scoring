"""Trajectory — assemble accepted tailset points, trim to the flight, robust parabola.

M4 deliverable (PLAN.md §5 ``trajectory.py``).

What this module is for
-----------------------
The per-frame records from :mod:`dog_diving.detect` are a *set of detections*, not a
trajectory.  A clip also contains the dog standing on the dock, the handler, and
the aftermath in the water — all of which this checkpoint happily gives confident
tailset keypoints to (see ``test_m4_trajectory.py``).  This module turns the
accepted detections into a *flight arc* that the rest of the pipeline can measure:

    assemble -> segment into temporal runs -> pick the flight run -> robust
    parabola fit inside it, dropping points further than ``arc_outlier_px``

PLAN §5 verbatim: *"Assemble accepted tailset points (dominant track only). Trim:
drop frames before the dog leaves the dock (first sustained upward motion) and
after entry. Outlier rejection: robust parabola fit (RANSAC or iteratively-
reweighted least squares) in image space; drop points with residual >
``cfg.arc_outlier_px`` (default 20 px)."*  Outputs it names: ``points[]``,
``inliers[]``, ``parabola coeffs``, ``arc_rms_px``, ``airborne_frame_range``,
``n_before_entry``, plus the *last accepted tailset frame* kept as
``last_contact_candidate`` for ``contact.py``.

The fit is in the TIME domain, deliberately
-------------------------------------------
The arc is fitted as a pair of quadratics in the frame index ``t``::

    x(t) = cx2·tc² + cx1·tc + cx0
    y(t) = cy2·tc² + cy1·tc + cy0          tc = t - t_ref

*Why not ``y = a·x² + b·x + c``:* the image x-coordinate of a jump is **not
monotonic** on this corpus (18-07 runs x 1579→1127 while y 885→383), so ``y(x)``
is multi-valued and un-fittable.  Frames are uniformly spaced in time, so a
quadratic in ``t`` *is* the free-fall model in image space, and it is the only
form that can be solved for a waterline-crossing **frame** — which is exactly
what ``contact.py`` candidate #2 needs (PLAN §5).

*Why ``tc`` is centred:* fitting a quadratic against raw frame indices in the
hundreds is numerically ill-conditioned.  ``np.polyfit`` on t=369…396 emits
``RankWarning: Polyfit may be poorly conditioned`` and returns coefficient values
that are unusable; centring on the run's mean frame fixes it.  ``t_ref`` is
carried in the output so a coefficient triple is always interpretable.  Pinned by
``test_m4_trajectory.py::test_centring_is_required``.

Trimming on a multi-event clip (fifth measured reality, not a PLAN correction)
-------------------------------------------------------------------------------
PLAN §5's trim assumes **one** jump per clip.  18-07.mp4 does not honour that: its
30 accepted frames fall into four temporal runs — 6-9, 342-347, 369-396, 428-437 —
and the *whole-clip* quadratic through all 30 has an RMS of **206 px**, i.e. a
single arc explains nothing.  (Frames 6-9 and 428-437 are two different handlers'
landings; 342-396 is the third event, where the keypoint lands in empty air beside
the handler rather than on a flying dog.)  So this module:

1. splits the accepted points into runs at any frame gap > ``max_frame_gap``
   (default 10; the choice is *not* knife-edge — every gap from 6 to 21 gives the
   same four runs on this clip, because within an event the gaps are <= 6 frames
   and between events they are >= 22);
2. takes the **flight run** = the run with the most points (tie-break: longest
   frame span, then lowest inlier RMS).  Measured on 18-07: the runs hold
   3 / 3 / **15** / 9 points, so the flight is 369-396.

This is a deterministic reading of "before the dog leaves the dock / after entry"
that still works when a clip holds more than one event.  It is recorded as an open
item in HANDOFF.md, not as a silent reinterpretation of PLAN.

Nothing is ever deleted
-----------------------
``points`` keeps *every* assembled accepted detection; trimming and outlier
rejection only *classify*.  ``inliers`` is the arc subset, ``n_before_leave`` /
``n_before_entry`` count the accepted frames outside it, and ``last_contact_candidate``
is the last accepted frame overall — PLAN §5 requires it survive into the output so
``contact.py`` candidate #1 can use it even when it sits past the fitted arc.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from .config import (ARC_OUTLIER_FT, ARC_OUTLIER_PX, TRAJ_MAX_FRAME_GAP, TRAJ_SEED,
                     TRAJ_SPACE)

# PLAN §6 does not list a trajectory section; these two live in config.py next to
# ARC_OUTLIER_PX (which PLAN §6 *does* list, default 20).
DEFAULT_RANSAC_ITERS = 3000


# --- configuration ----------------------------------------------------------
@dataclass(frozen=True)
class TrajConfig:
    """Knobs for arc assembly + cleaning.  ``arc_outlier_px`` is PLAN §6's key."""

    arc_outlier_px: float = ARC_OUTLIER_PX
    max_frame_gap: int = TRAJ_MAX_FRAME_GAP
    min_run_points: int = 3          # a quadratic needs three points
    ransac_iters: int = DEFAULT_RANSAC_ITERS
    seed: int = TRAJ_SEED            # fixed -> the RANSAC result is reproducible
    #: ``"2d"`` (image space, the fork's convention) or ``"3d"`` (world feet, the geometric
    #: route).  Both paths are kept; this selects one.
    space: str = TRAJ_SPACE
    #: The 3-D inlier gate in world feet — used instead of ``arc_outlier_px`` when space="3d".
    arc_outlier_ft: float = ARC_OUTLIER_FT

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- the fork's trajectory algorithm (authoritative) -------------------------
#: Where the algorithm comes from.  This is the fork's own pipeline script, and the app runs its fit
#: rather than a lookalike, so the curve drawn in Review is the curve that script draws:
#:
#:     Final_pipeline_w_json.py
#:     -> fit_parabolic_trajectory(points, frame_width, frame_height, min_points=6)
#:
#: (``draw_parabolic_trajectory.py`` carries the same function with a 40 px x-span gate; the pipeline
#: -- the one that produces the JSON results -- uses 30 px, and that is the number used here.)
REFERENCE_TRAJECTORY_SCRIPT = "Final_pipeline_w_json.py:fit_parabolic_trajectory"
LAST_N_POINTS = 20           # operator order 2026-10-28: fit the last 20 detected points only
X_SPAN_MIN_PX = 30.0         # the pipeline's gate (the draw script uses 40)
PARABOLA_MIN_POINTS = 6      # the pipeline's min_points=6
EXTRAPOLATE_STEP_PX = 3      # the pipeline's ±3 px walk

# --- the versioned centerline (operator order 2026-11-23) --------------------
#: The drawn parabola always opens toward the BOTTOM edge of the canvas: image y grows downward,
#: so that is a quadratic with ``a > 0``.  The fork's fit below has no such constraint, and on a
#: clip whose tail points are close to collinear it returns ``a < 0`` and the arc curls up at the
#: sky.  ``1.1`` mirrors those fits about their own apex (same apex, same |a|, both branches
#: descend) and leaves every other clip, gate and step untouched — see
#: :mod:`dog_diving.traj_centerline_1_1`.
TRAJ_CENTERLINE_VERSION = "traj_centerline_1.1"
#: The unconstrained fork fit, kept selectable so a number produced by it can be reproduced.
TRAJ_CENTERLINE_VERSION_1_0 = "traj_centerline_1.0"


def fit_centerline(
    points: Sequence[Any],
    frame_width: int,
    frame_height: int,
    *,
    version: str | None = None,
    min_points: int = PARABOLA_MIN_POINTS,
    x_span_min_px: float = X_SPAN_MIN_PX,
    x_end: float | None = None,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """The one front door to the drawn trajectory parabola — versioned, never unlabelled.

    ``version="traj_centerline_1.1"`` (default) is the current algorithm; ``"traj_centerline_1.0"``
    is :func:`fit_parabolic_trajectory` exactly as the fork wrote it, warts included.  Returns
    ``{version, curve, contact, coeffs, raw_coeffs, flipped, opens_toward, note}`` — see
    :func:`dog_diving.traj_centerline_1_1.fit_centerline`.

    ``coeffs``/``curve``/``contact`` are the parabola that gets DRAWN; ``raw_coeffs`` is the fit
    that was actually made, which is what residuals and ``rms`` must be measured against.

    ``weights`` (optional, one per point) swaps the fork's unweighted ``np.polyfit`` for a weighted
    least-squares parabola; ``None`` keeps the byte-identical 1.0/1.1 behaviour (ROADMAP-v2 T1/T2).
    """
    from . import traj_centerline_1_1 as _v11      # lazy: that module imports this one
    return _v11.fit_centerline(
        points, frame_width, frame_height,
        version=TRAJ_CENTERLINE_VERSION if version is None else version,
        min_points=min_points, x_span_min_px=x_span_min_px, x_end=x_end,
        weights=weights)


def fit_parabolic_trajectory(
    points: Sequence[Any],
    frame_width: int,
    frame_height: int,
    *,
    min_points: int = PARABOLA_MIN_POINTS,
    x_span_min_px: float = X_SPAN_MIN_PX,
    x_end: float | None = None,
) -> tuple[list[tuple[int, int]] | None, tuple[int, int] | None, dict[str, float] | None]:
    """``y = A·x² + B·x + C`` in PIXEL space, extrapolated to the bottom edge of the frame.

    **Deprecated for measurement — kept for display and parity.**  Under ``TRAJ_SPACE = "3d"``
    the entry is the world-space crossing ``Z(t) = z_water`` (phases 1-2 of
    ``intersection-algo.txt``) and this function's whole premise — that the water is the bottom
    edge of the picture, and that a pixel-space quadratic is the flight — is false: the frame's
    bottom is a property of the camera, while the water is a property of the pool.  It is retained
    because it is the fork's own convention, pinned bit-for-bit by ``test_m29``, and because the
    Review pane draws this curve; deleting it would delete the drawn arc with it.  Nothing on the
    3-D route calls it for a number.

    A port of the fork's ``fit_parabolic_trajectory``, kept line for line so the two agree: same
    two gates (``min_points``, then an x-span of at least ``x_span_min_px``), same ``np.polyfit``
    degree 2, same walk from the FIRST fitted point in ±3 px steps, and the same contact rule — the
    point where the curve leaves the bottom of the picture (``y >= frame_height - 1``).

    ``x_end`` is the one addition (operator order 2026-10-28): the walk stops there, so the drawn
    arc runs from the earliest fitted detection to the ENTRY detection's x instead of continuing to
    the edge of the picture.  ``None`` restores the fork's behaviour exactly, which is what the
    parity tests exercise.

    ``points`` may be ``{x, y}`` dicts (this project's point records) or ``(x, y)`` pairs (what the
    fork passes).  Returns ``(curve, contact, coeffs)``; ``(None, None, None)`` when the gates fail —
    the caller keeps whatever it had rather than drawing a line through nothing.
    """
    pts = list(points)
    if len(pts) < int(min_points):
        return None, None, None
    if isinstance(pts[0], dict):
        x = np.asarray([float(p["x"]) for p in pts], dtype=np.float64)
        y = np.asarray([float(p["y"]) for p in pts], dtype=np.float64)
    else:
        x = np.asarray([float(p[0]) for p in pts], dtype=np.float64)
        y = np.asarray([float(p[1]) for p in pts], dtype=np.float64)
    if float(np.max(x) - np.min(x)) < float(x_span_min_px):
        return None, None, None
    try:
        coeffs = np.polyfit(x, y, 2)
        parabola = np.poly1d(coeffs)
    except Exception:                                            # noqa: BLE001
        return None, None, None

    # flight direction decides which way the walk goes — the fork's own rule
    dx = float(x[-1] - x[0])
    step = EXTRAPOLATE_STEP_PX if dx >= 0 else -EXTRAPOLATE_STEP_PX

    curve: list[tuple[int, int]] = []
    contact: tuple[int, int] | None = None
    curr_x = int(x[0])
    while 0 <= curr_x < int(frame_width):
        curr_y = float(parabola(curr_x))
        if curr_y >= float(frame_height) - 1.0:
            contact = (int(curr_x), int(frame_height) - 1)
            curve.append(contact)
            break
        if curr_y >= 0.0:
            curve.append((int(curr_x), int(curr_y)))
        curr_x += step
        # Stop at the ENTRY detection (order 2026-10-28): the arc has to end on the x of the point
        # the dog entered at, not on the edge of the picture.  Checked after the step, so the curve
        # always contains at least the first fitted point.
        if x_end is not None and ((step > 0 and curr_x > int(x_end)) or
                                  (step < 0 and curr_x < int(x_end))):
            curve.append((int(x_end), int(parabola(int(x_end)))))
            break
    return curve, contact, {"a": float(coeffs[0]), "b": float(coeffs[1]),
                            "c": float(coeffs[2])}


# --- points -----------------------------------------------------------------
def _point_from_record(r: dict, kp_conf: float | None) -> dict | None:
    """A single accepted detection -> ``{frame, x, y, kp_conf}`` (or ``None``)."""
    ts = r.get("tailset")
    if not ts:
        return None
    accepted = r.get("accepted")
    if accepted is None:
        accepted = (kp_conf is None) or (float(ts[2]) > float(kp_conf))
    if not accepted:
        return None
    p = {"frame": int(r["frame"]), "x": float(ts[0]), "y": float(ts[1]),
         "kp_conf": float(ts[2])}
    # Provenance from detect's adaptive ladder — ONLY for rows the ladder judged, so a
    # fixed-threshold run's points keep exactly {frame, x, y, kp_conf} and a plain run's
    # trajectory.json stays byte-identical (PLAN §11).  Pinned by test_m4_trajectory.py's schema
    # test (plain) and test_m16_detect_ladder.py (ladder).
    if r.get("conf_used") is not None:
        p["box_conf"] = None if r.get("box_conf") is None else float(r["box_conf"])
        p["conf_used"] = float(r["conf_used"])
        p["kp_conf_used"] = float(r["kp_conf_used"])
        p["low_conf"] = bool(r.get("low_conf"))
    return p


def assemble(source: Any, kp_conf: float | None = None) -> list[dict]:
    """Accepted detections -> frame-ordered points.

    ``source`` is a :class:`dog_diving.detect.DetectResult` (its ``records`` are
    used), a sequence of detect records, or a sequence of already-assembled
    points.  Honours detect's ``accepted`` flag when present; a record without one
    is accepted iff ``kp_conf`` is ``None`` or its keypoint confidence exceeds it
    — this is how the vendored reference rule (``tail[2] > 0.3``) is replayed.
    """
    recs = getattr(source, "records", source)
    out: list[dict] = []
    for r in recs:
        if "tailset" in r:
            p = _point_from_record(r, kp_conf)
        elif "x" in r and "y" in r:
            p = {"frame": int(r["frame"]), "x": float(r["x"]), "y": float(r["y"]),
                 "kp_conf": float(r.get("kp_conf", float("nan")))}
            # The 3-D route's world columns ride along when the caller supplied them (the record is
            # already flat); dropping them here would turn a world point back into a pixel pair and
            # the fit would silently refuse — or worse, accept pixel columns as feet.
            for k in WORLD_KEYS_3D:
                if r.get(k) is not None:
                    p[k] = float(r[k])
        else:
            p = None
        if p is not None:
            out.append(p)
    out.sort(key=lambda p: p["frame"])
    return out


def temporal_runs(points: Sequence[dict], max_frame_gap: int = TRAJ_MAX_FRAME_GAP
                  ) -> list[tuple[int, int]]:
    """Index runs of points whose consecutive frames differ by <= ``max_frame_gap``.

    Returns half-open ``(i0, i1)`` index pairs into ``points``.
    """
    if not points:
        return []
    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(points)):
        if points[i]["frame"] - points[i - 1]["frame"] > max_frame_gap:
            runs.append((start, i))
            start = i
    runs.append((start, len(points)))
    return runs


# --- fitting ----------------------------------------------------------------
def _quad(tc: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Quadratic least-squares coefficients ``[a2, a1, a0]`` in centred time."""
    return np.polyfit(tc, v, 2)


def _residuals(cx: np.ndarray, cy: np.ndarray, tc: np.ndarray,
               x: np.ndarray, y: np.ndarray,
               cz: np.ndarray | None = None, z: np.ndarray | None = None) -> np.ndarray:
    """Per-point distance from the fitted curve, in px (2-D) or ft (3-D)."""
    r2 = (y - np.polyval(cy, tc)) ** 2 + (x - np.polyval(cx, tc)) ** 2
    if cz is None or z is None:
        return np.sqrt(r2)
    return np.sqrt(r2 + (z - np.polyval(cz, tc)) ** 2)


def robust_parabola(t: np.ndarray, x: np.ndarray, y: np.ndarray, thr: float,
                    iters: int = DEFAULT_RANSAC_ITERS, seed: int = TRAJ_SEED,
                    z: np.ndarray | None = None) -> dict[str, Any] | None:
    """Robust (RANSAC + least-squares) quadratic fit in centred time — 2-D or 3-D.

    ``t`` are absolute frame indices; the fit is done against ``tc = t - mean(t)``
    and ``t_ref`` is returned so the coefficients stay interpretable.

    **Two spaces, one function.** ``z=None`` is the image-space fit this project has always
    done: ``x(t), y(t)`` in pixels, inliers within ``thr`` px of the curve.  Passing ``z``
    switches to the 3-D route (``TRAJ_SPACE = "3d"``): the same RANSAC and the same refinement
    loop, but three quadratics ``X(t), Y(t), Z(t)`` in **world feet** and inliers within
    ``thr`` ft of the curve in 3-D.  Sharing the estimator is deliberate — a second, subtly
    different RANSAC is how a "3-D" refit ends up selecting different points than the arc the
    reviewer is looking at.

    Returns ``{t_ref, x:[a2,a1,a0], y:[a2,a1,a0], inliers:bool[], residuals:[...],
    n_inliers, arc_rms_px, max_inlier_res_px, arc_rms_all_px}`` in 2-D, and the same keys with
    ``z`` added plus ``residual_unit="ft"``, ``arc_rms_ft``, ``max_inlier_res_ft``,
    ``arc_rms_all_ft`` (and ``arc_rms_px = None``, so a caller reading that key gets an honest
    ``None`` instead of a pixel number that was really in feet) in 3-D.  ``None`` when fewer
    than three distinct frames are supplied (a quadratic is not determined).
    """
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    z = None if z is None else np.asarray(z, float)
    n = len(t)
    if n < 3 or len(set(t.tolist())) < 3:
        return None
    if z is not None and len(z) != n:
        raise ValueError(f"z has {len(z)} value(s) against {n} frame(s)")

    t_ref = float(t.mean())
    tc = t - t_ref

    def fit(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        return (_quad(tc[idx], x[idx]), _quad(tc[idx], y[idx]),
                None if z is None else _quad(tc[idx], z[idx]))

    if n == 3:                                    # exactly determined
        cx, cy, cz = fit(np.arange(n))
        mask = np.ones(n, bool)
    else:
        rng = np.random.default_rng(seed)
        best: tuple[int, float, np.ndarray] | None = None
        for _ in range(int(iters)):
            idx = rng.choice(n, 3, replace=False)
            cx_s, cy_s, cz_s = fit(idx)
            r = _residuals(cx_s, cy_s, tc, x, y, cz_s, z)
            m = r <= thr
            c = int(m.sum())
            if c == 0:
                continue
            rms = float(np.sqrt((r[m] ** 2).mean()))
            if best is None or c > best[0] or (c == best[0] and rms < best[1]):
                best = (c, rms, m.copy())
        if best is None:
            return None
        mask = best[2]
        # refinement: re-fit on the inliers until the inlier set stops growing
        for _ in range(50):
            cx, cy, cz = fit(np.flatnonzero(mask))
            r = _residuals(cx, cy, tc, x, y, cz, z)
            m2 = r <= thr
            if int(m2.sum()) == int(mask.sum()):
                mask = m2
                break
            mask = m2

    cx, cy, cz = fit(np.flatnonzero(mask))
    res = _residuals(cx, cy, tc, x, y, cz, z)
    in_res = res[mask]
    out = {
        "t_ref": t_ref,
        "x": [float(v) for v in cx],
        "y": [float(v) for v in cy],
        "inliers": [bool(v) for v in mask],
        "residuals": [float(v) for v in res],
        "n_inliers": int(mask.sum()),
        "arc_rms_px": float(np.sqrt((in_res ** 2).mean())) if in_res.size else float("nan"),
        "max_inlier_res_px": float(in_res.max()) if in_res.size else float("nan"),
        "arc_rms_all_px": float(np.sqrt((res ** 2).mean())),
    }
    if z is not None:
        # The px-named keys above are meaningless on the 3-D route; they are cleared rather than
        # left holding feet, because a number labelled `_px` that is really in ft is exactly the
        # kind of quietly-wrong value this codebase spends its comments on.
        out["z"] = [float(v) for v in cz]
        out["residual_unit"] = "ft"
        out["arc_rms_ft"] = out["arc_rms_px"]
        out["max_inlier_res_ft"] = out["max_inlier_res_px"]
        out["arc_rms_all_ft"] = out["arc_rms_all_px"]
        out["arc_rms_px"] = None
        out["max_inlier_res_px"] = None
        out["arc_rms_all_px"] = None
    return out


def predict(coeffs: dict, frame: float) -> tuple[float, float]:
    """``(x, y)`` on the fitted curve at an absolute ``frame``."""
    tc = float(frame) - float(coeffs["t_ref"])
    return float(np.polyval(coeffs["x"], tc)), float(np.polyval(coeffs["y"], tc))


def predict3(coeffs: dict, frame: float) -> tuple[float, float, float]:
    """``(X, Y, Z)`` on the fitted 3-D curve at an absolute ``frame``, in world feet.

    The 3-D counterpart of :func:`predict`: same centred-time convention, one more axis.  Raises
    ``KeyError``-free ``ValueError`` when handed a 2-D fit, because silently returning a zero Z
    would make a 2-D curve look like a trajectory that happens to be flat.
    """
    if not isinstance(coeffs, dict) or coeffs.get("z") is None:
        raise ValueError("predict3 was handed a fit with no world Z axis (a 2-D fit)")
    tc = float(frame) - float(coeffs["t_ref"])
    return (float(np.polyval(coeffs["x"], tc)), float(np.polyval(coeffs["y"], tc)),
            float(np.polyval(coeffs["z"], tc)))


def solve_frame_for_y(coeffs: dict, y_value: float, t_min: float | None = None
                      ) -> float | None:
    """Smallest frame >= ``t_min`` where the arc reaches ``y_value`` (image y).

    **Deprecated on the 3-D route.**  This is intersection (iii) of ``intersection-algo.txt``: a
    fitted image curve against a 1-D waterline *row*, which is what candidate #2 used to do.  Under
    ``TRAJ_SPACE = "3d"`` the crossing is solved in world space instead
    (:func:`dog_diving.pool.geometry.intersect_curve_with_elevation`), because a row is a
    property of one camera's picture and ``Z = z_water`` is a property of the pool.  Kept
    unchanged for the 2-D path and for the parity/contact tests that pin it.

    The bridge to ``contact.py`` candidate #2 (PLAN §5): solve ``y(t) = waterline.y``.
    Returns ``None`` when the arc never reaches that row.  Image y grows downward,
    so the *first* crossing after ``t_min`` is the descending branch of the arc.
    """
    a2, a1, a0 = (float(v) for v in coeffs["y"])
    t_ref = float(coeffs["t_ref"])
    roots = np.roots([a2, a1, a0 - float(y_value)])
    frames = sorted(float(r.real) + t_ref for r in roots
                    if abs(float(r.imag)) < 1e-6)
    cands = [f for f in frames if t_min is None or f >= float(t_min)]
    return cands[0] if cands else None


# --- the assembled result ---------------------------------------------------
@dataclass
class Trajectory:
    """PLAN §5's ``trajectory.py`` outputs, plus the evidence behind each judgement."""

    clip_id: str
    n_points: int
    points: list[dict]                        # every accepted detection, frame order
    runs: list[dict]                          # [{i0, i1, start_frame, end_frame, n}]
    flight_run: int | None
    airborne_frame_range: list[int] | None
    n_before_leave: int                       # accepted frames before the flight run
    n_before_entry: int                       # accepted frames after the flight run
    coeffs: dict | None
    inliers: list[dict]                       # arc subset (points within arc_outlier_px)
    n_outliers: int
    arc_rms_px: float | None
    arc_rms_all_px: float | None
    max_inlier_res_px: float | None
    residuals: list[float] | None             # per flight-run point, aligned with `flight_points`
    flight_points: list[dict]
    last_arc_frame: int | None
    last_contact_candidate: dict | None
    cfg: dict[str, Any] = field(default_factory=dict)
    # --- the fork's parabolic arc (``fit_parabolic_trajectory``) ---------------
    #: A, B, C of the pixel-space quadratic — the algorithm the fork's pipeline runs.
    parabola: dict | None = None
    #: Which centerline algorithm drew ``parabola``/``curve`` (``"traj_centerline_1.1"``, or
    #: ``"traj_centerline_1.0"`` for the fork's unconstrained fit).  Stamped so a saved curve
    #: says what produced it.
    traj_version: str | None = None
    #: True when 1.1 had to mirror the raw fit about its apex to make the open ends point at the
    #: bottom edge — i.e. when 1.0 would have drawn this clip concave up.
    parabola_flipped: bool = False
    #: True when even the mirror was undrawable (raw apex off-frame) and 1.1 drew the linear
    #: least-squares line instead; the drawn parabola then has ``a == 0``.
    parabola_linear: bool = False
    #: Its extrapolated points, in image px, from the launch end towards the water.
    curve: list[list[float]] = field(default_factory=list)
    #: Where that curve leaves the bottom edge of the frame (the fork's water contact).
    contact_point: list[float] | None = None
    #: The window actually fitted — the LAST ``LAST_N_POINTS`` accepted detections.
    fit_points: list[dict] = field(default_factory=list)
    fit_rms_px: float | None = None
    #: Why the parabola is missing, when it is (a gate failed, or no frame size was known).
    fit_note: str = ""
    # --- the 3-D route (``TRAJ_SPACE = "3d"``) --------------------------------
    #: ``"2d"`` (image space, the fork's convention) or ``"3d"`` (world feet) — which space
    #: ``coeffs`` lives in, and therefore what ``predict`` means downstream.
    space: str = "2d"
    #: RMS of the inliers in **feet**.  ``None`` on the 2-D route, where ``arc_rms_px`` speaks;
    #: keeping one field per unit is why neither route can be read with the other's tolerance.
    arc_rms_ft: float | None = None
    max_inlier_res_ft: float | None = None
    #: The vertical plane the flight run was taken to lie in — ``geometry.TrajectoryPlane.as_dict()``.
    #: Present only on the 3-D route; its ``rms_ft`` is the evidence that "the jump happened in
    #: one vertical plane" was a fair assumption for this clip.
    plane: dict | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def window_frames(traj: Any) -> list[int]:
    """The frames the trajectory was actually fitted on — ``Trajectory.fit_points``, the last 20.

    Review uses this to keep exactly those detections selected (order 2026-10-28: *"automatically
    deselect the points not being used for the trajectory"*).  Empty when the parabola gates
    rejected the window or the frame size was unknown — then there is no "used" set to keep.
    """
    pts = list(getattr(traj, "fit_points", None) or [])
    if not pts:
        pts = list(((getattr(traj, "parabola", None) or {}).get("fit_points") or []))
    out: list[int] = []
    for p in pts:
        try:
            out.append(int(p["frame"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _parabola_block(pts: Sequence[dict], frame_size: tuple[int, int] | None,
                    version: str | None = None) -> dict[str, Any]:
    """The LAST ``LAST_N_POINTS`` accepted detections, fitted and drawn (order 2026-10-28).

    Window first, then the fit: the reference accumulates every detection of the clip, and on a clip
    that starts with the dog standing on the dock that early tail pushes the quadratic around.  The
    operator asked for the last twenty, which is the flight plus its run-up, so that is the input.

    The parabola it returns is the one :func:`fit_centerline` draws — under ``traj_centerline_1.1``
    that always opens toward the bottom edge of the canvas, so the arc's open ends point at the
    water however the unconstrained quadratic came out.  ``fit_rms_px`` stays measured against the
    RAW fit (``raw_coeffs``), because mirroring a curve for display must not flatter its residual.

    Returns ``{}``-shaped keys ready to splat into :class:`Trajectory`; every value is ``None``/empty
    when the gates fail or the frame size is unknown, so a caller without a size (most unit tests)
    gets exactly the behaviour it had before.
    """
    empty = {"parabola": None, "curve": [], "contact_point": None, "fit_points": [],
             "fit_rms_px": None, "fit_note": "", "traj_version": None, "parabola_flipped": False,
             "parabola_linear": False}
    window = list(pts)[-LAST_N_POINTS:]
    if not window:
        return {**empty, "fit_note": "no accepted detections"}
    if not frame_size or int(frame_size[0]) <= 0 or int(frame_size[1]) <= 0:
        return {**empty, "fit_note": "frame size unknown — the arc needs the picture's edges"}
    fit = fit_centerline(
        window, int(frame_size[0]), int(frame_size[1]), version=version,
        # begin at the earliest of the window, end on the ENTRY detection's x (order 2026-10-28)
        x_end=float(window[-1]["x"]))
    coeffs = fit["coeffs"]
    if coeffs is None:
        return {**empty, "traj_version": fit["version"], "fit_note": fit["note"]}
    xs = np.asarray([float(p["x"]) for p in window], dtype=np.float64)
    ys = np.asarray([float(p["y"]) for p in window], dtype=np.float64)
    raw = fit["raw_coeffs"]
    resid = raw["a"] * xs * xs + raw["b"] * xs + raw["c"] - ys
    note = (f"{REFERENCE_TRAJECTORY_SCRIPT} on the last {len(window)} point(s), "
            f"x {int(window[-len(window)]['x'])} → {int(window[-1]['x'])} px "
            f"(first of the window → entry)")
    if fit["flipped"]:
        note += " — opened toward the bottom edge by " + fit["version"] + " (the raw fit was concave up)"
    if fit["linear_fallback"]:
        note += "; " + fit["note"]
    return {"parabola": coeffs,
            "curve": [[float(a), float(b)] for a, b in fit["curve"]],
            "contact_point": (None if fit["contact"] is None
                              else [float(fit["contact"][0]), float(fit["contact"][1])]),
            "fit_points": window,
            "fit_rms_px": float(np.sqrt(np.mean(resid * resid))),
            "fit_note": note,
            "traj_version": fit["version"],
            "parabola_flipped": bool(fit["flipped"]),
            "parabola_linear": bool(fit["linear_fallback"])}


#: The point keys each space fits against.  A 3-D point carries the pixel columns too (the drawn
#: arc and the 1-D cross-check still need them); the fit only reads these three.
WORLD_KEYS_3D = ("X_ft", "Y_ft", "Z_ft")


def _columns(points: Sequence[dict], use3d: bool) -> tuple[np.ndarray, np.ndarray,
                                                           np.ndarray, np.ndarray | None]:
    """``(t, x, y[, z])`` arrays for a point list, in the space the caller asked for.

    Raises rather than falling back: a 3-D fit quietly fed pixel columns would produce a curve
    whose Z is a row index, and every number downstream would be plausible and wrong.
    """
    t = np.array([float(p["frame"]) for p in points], dtype=float)
    if not use3d:
        return (t, np.array([float(p["x"]) for p in points], dtype=float),
                np.array([float(p["y"]) for p in points], dtype=float), None)
    missing = [k for k in WORLD_KEYS_3D
               if any(p.get(k) is None for p in points)]
    if missing:
        raise ValueError(
            f"space='3d' needs every point to carry {', '.join(WORLD_KEYS_3D)}; {', '.join(missing)} "
            f"is missing from at least one of {len(points)} point(s). Unproject the track first "
            f"(pool.pipeline.track_to_world), rather than letting a pixel column stand in for a "
            f"world coordinate.")
    return (t, *(np.array([float(p[k]) for p in points], dtype=float) for k in WORLD_KEYS_3D))


def build_trajectory(source: Any, cfg: TrajConfig | None = None,
                     clip_id: str | None = None, kp_conf: float | None = None,
                     frame_size: tuple[int, int] | None = None,
                     space: str | None = None, plane: Any = None
                     ) -> Trajectory:
    """Full pipeline: assemble -> runs -> flight run -> robust arc fit -> the fork's parabola.

    ``frame_size`` is ``(width, height)`` in px.  It is what the fork's extrapolation needs to know
    where the water is (the bottom edge of the picture); without it the parabola is skipped and the
    trajectory is exactly what it was before it existed.

    ``space`` picks the space the **fit** happens in — ``"2d"`` (default, image pixels, the fork's
    convention) or ``"3d"`` (world feet).  In 3-D mode every point must carry ``X_ft``/``Y_ft``/
    ``Z_ft``; ``plane`` is the :class:`dog_diving.pool.geometry.TrajectoryPlane` the caller fitted
    to unproject them (passed through rather than re-fitted here, so the curve, the plane and the
    per-frame points cannot disagree about which plane the run was in).
    """
    cfg = cfg or TrajConfig()
    space = str(space if space is not None else cfg.space).lower()
    if space not in ("2d", "3d"):
        raise ValueError(f"space must be '2d' or '3d', got {space!r}")
    use3d = space == "3d"
    if clip_id is None:
        clip_id = str(getattr(source, "clip_id", "") or "")
    pts = assemble(source, kp_conf=kp_conf)
    # The fork's pixel-space parabola is display + parity only; it is computed when the points
    # still carry pixels (they do on both routes) and skipped silently when they do not.
    pixel_pts = [p for p in pts if p.get("x") is not None and p.get("y") is not None]
    arc = _parabola_block(pixel_pts, frame_size) if len(pixel_pts) == len(pts) else {}
    runs_idx = temporal_runs(pts, cfg.max_frame_gap)
    runs = [{"i0": i0, "i1": i1, "start_frame": pts[i0]["frame"],
             "end_frame": pts[i1 - 1]["frame"], "n": i1 - i0} for i0, i1 in runs_idx]

    coeffs = None
    inliers: list[dict] = []
    residuals: list[float] | None = None
    flight_points: list[dict] = []
    flight_run: int | None = None
    airborne: list[int] | None = None
    n_before_leave = n_before_entry = 0
    #: The inlier gate: feet on the 3-D route, pixels on the 2-D one.  Named once so the two
    #: fits cannot be run with each other's tolerance.
    thr = float(cfg.arc_outlier_ft if use3d else cfg.arc_outlier_px)

    def _fit(sub: Sequence[dict]) -> dict | None:
        tt, xx, yy, zz = _columns(sub, use3d)
        return robust_parabola(tt, xx, yy, thr, cfg.ransac_iters, cfg.seed, z=zz)

    # the flight run = most points, then longest span, then lowest inlier RMS
    scored = [i for i, (i0, i1) in enumerate(runs_idx)
              if (i1 - i0) >= cfg.min_run_points]
    if scored:
        def _score(i: int):
            i0, i1 = runs_idx[i]
            fit = _fit(pts[i0:i1])
            rms = (fit["arc_rms_ft"] if use3d else fit["arc_rms_px"]) if fit else float("inf")
            return (-(i1 - i0), -(pts[i1 - 1]["frame"] - pts[i0]["frame"]),
                    float("inf") if rms is None else rms)

        flight_run = min(scored, key=_score)
        i0, i1 = runs_idx[flight_run]
        flight_points = pts[i0:i1]
        fit = _fit(flight_points)
        if fit is not None:
            coeffs = {k: fit[k] for k in (("t_ref", "x", "y", "z") if use3d
                                          else ("t_ref", "x", "y"))}
            residuals = fit["residuals"]
            inliers = [p for p, keep in zip(flight_points, fit["inliers"]) if keep]
            n_outliers = len(flight_points) - int(fit["n_inliers"])
            airborne = [flight_points[0]["frame"], flight_points[-1]["frame"]]
            n_before_leave = sum(1 for p in pts if p["frame"] < airborne[0])
            n_before_entry = sum(1 for p in pts if p["frame"] > airborne[1])
            last_arc_frame = inliers[-1]["frame"] if inliers else airborne[1]
            return Trajectory(
                clip_id=clip_id, n_points=len(pts), points=pts, runs=runs,
                flight_run=flight_run, airborne_frame_range=airborne,
                n_before_leave=n_before_leave, n_before_entry=n_before_entry,
                coeffs=coeffs, inliers=inliers, n_outliers=n_outliers,
                arc_rms_px=fit["arc_rms_px"], arc_rms_all_px=fit["arc_rms_all_px"],
                max_inlier_res_px=fit["max_inlier_res_px"], residuals=residuals,
                flight_points=flight_points, last_arc_frame=last_arc_frame,
                last_contact_candidate=(pts[-1] if pts else None), cfg=cfg.as_dict(),
                space=space, arc_rms_ft=fit.get("arc_rms_ft"),
                max_inlier_res_ft=fit.get("max_inlier_res_ft"),
                plane=(plane.as_dict() if hasattr(plane, "as_dict") else plane),
                **arc,
            )

    return Trajectory(
        clip_id=clip_id, n_points=len(pts), points=pts, runs=runs,
        flight_run=flight_run, airborne_frame_range=None, n_before_leave=0,
        n_before_entry=0, coeffs=None, inliers=[], n_outliers=0, arc_rms_px=None,
        arc_rms_all_px=None, max_inlier_res_px=None, residuals=None,
        flight_points=[], last_arc_frame=None,
        last_contact_candidate=(pts[-1] if pts else None), cfg=cfg.as_dict(),
        space=space, plane=(plane.as_dict() if hasattr(plane, "as_dict") else plane),
        **arc,
    )


# --- per-point confidence labels ---------------------------------------------
# PLAN §5's yellow polyline is drawn through *every accepted* point, so a clip whose
# accepted set contains arc outliers renders as a zig-zag and there is no way to tell a
# 0.99 keypoint from one scraped in at 0.31 by eye.  Printing each point's keypoint
# confidence makes the difference explicit rather than a matter of taste.
CONF_MIN_SPACING_PX = 24     # suppress a label this close to the previous one; 0 = all
CONF_FONT_SCALE = 0.45

def conf_colour(kp_conf: float) -> tuple[int, int, int]:
    """BGR for one point's confidence: green trusted, orange ok, red marginal."""
    if kp_conf >= 0.90:
        return (0, 220, 0)
    if kp_conf >= 0.70:
        return (0, 165, 255)
    return (0, 0, 255)


def conf_labels(
    points: Any,
    *,
    min_spacing_px: int = CONF_MIN_SPACING_PX,
    digits: int = 2,
) -> list[tuple[int, int, str, tuple[int, int, int]]]:
    """``(x, y, text, colour)`` for every point whose confidence should be printed.

    ``min_spacing_px`` suppresses a label sitting within that many pixels on *both* axes
    of the previous drawn label.  A dog that is hovering, or standing on the dock, yields
    dozens of accepted points in one spot with near-identical confidences, and printing
    all of them overprints into an unreadable blob.  ``0`` labels every point; the count
    of points vs the count of labels is reported by the gate so the thinning is never
    silent.  Points without a finite ``kp_conf`` are skipped rather than labelled ``nan``.
    """
    out: list[tuple[int, int, str, tuple[int, int, int]]] = []
    last: tuple[int, int] | None = None
    for p in points:
        c = p.get("kp_conf")
        if c is None or not np.isfinite(float(c)):
            continue
        c = float(c)
        x, y = int(round(float(p["x"]))), int(round(float(p["y"])))
        if min_spacing_px > 0 and last is not None:
            if abs(x - last[0]) < min_spacing_px and abs(y - last[1]) < min_spacing_px:
                continue
        out.append((x, y, f"{c:.{digits}f}", conf_colour(c)))
        last = (x, y)
    return out


def refit(points: Sequence[dict], cfg: "TrajConfig | None" = None,
          frame_size: tuple[int, int] | None = None,
          space: str | None = None) -> dict[str, Any]:
    """Fit the arc to an explicit point list — Review's include/exclude.

    Review lets the operator click a detection out of the arc (a handler's leg, a splash point, a box
    that latched onto a banner).  This is the same robust fit :func:`build_trajectory` uses, over
    whatever subset survives, so the arc panel and the arc drawn on the frame agree by construction.
    The fork's parabola is re-run on the same subset (last ``LAST_N_POINTS`` of it), so the drawn
    curve follows the points the operator kept.

    ``space="3d"`` refits in world feet from ``X_ft``/``Y_ft``/``Z_ft`` with the same estimator and
    the same gates, and reports ``rms_ft`` instead of ``rms_px`` — so deselecting a point on the 3-D
    route moves the world curve, not a pixel-space lookalike of it.

    Returns ``{coeffs, inliers, frame_range, n, rms_px, parabola, curve, contact}`` (plus ``z`` in
    ``coeffs`` and ``rms_ft`` when ``space="3d"``); ``coeffs`` is
    ``None`` when the remaining points cannot determine a quadratic (fewer than 3 distinct frames) —
    the caller should then keep the previous arc rather than draw a line through nothing.
    """
    cfg = cfg or TrajConfig()
    pts = list(points)
    space = str(space if space is not None else cfg.space).lower()
    use3d = space == "3d"
    has_px = all(p.get("x") is not None and p.get("y") is not None for p in pts)
    arc = (_parabola_block(pts, frame_size) if has_px
           else {"parabola": None, "curve": [], "contact_point": None})
    out: dict[str, Any] = {"coeffs": None, "inliers": [], "frame_range": None, "n": len(pts),
                           "rms_px": None,
                           "parabola": arc["parabola"], "curve": arc["curve"],
                           "contact": arc["contact_point"]}
    if len(pts) < 3:
        return out
    t, x, y, z = _columns(pts, use3d)
    thr = float(cfg.arc_outlier_ft if use3d else cfg.arc_outlier_px)
    fit = robust_parabola(t, x, y, thr, cfg.ransac_iters, cfg.seed, z=z)
    if fit is None:
        return out
    out["coeffs"] = {k: fit[k] for k in (("t_ref", "x", "y", "z") if use3d
                                         else ("t_ref", "x", "y"))}
    out["inliers"] = [p for p, keep in zip(pts, fit["inliers"]) if keep]
    out["frame_range"] = [int(min(t)), int(max(t))]
    out["rms_px"] = fit["arc_rms_px"]
    if use3d:
        out["rms_ft"] = fit["arc_rms_ft"]
    return out


# --- overlay (M4's visual check; annotate.py owns the full frame in M7) ------
def draw_overlay(
    frame,
    traj: Trajectory,
    thickness: int = 2,
    *,
    show_conf: bool = True,
    conf_min_spacing_px: int = CONF_MIN_SPACING_PX,
    conf_font_scale: float = CONF_FONT_SCALE,
    arc: dict[str, Any] | None = None,
    excluded: set[int] | tuple[int, ...] = (),
):
    """Draw the track (thin polyline) + the fitted arc, in the plane overlay's weights.

    Operator order (2026-10-21): *"copy the new formatting of the lines instead of the old bulky,
    obstructive lines"*.  The weights follow ``plane.draw_grid_on`` — 1-2 px lines and 3 px handles —
    instead of the vendored reference's ``thickness=4`` polyline with 5 px rings, which on a 960-px
    frame covered the dog it was meant to annotate.  This is therefore **no longer** byte-identical to
    ``draw_tail_trajectory.py``'s output, and the reference comparison in M4 is about geometry, not
    stroke width.

    ``arc`` overrides the fitted curve (Review's clicked-out subset: see :func:`refit`), and
    ``excluded`` marks the points that were taken out so the operator can see what is off the arc.
    """
    import cv2  # local: cv2 is only needed to draw

    out = frame.copy()
    drop = {int(f) for f in (excluded or ())}
    kept = [p for p in traj.points if int(p["frame"]) not in drop]
    pts = [(int(round(p["x"])), int(round(p["y"]))) for p in kept]
    if len(pts) > 1:
        cv2.polylines(out, [np.array(pts, np.int32).reshape(-1, 1, 2)], False,
                      (0, 255, 255), max(1, int(thickness)))

    coeffs = (arc or {}).get("coeffs") if arc is not None else traj.coeffs
    inliers = (arc or {}).get("inliers") if arc is not None else traj.inliers
    frame_range = ((arc or {}).get("frame_range") if arc is not None
                   else traj.airborne_frame_range)
    if coeffs and frame_range:
        f0, f1 = frame_range
        curve = [tuple(int(round(v)) for v in predict(coeffs, f)) for f in range(int(f0), int(f1) + 1)]
        if len(curve) > 1:
            cv2.polylines(out, [np.array(curve, np.int32).reshape(-1, 1, 2)], False,
                          (0, 200, 0), 2)

    for p in inliers or []:
        if int(p["frame"]) in drop:
            continue
        cv2.circle(out, (int(round(p["x"])), int(round(p["y"]))), 3, (255, 0, 255), 1)
    for f in excluded or ():
        for p in traj.points:
            if int(p["frame"]) == int(f):
                c = (int(round(p["x"])), int(round(p["y"])))
                cv2.circle(out, c, 3, (150, 150, 150), 1)          # hollow: out of the arc
                cv2.line(out, (c[0] - 3, c[1]), (c[0] + 3, c[1]), (150, 150, 150), 1)
                break
    if pts:
        cv2.circle(out, pts[-1], 4, (0, 0, 255), -1)

    if show_conf:
        h, w = out.shape[:2]
        for x, y, text, colour in conf_labels(traj.points, min_spacing_px=conf_min_spacing_px):
            if not (0 <= x < w and 0 <= y < h):
                continue
            cv2.circle(out, (x, y), 3, colour, -1)
            tw = int(11 * conf_font_scale * len(text))          # rough text width
            tx = x + 7 if x + 7 + tw < w else max(0, x - 9 - tw)
            ty = y - 6 if y - 6 > 12 else y + 18                # keep on the frame
            cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, conf_font_scale,
                        (0, 0, 0), 3)                           # outline: legible on any bg
            cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, conf_font_scale,
                        (255, 255, 255), 1)                     # face
    return out
