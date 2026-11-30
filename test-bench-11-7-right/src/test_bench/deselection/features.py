"""Features F1–F11 — one row per detection record (``PLAN-autodeselection.md`` §3).

Every feature is computable locally from ``detections.json``, ``manifest.json``, the
clip's plane document and (when it exists) the ``conf=0.03`` raw records.  Nothing here
decides anything: D1 is descriptive, and the rules that consume these columns live in
``rules.py`` (D2/D3).

The reference flight is the clip's own accepted points fitted with the *actual scoring
fit* (``dog_diving.trajectory.fit_centerline``, ``traj_centerline_1.0``), so a feature's
pixel residual means the same thing the scorer's residual means.  Exactly one fit is made
here; the three-fit ``ref0/ref1/ref2`` protocol belongs to ``reference.py`` (D2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from dog_diving import trajectory as _trajectory

from . import geometry as _geometry
from . import runs as _runs

#: C1's bracket window (frames) — a new detection is only "where the body must be" when
#: the accepted points on either side are this close in time.
BRACKET_GAP = 8
#: The scoring fit's own gates; a reference that cannot clear them is absent, not faked.
MIN_POINTS = _trajectory.PARABOLA_MIN_POINTS
FIT_VERSION = "traj_centerline_1.0"
#: Clip frame rate, for the one place a rule needs a *duration* rather than a frame count
#: (R3's "over ≥1 s").  Measured, not assumed: all 83 copies' ``manifest.json`` carry
#: ``meta.fps == 30.0`` (83/83, ``out/prebake/e4_chains.py`` run 2026-11-25).  A clip at a
#: different rate would make the second this rule reads wrong, so the constant is stated here
#: rather than buried in the rule.
CLIP_FPS = 30.0


def _kp(rec: dict, key: str) -> list | None:
    v = rec.get(key)
    return v if isinstance(v, (list, tuple)) and len(v) >= 3 else None


def keypoint(rec: dict) -> list | None:
    """The body keypoint a record is measured by: tailset, else nose (M0's rule)."""
    return _kp(rec, "tailset") or _kp(rec, "nose")


def tailset(rec: dict) -> list | None:
    """The record's tailset keypoint, or ``None`` — the row's body position, when present."""
    return _kp(rec, "tailset")


def nose(rec: dict) -> list | None:
    """The record's nose keypoint, or ``None``."""
    return _kp(rec, "nose")


@dataclass(frozen=True)
class Reference:
    """A fitted flight arc: coefficients, honesty metrics and the domain it was fitted on."""

    coeffs: dict
    rms_px: float
    x0: float
    x1: float
    frame0: int
    frame1: int
    n_points: int
    version: str

    def residual_px(self, px: float, py: float) -> float:
        """Vertical distance from ``(px, py)`` to the arc at ``px`` (px)."""
        return abs(float(np.polyval([self.coeffs["a"], self.coeffs["b"], self.coeffs["c"]], px)) - py)

    def in_span(self, px: float) -> bool:
        return self.x0 <= px <= self.x1

    def side(self, px: float) -> str:
        if px < self.x0:
            return "left"
        if px > self.x1:
            return "right"
        return "in"


def reference_from_points(points: Sequence[dict], frame_size: Sequence[int]) -> Reference | None:
    """Fit ``traj_centerline_1.0`` through accepted points; ``None`` when the fit refuses.

    ``points`` are assembled trajectory points (``{frame, x, y, kp_conf}``).  A refusal is
    reported as absence — the plan's no-fit default is that only the pixel-only rules may
    then apply, never a fudged reference.
    """
    pts = list(points)
    if len(pts) < MIN_POINTS:
        return None
    w, h = int(frame_size[0]), int(frame_size[1])
    fit = _trajectory.fit_centerline(pts, w, h, version=FIT_VERSION,
                                     x_end=float(pts[-1]["x"]))
    raw = fit.get("raw_coeffs")
    if not raw:
        return None
    xs = np.asarray([p["x"] for p in pts], float)
    ys = np.asarray([p["y"] for p in pts], float)
    resid = raw["a"] * xs * xs + raw["b"] * xs + raw["c"] - ys
    return Reference(coeffs=dict(raw), rms_px=float(np.sqrt(np.mean(resid * resid))),
                     x0=float(xs.min()), x1=float(xs.max()),
                     frame0=int(pts[0]["frame"]), frame1=int(pts[-1]["frame"]),
                     n_points=len(pts), version=fit.get("version") or FIT_VERSION)


def _chain(tail_rows: Iterable[dict], frame_height: float) -> dict[int, dict]:
    """``{frame: run block}`` for the rows of one source, chained by ``runs.group_runs``."""
    pts = []
    for r in tail_rows:
        k = keypoint(r)
        if k is None:
            continue
        pts.append((int(r["frame"]), float(k[0]), float(k[1]),
                    float(k[2]) if len(k) > 2 else None))
    pts.sort(key=lambda p: p[0])
    out: dict[int, dict] = {}
    for block in _runs.run_stats(pts, frame_height):
        for (f, _x, _y, _c) in block["run"]:
            out[f] = block
    return out


@dataclass
class ClipContext:
    """Everything one clip's feature rows are measured against."""

    clip_id: str
    camera: str
    frame_size: tuple[int, int]
    plane: _geometry.PlaneFrame | None
    ref: Reference | None
    accepted: list[dict]
    median_body_px: float | None
    chains: dict[str, dict[int, dict]] = field(default_factory=dict)
    #: The operator's ground-truth landing pixel ``(frame, x_px, y_px)``, when the clip has one.
    gt_point: tuple[int, float, float] | None = None
    #: Per-frame step into the row from the previous keypoint row of the *old* table:
    #: ``{frame: {"v_x_px", "v_y_px", "v_x_dev_px", "dt"}}`` — the (R) family's only input.
    steps: dict[int, dict] = field(default_factory=dict)
    #: The clip's own dominant image-x velocity (px/frame), median over accepted steps.
    trend_px: float | None = None
    #: The flight's apex frame (image y minimum), from a time-parameterised quadratic fit.
    apex_frame: float | None = None
    #: R5's window edge: the last accepted frame whose smoothed image-y step is still downward
    #: (the body still descending toward the water).  ``None`` when the clip cannot be measured,
    #: in which case R5 abstains rather than guessing a window edge.
    descent_end_frame: float | None = None
    #: Optional per-frame single-view review flags (I15b) from a paired camera view.
    single_view_flags: dict[int, bool] | None = None

    @property
    def accepted_frames(self) -> list[int]:
        return [p["frame"] for p in self.accepted]


def _has_view(rec: dict | None) -> bool:
    """True when ``rec`` carries a non-null tailset keypoint."""
    return bool(rec is not None and rec.get("tailset") is not None)


def _annotate_records(records: Sequence[dict] | None, flags: dict[int, bool] | None
                      ) -> list[dict] | None:
    """Return non-mutating copies with ``single_view_flag`` attached (never touches accepted)."""
    if records is None:
        return None
    return [
        {**r, "single_view_flag": (None if flags is None else flags.get(int(r.get("frame", i))))}
        for i, r in enumerate(records)
    ]


def compute_single_view_flags(cam0_records: Sequence[dict] | None,
                              cam1_records: Sequence[dict] | None) -> dict[str, Any]:
    """Compute I15b single-view review flags (flag only, never auto-remove or mutate).

    A paired frame-slot is flagged when ``xor(tailset_cam0 != None, tailset_cam1 != None)``.
    For single-camera jumps (either input ``None``), returns ``paired_jump=False`` and
    empty flag sets. Never mutates inputs or alters ``accepted`` / ``deselected``.
    """
    if cam0_records is None or cam1_records is None:
        return {
            "paired_jump": False,
            "flags": {}, "by_frame": {}, "view_by_frame": {},
            "flagged_frames": [], "cam0_only_frames": [], "cam1_only_frames": [],
            "both_view_frames": [], "neither_frames": [],
            "n_slots": 0, "n_single_view": 0, "n_both_view": 0,
            "n_cam0_only": 0, "n_cam1_only": 0, "n_neither": 0,
            "single_view_frac": 0.0,
            "cam0_records": _annotate_records(cam0_records, None),
            "cam1_records": _annotate_records(cam1_records, None),
        }

    map0 = {int(r.get("frame", i)): r for i, r in enumerate(cam0_records)}
    map1 = {int(r.get("frame", i)): r for i, r in enumerate(cam1_records)}
    frames = sorted(set(map0) & set(map1))
    flags: dict[int, bool] = {}
    view_by_frame: dict[int, str] = {}
    buckets: dict[str, list[int]] = {"both": [], "cam0_only": [], "cam1_only": [], "neither": []}
    flagged: list[int] = []
    for f in frames:
        s0, s1 = _has_view(map0[f]), _has_view(map1[f])
        flag = bool(s0 ^ s1)
        view = "both" if (s0 and s1) else ("cam0_only" if s0 else ("cam1_only" if s1 else "neither"))
        flags[f] = flag
        view_by_frame[f] = view
        buckets[view].append(f)
        if flag:
            flagged.append(f)

    n_slots = len(frames)
    return {
        "paired_jump": True,
        "flags": flags, "by_frame": dict(flags), "view_by_frame": view_by_frame,
        "flagged_frames": flagged,
        "cam0_only_frames": buckets["cam0_only"],
        "cam1_only_frames": buckets["cam1_only"],
        "both_view_frames": buckets["both"],
        "neither_frames": buckets["neither"],
        "n_slots": n_slots,
        "n_single_view": len(flagged),
        "n_both_view": len(buckets["both"]),
        "n_cam0_only": len(buckets["cam0_only"]),
        "n_cam1_only": len(buckets["cam1_only"]),
        "n_neither": len(buckets["neither"]),
        "single_view_frac": (len(flagged) / n_slots) if n_slots else 0.0,
        "cam0_records": _annotate_records(cam0_records, flags),
        "cam1_records": _annotate_records(cam1_records, flags),
    }


def accepted_points(records: Sequence[dict]) -> list[dict]:
    """``[{frame, x, y, kp_conf}]`` for rows the pipeline accepted (via ``trajectory``)."""
    return _trajectory.assemble(list(records))


def body_median_px(records: Sequence[dict]) -> float | None:
    """Median ``‖nose − tailset‖`` over accepted rows carrying both (F6's clip scale)."""
    seps = []
    for r in records:
        if not r.get("accepted"):
            continue
        n, t = _kp(r, "nose"), _kp(r, "tailset")
        if n is not None and t is not None:
            seps.append(float(np.hypot(n[0] - t[0], n[1] - t[1])))
    return float(np.median(seps)) if seps else None


def _clip_kinematics(records: Sequence[dict], window: int = 5
                     ) -> tuple[dict[int, dict], float | None, float | None]:
    """Steps into each keypoint row, the clip's own trend, and the apex frame (image space).

    Mirrors E2's arithmetic exactly (``out/prebake/e2_model.py``): a step is the difference from
    the **previous row that carries a keypoint**, normalised to px per frame; the trend is the
    median of those steps where both ends are accepted (falling back to all steps when the clip
    has no accepted pair); ``v_x_dev_px`` is the step minus the median of the ``window`` steps
    around it, the row's own step excluded — that is the plan's "median dx over a 5-frame
    window" and E2's ``R1w``.

    The apex is a *time-parameterised* quadratic ``py(t)`` over accepted rows (the skill's
    pitfall: ``y = f(x)`` is not a ballistic model).  When that fit is not a downward parabola
    in image y, the apex is the accepted row with the smallest py, and ``None`` when the clip has
    no accepted rows — the (R2) sentence then abstains rather than guessing a side.
    """
    pts = []
    for r in records:
        k = keypoint(r)
        if k is None:
            continue
        pts.append((int(r["frame"]), float(k[0]), float(k[1]), bool(r.get("accepted"))))
    pts.sort(key=lambda p: p[0])
    steps: dict[int, dict] = {}
    if len(pts) < 2:
        return steps, None, _apex_frame(pts)
    frames = np.asarray([p[0] for p in pts], float)
    px = np.asarray([p[1] for p in pts], float)
    py = np.asarray([p[2] for p in pts], float)
    acc = np.asarray([p[3] for p in pts], bool)
    dt = np.diff(frames)
    ok = dt > 0
    vx = np.zeros(len(dt))
    vy = np.zeros(len(dt))
    vx[ok] = np.diff(px)[ok] / dt[ok]
    vy[ok] = np.diff(py)[ok] / dt[ok]
    vx[~ok] = np.nan
    vy[~ok] = np.nan
    pair_acc = acc[1:] & acc[:-1] & ok
    finite = np.isfinite(vx)
    trend = (float(np.median(vx[pair_acc])) if pair_acc.any()
             else (float(np.median(vx[finite])) if finite.any() else None))
    half = max(1, int(window) // 2)
    for i in range(len(dt)):
        if not ok[i]:
            continue
        lo, hi = max(0, i - half), min(len(dt) - 1, i + half)
        others = [vx[j] for j in range(lo, hi + 1) if j != i and np.isfinite(vx[j])]
        med = float(np.median(others)) if others else trend
        steps[int(frames[i + 1])] = {
            "v_x_px": round(float(vx[i]), 2), "v_y_px": round(float(vy[i]), 2),
            "v_x_dev_px": None if med is None else round(float(vx[i]) - med, 2),
            "dt": float(dt[i])}
    return steps, trend, _apex_frame(pts)


def _apex_frame(pts: Sequence[tuple[int, float, float, bool]]) -> float | None:
    """Apex frame in image coordinates: the minimum of the fitted ``py(t)`` (skill: time first)."""
    acc = [(f, y) for (f, _x, y, a) in pts if a]
    if not acc:
        return None
    if len(acc) >= 3:
        t = np.asarray([f for f, _y in acc], float)
        y = np.asarray([yy for _f, yy in acc], float)
        a2, b2, _c2 = np.polyfit(t, y, 2)
        if np.isfinite(a2) and a2 > 0:
            return float(-b2 / (2.0 * a2))
    return float(min(acc, key=lambda p: p[1])[0])


#: R5's default bar: an accepted step of at least this many image px per frame, downward (image
#: y grows toward the water), is the body still descending.  2 px/frame at ``CLIP_FPS`` is
#: 0.12x the accepted intra-flight p50 of 17 px/frame (``PLAN-physics-v2.md`` §2), so the bar
#: reads "still heading for the pool", not "moving fast"; it is a knob, measured at 1/2/3 px in
#: ``out/prebake/E5_metrics.json`` before any arm was baked.
DESCENT_T_PX: float = 2.0
#: Steps smoothed over this many accepted steps (the skill's trap: a pair test is not a trend
#: test, so a single noisy step must not move the window edge).
DESCENT_WINDOW: int = 3
#: A fitted apex further than this many frames outside the accepted span is not the apex *of the
#: observed flight* (a poorly conditioned parabola can put the vertex tens of frames before the
#: first accepted row, e.g. -258 against rows 13..39); the observed image-y minimum is used then.
DESCENT_APEX_SLACK: float = 15.0


def _descent_end(pts: Sequence[tuple[int, float, float, bool]], apex_frame: float | None,
                 t_px: float = DESCENT_T_PX, window: int = DESCENT_WINDOW) -> float | None:
    """R5's window edge: the last accepted frame whose smoothed image-y step is still downward.

    Arithmetic (skill §1/§3): steps are taken between **consecutive accepted rows**,
    ``v_y = (y - y_prev) / (f - f_prev)`` px per frame, with image y growing downward toward the
    water; a step into a row is *descending* when its median over the ``window`` steps ending at
    that row is ``>= t_px``.  Only rows after the apex are eligible — before it the body is
    climbing, and the run-up can never be inside this window.  The edge is the largest eligible
    frame that qualifies, or ``None`` when no eligible step qualifies (a clip with no measurable
    descent), which makes R5 abstain rather than trim a window it cannot see.
    """
    acc = [(f, y) for (f, _x, y, a) in sorted(pts, key=lambda p: p[0]) if a]
    if apex_frame is None or len(acc) < 2:
        return None
    if not (acc[0][0] - DESCENT_APEX_SLACK <= apex_frame <= acc[-1][0] + DESCENT_APEX_SLACK):
        apex_frame = float(min(acc, key=lambda p: p[1])[0])
    steps: list[tuple[int, float]] = []
    for (f0, y0), (f1, y1) in zip(acc, acc[1:]):
        if f1 <= f0:
            continue
        steps.append((int(f1), (float(y1) - float(y0)) / float(f1 - f0)))
    best: float | None = None
    for i, (f, v) in enumerate(steps):
        if f <= apex_frame:
            continue
        lo = max(0, i - max(1, int(window)) + 1)
        win = [vv for (_ff, vv) in steps[lo:i + 1]]
        # Both conditions: the row's own step is still downward AND the smoothed trend is, so a
        # single noisy step can neither open nor extend the window.
        if v >= t_px and win and float(np.median(win)) >= t_px:
            best = float(f)
    return best



def build_context(clip_id: str, camera: str, records: Sequence[dict],
                  plane_doc: dict | None, frame_size: Sequence[int],
                  raw_records: Sequence[dict] | None = None,
                  gt_point: tuple[int, float, float] | None = None,
                  descent_t_px: float = DESCENT_T_PX,
                  descent_window: int = DESCENT_WINDOW,
                  partner_records: Sequence[dict] | None = None) -> ClipContext:
    """Assemble a :class:`ClipContext` (one reference fit, per-source run chains)."""
    size = (int(frame_size[0]), int(frame_size[1]))
    ctx = ClipContext(clip_id=clip_id, camera=camera, frame_size=size,
                      plane=_geometry.plane_frame(plane_doc, size),
                      ref=None, accepted=accepted_points(records),
                      median_body_px=body_median_px(records), gt_point=gt_point)
    ctx.ref = reference_from_points(ctx.accepted, size) if ctx.accepted else None
    ctx.steps, ctx.trend_px, ctx.apex_frame = _clip_kinematics(records)
    pts = []
    for r in records:
        k = keypoint(r)
        if k is None:
            continue
        pts.append((int(r["frame"]), float(k[0]), float(k[1]), bool(r.get("accepted"))))
    ctx.descent_end_frame = _descent_end(pts, ctx.apex_frame, t_px=descent_t_px,
                                         window=descent_window)
    ctx.chains["old"] = _chain(records, float(size[1]))
    if raw_records is not None:
        ctx.chains["raw"] = _chain(raw_records, float(size[1]))
    if partner_records is not None:
        ctx.single_view_flags = compute_single_view_flags(records, partner_records)["flags"]
    return ctx


def _time_bracket(acc: Sequence[dict], frame: int, px: float, py: float
                  ) -> tuple[float | None, int | None, float | None]:
    """Distance from ``(px, py)`` to the linear interpolation between the accepted points
    bracketing ``frame``, the bracket gap, and the bracket pair's x separation.

    No bracket (or a gap > ``BRACKET_GAP``) gives ``None`` distance — the row is out of the
    time domain the flight constrains.  ``dx`` is C1's one-sentence guard: interpolating
    between a static object and a real point is not a flight, so a pair closer than
    ``MIN_BRACKET_DX`` in x cannot legitimise a new detection sitting next to it.
    """
    if len(acc) < 2:
        return None, None, None
    fs = [p["frame"] for p in acc]
    i = int(np.searchsorted(fs, frame))
    if i <= 0 or i >= len(fs):
        return None, None, None
    f0, f1 = fs[i - 1], fs[i]
    gap = f1 - f0
    if gap <= 0 or gap > BRACKET_GAP:
        return None, gap, None
    t = (frame - f0) / float(gap)
    ix = acc[i - 1]["x"] + t * (acc[i]["x"] - acc[i - 1]["x"])
    iy = acc[i - 1]["y"] + t * (acc[i]["y"] - acc[i - 1]["y"])
    dx = abs(acc[i]["x"] - acc[i - 1]["x"])
    return float(np.hypot(ix - px, iy - py)), gap, float(dx)


def _anchor_line(acc: Sequence[dict], frame: int, px: float, py: float,
                 gt: tuple[int, float, float] | None
                 ) -> tuple[float | None, int | None, float | None]:
    """Distance from ``(px, py)`` to the straight-line interpolation of the clip's one flight,
    anchored at the first surviving accepted detection and the operator's ground-truth landing.

    This is the whole-flight counterpart of :func:`_time_bracket`: where no surviving pair
    brackets the frame, the body is still on *some* path from the first point it was seen at to
    the point the operator says it entered the water.  Frames outside ``[first, gt]`` abstain,
    and the caller's own x-separation guard rejects an anchor pair that is not a flight at all.
    """
    if not acc or gt is None:
        return None, None, None
    f0, x0, y0 = int(acc[0]["frame"]), float(acc[0]["x"]), float(acc[0]["y"])
    fg, xg, yg = int(gt[0]), float(gt[1]), float(gt[2])
    if fg <= f0:
        return None, None, None
    dx = abs(xg - x0)
    if frame < f0 or frame > fg:
        return None, fg - f0, float(dx)
    t = (frame - f0) / float(fg - f0)
    ix = x0 + t * (xg - x0)
    iy = y0 + t * (yg - y0)
    return float(np.hypot(ix - px, iy - py)), fg - f0, float(dx)


def phase_of(frame: int, ref: Reference | None) -> str:
    """``pre``/``in``/``post`` flight vs the reference's frame range, or ``no_ref``."""
    if ref is None:
        return "no_ref"
    if frame < ref.frame0:
        return "pre"
    if frame > ref.frame1:
        return "post"
    return "in"


def features_for(rec: dict, ctx: ClipContext, source: str,
                 point_px: tuple[float, float] | None = None) -> dict[str, Any] | None:
    """One feature row for ``rec``; ``None`` when the record carries no keypoint at all."""
    k = keypoint(rec)
    if point_px is not None:
        px, py = float(point_px[0]), float(point_px[1])
        kp_conf = None
    elif k is not None:
        px, py = float(k[0]), float(k[1])
        kp_conf = float(k[2]) if len(k) > 2 and k[2] is not None else None
    else:
        return None
    frame = int(rec["frame"])
    row: dict[str, Any] = {
        "clip": ctx.clip_id, "camera": ctx.camera, "frame": frame, "source": source,
        "accepted": bool(rec.get("accepted")), "deselected": bool(rec.get("deselected")),
        "has_tailset": _kp(rec, "tailset") is not None,
        "px": round(px, 2), "py": round(py, 2),
        "cluster_n_15px": (
            sum(1 for p in ctx.accepted if float(np.hypot(p["x"] - px, p["y"] - py)) <= 15.0)
            if ctx.accepted else None
        ),
    }

    # --- F1–F5: world-plane geometry, camera-independent ---
    if ctx.plane is not None:
        world = _geometry.px_to_world(ctx.plane, px, py)
        if world is not None:
            X, Y = world
            row.update(x_ft=round(X, 3), y_ft=round(Y, 3),
                       d_center_ft=round(_geometry.d_center_ft(ctx.plane, Y), 3),
                       behind_dock_ft=round(_geometry.behind_dock_ft(X), 3),
                       in_pool=_geometry.in_pool(ctx.plane, X, Y),
                       region=_geometry.region(ctx.plane, Y))
        else:
            row.update(x_ft=None, y_ft=None, d_center_ft=None, behind_dock_ft=None,
                       in_pool=None, region=None)
        row.update(edge_px=round(_geometry.edge_px(ctx.plane, px, py), 2),
                   edge_frac=round(_geometry.edge_frac(ctx.plane, px, py), 4))
    else:
        row.update(x_ft=None, y_ft=None, d_center_ft=None, behind_dock_ft=None,
                   in_pool=None, region=None, edge_px=None, edge_frac=None)

    # --- F6: body length proxy (guard only — measured weak, §3) ---
    n, t = _kp(rec, "nose"), _kp(rec, "tailset")
    body = (round(float(np.hypot(n[0] - t[0], n[1] - t[1])), 2)
            if (n is not None and t is not None) else None)
    row["body_px"] = body
    row["body_ratio"] = (round(body / ctx.median_body_px, 3)
                         if (body is not None and ctx.median_body_px) else None)

    # --- F7: run statistics from the same chaining M0 used ---
    block = ctx.chains.get(source, {}).get(frame)
    if block is None:
        row.update(run_n=None, run_x_span=None, run_x_span_ft=None, run_y_span=None,
                   run_rms_px=None, run_net_dy=None, run_motion=None, run_coherence=None,
                   run_radius_px=None, run_dur_s=None, run_world_span_ft=None,
                   run_all_behind=None, run_reaches_water=None)
    else:
        st = block["stats"]
        ys = [p[2] for p in block["run"]]
        rx = [p[1] for p in block["run"]]
        cx, cy = float(np.mean(rx)), float(np.mean(ys))
        radius_px = round(max(float(np.hypot(x - cx, y - cy)) for x, y in zip(rx, ys)), 2)
        # A3 is stated in world feet; a run's pixel span is camera-dependent, so the span
        # the rule reads is converted point-by-point through the same plane mapping.
        span_ft = None
        world_span_ft = None
        all_behind = None
        reaches_water = None
        if ctx.plane is not None:
            xs_ft = []
            ws = []
            for (_f, x, y, _c) in block["run"]:
                w = _geometry.px_to_world(ctx.plane, x, y)
                if w is not None:
                    xs_ft.append(w[0])
                    ws.append(w)
            if len(xs_ft) >= 2:
                span_ft = round(max(xs_ft) - min(xs_ft), 3)
            if ws and len(ws) == len(block["run"]):
                # R3's sentence is a *world* sentence: the run's largest excursion in either
                # world axis, and two conjuncts read off the same projection (behind the dock
                # edge; no member inside the pool rectangle).  ``None`` when any member fails
                # to project, so a rule reading these abstains instead of guessing.
                xw = [w[0] for w in ws]
                yw = [w[1] for w in ws]
                world_span_ft = round(max(max(xw) - min(xw), max(yw) - min(yw)), 3)
                all_behind = bool(all(v < 0.0 for v in xw))
                reaches_water = bool(any(_geometry.in_pool(ctx.plane, w[0], w[1]) for w in ws))
        frames = [p[0] for p in block["run"]]
        dur_s = round((max(frames) - min(frames) + 1) / CLIP_FPS, 3) if frames else None
        row.update(run_n=st.get("n"), run_x_span=st.get("x_span"), run_x_span_ft=span_ft,
                   run_y_span=st.get("y_span"), run_rms_px=st.get("rms_px"),
                   run_radius_px=radius_px, run_dur_s=dur_s,
                   run_world_span_ft=world_span_ft, run_all_behind=all_behind,
                   run_reaches_water=reaches_water,
                   run_net_dy=round(ys[-1] - ys[0], 1), run_motion=block["motion"],
                   run_coherence=block["coherence"])

    # --- F8: ballistic consistency (only meaningful in span, B4) ---
    if ctx.ref is not None:
        row.update(d_arc_px=round(ctx.ref.residual_px(px, py), 2),
                   in_span=ctx.ref.in_span(px), arc_side=ctx.ref.side(px),
                   ref_rms_px=round(ctx.ref.rms_px, 2),
                   ref_x0=round(ctx.ref.x0, 1), ref_x1=round(ctx.ref.x1, 1),
                   ref_frame0=ctx.ref.frame0, ref_frame1=ctx.ref.frame1)
    else:
        row.update(d_arc_px=None, in_span=None, arc_side=None, ref_rms_px=None,
                   ref_x0=None, ref_x1=None, ref_frame0=None, ref_frame1=None)

    # --- F9: the time-domain bracket (the sharpest measured signal) ---
    d_time, gap, dx = _time_bracket(ctx.accepted, frame, px, py)
    row.update(d_time_px=None if d_time is None else round(d_time, 2), dt_bracket=gap,
               bracket_dx_px=None if dx is None else round(dx, 2))

    # --- F9b: the whole-flight anchor pair (first accepted point → ground-truth landing) ---
    d_anchor, dt_anchor, anchor_dx = _anchor_line(ctx.accepted, frame, px, py, ctx.gt_point)
    row.update(d_anchor_px=None if d_anchor is None else round(d_anchor, 2),
               dt_anchor=dt_anchor,
               anchor_dx_px=None if anchor_dx is None else round(anchor_dx, 2))

    # --- F10/F11 ---
    row["phase"] = phase_of(frame, ctx.ref)
    # --- F12: the (R) family's step features (image space, px per frame) ---
    st = ctx.steps.get(frame)
    if st is None:
        row.update(v_x_px=None, v_y_px=None, v_x_dev_px=None, step_dt=None)
    else:
        row.update(v_x_px=st["v_x_px"], v_y_px=st["v_y_px"],
                   v_x_dev_px=st["v_x_dev_px"], step_dt=st["dt"])
    row["trend_px"] = None if ctx.trend_px is None else round(ctx.trend_px, 3)
    row["apex_side"] = (None if ctx.apex_frame is None
                        else ("pre" if frame < ctx.apex_frame else "post"))
    # --- F12b: R5's window edge (the frame the descent into the pool ends at) ---
    de = ctx.descent_end_frame
    row["descent_end_frame"] = None if de is None else int(de)
    row["after_descent_end"] = None if de is None else bool(frame > de)
    row["post_descent_frames"] = None if de is None else round(float(frame - de), 1)
    row["box_conf"] = None if rec.get("box_conf") is None else round(float(rec["box_conf"]), 4)
    row["kp_conf"] = None if kp_conf is None else round(kp_conf, 4)
    row["single_view_flag"] = (
        ctx.single_view_flags.get(frame)
        if ctx.single_view_flags is not None
        else rec.get("single_view_flag")
    )
    return row
