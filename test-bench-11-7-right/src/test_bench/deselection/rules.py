"""Rejection rules as one physics/geometry sentence each (``PLAN-autodeselection.md`` §4).

D1 implements the **(A)** family only — the pattern review of what the technician removes.
A rule here is a *pure function of one feature row*: it decides nothing about the clip, the
reference fit or the other rules, so it can be measured on the feature CSVs without touching
``analyzed-clips/``.

A rule's *sentence* is part of its contract: it is stored verbatim in each rejected record
(``auto.sentence``, §5.2), so the operator can read why a point went away without consulting
this file.  Thresholds are the plan's round defaults and are knobs, not fitted constants;
``DEFAULT_A`` is the value D1 measured them at.

A study, not a classifier (§1.1): the labels encode "is this row on the flight?", not "is this
a dog", so (A) only ships a rule whose precision on the **accepted** class is ≥ 99% and which
fires on ≥ 10 manual deselections (§4 A paragraph).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

#: The sentences stored verbatim with every (A) rejection.  Indexed by rule id.
RULE_SENTENCES: dict[str, str] = {
    "A1": ("A detection whose keypoint projects behind the dock edge lies on the dock, not over "
           "the water where the jump is measured, so it cannot be part of the flight."),
    "A2": ("A detection pinned to the image border is a clipped, partially visible object, so its "
           "keypoint is not the dog's body centre."),
    "A3": ("A run that holds within 1 ft of the pool centreline in world Y while moving under 1 ft "
           "in world X is a fixture (railing, lane line, edge shadow), because a dog crosses the "
           "centreline only while translating along the pool."),
    "A4": ("A detection whose nose-tailset separation is less than 40% or more than 250% of the "
           "clip's own accepted median cannot be the same rigid body, so it is a box on another "
           "object."),
    "B1": ("Five or more consecutive detections that all lie inside a 12 px radius are one "
           "stationary object — a post, a handler or a reflection — because the body centre of a "
           "dog crossing the frame cannot stay inside a 12 px circle for five frames."),
    "B2": ("A detection behind the dock edge (x below −0.25 ft) that falls after the reference "
           "flight's last fitted frame is a handler or a dock-edge artefact, because by then the "
           "dog has already left the dock and is over the water."),
    "B3": ("A detection inside the reference flight's x-span whose vertical residual exceeds the "
           "larger of 20 px and four times the fit's own RMS is not on the ballistic arc, and "
           "gravity leaves no such excursion for a body in free flight."),
    "B4": ("A detection outside the reference flight's x-span is an extrapolation the quadratic "
           "cannot constrain, so its residual can neither keep nor reject it."),
    "B5": ("Three or more candidate detections inside a 12 px radius spanning at least four "
           "frames describe one object, so only the candidate closest to the flight's "
           "time-interpolated path is kept and the rest are duplicates of it."),
    "C1": ("A new detection at frame f that lies within 20 px of the straight-line interpolation "
           "between the accepted detections bracketing f is where the body must be at that "
           "frame, so it is kept."),
    "C2": ("A new detection whose x lies inside the fit's span and whose vertical residual to the "
           "flight parabola is within the tolerance is consistent with the flight's ballistics, "
           "so it is kept."),
    "C3": ("When old and new both carry a detection at the same frame, keep the one closer to the "
           "reference path (time interpolation first, arc residual second), because at most one "
           "of them is the body that produced the fit."),
    "C4": ("A new detection that satisfies neither C1 nor C2 is rejected, because it is not where "
           "the existing flight says the body must be."),
    "C5": ("A new detection at a frame between the first accepted detection and the operator's "
           "ground-truth landing point that lies within 20 px of the straight-line interpolation "
           "of that anchor pair is where the body must be on the one flight the clip contains, "
           "so it is kept."),
    # --- (R) family: PLAN-physics-v2.md §3, image space, evaluated as steps into a row ---
    "R1": ("A detection whose image-x step opposes the clip's own 5-frame median trend by more "
           "than 15 px per frame is the body moving backwards, because a dog crossing the dock "
           "advances monotonically in image x and only a reversal produces a step against the "
           "dominant direction."),
    "R2": ("Before the accepted apex the image y of the body must not increase, and after it "
           "must not decrease, by more than 10 px per frame, because the flight descends into "
           "the pool and a body climbing after the apex is a swim, not a jump."),
    #: R3 is the operator's own sentence, stored verbatim (``PLAN-physics-v2.md`` §3).  It is
    #: a *world* sentence, so ``form="world"`` is the reading it names; ``form="px"`` is E4's
    #: second reading of the same three conjuncts with only the static test moved to image px
    #: (E1 measured the 0.5 ft bar to sit below the projection jitter of a genuinely static
    #: object — see ``R3_PX_SENTENCE`` and ``out/prebake/E4_gate.md``).
    "R3": ("Trainer — static (world Δ < 0.5 ft over ≥1 s), behind the dock edge, and on no chain "
           "that reaches the water: a different object, not the dog."),
    "R4": ("A frame contains one dog position; stacked duplicates collapse to the chain member "
           "nearest the model, so where a frame yields more than one candidate detection only "
           "the one nearest the flight's time-interpolated path is the body."),
    #: R5 is the operator's own sentence, stored verbatim (``PLAN-physics-v2.md`` §3): the fit
    #: window ends at the frame where the descent into the pool ends.
    "R5": ("The flight ends when the body stops descending into the pool: accepted detections "
           "after the last frame whose smoothed image-y step is still downward are the swim or "
           "the dock return, not the trajectory descending into the water, so they lie outside "
           "the fit window."),
    "R6": ("Five or more accepted detections across any frames that all lie within a 15 px "
           "radius are a stationary background object rather than a dog in flight, even when "
           "interleaved with flight frames."),
}

#: The image-space reading of R3, stored verbatim when ``form="px"`` runs (E4's arm).  It is a
#: separate sentence because the stored ``auto.sentence`` must describe what the rule did.
R3_PX_SENTENCE: str = (
    "Trainer — a detection on a run that never leaves a 20 px radius over at least one second, "
    "whose every point projects behind the dock edge, and which reaches no water point, is a "
    "standing object on the dock, not the dog: the dog's body crosses the dock edge and descends "
    "into the pool before any point of its path is stationary.")

#: Default knobs, one dict per rule — a config enables a rule and may override one value (§4).
DEFAULT_A: dict[str, dict[str, Any]] = {
    "A1": {"x_ft": -0.25},
    "A2": {"edge_px": 4.0},
    "A3": {"d_center_ft": 1.0, "x_span_ft": 1.0, "run_n": 3},
    "A4": {"body_ratio_lo": 0.4, "body_ratio_hi": 2.5},
}

#: (B) knobs.  ``B4`` has none: it is the boundary statement for ``B3``, not a rejection.
DEFAULT_B: dict[str, dict[str, Any]] = {
    "B1": {"run_n": 5, "radius_px": 12.0},
    "B2": {"x_ft": -0.25},
    "B3": {"floor_px": 20.0, "rms_mult": 4.0},
    "B4": {},
    "B5": {"radius_px": 12.0, "min_members": 3, "min_frame_span": 4},
}

#: (C) knobs — the keep-gate's only numbers.  ``C1`` reads the 12 px bracket guard the plan's
#: §(C) paragraph adds to B5 ("the bracket pair must be two surviving points at least 12 px
#: apart in x"); ``C2`` ships at 5 px because 20 px measured too loose (§4 table).
DEFAULT_C: dict[str, dict[str, Any]] = {
    "C1": {"d_px": 20.0, "max_gap": 8, "min_bracket_dx_px": 12.0},
    "C2": {"tol_px": 5.0},
    "C3": {},
    "C4": {},
    #: C5 = the whole-flight anchor pair (first surviving accepted point → operator GT landing),
    #: measured on train after (C) as authored (C1/C2) closed negative.  Same 20 px / 12 px guard.
    "C5": {"d_px": 20.0, "min_dx_px": 12.0},
}

#: (R) knobs — ``PLAN-physics-v2.md`` §3.  ``R1``'s ``form`` selects *which* sentence is being
#: tested: ``"window"`` is the plan's own wording (step minus the clip's 5-frame median trend,
#: E2's ``R1w``); ``"step"`` is the raw step (E2's declared-primary ``R1``).  Both were measured
#: separately in ``out/prebake/E2_metrics.json``; the default is the plan's sentence, because the
#: stored ``auto.sentence`` must describe what the rule actually does.
DEFAULT_R: dict[str, dict[str, Any]] = {
    "R1": {"t_px": 15.0, "window": 5, "form": "window"},
    "R2": {"t_y_px": 10.0},
    #: R3's three conjuncts.  ``form="world"`` is the plan's sentence (0.5 ft over ≥1 s in the
    #: plane's own frame); ``form="px"`` replaces only the static test with a 20 px radius over
    #: the same second.  Both need the run's duration, the same 1 s.
    "R3": {"form": "world", "max_span_ft": 0.5, "radius_px": 20.0, "min_dur_s": 1.0},
    "R4": {},
    #: R5's window edge.  ``t_descent_px`` is the downward image-y step (px per frame) below which
    #: the body is no longer heading for the pool; ``window`` is the number of accepted steps the
    #: step is smoothed over (a pair test is not a trend test).  Read at context-build time.
    "R5": {"t_descent_px": 2.0, "window": 3},
    "R6": {"min_n": 5},
}


@dataclass(frozen=True)
class Decision:
    """One rule's verdict on one row — the unit written into ``auto`` (§5.2)."""

    rule: str
    sentence: str
    feature: dict = field(default_factory=dict)
    verdict: str = "reject"

    def as_auto(self, config_id: str) -> dict:
        """The record's ``auto`` block (``PLAN`` §5.2; ``sentence`` stored verbatim)."""
        return {"verdict": self.verdict, "rule": self.rule, "sentence": self.sentence,
                "config_id": config_id}


def _num(row: Mapping[str, Any], key: str, default: float | None = None) -> float | None:
    """A numeric feature, tolerating CSV strings and blanks; ``None`` when unusable."""
    v = row.get(key)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _bool(row: Mapping[str, Any], key: str) -> bool | None:
    v = row.get(key)
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes")


def a1(row: Mapping[str, Any], *, x_ft: float = -0.25) -> Decision | None:
    """A1 — keypoint behind the dock edge (``x_ft < x_ft``)."""
    x = _num(row, "x_ft")
    if x is None or not x < x_ft:
        return None
    return Decision("A1", RULE_SENTENCES["A1"], {"x_ft": round(x, 3), "threshold": x_ft})


def a2(row: Mapping[str, Any], *, edge_px: float = 4.0) -> Decision | None:
    """A2 — keypoint pinned to the image border (``edge_px <= edge_px``)."""
    e = _num(row, "edge_px")
    if e is None or not e <= edge_px:
        return None
    return Decision("A2", RULE_SENTENCES["A2"], {"edge_px": round(e, 2), "threshold": edge_px})


def a3(row: Mapping[str, Any], *, d_center_ft: float = 1.0, x_span_ft: float = 1.0,
       run_n: int = 3) -> Decision | None:
    """A3 — a near-centreline run that barely translates in world X is a fixture."""
    n = _num(row, "run_n")
    d = _num(row, "d_center_ft")
    span = _num(row, "run_x_span_ft")
    if n is None or d is None or span is None:
        return None
    if n < run_n or not (d <= d_center_ft and span < x_span_ft):
        return None
    return Decision("A3", RULE_SENTENCES["A3"],
                    {"run_n": int(n), "d_center_ft": round(d, 3), "run_x_span_ft": round(span, 3),
                     "threshold": [d_center_ft, x_span_ft]})


def a4(row: Mapping[str, Any], *, body_ratio_lo: float = 0.4,
       body_ratio_hi: float = 2.5) -> Decision | None:
    """A4 — body-length ratio outside the rigid-body band (guard only, §3 F6)."""
    r = _num(row, "body_ratio")
    if r is None or (body_ratio_lo <= r <= body_ratio_hi):
        return None
    return Decision("A4", RULE_SENTENCES["A4"],
                    {"body_ratio": round(r, 3), "band": [body_ratio_lo, body_ratio_hi]})


#: Rule id → evaluator.  (B)/(C) families are added in D2/D3; the registry is the one place
#: their ids, sentences and callables are declared.
A_RULES = {"A1": a1, "A2": a2, "A3": a3, "A4": a4}


# --- (B) trajectory-relative rejections -------------------------------------------------
#
# (B) reads ``ref0`` — the arc fitted on the accepted set *before* any rejection — so a rejection
# cannot move the arc that justified it (§2).  Every (B) rule is still a pure function of one
# feature row; the three-fit bookkeeping lives in ``reference.py``.

def b1(row: Mapping[str, Any], *, run_n: int = 5, radius_px: float = 12.0) -> Decision | None:
    """B1 — a run of ≥5 detections inside a 12 px radius is a stationary object."""
    n = _num(row, "run_n")
    r = _num(row, "run_radius_px")
    if n is None or r is None:
        return None
    if n < run_n or not r <= radius_px:
        return None
    return Decision("B1", RULE_SENTENCES["B1"],
                    {"run_n": int(n), "run_radius_px": round(r, 2),
                     "threshold": [run_n, radius_px]})


def b2(row: Mapping[str, Any], *, x_ft: float = -0.25) -> Decision | None:
    """B2 — behind the dock edge *after* the flight's last fitted frame."""
    x = _num(row, "x_ft")
    if x is None or row.get("phase") != "post" or not x < x_ft:
        return None
    return Decision("B2", RULE_SENTENCES["B2"], {"x_ft": round(x, 3), "threshold": x_ft})


def b3(row: Mapping[str, Any], *, floor_px: float = 20.0, rms_mult: float = 4.0
       ) -> Decision | None:
    """B3 — inside the span, off the arc by more than max(20 px, 4·RMS)."""
    if not _bool(row, "in_span"):
        return None
    d = _num(row, "d_arc_px")
    rms = _num(row, "ref_rms_px", 0.0)
    if d is None or rms is None:
        return None
    lim = max(floor_px, rms_mult * rms)
    if not d > lim:
        return None
    return Decision("B3", RULE_SENTENCES["B3"],
                    {"d_arc_px": round(d, 2), "ref_rms_px": round(rms, 2),
                     "threshold": round(lim, 2)})


def b4(row: Mapping[str, Any]) -> Decision | None:
    """B4 — outside the span the arc constrains nothing: an *abstain*, never a rejection."""
    inside = _bool(row, "in_span")
    if inside is None or inside:
        return None
    return Decision("B4", RULE_SENTENCES["B4"], {"in_span": False},
                    verdict="abstain")


B_RULES = {"B1": b1, "B2": b2, "B3": b3, "B4": b4}


def b_decisions(row: Mapping[str, Any], knobs: Mapping[str, Mapping[str, Any]] | None = None
                ) -> list[Decision]:
    """Every per-row (B) rule that fires on ``row``, in id order (``B4`` is an abstain)."""
    cfg = dict(DEFAULT_B)
    for rid, over in (knobs or {}).items():
        if rid in cfg:
            cfg[rid] = {**cfg[rid], **dict(over)}
    out: list[Decision] = []
    for rid in ("B1", "B2", "B3", "B4"):
        d = B_RULES[rid](row, **cfg[rid])
        if d is not None:
            out.append(d)
    return out


# --- B5: candidate-side cluster collapse (new rows only) --------------------------------

def collapse_candidates(rows: Sequence[Mapping[str, Any]], *, radius_px: float = 12.0,
                        min_members: int = 3, min_frame_span: int = 4) -> list[dict]:
    """Group candidate rows into blobs of one object and pick one survivor per blob.

    ``rows`` are *new* (candidate) rows only — (B5) never touches an accepted old row, which is
    why it cannot remove a point the pipeline already scores.  Blobs are grown by centroid
    proximity (not single link) so a long detector trail cannot chain across the frame.  The
    survivor is the member closest to the flight's time-interpolated path (``d_time_px``), then
    the higher ``box_conf``, then the earlier frame.  A blob is collapsed only when it has
    ``min_members`` members spanning at least ``min_frame_span`` frames — collapsing never
    empties a blob, and a rejected row is never re-accepted to reach four.
    """
    clusters: list[dict] = []
    for r in sorted(rows, key=lambda x: int(x["frame"])):
        px, py = float(r["px"]), float(r["py"])
        target = None
        for c in clusters:
            if float(np.hypot(px - c["cx"], py - c["cy"])) <= radius_px:
                target = c
                break
        if target is None:
            clusters.append({"members": [dict(r)], "cx": px, "cy": py})
        else:
            target["members"].append(dict(r))
            n = len(target["members"])
            target["cx"] += (px - target["cx"]) / n
            target["cy"] += (py - target["cy"]) / n

    out: list[dict] = []
    for c in clusters:
        mem = c["members"]
        frames = [int(m["frame"]) for m in mem]
        span = max(frames) - min(frames)
        collapsed = len(mem) >= min_members and span >= min_frame_span

        def _key(m: Mapping[str, Any]) -> tuple:
            d = _num(m, "d_time_px", 1e9)
            conf = _num(m, "box_conf", 0.0) or 0.0
            return (d if d is not None else 1e9, -conf, int(m["frame"]))

        keep = min(mem, key=_key)
        out.append({
            "n_members": len(mem), "frame_span": span, "collapsed": collapsed,
            "frames": sorted(frames),
            "kept_frame": int(keep["frame"]),
            "rejected_frames": sorted(int(m["frame"]) for m in mem
                                      if int(m["frame"]) != int(keep["frame"])) if collapsed else [],
            "radius_px": round(max(float(np.hypot(float(m["px"]) - c["cx"],
                                                  float(m["py"]) - c["cy"])) for m in mem), 2),
        })
    return out

# --- (C) keep-gate: new (candidate) rows only ------------------------------------------

def c1(row: Mapping[str, Any], *, d_px: float = 20.0, max_gap: int = 8,
       min_bracket_dx_px: float = 12.0) -> Decision | None:
    """C1 — the candidate is where the bracketing survivors say the body must be.

    Keep when ``d_time_px ≤ d_px`` against the two *surviving* accepted points that bracket
    the frame, those points are ``≤ max_gap`` frames apart, and they are at least
    ``min_bracket_dx_px`` apart in x (interpolating between a static object and a real point
    is not a flight).  Any missing feature abstains — a keep is never inferred.
    """
    d = _num(row, "d_time_px")
    gap = _num(row, "dt_bracket")
    dx = _num(row, "bracket_dx_px")
    if d is None or gap is None or dx is None:
        return None
    if gap > max_gap or dx < min_bracket_dx_px or not d <= d_px:
        return None
    return Decision("C1", RULE_SENTENCES["C1"],
                    {"d_time_px": round(d, 2), "dt_bracket": int(gap),
                     "bracket_dx_px": round(dx, 2), "threshold": d_px}, verdict="keep")


def c2(row: Mapping[str, Any], *, tol_px: float = 5.0) -> Decision | None:
    """C2 — the candidate is on the flight's ballistic arc inside the fit's x-span."""
    if _bool(row, "in_span") is not True:
        return None
    d = _num(row, "d_arc_px")
    if d is None or not d <= tol_px:
        return None
    return Decision("C2", RULE_SENTENCES["C2"],
                    {"d_arc_px": round(d, 2), "threshold": tol_px}, verdict="keep")


def c3(row: Mapping[str, Any]) -> Decision | None:
    """C3 — at a shared frame, keep the candidate only if it is closer to the path.

    The union gives a frame to the old row whenever the old row carries a tailset, so a twin
    exists only when the old record at that frame has no body keypoint (it is not a point at
    all) — then the candidate is kept outright.  When ``apply`` does supply a twin's
    distances the comparison is ``(d_time_px, d_arc_px)``, lexicographic, as measured.
    """
    twin = _num(row, "twin_d_time_px")
    if twin is None:
        return None
    mine = _num(row, "d_time_px")
    if mine is None:
        return None
    if mine < twin:
        return Decision("C3", RULE_SENTENCES["C3"],
                        {"d_time_px": round(mine, 2), "twin_d_time_px": round(twin, 2)},
                        verdict="keep")
    return None


def c5(row: Mapping[str, Any], *, d_px: float = 20.0, min_dx_px: float = 12.0
       ) -> Decision | None:
    """C5 — the candidate is on the flight anchored by (first accepted point, GT landing).

    Keep when the frame sits inside that anchor span, the candidate is ``≤ d_px`` from the
    anchor pair's straight-line interpolation, and the pair is at least ``min_dx_px`` apart in
    x.  Missing features abstain: no GT, no anchors, no keep.
    """
    d = _num(row, "d_anchor_px")
    dx = _num(row, "anchor_dx_px")
    if d is None or dx is None:
        return None
    if dx < min_dx_px or not d <= d_px:
        return None
    return Decision("C5", RULE_SENTENCES["C5"],
                    {"d_anchor_px": round(d, 2), "anchor_dx_px": round(dx, 2),
                     "threshold": d_px}, verdict="keep")


def c4(row: Mapping[str, Any]) -> Decision:
    """C4 — the default: a candidate that satisfies neither keep rule is rejected."""
    return Decision("C4", RULE_SENTENCES["C4"],
                    {"d_time_px": _num(row, "d_time_px"), "d_arc_px": _num(row, "d_arc_px")})


C_RULES = {"C1": c1, "C2": c2, "C3": c3, "C5": c5}


def c_decision(row: Mapping[str, Any], knobs: Mapping[str, Mapping[str, Any]] | None = None
               ) -> Decision:
    """The first (C) keep that fires on ``row``, else the C4 default rejection.

    ``knobs`` names the rules the config enabled — presence is enablement (§4), and C4 is the
    else-branch of the keep-gate rather than a knob, so it needs no entry.
    """
    cfg = {rid: {**DEFAULT_C[rid], **(knobs or {}).get(rid, {})} for rid in C_RULES}
    for rid in ("C1", "C2", "C3", "C5"):
        if rid not in (knobs or {}):
            continue
        d = C_RULES[rid](row, **cfg[rid])
        if d is not None and d.verdict == "keep":
            return d
    return c4(row)


# --- (R) family: physics v2, one image-space sentence each, evaluated per STEP into a row ----

def _sign(v: float) -> int:
    """``-1/0/+1`` — a zero step opposes nothing (``np.sign``'s convention, spelled out)."""
    return -1 if v < 0 else (1 if v > 0 else 0)


def r1(row: Mapping[str, Any], *, t_px: float = 15.0, window: int = 5,
       form: str = "window") -> Decision | None:
    """R1 — the step into this row opposes the clip's own trend by more than ``t_px``.

    ``form="window"`` reads ``v_x_dev_px`` (step minus the clip's ``window``-step median trend,
    the plan's sentence); ``form="step"`` reads ``v_x_px`` (the raw step, E2's primary).  The
    trend sign is derived per clip from accepted steps, never from a fixed +x.
    """
    if form not in ("window", "step"):
        raise ValueError(f"R1 form must be 'window' or 'step', not {form!r}")
    key = "v_x_dev_px" if form == "window" else "v_x_px"
    v = _num(row, key)
    trend = _num(row, "trend_px")
    if v is None or trend is None:
        return None                                   # no step / no clip trend: abstain
    s, sg = _sign(v), _sign(trend)
    if s == 0 or s == sg or not abs(v) > t_px:
        return None
    return Decision("R1", RULE_SENTENCES["R1"],
                    {"v_px": round(v, 2), "trend_px": round(trend, 3), "threshold": t_px,
                     "form": form, "window": window})


def r2(row: Mapping[str, Any], *, t_y_px: float = 10.0) -> Decision | None:
    """R2 — the body climbs before the apex or falls after it by more than ``t_y_px``.

    ``apex_side`` is ``pre``/``post`` against the clip's fitted apex frame; a row whose side is
    unknown abstains, because "before" and "after" have opposite signs and guessing one inverts
    the sentence.
    """
    v = _num(row, "v_y_px")
    side = row.get("apex_side")
    if v is None or side not in ("pre", "post"):
        return None
    rise = v > t_y_px if side == "pre" else v < -t_y_px
    if not rise:
        return None
    return Decision("R2", RULE_SENTENCES["R2"],
                    {"v_y_px": round(v, 2), "apex_side": side, "threshold": t_y_px})


def r3(row: Mapping[str, Any], *, form: str = "world", max_span_ft: float = 0.5,
       radius_px: float = 20.0, min_dur_s: float = 1.0) -> Decision | None:
    """R3 — a long stationary run behind the dock edge that reaches no water point.

    Three conjuncts, all read off the row's **run** (the chain the detection belongs to), so a
    single stray point can never fire it:

    * stationary — ``form="world"``: the run's largest excursion in either world axis is under
      ``max_span_ft``; ``form="px"``: every member lies inside ``radius_px`` of the run's mean;
    * long — the run spans at least ``min_dur_s`` seconds;
    * behind the dock edge — every member projects to world x < 0;
    * reaches no water — no member projects inside the pool rectangle.

    Every conjunct is a sign or a span, and any conjunct that cannot be computed makes the rule
    abstain: an unmeasurable run is not a trainer.  The operator's own reading of his labels is
    the target: the only "standing on the dock" case is the trainer falsely detected as a
    tailset, and a run that reaches water — the run-up, the dive — is never that.
    """
    if form not in ("world", "px"):
        raise ValueError(f"R3 form must be 'world' or 'px', not {form!r}")
    dur = _num(row, "run_dur_s")
    behind = row.get("run_all_behind")
    water = row.get("run_reaches_water")
    if dur is None or behind is None or water is None:
        return None                                   # run did not project: abstain
    static_val = _num(row, "run_world_span_ft") if form == "world" else _num(row, "run_radius_px")
    bar = max_span_ft if form == "world" else radius_px
    if static_val is None:
        return None
    if not (bool(behind) and not bool(water) and dur >= min_dur_s and static_val <= bar):
        return None
    return Decision("R3", RULE_SENTENCES["R3"] if form == "world" else R3_PX_SENTENCE,
                    {"form": form, "run_dur_s": dur, "run_static": round(static_val, 3),
                     "bar": bar, "unit": "ft" if form == "world" else "px",
                     "run_all_behind": True, "run_reaches_water": False})


def r5(row: Mapping[str, Any], *, t_descent_px: float = 2.0, window: int = 3
       ) -> Decision | None:
    """R5 — a row after the frame the descent into the pool ends at is outside the fit window.

    The edge is measured per clip by :func:`features._descent_end`: the last accepted frame whose
    smoothed image-y step is still downward (``>= t_descent_px`` px per frame toward the water).
    A row that cannot be placed against a measured edge (``after_descent_end is None``) abstains —
    an unmeasurable descent is not a reason to trim a window.  The rule never fires before the
    apex, so the run-up the operator says is always valid cannot be inside it by construction.
    """
    after = _bool(row, "after_descent_end")
    if after is None or not after:
        return None
    return Decision("R5", RULE_SENTENCES["R5"],
                    {"frame": row.get("frame"),
                     "descent_end_frame": row.get("descent_end_frame"),
                     "post_descent_frames": row.get("post_descent_frames"),
                     "t_descent_px": t_descent_px, "window": window})


def one_body_per_frame(rows: Sequence[Mapping[str, Any]],
                       *, keys: Sequence[str] = ("d_time_px", "d_arc_px", "d_anchor_px")
                       ) -> list[dict]:
    """R4 — collapse a frame that yields more than one candidate to the body nearest the model.

    ``rows`` are candidate feature rows.  A frame is the atom: two detections cannot both be the
    dog at one instant, so where a frame carries more than one, the survivor is the one with the
    smallest ``keys[0]`` (then ``keys[1]``, ...; a missing distance sorts last, because absent
    evidence must never beat present evidence).  Returns one dict per stacked frame —
    ``{"frame", "kept_frame", "rejected_frames"}`` — and nothing at all when every frame carries
    at most one candidate, which is the case the copies' tables are measured to be in
    (``out/prebake/E4_candidates.json``: 0/772 candidate frames stacked).
    """
    by_frame: dict[int, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_frame.setdefault(int(r["frame"]), []).append(r)

    def rank(r: Mapping[str, Any]) -> tuple:
        out = []
        for k in keys:
            v = _num(r, k)
            out.append(float("inf") if v is None else v)
        return tuple(out)

    stacks: list[dict] = []
    for frame in sorted(by_frame):
        group = by_frame[frame]
        if len(group) < 2:
            continue
        order = sorted(group, key=rank)
        keep = int(order[0]["frame"])
        stacks.append({"frame": frame, "kept_frame": keep,
                       "rejected_frames": [frame] * (len(group) - 1),
                       "rank": [round(x, 2) if x != float("inf") else None for x in rank(order[0])]})
    return stacks


def r6(row: Mapping[str, Any], *, min_n: int = 5) -> Decision | None:
    """R6 — non-consecutive stationary cluster (>= min_n accepted points within 15 px)."""
    cn = _num(row, "cluster_n_15px")
    if cn is None or cn < min_n:
        return None
    return Decision("R6", RULE_SENTENCES["R6"], {"cluster_n_15px": int(cn), "min_n": min_n})


#: Row-level (R) rules — one feature row in, one :class:`Decision` out, so ``decide_row`` can
#: dispatch them like any (A)/(B) rule.
R_RULES = {"R1": r1, "R2": r2, "R3": r3, "R5": r5, "R6": r6}
#: Set-level (R) rules — they need the *whole frame* of candidates, not one row.
R_SET_RULES = {"R4": one_body_per_frame}


def r_decisions(row: Mapping[str, Any], knobs: Mapping[str, Mapping[str, Any]] | None = None
                ) -> list[Decision]:
    """Every (R) rule that fires on ``row``, in id order — evaluation only, like ``a_decisions``."""
    cfg = dict(DEFAULT_R)
    for rid, over in (knobs or {}).items():
        if rid in cfg:
            cfg[rid] = {**cfg[rid], **dict(over)}
    out: list[Decision] = []
    for rid, fn in R_RULES.items():
        d = fn(row, **cfg[rid])
        if d is not None:
            out.append(d)
    return out


#: E3's measured enablement of (R1, R2): **both OFF**.  E2 (``out/prebake/E2_metrics.json``,
#: all 1,999 rows) measured them as non-discriminators before any bake existed:
#:
#: * R1w (the plan's own sentence, ``form="window"``): 15/175 = 8.57% of the manual breaks vs
#:   106/1824 = 5.81% of accepted rows — lift 1.48x;
#: * R1 (raw step): 10/175 = 5.71% vs 66/1824 = 3.62% — lift 1.58x;
#: * R2: 9/175 = 5.14% vs 63/1824 = 3.45% — lift 1.49x;
#: * must-not-remove run-up (accepted, phase=pre, n=338): R1w 15/338 = 4.44%, R2 12/338 = 3.55%.
#:
#: A rule that fires more often on the legitimate class than on its target cannot be shipped at
#: any threshold in the measured range (best lift anywhere 2.1x at T=5 px).  The ids stay
#: declared and configurable so E3's A/B can measure the bake-side cost of the removal itself.
SHIPPING_R: dict[str, bool] = {"R1": False, "R2": False, "R3": False, "R4": False,
                               "R5": False}


#: Measured enablement after D1's study on the 1,052 accepted / 175 manual rows
#: (``out/prebake/signature.json``, 2026-11-25): A1 precision 0.8007 (116 accepted rows on 52
#: clips — homography blow-ups and genuine near-dock points, not one dock signature), A2 0.6781
#: (47 accepted rows with the keypoint just outside the frame), A4 fired once in total.  Only A3
#: cleared both bars: 0 accepted rows, 19 manual fires on both cameras, precision 1.0000.  A rule
#: is dropped as *measured-rejected*, never retuned; the ids stay declared so a config that asks
#: for one fails loudly.
SHIPPING_A: dict[str, bool] = {"A1": False, "A2": False, "A3": True, "A4": False}


def shipping_ids() -> tuple[str, ...]:
    """The (A) rules D1's gate admitted, in id order — what a config may enable."""
    return tuple(rid for rid, on in SHIPPING_A.items() if on)


#: D2's measured enablement of the (B) family (``out/prebake/b_study.json``, 2026-11-25).
#: The D2 gate **FAILED** on its two cheap halves, on train (58 clips, 765 accepted, 97 phase rows):
#:
#: * accepted removed **66/765 = 8.63%** (gate ≤ 2%);
#: * manual phase recall **52/97 = 53.61%** (gate ≥ 60%);
#: * B1 is the only rule with phase recall, and all 118 of its fires are **camera0** — a
#:   camera-conditional rule ships off (§10.3). Its 66 accepted false hits are all in-flight,
#:   water-region stationary runs: the technician keeps some of those (they shape the arc) and
#:   removes others, which is exactly why a stationary-run radius cannot separate the class.
#: * B2 fires on 0 accepted and 2 phase rows, B3 on 0 accepted and 0 phase rows, B4 abstains.
#:
#: Nothing is retuned: a failed gate is recorded, not negotiated.  The rules stay declared (and
#: configs may still opt in explicitly for measurement) so a later A/B can test a *different*
#: sentence; the shipped default enables none of the old-row (B) rules.
#:
#: B5.new is candidate-side only — it cannot remove an accepted point by construction — and its
#: measured effect (504 raw-only rows in 31 collapsed blobs, 0 accepted touched; plan anchor
#: 518/41 measured with a different blob rule) is what D3 needs, so it stays available.
SHIPPING_B: dict[str, bool] = {"B1": False, "B2": False, "B3": False, "B4": False, "B5": True}


def a_decisions(row: Mapping[str, Any], knobs: Mapping[str, Mapping[str, Any]] | None = None
                ) -> list[Decision]:
    """Every (A) rule that fires on ``row``, in id order.

    ``knobs`` overrides individual defaults (``{"A1": {"x_ft": -0.5}}``).  Evaluation is
    unconditional: D1 *studies* the rules, and whether one is enabled is the config's business
    (``apply.py``), never the rule's — that is what keeps a study measurement honest.
    """
    cfg = dict(DEFAULT_A)
    for rid, over in (knobs or {}).items():
        if rid in cfg:
            cfg[rid] = {**cfg[rid], **dict(over)}
    out: list[Decision] = []
    for rid, fn in A_RULES.items():
        d = fn(row, **cfg[rid])
        if d is not None:
            out.append(d)
    return out
