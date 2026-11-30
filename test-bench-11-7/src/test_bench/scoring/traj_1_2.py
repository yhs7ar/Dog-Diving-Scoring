"""``traj_1_2`` — the original ``arc_2d_centerline``, refusing concave-up parabolas.

Applies ``arc_2d_centerline`` on the **unconstrained 1.0 fit** (the fit that method used
before the 1.1 mirror wiring), then adds one gate: if the fitted parabola is
concave-up (``coeffs["a"] < 0`` — open ends toward the top edge), no score is produced.

A concave-up fit means the tail detections read as an arch, not a dive; the 1.1 fit
mirrors those into a forced landing that drags the mean up, whereas this method simply
refuses to score them (``no_crossing``).

Thin by design: it delegates to :func:`arc_2d_centerline.arc_2d_centerline` with
``traj_version`` pinned to ``traj_centerline_1.0``, so every centerline-crossing rule is
shared and the two can never drift apart.  No fit or crossing logic lives here.
"""
from __future__ import annotations

from typing import Any, Sequence

from dog_diving import traj_centerline_1_1 as _v11

from . import contract
from .arc_2d import DEFAULT_N_POINTS, DEFAULT_SELECTION, _select
from .arc_2d_centerline import arc_2d_centerline
from .takeoff_prior import apply_takeoff_prior

METHOD = "traj_1_2"
_PARABOLA_MIN_POINTS = 6
_FRAG_MAX_GAP = 5


def _window_stats(frames: Sequence[int]) -> dict[str, Any]:
    """Compute span, empty count, max frame gap, and density for ``frames``."""
    fs = sorted(int(f) for f in frames)
    if not fs:
        return {"n": 0, "span": 0, "empty": 0, "max_gap": 0, "density": 0.0}
    n = len(fs)
    span = fs[-1] - fs[0] + 1
    empty = max(0, span - n)
    gaps = [max(0, fs[i] - fs[i - 1] - 1) for i in range(1, n)]
    max_gap = max(gaps) if gaps else 0
    return {
        "n": n, "span": int(span), "empty": int(empty),
        "max_gap": int(max_gap), "density": float(n / span) if span > 0 else 0.0,
    }


def classify_postfit_failure(
    res: dict[str, Any], points: Sequence[dict], config: dict[str, Any],
    *, resid_rejected: bool = False,
) -> tuple[str, dict[str, str]]:
    """Classify a non-``ok`` ScoreResult into a fail-closed status and action."""
    st = res.get("status")
    fit = res.get("fit") or {}
    coeffs = fit.get("coeffs") or {}
    raw_a = coeffs.get("a")
    sel_frames = fit.get("selected_frames")
    if sel_frames is None and points:
        sel = _select(list(points), config.get("selection", DEFAULT_SELECTION),
                      config.get("n_points", DEFAULT_N_POINTS))
        sel_frames = [int(p["frame"]) for p in sel]
    n_selected = fit.get("n_selected")
    if n_selected is None and sel_frames is not None:
        n_selected = len(sel_frames)
    stats = _window_stats(sel_frames or [])

    if st == "no_calibration":
        return "no_calibration", contract.failure_info(
            "no_calibration", "no_calibration: no pool plane calibration attached",
            "Assign a calibrated pool plane")
    if st == "error":
        return "error", contract.failure_info(
            "invalid_config", "invalid_config: missing frame_size or pool centerline",
            "Check clip frame_size and plane extent/corners")
    if st == "no_fit" and raw_a is None and (n_selected is None or int(n_selected) >= _PARABOLA_MIN_POINTS):
        return "no_fit", contract.failure_info(
            "insufficient_x_span",
            f"insufficient_x_span: parabola fit rejected (n={n_selected})",
            "Check detections/x-span or fall back to partner camera")
    if n_selected is not None and int(n_selected) < _PARABOLA_MIN_POINTS:
        n_val = int(n_selected)
        return "few_points", contract.failure_info(
            "thin_chain",
            f"thin_chain: too thin to score (n={n_val} < {_PARABOLA_MIN_POINTS}, span={stats['span']}f, max_gap={stats['max_gap']}f)",
            "Recover missed flight detections or use partner camera")
    if sel_frames and (stats["max_gap"] >= _FRAG_MAX_GAP or stats["empty"] > len(sel_frames)):
        return "few_points", contract.failure_info(
            "fragmented_chain",
            f"fragmented_chain: fragmented chain (n={len(sel_frames)}, span={stats['span']}f, empty={stats['empty']}f, max_gap={stats['max_gap']}f)",
            "Review frame gaps/clutter in flight span or use partner camera")
    if raw_a is not None and float(raw_a) < 0.0:
        return "no_fit", contract.failure_info(
            "concave_up_short_arc",
            f"concave_up_short_arc: concave-up arc (a={float(raw_a):.5f} < 0, n={n_selected}, span={stats['span']}f)",
            "Inspect deselections/frame boundaries or use partner camera")
    if resid_rejected:
        return "no_crossing", contract.failure_info(
            "residual_rms_exceeded", "residual_rms_exceeded: residual RMS exceeds threshold",
            "Inspect outlier detections or relax resid_reject_px")
    return "no_crossing", contract.failure_info(
        "no_centerline_crossing",
        "no_centerline_crossing: fitted parabola does not cross pool centerline within extent",
        "Check plane calibration or partner camera")


def traj_1_2(points: Sequence[dict], plane_doc: dict | None,
             config: dict[str, Any]) -> dict[str, Any]:
    """Score with the unconstrained 1.0 fit and centerline entry; refuse concave-up fits.

    Also supports M3 (ROADMAP-v2 T5) residual rejection via ``config["resid_reject_px"]``:
    when set to a pixel count, any fit whose residual RMS exceeds it is refused
    (``no_crossing``), regardless of the sign of ``a`` — the concave-up gate generalised.
    The knob is **off by default** (``None``): measured 2026-11-24, residual RMS does not
    predict score error on the 83-clip suite (the sparse-clip failures are *low*-RMS), so
    it was rejected as a ``traj_1_2`` default and left here for M4/M6 reuse only.
    """
    res = arc_2d_centerline(points, plane_doc, {**dict(config), "traj_version": _v11.VERSION_1_0})
    resid_rejected = False
    if res["status"] == "ok":
        fit = res.get("fit") or {}
        coeffs = fit.get("coeffs") or {}
        reject_reasons: list[str] = []
        if float(coeffs.get("a", 0.0)) < 0.0:
            reject_reasons.append("fitted parabola is concave-up (a < 0)")
        resid_reject_px = config.get("resid_reject_px")
        if resid_reject_px is not None:
            rms = float(fit.get("rms_px") or 0.0)
            if rms > float(resid_reject_px):
                reject_reasons.append(f"residual rms {rms:.1f} px > {resid_reject_px} px")
                resid_rejected = True
        if reject_reasons:
            res["status"] = "no_crossing"
            for key in ("entry_px", "entry_frame", "distance_in", "distance_ft", "x_px", "y_px"):
                res[key] = None
            res["warnings"].extend(f"{r} — no score" for r in reject_reasons)
    if config.get("takeoff_prior"):
        res = apply_takeoff_prior(points, plane_doc, config, res)
    if res["status"] != "ok" and config.get("fail_closed_routing", True):
        new_status, failure = classify_postfit_failure(
            res, points, config, resid_rejected=resid_rejected,
        )
        res["status"] = new_status
        res["failure"] = failure
        res.setdefault("fit", {})["failure"] = failure
        res["warnings"].append(f"{failure['reason']} — action: {failure['action']}")
    res["method"] = METHOD
    res["route"] = METHOD
    return res


# The registry validates ``res["method"] in contract.METHODS`` on the way out; keep the two in
# agreement here so a renamed key cannot silently pass validation.
assert METHOD in contract.METHODS
