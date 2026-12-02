"""End-to-end ``pipeline_v2`` scoring runner bridging ``scoring`` to ``measure``/``report``."""
from __future__ import annotations

from typing import Any, Sequence

from dog_diving import distance as _distance
from dog_diving import measure as _measure
from dog_diving.pipeline_config import PipelineConfig

from . import calibrate_output, registry, single_view, two_view

_local_in_per_px = _measure.local_in_per_px
_compute_sigma_in = _measure.compute_rss_sigma_in


def _sv_summary(sv: dict[str, Any] | None) -> dict[str, Any] | None:
    if sv is None:
        return None
    return {
        "paired_jump": bool(sv.get("paired_jump")),
        "n_slots": int(sv.get("n_slots", 0)),
        "n_single_view": int(sv.get("n_single_view", 0)),
        "n_both_view": int(sv.get("n_both_view", 0)),
        "n_cam0_only": int(sv.get("n_cam0_only", 0)),
        "n_cam1_only": int(sv.get("n_cam1_only", 0)),
        "n_neither": int(sv.get("n_neither", 0)),
        "single_view_frac": float(sv.get("single_view_frac", 0.0)),
        "flagged_frames": list(sv.get("flagged_frames") or []),
    }


def score_clip_v2(
    traj: Any,
    plane_doc: dict[str, Any] | None,
    cfg: PipelineConfig,
    *,
    frame_size: Sequence[int],
    clip_id: str = "clip",
    records: Sequence[dict[str, Any]] | None = None,
    manual_point: Sequence[float] | None = None,
    output_calib_doc: dict[str, Any] | None = None,
    partner_records: Sequence[dict[str, Any]] | None = None,
    partner_score: dict[str, Any] | None = None,
    partner_plane_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ``pipeline_v2`` scoring and return a ``measure.py``-compatible dict."""
    if manual_point is not None:
        meas = _measure.plane_distance(traj, plane_doc, manual_point=manual_point)
        meas["pipeline_version"] = cfg.version
        return meas

    points = list(getattr(traj, "points", None) or [])
    method_cfg = {
        "selection": cfg.selection,
        "n_points": cfg.n_points,
        "frame_size": [int(frame_size[0]), int(frame_size[1])],
        "takeoff_prior": bool(cfg.takeoff_prior),
        "fail_closed_routing": bool(cfg.fail_closed_routing),
    }
    score = registry.run(cfg.method, points, plane_doc, method_cfg)

    if partner_score is not None:
        score = two_view.select_jump_view(
            score,
            partner_score,
            policy=cfg.two_view,
            plane0=plane_doc,
            plane1=partner_plane_doc,
            triangulate_y=bool(cfg.triangulate_y),
        )
    else:
        score["selected_camera"] = two_view.camera_of(clip_id)
        score["resolved_by"] = "single_view"
        score["policy"] = cfg.two_view
        score["triangulation"] = None

    if cfg.output_calibration != "off":
        cam = score.get("selected_camera") or two_view.camera_of(clip_id)
        score = calibrate_output.apply_camera_calibration(score, cam, output_calib_doc)
    else:
        score.setdefault("fit", {})["output_calibration"] = {
            "camera": score.get("selected_camera") or two_view.camera_of(clip_id),
            "applied": False,
            "reason": "disabled",
            "raw_distance_in": score.get("distance_in"),
            "calibrated_distance_in": score.get("distance_in"),
        }

    sv_res = (
        single_view.compute_single_view_flags(records, partner_records)
        if cfg.single_view_flags
        else None
    )
    sv_summary = _sv_summary(sv_res)

    dist_in = score.get("distance_in")
    dist_ft = score.get("distance_ft")
    active_plane_doc = (
        partner_plane_doc
        if partner_plane_doc is not None and score.get("selected_camera") == "camera1"
        else plane_doc
    )
    sigma_in, sigma_terms = _compute_sigma_in(score, active_plane_doc)
    return {
        "route": score.get("route") or cfg.method,
        "pipeline_version": cfg.version,
        "status": score.get("status"),
        "failure": score.get("failure"),
        "total_inches": None if dist_in is None else float(dist_in),
        "distance_ft": None if dist_ft is None else float(dist_ft),
        "display": "n/a" if dist_in is None else _distance.format_feet_inches(float(dist_in)),
        "sigma_in": sigma_in,
        "sigma_terms": sigma_terms,
        "frame": score.get("entry_frame"),
        "point_source": "model",
        "point_origin": "trajectory_fit",
        "x_px": score.get("x_px"),
        "y_px": score.get("y_px"),
        "warnings": list(score.get("warnings") or []),
        "output_calibration": (score.get("fit") or {}).get("output_calibration"),
        "single_view_flags": sv_summary,
        "score_v2": score,
    }
