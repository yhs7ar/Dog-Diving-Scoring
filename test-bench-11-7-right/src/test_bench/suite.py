"""The test-suite runner: grid the three axes, score every cell, average.

A prepared clip is ``{clip_id, points, plane_doc, gt, frame_size}``.  A method
config is ``{method, n_points, selection}``; ``frame_size`` rides with the clip
(from its manifest ``meta``), so the same config list applies across clips.

``run_suite`` emits the results document (ROADMAP §5.4): one row per clip with
its ``gt`` and one ``runs`` cell per config (ScoreResult + errors), plus
``overall`` and ``per_method`` averages.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from . import ingest, metrics
from .scoring import calibrate_output, registry, two_view
from .scoring.arc_2d import DEFAULT_N_POINTS, DEFAULT_SELECTION


def default_config(method: str = "traj_1_2") -> dict[str, Any]:
    """Default single-cell pipeline config (v5: poly_t_inliers + n_points=20 + takeoff_prior + fail_closed_routing)."""
    return {
        "method": method,
        "selection": DEFAULT_SELECTION,
        "n_points": DEFAULT_N_POINTS,
        "takeoff_prior": True,
        "fail_closed_routing": True,
    }


def grid_configs(n_points_values: Sequence[Any], selection_values: Sequence[str],
                 methods: Sequence[str] = ("arc_2d",)) -> list[dict[str, Any]]:
    """The cross-product of the axes (method x n_points x selection)."""
    if isinstance(methods, str):
        methods = (methods,)
    return [{"method": m, "n_points": n, "selection": s}
            for m in methods for n in n_points_values for s in selection_values]


def _errors_for(clip: dict, cfg: dict) -> dict[str, Any]:
    # Pass every config key except ``method`` through to the method, so a new axis
    # (e.g. ``fit_weight``) rides along without a per-key edit here.  ``frame_size``
    # always comes from the clip.
    config = {k: v for k, v in cfg.items() if k != "method"}
    config["frame_size"] = clip["frame_size"]
    score = registry.run(cfg["method"], clip["points"], clip["plane_doc"], config)
    err = metrics.compute_errors(score, clip["gt"])
    return {"method": cfg["method"], "n_points": cfg.get("n_points", DEFAULT_N_POINTS),
            "selection": cfg.get("selection", DEFAULT_SELECTION),
            "fit_weight": cfg.get("fit_weight"), **err, "score": score}


def _apply_output_cal(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """Fit and apply per-camera ``gt_in`` calibration across suite rows."""
    cal_doc = calibrate_output.fit_camera_calibration(rows, mode=mode, target="gt_in")
    for row in rows:
        cid = row["clip_id"]
        for r in row["runs"]:
            cal_score = calibrate_output.apply_camera_calibration(r["score"], cid, cal_doc)
            r["score"] = cal_score
            r.update(metrics.compute_errors(cal_score, row["gt"]))
    return cal_doc


def _summarize_sv_flags(records_by_clip: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute I15b single-view review flags per jump without mutating detections."""
    from .deselection import features
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for cid, recs in records_by_clip.items():
        grouped.setdefault(two_view.jump_id_of(cid), {})[two_view.camera_of(cid)] = recs
    by_jump = {}
    for jid in sorted(grouped):
        cams = grouped[jid]
        by_jump[jid] = features.compute_single_view_flags(cams.get("camera0"), cams.get("camera1"))
    return {"by_jump": by_jump,
            "n_flagged": sum(len(v["flags"]) for v in by_jump.values())}


def run_suite(
    clips: Iterable[dict],
    configs: Sequence[dict],
    *,
    triangulate_y: bool = False,
    output_calibration: str = "scale",
    single_view_flags: bool = True,
    records_by_clip: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    clip_list = list(clips)
    rows = []
    for clip in clip_list:
        runs = [_errors_for(clip, cfg) for cfg in configs]
        rows.append({"clip_id": clip["clip_id"], "gt": clip["gt"], "runs": runs})

    cal_doc = None
    if output_calibration and output_calibration != "off":
        cal_doc = _apply_output_cal(rows, output_calibration)

    all_runs = [run for row in rows for run in row["runs"]]
    judge_present_runs = [row["gt"] for row in rows if row["gt"].get("judge_present")]
    planes_map = {c["clip_id"]: c["plane_doc"] for c in clip_list if c.get("plane_doc") is not None}
    summary = summarize_suite(rows, planes=planes_map, triangulate_y=triangulate_y)

    averages = {
        "overall": {
            "pixel_error_px": metrics.mean(r["pixel_error_px"] for r in all_runs),
            "score_error_in": metrics.mean(r["score_error_in"] for r in all_runs),
            "judge_error_in": metrics.mean(metrics.judge_error_in(g) for g in judge_present_runs),
            "vs_judge_error_in": metrics.mean(r["vs_judge_in"] for r in all_runs),
            "vs_gt": summary["M1"]["vs_gt"],
            "vs_judge": summary["M1"]["vs_judge"],
            "accuracy_pct": metrics.mean(r["accuracy_pct"] for r in all_runs),
        },
        "per_method": {},
        "M1": summary["M1"],
        "M2": summary["M2"],
        "jump": summary["jump"],
    }
    for method in sorted({r["method"] for r in all_runs}):
        m_runs = [r for r in all_runs if r["method"] == method]
        averages["per_method"][method] = {
            "pixel_error_px": metrics.mean(r["pixel_error_px"] for r in m_runs),
            "score_error_in": metrics.mean(r["score_error_in"] for r in m_runs),
            "judge_error_in": metrics.mean(r["judge_error_in"] for r in m_runs),
            "vs_judge_error_in": metrics.mean(r["vs_judge_in"] for r in m_runs),
            "vs_gt": metrics.summarize_errors((r["score_error_in"] for r in m_runs),
                                              n_total=len(m_runs), label="M1"),
            "vs_judge": metrics.summarize_errors((r["vs_judge_in"] for r in m_runs),
                                                 n_total=len(m_runs), label="M1"),
            "accuracy_pct": metrics.mean(r["accuracy_pct"] for r in m_runs),
        }
    out: dict[str, Any] = {"rows": rows, "averages": averages, "summary": summary,
            "M1": summary["M1"], "M2": summary["M2"], "jump": summary["jump"]}
    if cal_doc is not None:
        out["output_calibration"] = cal_doc
    if single_view_flags and records_by_clip is not None:
        out["single_view_flags"] = _summarize_sv_flags(records_by_clip)
    return out


def clip_provenance(manifest: dict, plane_doc: dict | None, gt: dict | None) -> dict[str, Any]:
    """What a run's metrics depend on, recorded so a re-do is detected on load.

    ROADMAP §6.4/§9.3: re-place GT, re-detect with a different model, or re-assign
    the plane all change one of these three, so a stale ``results/*.json`` is
    flagged instead of silently shown.  Deselecting a detection (Review) changes
    ``excluded_frames`` and must invalidate the run the same way.
    """
    model_sha = (manifest.get("detections") or {}).get("model_sha")
    if model_sha is None and (manifest.get("source") or manifest.get("clip_id")):
        model_sha = ingest.resolve_model_sha(manifest)
    return {
        "model_sha": model_sha,
        "plane_setup_id": (plane_doc or {}).get("setup_id"),
        "gt_updated": (gt or {}).get("updated"),
        "excluded_frames": (manifest.get("excluded_frames") or []),
    }


def is_stale(recorded: dict[str, Any] | None, manifest: dict,
             plane_doc: dict | None, gt: dict | None) -> bool:
    """True when a run's recorded provenance no longer matches the current inputs.

    A missing/None ``recorded`` (older run, or one written before provenance was
    captured) is conservatively treated as stale rather than silently trusted.
    """
    if not recorded:
        return True
    return recorded != clip_provenance(manifest, plane_doc, gt)


def _row_score(row: dict[str, Any], run_index: int) -> dict[str, Any]:
    if "runs" in row:
        return row["runs"][run_index]["score"]
    score = row.get("score")
    return score if isinstance(score, dict) else row


def summarize_jumps(
    rows: Iterable[dict[str, Any]],
    *,
    policy: str = two_view.DEFAULT_POLICY,
    planes: dict[str, Any] | None = None,
    triangulate_y: bool = False,
    run_index: int = 0,
) -> dict[str, Any]:
    """Group clip rows by ``jump_id = clip_id.rsplit('_', 1)[0]`` and resolve views."""
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        cid = row["clip_id"]
        jid = two_view.jump_id_of(cid)
        cam = two_view.camera_of(cid)
        plane_doc = row.get("plane_doc") or (planes or {}).get(cam) or (planes or {}).get(cid)
        grouped.setdefault(jid, {})[cam] = {
            "clip_id": cid, "score": _row_score(row, run_index),
            "gt": row.get("gt") or {}, "plane_doc": plane_doc,
        }

    jump_rows: list[dict[str, Any]] = []
    counts = {"both_ok": 0, "only_cam0_ok": 0, "only_cam1_ok": 0, "none_ok": 0}
    picked = {"camera0": 0, "camera1": 0, "none": 0}
    for jid in sorted(grouped):
        views = grouped[jid]
        c0, c1 = views.get("camera0"), views.get("camera1")
        s0 = c0["score"] if c0 else None
        s1 = c1["score"] if c1 else None
        ok0 = two_view._is_ok(s0)
        ok1 = two_view._is_ok(s1)
        counts["both_ok" if (ok0 and ok1) else "only_cam0_ok" if ok0
               else "only_cam1_ok" if ok1 else "none_ok"] += 1

        resolved = two_view.select_jump_view(
            s0, s1, policy=policy,
            plane0=(c0["plane_doc"] if c0 else None),
            plane1=(c1["plane_doc"] if c1 else None),
            triangulate_y=triangulate_y,
        )
        sel_cam = resolved.get("selected_camera")
        picked[sel_cam if sel_cam in ("camera0", "camera1") else "none"] += 1

        g0, g1 = (c0["gt"] if c0 else {}), (c1["gt"] if c1 else {})
        gt0_in = g0.get("gt_in") if g0.get("gt_in") is not None else g1.get("gt_in")
        gt_own = g0.get("gt_in") if sel_cam == "camera0" else (
            g1.get("gt_in") if sel_cam == "camera1" else gt0_in)
        jg_src = g0 if g0.get("judge_in") is not None else g1
        judge_in = jg_src.get("judge_in") if jg_src.get("judge_present", True) else None
        d = resolved.get("distance_in") if resolved.get("status") == "ok" else None
        jump_rows.append({
            "jump_id": jid, "status": resolved.get("status"),
            "selected_camera": sel_cam, "resolved_by": resolved.get("resolved_by"),
            "distance_in": d, "gt0_in": gt0_in, "gt1_in": g1.get("gt_in"),
            "gt_own_in": gt_own, "judge_in": judge_in,
            "score_error_in": abs(float(d) - float(gt_own)) if (d is not None and gt_own is not None) else None,
            "gt0_error_in": abs(float(d) - float(gt0_in)) if (d is not None and gt0_in is not None) else None,
            "judge_error_in": abs(float(d) - float(judge_in)) if (d is not None and judge_in is not None) else None,
            "score": resolved,
        })

    vs_gt0 = metrics.summarize_errors((j["gt0_error_in"] for j in jump_rows),
                                      n_total=len(jump_rows), label="jump")
    vs_gt_own = metrics.summarize_errors((j["score_error_in"] for j in jump_rows),
                                         n_total=len(jump_rows), label="jump")
    vs_judge = metrics.summarize_errors((j["judge_error_in"] for j in jump_rows),
                                        n_total=len(jump_rows), label="jump")

    return {
        "label": "jump",
        "policy": policy,
        "triangulate_y": bool(triangulate_y or policy in ("prefer_cam0_or_i1_cam1", "i1_prefer_cam0")),
        "n_jumps": len(jump_rows),
        "n_ok": sum(1 for j in jump_rows if j["status"] == "ok"),
        "n_both_ok": counts["both_ok"], "n_only_cam0_ok": counts["only_cam0_ok"],
        "n_only_cam1_ok": counts["only_cam1_ok"], "n_none_ok": counts["none_ok"],
        "picked_counts": picked,
        "score_error_in": metrics.mean(j["score_error_in"] for j in jump_rows),
        "gt0_error_in": metrics.mean(j["gt0_error_in"] for j in jump_rows),
        "judge_error_in": metrics.mean(j["judge_error_in"] for j in jump_rows),
        "vs_gt": vs_gt0,
        "vs_gt0": vs_gt0,
        "vs_gt_own": vs_gt_own,
        "vs_judge": vs_judge,
        "jumps": jump_rows,
    }


def summarize_suite(
    rows: Iterable[dict[str, Any]],
    *,
    policy: str = two_view.DEFAULT_POLICY,
    planes: dict[str, Any] | None = None,
    triangulate_y: bool = False,
    run_index: int = 0,
) -> dict[str, Any]:
    """Emit dual ``vs_gt`` and ``vs_judge`` summaries labeled ``M1``, ``M2``, and ``jump``."""
    row_list = list(rows)
    all_runs = [run for row in row_list for run in (row.get("runs") or ())]
    m1_gt = metrics.summarize_errors((r.get("score_error_in") for r in all_runs),
                                     n_total=len(all_runs), label="M1")
    m1_jg = metrics.summarize_errors((r.get("vs_judge_in") for r in all_runs),
                                     n_total=len(all_runs), label="M1")
    m1 = {"label": "M1", "n_ok": m1_gt["n_ok"], "n_total": len(all_runs),
          "vs_gt": m1_gt, "vs_judge": m1_jg}

    clip_gt_errs: list[float | None] = []
    clip_jg_errs: list[float | None] = []
    for row in row_list:
        runs = row.get("runs") or [row]
        gt_vals = [r["score_error_in"] for r in runs if r.get("score_error_in") is not None]
        jg_vals = [r["vs_judge_in"] for r in runs if r.get("vs_judge_in") is not None]
        clip_gt_errs.append(min(gt_vals) if gt_vals else None)
        clip_jg_errs.append(min(jg_vals) if jg_vals else None)
    m2_gt = metrics.summarize_errors(clip_gt_errs, n_total=len(row_list), label="M2")
    m2_jg = metrics.summarize_errors(clip_jg_errs, n_total=len(row_list), label="M2")
    m2 = {"label": "M2", "n_ok": m2_gt["n_ok"], "n_total": len(row_list),
          "vs_gt": m2_gt, "vs_judge": m2_jg}

    jmp = summarize_jumps(row_list, policy=policy, planes=planes,
                          triangulate_y=triangulate_y, run_index=run_index)
    return {"M1": m1, "M2": m2, "jump": jmp}
