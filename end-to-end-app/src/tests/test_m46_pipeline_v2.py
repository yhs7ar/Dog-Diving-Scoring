"""Tests for versioned ``pipeline_v2`` scoring integration and ``v1`` compatibility."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cli_run  # noqa: E402
from dog_diving import pipeline_config as PC  # noqa: E402
from dog_diving import report as R  # noqa: E402
from dog_diving import trajectory as T  # noqa: E402
from dog_diving.scoring import calibrate_output, registry, single_view, two_view  # noqa: E402
from dog_diving.scoring.arc_2d import _select  # noqa: E402
from dog_diving.scoring.runner import score_clip_v2  # noqa: E402
from tests import pool_scene as PS  # noqa: E402
from tests.test_m19_measure import plane_doc  # noqa: E402

G_FT_PER_FRAME2 = 32.174 / 30.0 ** 2


def _synthetic_jump(sc, *, n: int = 18, y0: float = 10.5, start_frame: int = 10):
    """Generate a ballistic jump projecting onto ``plane_doc(sc)``."""
    pts = []
    recs = []
    for k in range(n):
        t = float(k)
        X = 2.0 + 0.70 * t
        Z = sc.water_z_ft + 2.5 + 0.15 * t - 0.5 * G_FT_PER_FRAME2 * t * t
        uv = sc.project(X, y0, Z)
        f = start_frame + k
        pts.append({"frame": f, "x": float(uv[0]), "y": float(uv[1]), "kp_conf": 0.95,
                    "nose_x": float(uv[0]) + 30.0, "nose_y": float(uv[1]) - 5.0})
        recs.append({"frame": f, "tailset": [float(uv[0]), float(uv[1]), 0.95],
                     "nose": [float(uv[0]) + 30.0, float(uv[1]) - 5.0, 0.95],
                     "box_conf": 0.8, "track_id": 1, "accepted": True})
    return pts, recs


def test_pipeline_config_versions_and_v2_defaults() -> None:
    v2 = PC.load_pipeline_config("v2")
    assert v2.version == "v2"
    assert v2.config_id == "pipeline_v2"
    assert v2.method == "traj_1_2"
    assert v2.selection == "flight_run_drop"
    assert v2.n_points == 20
    assert v2.takeoff_prior is True
    assert v2.fail_closed_routing is True
    assert v2.two_view == "prefer_cam0"
    assert v2.triangulate_y is False
    assert v2.output_calibration == "scale"
    assert v2.single_view_flags is True

    v1 = PC.load_pipeline_config("v1")
    assert v1.version == "v1"
    assert v1.method == "plane_distance"
    assert v1.output_calibration == "off"
    assert v1.single_view_flags is False
    assert v1.takeoff_prior is False


def test_pipeline_config_env_and_cli_lever_toggles(monkeypatch) -> None:
    monkeypatch.setenv("DD_PIPELINE_VERSION", "v1")
    assert PC.load_pipeline_config().version == "v1"
    monkeypatch.delenv("DD_PIPELINE_VERSION", raising=False)

    with pytest.raises(ValueError, match="unsupported pipeline_config schema"):
        PC.load_pipeline_config({"schema": "bad.schema/99"})

    args = cli_run.build_parser().parse_args([
        "--clip", "dummy.mp4",
        "--pipeline-version", "v2",
        "--no-takeoff-prior",
        "--triangulate-y",
        "--output-calibration", "off",
        "--no-single-view-flags",
    ])
    assert args.pipeline_version == "v2"
    assert args.takeoff_prior is False
    assert args.triangulate_y is True
    assert args.output_calibration == "off"
    assert args.single_view_flags is False


def test_flight_run_drop_selects_downward_run_and_caps_n_points() -> None:
    clutter = [{"frame": f, "x": 100.0 + f, "y": 400.0 - 2.0 * f, "kp_conf": 0.9}
               for f in range(1, 6)]
    flight = [{"frame": 30 + k, "x": 200.0 + 15.0 * k, "y": 250.0 + 12.0 * k, "kp_conf": 0.95}
              for k in range(25)]
    sel = _select(clutter + flight, "flight_run_drop", 20)
    assert len(sel) == 20
    assert sel[0]["frame"] == 35
    assert sel[-1]["frame"] == 54


def test_fail_closed_routing_for_thin_fragmented_and_concave_up() -> None:
    sc = PS.deck_marks_scene()
    doc = plane_doc(sc)
    base_cfg = {"selection": "flight_run_drop", "n_points": 20,
                "frame_size": [sc.image_size[0], sc.image_size[1]],
                "takeoff_prior": False, "fail_closed_routing": True}

    thin = [{"frame": k, "x": 400.0 + 20.0 * k, "y": 300.0 + 10.0 * k, "kp_conf": 0.9}
            for k in range(2)]
    res_thin = registry.run("traj_1_2", thin, doc, base_cfg)
    assert res_thin["status"] == "few_points"
    assert res_thin["failure"]["code"] == "thin_chain"
    assert res_thin["distance_in"] is None

    frag = [{"frame": k * 7, "x": 400.0 + 30.0 * k,
             "y": 450.0 - 0.002 * (30.0 * k) ** 2, "kp_conf": 0.9}
            for k in range(6)]
    res_frag = registry.run("traj_1_2", frag, doc, base_cfg)
    assert res_frag["status"] == "few_points"
    assert res_frag["failure"]["code"] == "fragmented_chain"

    # Concave-up parabola (a < 0 in image coords) must be refused
    concave = [{"frame": k, "x": 400.0 + 25.0 * k, "y": 450.0 - 0.002 * (25.0 * k) ** 2, "kp_conf": 0.9}
               for k in range(10)]
    res_conc = registry.run("traj_1_2", concave, doc, base_cfg)
    assert res_conc["status"] != "ok"
    assert res_conc["distance_in"] is None
    assert res_conc["failure"]["code"] == "concave_up_short_arc"


def test_output_calibration_min_jumps_fallback_and_missing_doc() -> None:
    # Fewer than 15 jumps -> affine downgrades to scale
    small_recs = [
        {"clip_id": f"j{i}_camera0", "status": "ok", "distance_in": 100.0 + i, "judge_in": 102.0 + i}
        for i in range(10)
    ]
    cal = calibrate_output.fit_camera_calibration(
        small_recs, mode="affine", target="judge_in", min_jumps=15, fallback_mode="scale"
    )
    cam0 = cal["cameras"]["camera0"]
    assert cam0["requested_mode"] == "affine"
    assert cam0["effective_mode"] == "scale"
    assert cam0["downgraded"] is True

    # Missing or empty calibration doc falls back gracefully without mutating distance
    sc = PS.deck_marks_scene()
    doc = plane_doc(sc)
    pts, _ = _synthetic_jump(sc, n=18)
    raw = registry.run("traj_1_2", pts, doc, {
        "selection": "flight_run_drop", "n_points": 20,
        "frame_size": [sc.image_size[0], sc.image_size[1]],
        "takeoff_prior": True, "fail_closed_routing": True,
    })
    assert raw["status"] == "ok"
    uncal = calibrate_output.apply_camera_calibration(raw, "camera0", None)
    assert uncal["distance_in"] == pytest.approx(raw["distance_in"])
    assert uncal["fit"]["output_calibration"]["applied"] is False
    assert uncal["fit"]["output_calibration"]["reason"] == "missing_calibration_doc"


def test_two_view_prefer_cam0_and_single_view_flags() -> None:
    ok0 = {"status": "ok", "distance_in": 180.0, "distance_ft": 15.0, "fit": {}}
    ok1 = {"status": "ok", "distance_in": 192.0, "distance_ft": 16.0, "fit": {}}
    fail0 = {"status": "few_points", "distance_in": None, "distance_ft": None,
             "failure": {"code": "thin_chain", "reason": "thin", "action": "retry"}, "fit": {}}

    sel0 = two_view.select_jump_view(ok0, ok1, policy="prefer_cam0")
    assert sel0["selected_camera"] == "camera0"
    assert sel0["distance_in"] == 180.0

    sel1 = two_view.select_jump_view(fail0, ok1, policy="prefer_cam0")
    assert sel1["selected_camera"] == "camera1"
    assert sel1["resolved_by"] == "camera1_fallback"
    assert sel1["distance_in"] == 192.0

    both_fail = two_view.select_jump_view(fail0, fail0, policy="prefer_cam0")
    assert both_fail["resolved_by"] == "fail_closed"
    assert both_fail["distance_in"] is None

    r0 = [{"frame": 1, "tailset": [10, 20, 0.9], "accepted": True},
          {"frame": 2, "tailset": [12, 22, 0.9], "accepted": True}]
    r1 = [{"frame": 1, "tailset": [15, 25, 0.9], "accepted": True},
          {"frame": 2, "tailset": None, "accepted": False}]
    sv = single_view.compute_single_view_flags(r0, r1)
    assert sv["paired_jump"] is True
    assert sv["flagged_frames"] == [2]
    assert r0[1]["accepted"] is True  # never mutated


def test_score_clip_v2_and_report_schema_backward_compat() -> None:
    sc = PS.deck_marks_scene()
    doc = plane_doc(sc)
    pts, recs = _synthetic_jump(sc, n=18)
    traj = T.build_trajectory(recs, clip_id="m46_jump_camera0")
    v2_cfg = PC.load_pipeline_config("v2")

    meas_v2 = score_clip_v2(
        traj, doc, v2_cfg,
        frame_size=sc.image_size,
        clip_id="m46_jump_camera0",
        records=recs,
    )
    assert meas_v2["pipeline_version"] == "v2"
    assert meas_v2["route"] == "traj_1_2"
    assert meas_v2["status"] == "ok"
    assert meas_v2["total_inches"] is not None
    assert meas_v2["output_calibration"]["applied"] is False
    assert meas_v2["single_view_flags"]["paired_jump"] is False

    res_v2 = R.build_result(clip_id="m46_jump_camera0", traj=traj, measurement=meas_v2,
                            pipeline_config=v2_cfg.as_dict())
    assert "pipeline_config" in res_v2
    assert "scoring" in res_v2
    assert "single_view_flags" in res_v2
    assert "output_calibration" in res_v2

    # v1 result.json must omit v2-only keys
    res_v1 = R.build_result(clip_id="m46_jump_camera0", traj=traj, measurement={"total_inches": 120.0})
    assert "pipeline_config" not in res_v1
    assert "single_view_flags" not in res_v1
