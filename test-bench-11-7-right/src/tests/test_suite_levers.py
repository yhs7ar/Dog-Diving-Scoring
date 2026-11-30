"""Tests for toggleable scoring levers in pipeline_v2.json, cli_run.py, and suite.py."""
from __future__ import annotations

import json
from pathlib import Path

import cli_run
from test_bench import suite

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pipeline_v2_config_exposes_levers() -> None:
    cfg = json.loads((_REPO_ROOT / "configs" / "pipeline_v2.json").read_text(encoding="utf-8"))
    assert cfg["takeoff_prior"] is True
    assert cfg["methods"][0]["takeoff_prior"] is True
    assert cfg["triangulate_y"] is False
    assert cfg["output_calibration"] == "scale"
    assert cfg["single_view_flags"] is True


def test_cli_run_suite_parses_lever_overrides() -> None:
    p = cli_run.build_parser()
    args = p.parse_args([
        "run-suite", "--config", "configs/pipeline_v2.json",
        "--no-takeoff-prior", "--triangulate-y",
        "--output-calibration", "scale", "--single-view-flags",
    ])
    assert args.takeoff_prior is False
    assert args.triangulate_y is True
    assert args.output_calibration == "scale"
    assert args.single_view_flags is True


def test_run_suite_output_cal_gt_in_and_single_view_flags() -> None:
    plane = {
        "schema": "test_bench.plane/1", "setup_id": "s", "frame_size": [1920, 1080],
        "H": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "pool_x_origin_ft": 0.0, "pool_y_center_ft": 0.0,
    }
    # Minimal parabolic points descending toward y=120
    pts = [{"frame": f, "x": 100.0 + 10.0 * f, "y": 50.0 + 2.0 * f * f} for f in range(1, 8)]
    clips = [
        {"clip_id": "j1_camera0", "points": pts, "plane_doc": plane,
         "gt": {"gt_in": 120.0, "judge_in": 130.0, "judge_present": True}, "frame_size": [1920, 1080]},
        {"clip_id": "j1_camera1", "points": pts, "plane_doc": plane,
         "gt": {"gt_in": 120.0, "judge_in": 130.0, "judge_present": True}, "frame_size": [1920, 1080]},
    ]
    records = {
        "j1_camera0": [{"frame": 1, "tailset": True, "accepted": True}],
        "j1_camera1": [{"frame": 1, "tailset": False, "accepted": True}],
    }
    res = suite.run_suite(
        clips, [suite.default_config("traj_1_2")],
        output_calibration="scale", single_view_flags=True, records_by_clip=records,
    )
    assert "output_calibration" in res
    assert res["output_calibration"]["target"] == "gt_in"
    assert res["single_view_flags"]["n_flagged"] == 1
