"""Tests for S4 per-camera output calibration (I10)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from test_bench.scoring import calibrate_output, contract  # noqa: E402


def _score_result(distance_in: float | None, status: str = "ok") -> dict:
    res = contract.new_result("traj_1_2", {"selection": "flight_run_drop", "n_points": 20})
    res["status"] = status
    if status == "ok" and distance_in is not None:
        res["distance_in"] = float(distance_in)
        res["distance_ft"] = float(distance_in) / 12.0
        res["entry_px"] = [420.0, 330.0]
        res["x_px"] = 420.0
        res["y_px"] = 330.0
    return res


def _synthetic_records(n_jumps: int = 16) -> list[dict]:
    records: list[dict] = []
    for idx in range(n_jumps):
        jid = f"jump_{idx:02d}"
        d0 = 160.0 + 7.5 * idx
        d1 = 165.0 + 8.0 * idx
        records.append({
            "clip_id": f"{jid}_camera0",
            "jump_id": jid,
            "camera": "camera0",
            "status": "ok",
            "distance_in": d0,
            "judge_in": 1.08 * d0,
            "gt_in": d0 + 3.5,
        })
        records.append({
            "clip_id": f"{jid}_camera1",
            "jump_id": jid,
            "camera": "camera1",
            "status": "ok",
            "distance_in": d1,
            "judge_in": 0.95 * d1 - 12.0,
            "gt_in": d1 - 17.0,
        })
    return records


def test_fit_and_apply_synthetic_per_camera_bias():
    records = _synthetic_records(16)

    scale_doc = calibrate_output.fit_camera_calibration(records, mode="scale", target="judge_in")
    assert scale_doc["schema"] == calibrate_output.SCHEMA
    assert scale_doc["cameras"]["camera0"]["a"] == pytest.approx(1.08, abs=1e-6)
    assert scale_doc["cameras"]["camera0"]["b"] == 0.0
    assert scale_doc["cameras"]["camera0"]["cal_mae_in"] == pytest.approx(0.0, abs=1e-6)

    off_doc = calibrate_output.fit_camera_calibration(records, mode="offset", target="gt_in")
    assert off_doc["cameras"]["camera0"]["a"] == 1.0
    assert off_doc["cameras"]["camera0"]["b"] == pytest.approx(3.5, abs=1e-6)
    assert off_doc["cameras"]["camera1"]["b"] == pytest.approx(-17.0, abs=1e-6)

    aff_doc = calibrate_output.fit_camera_calibration(
        records, mode="affine", target="judge_in", min_jumps=15,
    )
    c1 = aff_doc["cameras"]["camera1"]
    assert c1["requested_mode"] == "affine"
    assert c1["effective_mode"] == "affine"
    assert c1["downgraded"] is False
    assert c1["a"] == pytest.approx(0.95, abs=1e-6)
    assert c1["b"] == pytest.approx(-12.0, abs=1e-6)
    assert c1["cal_mae_in"] == pytest.approx(0.0, abs=1e-6)

    raw_res = _score_result(200.0)
    snap = copy.deepcopy(raw_res)
    cal_res = calibrate_output.apply_camera_calibration(raw_res, "camera1", aff_doc)
    assert raw_res == snap
    assert cal_res["distance_in"] == pytest.approx(0.95 * 200.0 - 12.0)
    assert cal_res["distance_ft"] == pytest.approx(cal_res["distance_in"] / 12.0)
    meta = cal_res["fit"]["output_calibration"]
    assert meta["applied"] is True
    assert meta["camera"] == "camera1"
    assert meta["mode"] == "affine"
    assert meta["raw_distance_in"] == pytest.approx(200.0)
    assert contract.validate(cal_res) == []


def test_min_jumps_15_guard_prevents_affine_overfitting():
    small_records = _synthetic_records(10)
    guarded = calibrate_output.fit_camera_calibration(
        small_records, mode="affine", min_jumps=15,
    )
    for cam in ("camera0", "camera1"):
        c = guarded["cameras"][cam]
        assert c["requested_mode"] == "affine"
        assert c["effective_mode"] == "scale"
        assert c["downgraded"] is True
        assert c["n_jumps"] == 10
        assert c["b"] == 0.0

    guarded_off = calibrate_output.fit_camera_calibration(
        small_records, mode="affine", min_jumps=15, fallback_mode="offset",
    )
    assert guarded_off["cameras"]["camera1"]["effective_mode"] == "offset"
    assert guarded_off["cameras"]["camera1"]["downgraded"] is True
    assert guarded_off["cameras"]["camera1"]["a"] == 1.0

    exact15 = calibrate_output.fit_camera_calibration(
        _synthetic_records(15), mode="affine", min_jumps=15,
    )
    assert exact15["cameras"]["camera0"]["effective_mode"] == "affine"
    assert exact15["cameras"]["camera0"]["downgraded"] is False


def test_apply_camera_calibration_non_ok_and_suite_row_inputs():
    cam0_only = calibrate_output.fit_camera_calibration(
        [r for r in _synthetic_records(16) if r["camera"] == "camera0"],
        mode="offset", target="gt_in",
    )
    fail_res = _score_result(None, status="no_fit")
    fail_cal = calibrate_output.apply_camera_calibration(fail_res, "camera0", cam0_only)
    assert fail_cal["distance_in"] is None
    assert fail_cal["fit"]["output_calibration"]["applied"] is False
    assert contract.validate(fail_cal) == []

    missing_cam = calibrate_output.apply_camera_calibration(_score_result(210.0), "camera1", cam0_only)
    assert missing_cam["distance_in"] == pytest.approx(210.0)
    assert missing_cam["fit"]["output_calibration"]["applied"] is False
    assert missing_cam["fit"]["output_calibration"]["camera"] == "camera1"

    rows = [
        {"clip_id": "j1_camera0", "gt": {"judge_in": 220.0, "judge_present": True}, "runs": [{"score": _score_result(200.0)}]},
        {"clip_id": "j2_camera0", "gt": {"judge_in": 220.0, "judge_present": False}, "runs": [{"score": _score_result(200.0)}]},
        {"clip_id": "j3_camera0", "gt": {"judge_in": 220.0, "judge_present": True}, "runs": [{"score": _score_result(None, status="no_fit")}]},
    ]
    fitted = calibrate_output.fit_camera_calibration(rows, mode="offset", target="judge_in")
    assert fitted["cameras"]["camera0"]["n_jumps"] == 1
    assert fitted["cameras"]["camera0"]["offset_in"] == pytest.approx(20.0)

    with pytest.raises(ValueError):
        calibrate_output.fit_camera_calibration(rows, mode="bogus")
    with pytest.raises(ValueError):
        calibrate_output.fit_camera_calibration(rows, target="bogus")
