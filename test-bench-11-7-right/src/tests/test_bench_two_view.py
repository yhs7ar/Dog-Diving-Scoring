"""Tests for S3 two-view jump selection (I7) and landing-Y triangulation (I1)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from dog_diving.pool import homography as _homography  # noqa: E402
from test_bench import suite  # noqa: E402
from test_bench.scoring import contract, two_view  # noqa: E402

H_CAM0 = np.array([
    [-11.597055336720645, -20.477160095625898, 678.0594691871869],
    [1.9736456245404326, -11.544693845011741, 322.0332220394997],
    [0.005261988945865071, -0.03899618438553591, 1.0],
], dtype=float)

H_CAM1 = np.array([
    [-15.996106421002143, -16.417778066223864, 875.1323362245791],
    [-0.32264059351393404, -10.447828478401549, 328.45080335797996],
    [-0.0009346450800872163, -0.034850006219107964, 1.0],
], dtype=float)


def _plane_doc(H: np.ndarray) -> dict:
    return {
        "homography": H.tolist(),
        "extent": {"x_min": 0.0, "x_max": 35.0, "y_min": 0.0, "y_max": 21.0},
        "plane": {"length_ft": 35.0, "width_ft": 21.0},
    }


def _parabola_through(H: np.ndarray, x_ft: float, y_ft: float, a: float = 0.002) -> dict:
    px = _homography.apply_homography(H, np.array([[x_ft, y_ft]], dtype=float))[0]
    xe, ye = float(px[0]), float(px[1])
    x_apex = xe + 120.0
    b = -2.0 * a * x_apex
    c = ye - a * xe * xe - b * xe
    return {"a": a, "b": b, "c": c}


def _ok_result(distance_in: float, coeffs: dict | None = None, *, method: str = "traj_1_2") -> dict:
    res = contract.new_result(method, {"selection": "flight_run_drop", "n_points": 20})
    res["status"] = "ok"
    res["distance_in"] = float(distance_in)
    res["distance_ft"] = float(distance_in) / 12.0
    res["entry_px"] = [400.0, 340.0]
    res["x_px"] = 400.0
    res["y_px"] = 340.0
    if coeffs is not None:
        res["fit"]["coeffs"] = coeffs
    return res


def _fail_result(status: str = "no_fit", code: str = "concave_up_short_arc") -> dict:
    res = contract.new_result("traj_1_2", {"selection": "flight_run_drop", "n_points": 20})
    res["status"] = status
    failure = contract.failure_info(code, f"{code}: synthetic failure", "Use partner camera")
    res["failure"] = failure
    res["fit"]["failure"] = failure
    return res


def test_triangulate_landing_y_synthetic_off_center():
    p0, p1 = _plane_doc(H_CAM0), _plane_doc(H_CAM1)
    c0 = _parabola_through(H_CAM0, 18.0, 7.5)
    c1 = _parabola_through(H_CAM1, 18.0, 7.5)
    d0_105 = two_view.cross_at_y(p0, c0, 10.5)
    d1_105 = two_view.cross_at_y(p1, c1, 10.5)
    assert d0_105 is not None and d1_105 is not None
    assert abs(d1_105 - d0_105) > 10.0

    r0, r1 = _ok_result(d0_105, c0), _ok_result(d1_105, c1)
    tri = two_view.triangulate_landing_y(r0, p0, r1, p1)
    assert tri is not None
    assert tri["n_roots"] == 1
    assert tri["y_ft"] == pytest.approx(7.5, abs=0.05)
    assert tri["distance_in"] == pytest.approx(216.0, abs=0.25)
    assert two_view.triangulate_landing_y(_fail_result(), p0, r1, p1) is None
    assert two_view.triangulate_landing_y(_ok_result(200.0), p0, r1, p1) is None


def test_select_jump_view_prefer_cam0_and_fallback():
    r0, r1 = _ok_result(210.0), _ok_result(235.0)
    both = two_view.select_jump_view(r0, r1)
    assert both["selected_camera"] == "camera0"
    assert both["resolved_by"] == "prefer_cam0"
    assert both["distance_in"] == 210.0

    fb = two_view.select_jump_view(_fail_result(), r1)
    assert fb["selected_camera"] == "camera1"
    assert fb["resolved_by"] == "camera1_fallback"
    assert fb["distance_in"] == 235.0

    single = two_view.select_jump_view(r0, None)
    assert single["selected_camera"] == "camera0"
    assert single["distance_in"] == 210.0

    dead = two_view.select_jump_view(_fail_result(), _fail_result("few_points", "thin_chain"))
    assert dead["status"] != "ok"
    assert dead["distance_in"] is None
    assert dead["selected_camera"] is None
    assert dead["resolved_by"] == "fail_closed"
    assert dead["failure"]["code"] == "concave_up_short_arc"
    assert contract.validate(dead) == []


def test_select_jump_view_opt_in_i1_triangulation():
    p0, p1 = _plane_doc(H_CAM0), _plane_doc(H_CAM1)
    c0, c1 = _parabola_through(H_CAM0, 18.0, 7.5), _parabola_through(H_CAM1, 18.0, 7.5)
    r0 = _ok_result(two_view.cross_at_y(p0, c0, 10.5), c0)
    r1 = _ok_result(two_view.cross_at_y(p1, c1, 10.5), c1)

    for kwargs in ({"policy": "prefer_cam0_or_i1_cam1"}, {"triangulate_y": True}):
        out = two_view.select_jump_view(r0, r1, plane0=p0, plane1=p1, **kwargs)
        assert out["status"] == "ok"
        assert out["resolved_by"] == "i1_triangulation"
        assert out["distance_in"] == pytest.approx(216.0, abs=0.25)
        assert out["fit"]["landing_y_ft"] == pytest.approx(7.5, abs=0.05)

    fb = two_view.select_jump_view(r0, _fail_result(), policy="prefer_cam0_or_i1_cam1", plane0=p0, plane1=p1)
    assert fb["resolved_by"] == "prefer_cam0"
    assert fb["distance_in"] == r0["distance_in"]


@pytest.mark.parametrize("bad_policy", [*two_view.REJECTED_POLICIES, "unknown_policy"])
def test_select_jump_view_rejects_naive_avg_and_min_rms(bad_policy: str):
    with pytest.raises(ValueError):
        two_view.select_jump_view(_ok_result(200.0), _ok_result(220.0), policy=bad_policy)


def test_summarize_jumps_groups_by_jump_id():
    rows = [
        {"clip_id": "jumpA_camera0", "gt": {"gt_in": 200.0, "judge_in": 205.0},
         "runs": [{"score": _ok_result(202.0)}]},
        {"clip_id": "jumpA_camera1", "gt": {"gt_in": 204.0, "judge_in": 205.0},
         "runs": [{"score": _ok_result(230.0)}]},
        {"clip_id": "jumpB_camera0", "gt": {"gt_in": 180.0, "judge_in": 184.0},
         "runs": [{"score": _fail_result()}]},
        {"clip_id": "jumpB_camera1", "gt": {"gt_in": 182.0, "judge_in": 184.0},
         "runs": [{"score": _ok_result(190.0)}]},
        {"clip_id": "jumpC_camera0", "gt": {"gt_in": 150.0, "judge_in": 150.0},
         "runs": [{"score": _fail_result()}]},
        {"clip_id": "jumpC_camera1", "gt": {"gt_in": 150.0, "judge_in": 150.0},
         "runs": [{"score": _fail_result()}]},
        {"clip_id": "jumpD_camera0", "gt": {"gt_in": 220.0, "judge_in": 221.0},
         "runs": [{"score": _ok_result(224.0)}]},
    ]
    summ = suite.summarize_jumps(rows)
    assert summ["n_jumps"] == 4
    assert summ["n_ok"] == 3
    assert summ["n_both_ok"] == 1
    assert summ["n_only_cam0_ok"] == 1
    assert summ["n_only_cam1_ok"] == 1
    assert summ["n_none_ok"] == 1
    assert summ["picked_counts"] == {"camera0": 2, "camera1": 1, "none": 1}
    assert summ["score_error_in"] == pytest.approx((2.0 + 8.0 + 4.0) / 3.0)
    assert summ["gt0_error_in"] == pytest.approx((2.0 + 10.0 + 4.0) / 3.0)
    assert summ["judge_error_in"] == pytest.approx((3.0 + 6.0 + 3.0) / 3.0)
