"""Unit tests for M1 opt-in takeoff_prior integration in traj_1_2."""
from __future__ import annotations

import numpy as np

from test_bench.scoring import contract
from test_bench.scoring.takeoff_prior import fit_prior_parabola
from test_bench.scoring.traj_1_2 import traj_1_2


def _synthetic_plane() -> dict:
    # Simple identity-like homography mapping X in [0, 50] ft, Y in [0, 21] ft
    # to pixel coordinates x in [100, 1100], y in [400, 610].
    H = np.array([
        [20.0, 0.0, 100.0],
        [0.0, 10.0, 400.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)
    return {
        "schema": "dog_diving_pool_calibration/v1",
        "homography": H.tolist(),
        "extent": {"x_min": 0.0, "x_max": 50.0, "y_min": 0.0, "y_max": 21.0},
        "plane": {"length_ft": 50.0, "width_ft": 21.0},
        "lens": {"K": [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]], "dist": [0.0, 0.0, 0.0, 0.0, 0.0], "image_size": [1920, 1080]},
        "pose": {"R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 10.0]},
        "water": {"z_ft": 0.0},
    }


def test_fit_prior_parabola_recovers_quadratic() -> None:
    # y = 0.002 * x^2 - 0.5 * x + 300
    pts = [
        {"frame": i, "x": 200.0 + 30.0 * i, "y": 0.002 * (200.0 + 30.0 * i) ** 2 - 0.5 * (200.0 + 30.0 * i) + 300.0}
        for i in range(6)
    ]
    coeffs = fit_prior_parabola(pts, s0=None, lam_slope=0.0, a_prior=None, lam_a=0.0)
    assert coeffs is not None
    a, b, c = coeffs
    assert abs(a - 0.002) < 1e-6
    assert abs(b - (-0.5)) < 1e-4
    assert abs(c - 300.0) < 1e-2


def test_traj_1_2_takeoff_prior_opt_in_rescues_sparse_concave_up() -> None:
    plane = _synthetic_plane()
    # 5 points (< 6 min_points) -> baseline traj_1_2 fails with few_points
    pts = [
        {"frame": 10 + i, "x": 300.0 + 30.0 * i, "y": 420.0 + 15.0 * i, "kp_conf": 0.9,
         "nose_x": 320.0 + 30.0 * i, "nose_y": 425.0 + 15.0 * i}
        for i in range(5)
    ]
    cfg_base = {"selection": "flight_run_drop", "n_points": 20, "frame_size": [1920, 1080]}
    res_base = traj_1_2(pts, plane, cfg_base)
    assert res_base["status"] != "ok"

    cfg_m1 = {**cfg_base, "takeoff_prior": True, "takeoff_g_eff": 1.8}
    res_m1 = traj_1_2(pts, plane, cfg_m1)
    assert res_m1["status"] == "ok"
    assert res_m1["fit"].get("takeoff_prior") is True
    assert contract.validate(res_m1) == []
