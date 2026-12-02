"""Unit tests for mono-MP4 RSS uncertainty (sigma_in) and GUI confidence tiers."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import app_gui
from dog_diving.pipeline_config import V5_DEFAULTS
from dog_diving.scoring import runner


def _scale_plane_doc(in_per_px: float = 0.6) -> dict:
    """Plane doc with pure X-scale: 1 px = in_per_px / 12 ft."""
    ft_per_px = in_per_px / 12.0
    px_per_ft = 1.0 / ft_per_px
    H = np.array([
        [px_per_ft, 0.0, 100.0],
        [0.0, px_per_ft, 200.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)
    return {
        "schema": "dog_diving_pool_calibration/v1",
        "homography": H.tolist(),
        "extent": {"x_min": 0.0, "x_max": 45.0, "y_min": 0.0, "y_max": 21.0},
        "plane": {"length_ft": 45.0, "width_ft": 21.0},
        "origin_uv": [100.0, 200.0],
        "lens": {
            "image_size": [1280, 720],
            "K": [[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]],
            "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
        },
    }


def test_local_in_per_px_and_rss_with_rms_px() -> None:
    s_px_expected = 0.6
    plane_doc = _scale_plane_doc(in_per_px=s_px_expected)
    score = {
        "status": "ok",
        "distance_in": 240.0,
        "x_px": 500.0,
        "y_px": 300.0,
        "fit": {"rms_px": 3.0},
    }
    sigma_in, terms = runner._compute_sigma_in(score, plane_doc)
    assert sigma_in is not None and terms is not None
    assert terms["s_px_in_per_px"] == pytest.approx(s_px_expected, rel=1e-9)
    assert terms["px_in"] == pytest.approx(s_px_expected / math.sqrt(12.0), rel=1e-9)
    assert terms["kp_fit_in"] == pytest.approx(3.0 * s_px_expected, rel=1e-9)
    assert terms["kp_floor_in"] == pytest.approx(0.005 * 240.0, rel=1e-9)
    assert terms["kp_in"] == pytest.approx(1.8, rel=1e-9)
    expected = math.hypot(1.8, s_px_expected / math.sqrt(12.0))
    assert sigma_in == pytest.approx(expected, rel=1e-9)


def test_rss_uses_half_percent_floor_on_clean_arc() -> None:
    plane_doc = _scale_plane_doc(in_per_px=0.5)
    score = {
        "status": "ok",
        "distance_in": 300.0,
        "x_px": 400.0,
        "y_px": 250.0,
        "fit": {"rms_px": 0.2},
    }
    sigma_in, terms = runner._compute_sigma_in(score, plane_doc, scale_k=1.2)
    assert sigma_in is not None and terms is not None
    assert terms["kp_fit_in"] == pytest.approx(0.1, rel=1e-9)
    assert terms["kp_floor_in"] == pytest.approx(1.5, rel=1e-9)
    assert terms["kp_in"] == pytest.approx(1.5, rel=1e-9)
    expected = 1.2 * math.hypot(1.5, 0.5 / math.sqrt(12.0))
    assert sigma_in == pytest.approx(expected, rel=1e-9)


def test_rss_returns_none_when_not_ok() -> None:
    sigma_in, terms = runner._compute_sigma_in({"status": "no_crossing", "distance_in": None}, _scale_plane_doc())
    assert sigma_in is None and terms is None


def test_score_clip_v2_populates_sigma_in() -> None:
    from dataclasses import replace
    from dog_diving import trajectory as T
    from tests import pool_scene as PS
    from tests.test_m19_measure import plane_doc

    sc = PS.deck_marks_scene()
    doc = plane_doc(sc)
    g_ft = 32.174 / (30.0 ** 2)
    recs = []
    for k in range(18):
        t = float(k)
        X = 2.0 + 0.70 * t
        Z = sc.water_z_ft + 2.5 + 0.15 * t - 0.5 * g_ft * t * t
        uv = sc.project(X, 10.5, Z)
        recs.append({
            "frame": 10 + k,
            "tailset": [float(uv[0]), float(uv[1]), 0.95],
            "nose": [float(uv[0]) + 30.0, float(uv[1]) - 5.0, 0.95],
            "box_conf": 0.85,
            "track_id": 1,
            "accepted": True,
        })
    traj = T.build_trajectory(recs, clip_id="m49_jump_camera0")
    cfg = replace(V5_DEFAULTS, selection="all")
    meas = runner.score_clip_v2(
        traj, doc, cfg, frame_size=sc.image_size, clip_id="m49_jump_camera0", records=recs,
    )
    assert meas["status"] == "ok"
    assert meas["sigma_in"] is not None and meas["sigma_in"] > 0.0
    assert meas["sigma_terms"] is not None
    assert meas["sigma_terms"]["kp_in"] >= 0.005 * meas["total_inches"]
    assert meas["sigma_terms"]["px_in"] > 0.0


def test_gui_confidence_badge_tiers() -> None:
    hi = app_gui.confidence_badge_spec(2.5)
    assert hi["tier"] == "High" and hi["fg"] == "#1b5e20" and "HIGH" in hi["text"]

    mod = app_gui.confidence_badge_spec(4.5)
    assert mod["tier"] == "Moderate" and mod["fg"] == "#8a5300" and "VERIFY" in mod["text"]

    lo = app_gui.confidence_badge_spec(6.5)
    assert lo["tier"] == "Low" and lo["fg"] == "#b71c1c" and "JUDGE REVIEW REQUIRED" in lo["text"]

    na = app_gui.confidence_badge_spec(None)
    assert na["tier"] == "Unavailable" and na["fg"] == "#b71c1c" and "JUDGE REVIEW REQUIRED" in na["text"]


def test_format_sigma_breakdown_shows_all_rss_factors() -> None:
    txt = app_gui.format_sigma_breakdown({
        "sigma_in": 1.808,
        "sigma_terms": {
            "kp_in": 1.80,
            "kp_fit_in": 1.80,
            "kp_floor_in": 1.20,
            "px_in": 0.173,
            "s_px_in_per_px": 0.60,
            "scale_k": 1.0,
        },
    })
    assert "±1.81 in" in txt
    assert "Flight-path fit" in txt
    assert "Pixel precision" in txt
    assert "1.800 in" in txt
    assert "1.200 in" in txt
    assert "0.173 in" in txt
    assert "0.60 in/px" in txt
    assert "[" not in txt and "(k =" not in txt
    assert "unavailable" in app_gui.format_sigma_breakdown({"sigma_in": None}).lower()


def test_measure_plane_and_arc3d_populate_sigma_in() -> None:
    from dog_diving import measure as M
    from dog_diving import trajectory as T
    from tests import pool_scene as PS
    from tests.test_m19_measure import plane_doc

    sc = PS.deck_marks_scene()
    doc = plane_doc(sc)
    g_ft = 32.174 / (30.0 ** 2)
    recs = []
    for k in range(18):
        t = float(k)
        X = 2.0 + 0.70 * t
        Z = sc.water_z_ft + 2.5 + 0.15 * t - 0.5 * g_ft * t * t
        uv = sc.project(X, 10.5, Z)
        recs.append({
            "frame": 10 + k,
            "tailset": [float(uv[0]), float(uv[1]), 0.95],
            "nose": [float(uv[0]) + 30.0, float(uv[1]) - 5.0, 0.95],
            "box_conf": 0.85,
            "track_id": 1,
            "accepted": True,
        })
    traj = T.build_trajectory(recs, clip_id="m49_gui_meas")

    m_plane = M.plane_distance(traj, doc)
    assert m_plane["total_inches"] is not None
    assert m_plane["sigma_in"] is not None and m_plane["sigma_in"] > 0.0
    assert m_plane["sigma_terms"] is not None and m_plane["sigma_terms"]["px_in"] > 0.0

    m_arc3d = M.trajectory_plane_distance(traj, doc)
    assert m_arc3d["total_inches"] is not None
    assert m_arc3d["sigma_in"] is not None and m_arc3d["sigma_in"] > 0.0
    assert m_arc3d["sigma_terms"] is not None and m_arc3d["sigma_terms"]["kp_in"] >= 0.005 * m_arc3d["total_inches"]
