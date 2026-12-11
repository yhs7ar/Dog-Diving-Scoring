"""Unit tests for v5 pipeline upgrades and individual ablation fixes."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch

from dog_diving.deselection import deselect_v5, extract_clip_features_v5, features_v5
from dog_diving.deselection.ml_bigru import BiGRUClassifier
from dog_diving import pipeline_config as pc


def _make_parabolic_clip(n_inliers: int = 16, n_outliers: int = 24) -> list[dict]:
    """Synthetic flight parabola with heavy low-confidence false-positive clutter."""
    recs = []
    rng = np.random.default_rng(7)
    for k in range(n_inliers):
        f = 40 + k * 2
        x = 200.0 + k * 20.0
        y = 260.0 - 12.0 * k + 0.8 * (k ** 2)
        recs.append({
            "frame": f,
            "box_conf": 0.85,
            "tailset": [x, y, 0.90],
            "nose": [x + 30.0, y - 5.0, 0.85],
        })
    # Add low-confidence false positives near top-left (y=10) and early frames
    for k in range(n_outliers):
        f = 2 + k * 5
        recs.append({
            "frame": f,
            "box_conf": 0.02,
            "tailset": [float(rng.uniform(50, 900)), float(rng.uniform(5, 30)), 0.16],
            "nose": [100.0, 10.0, 0.20],
        })
    return recs


def test_v5_loo_uses_inliers_only() -> None:
    t = np.linspace(0.0, 1.0, 12)
    x = 100.0 + 300.0 * t
    y = 300.0 - 200.0 * t + 250.0 * (t ** 2)
    y_noisy = y.copy()
    y_noisy[0] = 5.0  # gross outlier
    inliers = np.ones(12, dtype=bool)
    inliers[0] = False
    loo = features_v5.loo_delta_rmse_inliers(t, x, y_noisy, inliers)
    assert loo[0] == 0.0
    assert np.allclose(loo[1:], 0.0, atol=1e-4)


def test_v5_conf_gated_ransac_ignores_low_conf_clutter() -> None:
    recs = _make_parabolic_clip(n_inliers=16, n_outliers=24)
    v_idx, X = features_v5.extract_clip_features_v5(recs)
    inl_col = features_v5.FEATURE_NAMES_V5.index("ransac_inlier")
    tail_col = features_v5.FEATURE_NAMES_V5.index("tailset_conf")
    high_conf = X[:, tail_col] >= 0.80
    low_conf = X[:, tail_col] < 0.30
    assert X[high_conf, inl_col].mean() == 1.0
    assert X[low_conf, inl_col].mean() < 0.15


def test_v5_inlier_takeoff_not_triggered_by_early_fp() -> None:
    recs = _make_parabolic_clip(n_inliers=16, n_outliers=10)
    # Inject two early low-conf FPs with forward+upward motion at frames 2, 4
    recs.append({"frame": 2, "box_conf": 0.02, "tailset": [50.0, 20.0, 0.16], "nose": None})
    recs.append({"frame": 4, "box_conf": 0.02, "tailset": [60.0, 15.0, 0.16], "nose": None})
    recs.append({"frame": 6, "box_conf": 0.02, "tailset": [70.0, 10.0, 0.16], "nose": None})
    _, X5 = features_v5.extract_clip_features_v5(recs)
    pre_col = features_v5.FEATURE_NAMES_V5.index("is_pre_takeoff")
    tail_col = features_v5.FEATURE_NAMES_V5.index("tailset_conf")
    # Early low-conf FPs before frame 40 should be marked pre-takeoff in v5
    assert X5[X5[:, tail_col] < 0.30, pre_col].sum() >= 3


def test_v5_unscaled_theta_nt_independent_of_nose_conf() -> None:
    r_hi = [{"frame": f, "box_conf": 0.9, "tailset": [100.0 + f * 10, 200.0, 0.9], "nose": [130.0 + f * 10, 230.0, 0.95]} for f in range(8)]
    r_lo = [{"frame": f, "box_conf": 0.9, "tailset": [100.0 + f * 10, 200.0, 0.9], "nose": [130.0 + f * 10, 230.0, 0.25]} for f in range(8)]
    th_col = features_v5.FEATURE_NAMES_V5.index("theta_nt")
    _, X_hi = features_v5.extract_clip_features_v5(r_hi)
    _, X_lo = features_v5.extract_clip_features_v5(r_lo)
    assert np.allclose(X_hi[:, th_col], X_lo[:, th_col], atol=1e-5)


def test_v5_deselect_few_points_fallback_and_config(tmp_path: pathlib.Path) -> None:
    assert pc.DEFAULT_PIPELINE_VERSION == "v5"
    cfg_default = pc.load_pipeline_config()
    assert cfg_default == pc.V5_DEFAULTS
    assert cfg_default.version == "v5"
    assert cfg_default.method == "traj_1_2"
    assert cfg_default.selection == "poly_t_inliers"
    assert cfg_default.two_view == "prefer_cam0"

    cfg = pc.load_pipeline_config(pathlib.Path(__file__).resolve().parents[2] / "configs" / "pipeline_v5.json")
    assert cfg == pc.V5_DEFAULTS
    assert callable(extract_clip_features_v5)

    ckpt_path = tmp_path / "bigru_v5_test.pt"
    net = BiGRUClassifier(in_dim=26)
    torch.save({
        "state_dict": net.state_dict(),
        "mean": np.zeros(26, dtype=np.float32),
        "std": np.ones(26, dtype=np.float32),
        "thresh": 0.75,
    }, ckpt_path)
    recs = _make_parabolic_clip(n_inliers=10, n_outliers=5)
    out = deselect_v5(recs, bigru_path=ckpt_path, thresh=0.75, few_points_fallback=True)
    assert len(out) == len(recs)
    assert all("accepted" in r for r in out if r.get("tailset") is not None)


def test_v5_stationary_cluster_suppression(tmp_path: pathlib.Path) -> None:
    recs = _make_parabolic_clip(n_inliers=12, n_outliers=0)
    # Inject 6 high-confidence stationary dock/reflection detections within 5 px
    for k in range(6):
        recs.append({
            "frame": 100 + k,
            "box_conf": 0.95,
            "tailset": [490.0 + (k % 2) * 1.5, 345.0, 0.95],
            "nose": [510.0, 340.0, 0.90],
        })
    _, X = features_v5.extract_clip_features_v5(recs)
    inl_col = features_v5.FEATURE_NAMES_V5.index("ransac_inlier")
    # All 12 moving parabolic frames should remain RANSAC inliers despite stationary clutter
    assert X[:12, inl_col].mean() == 1.0

    ckpt_path = tmp_path / "bigru_v5_stat.pt"
    net = BiGRUClassifier(in_dim=26)
    torch.save({
        "state_dict": net.state_dict(),
        "mean": np.zeros(26, dtype=np.float32),
        "std": np.ones(26, dtype=np.float32),
        "thresh": 0.75,
    }, ckpt_path)
    out = deselect_v5(recs, bigru_path=ckpt_path, thresh=0.0, few_points_fallback=True)
    stat_recs = [r for r in out if r["frame"] >= 100]
    assert all(r["accepted"] is False and r["reject_reason"] == "v5_stationary" for r in stat_recs)



def _bigru_checkpoint(tmp_path: Path, name: str = "bigru_v5.pt", *, make_engine: bool = False) -> Path:
    pt = tmp_path / name
    pt.write_text("dummy")
    if make_engine:
        pt.with_suffix(".engine").write_text("dummy")
        pt.with_suffix(".meta.json").write_text("{}")
    return pt


def test_bigru_has_zed_sdk_is_bool() -> None:
    from dog_diving.deselection.ml_bigru import HAS_ZED_SDK

    assert isinstance(HAS_ZED_SDK, bool)


def test_bigru_zed_present_engine_exists_uses_engine(tmp_path: Path) -> None:
    from dog_diving.deselection.ml_bigru import resolve_runtime_model

    pt = _bigru_checkpoint(tmp_path, make_engine=True)
    path, note = resolve_runtime_model(pt, has_zed_sdk=True)
    assert path == pt.with_suffix(".engine")
    assert note is not None and "TensorRT engine" in note


def test_bigru_zed_present_engine_missing_falls_back_to_pt(tmp_path: Path) -> None:
    from dog_diving.deselection.ml_bigru import resolve_runtime_model

    pt = _bigru_checkpoint(tmp_path, make_engine=False)
    path, note = resolve_runtime_model(pt, has_zed_sdk=True)
    assert path == pt
    assert note is not None and "falling back" in note


def test_bigru_no_zed_uses_pt_even_if_engine_exists(tmp_path: Path) -> None:
    from dog_diving.deselection.ml_bigru import resolve_runtime_model

    pt = _bigru_checkpoint(tmp_path, make_engine=True)
    path, note = resolve_runtime_model(pt, has_zed_sdk=False)
    assert path == pt
    assert note is None


def test_traj_v2_concave_up_not_rescued_by_takeoff_prior(monkeypatch) -> None:
    import importlib
    tv2 = importlib.import_module("dog_diving.scoring.traj_v2")

    called = {"prior": False}

    def fake_arc(_pts, _plane, _cfg):
        return {
            "status": "ok",
            "entry_px": [500.0, 340.0],
            "entry_frame": 100,
            "distance_in": 120.0,
            "distance_ft": 10.0,
            "x_px": 500.0,
            "y_px": 340.0,
            "warnings": [],
            "fit": {"coeffs": {"a": -0.01, "b": 1.0, "c": 100.0}, "n_selected": 6, "selected_frames": [1, 2, 3, 4, 5, 6]},
        }

    def fake_prior(*_args, **_kwargs):
        called["prior"] = True
        return {"status": "ok", "distance_in": 120.0}

    monkeypatch.setattr(tv2, "arc_2d_centerline", fake_arc)
    monkeypatch.setattr(tv2, "apply_takeoff_prior", fake_prior)
    res = tv2.traj_v2(
        [{"frame": f, "x": 100.0 + f * 10, "y": 200.0} for f in range(1, 7)],
        None,
        {"takeoff_prior": True, "fail_closed_routing": True},
    )
    assert not called["prior"]
    assert res["status"] == "no_fit"
    assert res["failure"]["reason"].startswith("concave_up_short_arc")
