"""Unit tests for test-bench-11-7-right v5 pipeline alignment."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dog_diving import detect, pipeline_config as pc, pose_layout
from test_bench import suite
from test_bench.deselection import deselect_v5, extract_clip_features_v5, features_v5
from test_bench.deselection.ml_bigru import BiGRUClassifier, load_deselector, resolve_runtime_model


def test_pose_layout_resolves_empty_kpt_shape_for_engine() -> None:
    engine_dog = SimpleNamespace(model=SimpleNamespace(kpt_shape=[], names={0: "dog"}))
    layout = detect.verify_checkpoint(engine_dog)
    assert layout.key == "dog-2kpt"
    assert layout.tailset_index == 1

    engine_person = SimpleNamespace(model=SimpleNamespace(kpt_shape=[], names={0: "person"}))
    assert detect.verify_checkpoint(engine_person).key == "coco-person-17"


def test_detect_defaults_and_runtime_model_resolution(tmp_path: Path) -> None:
    cfg = detect.DetectConfig()
    assert cfg.model_path.name == "yolo26s-pose_dogs_inflated_clahe_720p.pt"
    assert cfg.imgsz == 1280
    assert cfg.conf == 0.01
    assert cfg.kp_conf == 0.15
    assert cfg.max_det == 3

    pt = tmp_path / "yolo26s-pose_dogs_inflated_clahe_720p.pt"
    engine = tmp_path / "yolo26s-pose_dogs_inflated_clahe_720p.engine"
    pt.write_text("pt")
    engine.write_text("engine")

    p_zed, _ = detect.resolve_runtime_model(pt, has_zed_sdk=True)
    assert p_zed == engine
    p_cpu, _ = detect.resolve_runtime_model(pt, has_zed_sdk=False)
    assert p_cpu == pt


def test_v5_pipeline_config_and_suite_defaults() -> None:
    assert pc.DEFAULT_PIPELINE_VERSION == "v5"
    cfg = pc.load_pipeline_config()
    assert cfg == pc.V5_DEFAULTS
    assert cfg.method == "traj_1_2"
    assert cfg.selection == "poly_t_inliers"
    assert cfg.n_points == 20
    assert cfg.takeoff_prior is True
    assert cfg.fail_closed_routing is True
    assert cfg.two_view == "prefer_cam0"
    assert cfg.triangulate_y is False
    assert cfg.output_calibration == "scale"
    assert cfg.single_view_flags is True

    root = Path(__file__).resolve().parents[2]
    cfg_json = json.loads((root / "configs" / "pipeline_v5.json").read_text(encoding="utf-8"))
    sels = [m["selection"] for m in cfg_json["methods"]]
    assert sels == ["poly_t_inliers", "linear_flight_inliers", "all"]
    assert suite.default_config() == {
        "method": "traj_1_2",
        "selection": "poly_t_inliers",
        "n_points": 20,
        "takeoff_prior": True,
        "fail_closed_routing": True,
    }


def test_v5_deselect_and_bigru_runtime_resolution(tmp_path: Path) -> None:
    pt = tmp_path / "bigru_v5.pt"
    engine = tmp_path / "bigru_v5.engine"
    meta = tmp_path / "bigru_v5.meta.json"

    net = BiGRUClassifier(in_dim=26)
    torch.save({
        "state_dict": net.state_dict(),
        "mean": np.zeros(26, dtype=np.float32),
        "std": np.ones(26, dtype=np.float32),
        "thresh": 0.75,
    }, pt)
    engine.write_text("dummy")
    meta.write_text('{"mean": [0.0], "std": [1.0], "thresh": 0.75}')

    p_zed, _ = resolve_runtime_model(pt, has_zed_sdk=True)
    assert p_zed == engine
    p_cpu, _ = resolve_runtime_model(pt, has_zed_sdk=False)
    assert p_cpu == pt

    desel, thresh = load_deselector(pt, has_zed_sdk=False)
    assert thresh == 0.75
    assert callable(desel.predict_proba)

    recs = []
    for k in range(10):
        recs.append({
            "frame": 40 + k * 2,
            "box_conf": 0.85,
            "tailset": [200.0 + k * 20.0, 260.0 - 12.0 * k + 0.8 * (k ** 2), 0.90],
            "nose": [230.0 + k * 20.0, 255.0 - 12.0 * k + 0.8 * (k ** 2), 0.85],
        })
    for k in range(4):
        recs.append({
            "frame": 100 + k,
            "box_conf": 0.95,
            "tailset": [120.0, 480.0, 0.96],
            "nose": [140.0, 470.0, 0.90],
        })
    v_idx, X = extract_clip_features_v5(recs)
    assert X.shape == (len(v_idx), len(features_v5.FEATURE_NAMES_V5))

    out = deselect_v5(recs, bigru_path=pt, thresh=0.75, few_points_fallback=True)
    assert all(r["accepted"] is False and r["reject_reason"] == "v5_stationary" for r in out[-4:])
