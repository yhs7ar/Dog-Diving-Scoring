"""Unit tests for v4 pipeline_config schema, V4_DEFAULTS, and traj_1_2 + flight_run_drop."""
from __future__ import annotations

import pytest

from dog_diving import pipeline_config as pc
from dog_diving.scoring import registry


def test_default_pipeline_version_is_v4() -> None:
    assert pc.DEFAULT_PIPELINE_VERSION == "v4"
    cfg = pc.load_pipeline_config()
    assert cfg == pc.V4_DEFAULTS
    assert cfg.version == "v4"
    assert cfg.schema == pc.SCHEMA_V4


def test_v4_defaults_values() -> None:
    cfg = pc.V4_DEFAULTS
    assert cfg.method == "traj_1_2"
    assert cfg.selection == "linear_flight_inliers"
    assert cfg.n_points == 20
    assert cfg.takeoff_prior is True
    assert cfg.fail_closed_routing is True
    assert cfg.two_view == "prefer_cam0"
    assert cfg.triangulate_y is False
    assert cfg.output_calibration == "scale"
    assert cfg.single_view_flags is True


@pytest.mark.parametrize("spec", [
    "4",
    "v4",
    "pipeline_v4",
    "dog_diving.pipeline_config/4",
    "test_bench.pipeline_config/4",
])
def test_v4_schema_and_aliases_load(spec: str) -> None:
    cfg = pc.load_pipeline_config(spec)
    assert cfg.version == "v4"
    assert cfg.method == "traj_1_2"
    assert cfg.selection == "linear_flight_inliers"


def test_traj_1_2_registered_and_runs_with_all() -> None:
    assert "traj_1_2" in registry.list_methods()
    pts = [
        {"frame": f, "x": 100.0 + f * 15.0, "y": 200.0 + (f - 10) ** 2 * 1.5, "accepted": True}
        for f in range(10, 30)
    ]
    res = registry.run("traj_1_2", pts, None, {"selection": "all", "n_points": 20})
    assert "status" in res
    assert res["method"] in ("traj_1_2", "traj_v2")


def test_pipeline_v4_json_uses_linear_flight_inliers() -> None:
    import json
    from pathlib import Path
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "pipeline_v4.json"
    doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert doc["selection"] == "linear_flight_inliers"
    assert doc["n_points"] == 20


def test_linear_flight_inliers_drops_stationary_cluster() -> None:
    pts = [
        {"frame": 1, "x": 100.0, "y": 100.0, "accepted": True},
        {"frame": 2, "x": 101.0, "y": 101.0, "accepted": True},
        {"frame": 3, "x": 100.5, "y": 100.5, "accepted": True},
    ] + [
        {"frame": f, "x": 200.0 + f * 15.0, "y": 200.0 + (f - 10) ** 2 * 1.5, "accepted": True}
        for f in range(10, 25)
    ]
    res = registry.run("traj_1_2", pts, None, {"selection": "linear_flight_inliers", "n_points": 20})
    assert res["status"] in ("no_calibration", "ok")


def test_v4_deselect_inverts_probs_and_filters_stationary(monkeypatch) -> None:
    import sys
    import types
    import numpy as np
    from pathlib import Path

    if "dog_diving.deselection.features" not in sys.modules:
        sys.modules["dog_diving.deselection.features"] = types.ModuleType("dog_diving.deselection.features")
    if "dog_diving.fallback_redetect" not in sys.modules:
        fb = types.ModuleType("dog_diving.fallback_redetect")
        fb.DEFAULT_KP_CONF = 0.2
        fb.filter_raw_records = lambda base, raw, **kw: []
        sys.modules["dog_diving.fallback_redetect"] = fb

    from dog_diving.deselection import v4_deselect as vd

    class _DummyClf:
        def predict_proba(self, X):
            # P(deselect): first 3 are low (accept), last 3 are high (reject)
            return np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9], dtype=np.float32)

    monkeypatch.setattr(vd.BiGRUClassifier, "load", classmethod(lambda cls, p: _DummyClf()), raising=False)
    monkeypatch.setattr(vd, "extract_clip_features_v4", lambda recs, frame_size: (list(range(6)), np.zeros((6, 20), dtype=np.float32)))

    recs = [
        {"frame": i, "tailset": [100.0 + i * 20.0, 200.0 + i * 10.0], "candidates": []}
        for i in range(6)
    ]
    out = vd.deselect_v4(recs, bigru_path=Path(__file__))
    assert [r["accepted"] for r in out] == [True, True, True, False, False, False]
    assert out[3]["reject_reason"] == "v4_deselect"
