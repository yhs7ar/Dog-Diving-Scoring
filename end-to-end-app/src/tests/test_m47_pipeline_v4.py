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
    assert cfg.selection == "all"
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
    assert cfg.selection == "all"


def test_traj_1_2_registered_and_runs_with_all() -> None:
    assert "traj_1_2" in registry.list_methods()
    pts = [
        {"frame": f, "x": 100.0 + f * 15.0, "y": 200.0 + (f - 10) ** 2 * 1.5, "accepted": True}
        for f in range(10, 30)
    ]
    res = registry.run("traj_1_2", pts, None, {"selection": "all", "n_points": 20})
    assert "status" in res
    assert res["method"] in ("traj_1_2", "traj_v2")
