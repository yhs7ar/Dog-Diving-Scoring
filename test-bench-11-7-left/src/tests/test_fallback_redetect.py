"""Tests for R6 non-consecutive stationary cluster rule and fallback_redetect."""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from test_bench import fallback_redetect as FR  # noqa: E402
from test_bench.deselection import apply as A  # noqa: E402
from test_bench.deselection import rules as R  # noqa: E402


def test_r6_fires_and_abstains():
    assert R.r6({"cluster_n_15px": 5}) is not None
    assert R.r6({"cluster_n_15px": 5}).rule == "R6"
    assert R.r6({"cluster_n_15px": 4}) is None
    assert R.r6({"cluster_n_15px": None}) is None


def test_fallback_rules_are_ref0_free():
    rules = A.fallback_rules()
    assert set(rules) == {"A3", "R1", "R2", "R6"}
    assert "B1" not in rules and "B3" not in rules


def test_filter_raw_records_preserves_human_deselected():
    base = [
        {"frame": 0, "deselected": True, "accepted": False},
        {"frame": 1, "accepted": False},
        {"frame": 2, "accepted": False},
    ]
    raw = [
        {"frame": 0, "tailset": [100.0, 200.0, 0.95], "box_conf": 0.50},
        {"frame": 1, "tailset": [110.0, 210.0, 0.90], "box_conf": 0.04},
        {"frame": 2, "tailset": [120.0, 220.0, 0.90], "box_conf": 0.06},
    ]
    out = FR.filter_raw_records(base, raw, box_conf=0.05, kp_conf=0.30)
    assert out[0]["accepted"] is False and out[0]["deselected"] is True
    assert out[1]["accepted"] is False
    assert out[2]["accepted"] is True


def test_apply_fallback_deselection_removes_interleaved_stationary_cluster(tmp_path):
    cdir = tmp_path / "000000_camera0"
    cdir.mkdir()
    (cdir / "manifest.json").write_text(
        json.dumps({"schema": "test_bench.manifest/1", "clip_id": "000000_camera0",
                    "meta": {"width": 960, "height": 600}}),
        encoding="utf-8",
    )
    recs = [
        {"frame": 0, "tailset": [700.0, 200.0, 0.9], "box_conf": 0.2, "accepted": True},
        {"frame": 1, "tailset": [820.0, 310.0, 0.9], "box_conf": 0.06, "accepted": True},
        {"frame": 2, "tailset": [650.0, 220.0, 0.9], "box_conf": 0.2, "accepted": True},
        {"frame": 3, "tailset": [821.0, 311.0, 0.9], "box_conf": 0.06, "accepted": True},
        {"frame": 4, "tailset": [600.0, 240.0, 0.9], "box_conf": 0.2, "accepted": True},
        {"frame": 5, "tailset": [819.0, 309.0, 0.9], "box_conf": 0.06, "accepted": True},
        {"frame": 6, "tailset": [550.0, 260.0, 0.9], "box_conf": 0.2, "accepted": True},
        {"frame": 7, "tailset": [820.0, 312.0, 0.9], "box_conf": 0.06, "accepted": True},
        {"frame": 8, "tailset": [500.0, 280.0, 0.9], "box_conf": 0.2, "accepted": True},
        {"frame": 9, "tailset": [822.0, 310.0, 0.9], "box_conf": 0.06, "accepted": True},
    ]
    out = FR.apply_fallback_deselection(cdir, recs, rules={"R6": {}})
    kept_frames = [r["frame"] for r in out if r["accepted"]]
    assert kept_frames == [0, 2, 4, 6, 8]
