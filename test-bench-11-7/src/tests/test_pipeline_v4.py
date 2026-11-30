"""Unit tests for pipeline_v4 config, clip filtering, and detections_v4 staging."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from test_bench.pipeline_v4 import (
    CONF,
    DETECTIONS_FILENAME,
    IMGSZ,
    KP_CONF,
    MAX_DET,
    filter_valid_clips,
    is_recording_error,
    raw_to_detections_v4,
)


def test_pipeline_v4_config_settings() -> None:
    cfg = json.loads((_REPO_ROOT / "configs" / "pipeline_v4.json").read_text(encoding="utf-8"))
    assert cfg["config_id"] == "pipeline_v4"
    det = cfg["detection"]
    assert det["mode"] == "single_pass"
    assert det["model_path"] == "models/yolo26s-pose_dogs_inflated_clahe_720p.pt"
    assert det["imgsz"] == IMGSZ == 1280
    assert det["conf"] == CONF == 0.01
    assert det["kp_conf"] == KP_CONF == 0.15
    assert det["max_det"] == MAX_DET == 3
    assert det["detections_file"] == DETECTIONS_FILENAME
    assert det["fallback_two_round"] is False
    assert cfg["deselection"]["fallback_two_round"] is False
    assert "recording_error" in cfg["exclude_classifications"]


def test_filter_valid_clips_excludes_recording_error(tmp_path: Path) -> None:
    (tmp_path / "good_clip").mkdir()
    (tmp_path / "good_clip" / "manifest.json").write_text(
        json.dumps({"clip_id": "good_clip", "classification": "ok"}), encoding="utf-8"
    )
    (tmp_path / "bad_clip").mkdir()
    (tmp_path / "bad_clip" / "manifest.json").write_text(
        json.dumps({"clip_id": "bad_clip", "classification": "recording_error"}), encoding="utf-8"
    )
    assert is_recording_error(tmp_path / "bad_clip") is True
    assert is_recording_error(tmp_path / "good_clip") is False
    assert filter_valid_clips(tmp_path) == ["good_clip"]


def test_raw_to_detections_v4() -> None:
    raw_doc = {
        "clip_id": "clip1",
        "records": [
            {
                "frame": 5,
                "candidates": [
                    {"nose": [10.0, 20.0, 0.9], "tailset": [30.0, 40.0, 0.8], "box_conf": 0.5},
                    {"nose": [50.0, 60.0, 0.4], "tailset": [70.0, 80.0, 0.3], "box_conf": 0.2},
                ],
            }
        ],
    }
    recs = raw_to_detections_v4(raw_doc)
    assert len(recs) == 1
    assert recs[0]["frame"] == 5
    assert recs[0]["accepted"] is True
    assert len(recs[0]["candidates"]) == 2
