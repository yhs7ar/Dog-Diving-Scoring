"""Pipeline v4: single-pass high-recall YOLO pose detection & staging.

Model: ``models/yolo26s-pose_dogs_inflated_clahe_720p.pt``
Settings: ``imgsz=1280``, ``conf=0.01``, ``kp_conf=0.15``, ``max_det=3``
No two-round fallback logic; ``recording_error`` clips are excluded.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

MODEL_REL_PATH = Path("models/yolo26s-pose_dogs_inflated_clahe_720p.pt")
IMGSZ = 1280
CONF = 0.01
KP_CONF = 0.15
MAX_DET = 3
DETECTIONS_FILENAME = "detections_v4.json"
EXCLUDED_CLASSIFICATION = "recording_error"


def is_recording_error(clip_dir: Path) -> bool:
    """Return True if ``clip_dir/manifest.json`` has classification == 'recording_error'."""
    mpath = clip_dir / "manifest.json"
    if not mpath.is_file():
        return False
    try:
        man = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return man.get("classification") == EXCLUDED_CLASSIFICATION


def filter_valid_clips(root_dir: Path, clip_ids: list[str] | None = None) -> list[str]:
    """Return sorted clip IDs excluding any ``recording_error`` clips."""
    if clip_ids is None:
        clip_ids = sorted(
            p.name for p in root_dir.iterdir()
            if p.is_dir() and (p / "manifest.json").is_file()
        )
    return [cid for cid in clip_ids if not is_recording_error(root_dir / cid)]


def raw_to_detections_v4(raw_doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a ``raw/<clip_id>.raw.json`` payload into ``detections_v4.json`` records."""
    out: list[dict[str, Any]] = []
    for rec in raw_doc.get("records") or []:
        cands = list(rec.get("candidates") or [])[:MAX_DET]
        top = cands[0] if cands else None
        tailset = top.get("tailset") if top else None
        out.append({
            "frame": int(rec.get("frame", -1)),
            "nose": top.get("nose") if top else None,
            "tailset": tailset,
            "box_conf": float(top.get("box_conf", 0.0)) if top else 0.0,
            "track_id": None,
            "accepted": bool(tailset is not None),
            "candidates": cands,
        })
    return out
