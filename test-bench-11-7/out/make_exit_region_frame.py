#!/usr/bin/env python
"""A camera0 frame with a pixel grid, so a human can declare a region by its pixels.

One frame at the apex of the accepted flight (whole dock and flight in view), native 960x600,
grid every 50 px with labels every 100 px in **native image pixels**.  Red dots are the accepted
tailset points of that clip, the green cross is the operator's ground-truth landing, so the
region you declare can be read straight off the picture and typed back as coordinates.

Usage::

    python out/make_exit_region_frame.py            # 190321_camera0, apex frame
    python out/make_exit_region_frame.py 191551_camera1
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
REPO = OUT.parent
sys.path.insert(0, str(REPO / "src"))

from test_bench import manifest as M  # noqa: E402

CLIPS = REPO / "analyzed-clips"
DEST = OUT / "exit_region"
SCALE = 2                      # render magnification; label text stays readable
STEP_MINOR, STEP_MAJOR = 50, 100


def _frame(video: Path, idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, img = cap.read()
    finally:
        cap.release()
    if not ok:
        raise SystemExit(f"could not read frame {idx} of {video}")
    return img


def _label(img: np.ndarray, text: str, x: int, y: int, color=(0, 0, 0)) -> None:
    """Text with a light outline, so it reads over both water and dock."""
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def build(clip_id: str, frame: int | None = None) -> Path:
    cdir = CLIPS / clip_id
    man = M.read_manifest(cdir)
    records = M.read_json(cdir / "detections.json")
    acc = sorted((int(r["frame"]), float(r["tailset"][0]), float(r["tailset"][1]))
                 for r in records if r.get("accepted") and r.get("tailset"))
    if not acc:
        raise SystemExit(f"{clip_id}: no accepted tailset points")
    apex = min(acc, key=lambda p: p[2])            # highest dog = whole flight in shot
    idx = apex[0] if frame is None else int(frame)
    img = _frame(M.clip_video_path(man), idx)
    h, w = img.shape[:2]

    big = cv2.resize(img, (w * SCALE, h * SCALE), interpolation=cv2.INTER_CUBIC)
    grid = big.copy()
    for x in range(0, w + 1, STEP_MINOR):
        major = x % STEP_MAJOR == 0
        cv2.line(grid, (x * SCALE, 0), (x * SCALE, h * SCALE),
                 (255, 255, 255) if major else (200, 200, 200), 2 if major else 1, cv2.LINE_AA)
    for y in range(0, h + 1, STEP_MINOR):
        major = y % STEP_MAJOR == 0
        cv2.line(grid, (0, y * SCALE), (w * SCALE, y * SCALE),
                 (255, 255, 255) if major else (200, 200, 200), 2 if major else 1, cv2.LINE_AA)
    big = cv2.addWeighted(grid, 0.45, big, 0.55, 0)
    for x in range(0, w, STEP_MAJOR):
        _label(big, str(x), x * SCALE + 3, 14)
        _label(big, str(x), x * SCALE + 3, h * SCALE - 6)
    for y in range(STEP_MAJOR, h, STEP_MAJOR):
        _label(big, str(y), 3, y * SCALE - 4)
        _label(big, str(y), w * SCALE - 40, y * SCALE - 4)

    for (f, x, y) in acc:
        cv2.circle(big, (int(round(x * SCALE)), int(round(y * SCALE))), 6, (0, 0, 255), -1,
                   cv2.LINE_AA)
    gt = M.read_json(cdir / "ground_truth.json") if (cdir / "ground_truth.json").is_file() else {}
    if gt.get("x_px") is not None and gt.get("y_px") is not None:
        gx, gy = gt["x_px"] * SCALE, gt["y_px"] * SCALE
        cv2.drawMarker(big, (int(gx), int(gy)), (0, 200, 0), cv2.MARKER_CROSS, 34, 3, cv2.LINE_AA)
        _label(big, f"gt landing ({gt['x_px']:.0f},{gt['y_px']:.0f}) f{gt.get('frame')}",
               int(gx) + 16, int(gy) - 10, (0, 90, 0))
    _label(big, f"{clip_id}  frame {idx}  native {w}x{h}  |  red = accepted tailset, "
                f"green = GT landing  |  labels are native pixels",
           8, h * SCALE - 24)

    DEST.mkdir(parents=True, exist_ok=True)
    p = DEST / f"{clip_id}_f{idx:03d}_grid.png"
    cv2.imwrite(str(p), big)
    print(p)
    print(f"accepted points: {len(acc)}  frame {idx}  size {w}x{h}")
    return p


if __name__ == "__main__":
    build(*(sys.argv[1:2] or ["190321_camera0"]), *(sys.argv[2:3] or []))
