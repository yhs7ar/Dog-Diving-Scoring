"""Multi-pass annotated MP4 renderer for YOLO detections and poly_t_inliers deselection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .annotate import DEFAULT_FOURCC
from .scoring.arc_2d import _poly_t_inliers

# BGR colors
_YELLOW = (0, 235, 255)
_GREEN = (60, 220, 60)
_RED = (40, 40, 240)
_GOLD = (0, 215, 255)
_TRAJ_COLOR = (255, 200, 40)
_WHITE = (255, 255, 255)
_DARK_BG = (20, 20, 20)


def _pt_key(p: dict[str, Any]) -> tuple[int, float, float]:
    return (int(p["frame"]), round(float(p["x"]), 2), round(float(p["y"]), 2))


def _load_clip_frames(
    video_path: Path,
    start_frame: int | None,
    end_frame: int | None,
    points: Sequence[dict[str, Any]],
    buffer_frames: int = 12,
) -> tuple[list[np.ndarray], float, tuple[int, int], int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        det_frames = [int(p["frame"]) for p in points]
        s = start_frame if start_frame is not None else max(0, (min(det_frames) - buffer_frames) if det_frames else 0)
        e = end_frame if end_frame is not None else (
            min(total - 1, max(det_frames) + buffer_frames) if (det_frames and total > 0) else max(0, total - 1)
        )
        if e < s:
            e = s

        cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        frames: list[np.ndarray] = []
        for _ in range(s, e + 1):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if not frames:
            raise RuntimeError(f"No frames read from {video_path} in [{s}, {e}]")
        return frames, fps, (w, h), s, s + len(frames) - 1
    finally:
        cap.release()


def _draw_yellow_circle(img: np.ndarray, x: float, y: float) -> None:
    center = (int(round(x)), int(round(y)))
    cv2.circle(img, center, 4, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, center, 3, _YELLOW, -1, cv2.LINE_AA)


def _draw_green_circle(img: np.ndarray, x: float, y: float) -> None:
    center = (int(round(x)), int(round(y)))
    cv2.circle(img, center, 5, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, center, 4, _GREEN, -1, cv2.LINE_AA)


def _draw_red_x(img: np.ndarray, x: float, y: float, r: int = 6) -> None:
    cx, cy = int(round(x)), int(round(y))
    cv2.line(img, (cx - r, cy - r), (cx + r, cy + r), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.line(img, (cx - r, cy + r), (cx + r, cy - r), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.line(img, (cx - r, cy - r), (cx + r, cy + r), _RED, 2, cv2.LINE_AA)
    cv2.line(img, (cx - r, cy + r), (cx + r, cy - r), _RED, 2, cv2.LINE_AA)


def _draw_golden_ring(img: np.ndarray, x: float, y: float) -> None:
    center = (int(round(x)), int(round(y)))
    cv2.circle(img, center, 14, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.circle(img, center, 14, _GOLD, 1, cv2.LINE_AA)
    cv2.circle(img, center, 3, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, center, 2, _GOLD, -1, cv2.LINE_AA)


def _draw_trajectory(img: np.ndarray, curve: Sequence[Sequence[float]]) -> None:
    if len(curve) < 2:
        return
    pts = np.asarray([[int(round(p[0])), int(round(p[1]))] for p in curve], dtype=np.int32)
    cv2.polylines(img, [pts], False, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.polylines(img, [pts], False, _GOLD, 2, cv2.LINE_AA)


def _draw_rewind_badge(img: np.ndarray) -> None:
    cv2.rectangle(img, (16, 16), (170, 50), _DARK_BG, -1)
    cv2.putText(img, "REWIND <<", (26, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _WHITE, 2, cv2.LINE_AA)


def _fit_poly_t_curve(inliers: Sequence[dict[str, Any]], n_samples: int = 80) -> tuple[list[list[float]], list[float] | None]:
    if len(inliers) < 3:
        return [], None
    t = np.asarray([float(p["frame"]) for p in inliers], dtype=float)
    x = np.asarray([float(p["x"]) for p in inliers], dtype=float)
    y = np.asarray([float(p["y"]) for p in inliers], dtype=float)
    mx, cx = np.polyfit(t, x, 1)
    ay, by, cy = np.polyfit(t, y, 2)
    ts = np.linspace(float(t.min()), float(t.max()), n_samples)
    curve = [[float(mx * ti + cx), float(ay * ti * ti + by * ti + cy)] for ti in ts]
    return curve, curve[-1]


def render_deselection_video(
    video_path: str | Path,
    points: Sequence[dict[str, Any]],
    out_path: str | Path,
    *,
    inlier_points: Sequence[dict[str, Any]] | None = None,
    curve: Sequence[Sequence[float]] | None = None,
    entry_px: Sequence[float] | None = None,
    start_frame: int | None = None,
    end_frame: int | None = None,
    slow_repeat: int = 6,
    detection_hold: int = 6,
    rewind_step: int = 1,
    traj_anim_frames: int = 24,
    entry_hold_frames: int = 15,
    fourcc: str = DEFAULT_FOURCC,
) -> Path:
    """Render the 8-stage multi-pass YOLO detection & poly_t_inliers deselection MP4."""
    pts_sorted = sorted(points, key=lambda p: (int(p["frame"]), float(p.get("x", 0.0))))
    inliers = list(inlier_points) if inlier_points is not None else _poly_t_inliers(pts_sorted)
    inlier_keys = {_pt_key(p) for p in inliers}

    if curve is None:
        curve, inferred_entry = _fit_poly_t_curve(inliers)
        if entry_px is None:
            entry_px = inferred_entry
    elif entry_px is None and len(curve) > 0:
        entry_px = curve[-1]

    frames, fps, (w, h), s_frame, e_frame = _load_clip_frames(
        Path(video_path), start_frame, end_frame, inliers if inliers else pts_sorted
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"cv2.VideoWriter could not open {out} with fourcc={fourcc!r}")

    by_frame: dict[int, list[dict[str, Any]]] = {}
    for p in pts_sorted:
        by_frame.setdefault(int(p["frame"]), []).append(p)

    try:
        # 1. Raw jump (real time)
        for frame in frames:
            vw.write(frame)

        # 2. Rewind 1
        for idx in range(len(frames) - 1, -1, -max(1, rewind_step)):
            img = frames[idx].copy()
            _draw_rewind_badge(img)
            vw.write(img)

        # 3. Pass 2: Yellow circles pop in frame-by-frame
        shown_yellow: list[dict[str, Any]] = []
        for idx, frame in enumerate(frames):
            fnum = s_frame + idx
            if fnum in by_frame:
                shown_yellow.extend(by_frame[fnum])
            img = frame.copy()
            for p in shown_yellow:
                _draw_yellow_circle(img, float(p["x"]), float(p["y"]))
            reps = slow_repeat + (detection_hold if fnum in by_frame else 0)
            for _ in range(max(1, reps)):
                vw.write(img)

        # 4. Rewind 2 (keep yellow circles)
        for idx in range(len(frames) - 1, -1, -max(1, rewind_step)):
            img = frames[idx].copy()
            for p in shown_yellow:
                _draw_yellow_circle(img, float(p["x"]), float(p["y"]))
            _draw_rewind_badge(img)
            vw.write(img)

        # 5. Pass 3: Replace yellow circles with green circles (inliers) or red Xs (outliers)
        replaced_keys: set[tuple[int, float, float]] = set()
        for idx, frame in enumerate(frames):
            fnum = s_frame + idx
            if fnum in by_frame:
                for p in by_frame[fnum]:
                    replaced_keys.add(_pt_key(p))
            img = frame.copy()
            for p in shown_yellow:
                k = _pt_key(p)
                px, py = float(p["x"]), float(p["y"])
                if k in replaced_keys:
                    if k in inlier_keys:
                        _draw_green_circle(img, px, py)
                    else:
                        _draw_red_x(img, px, py)
                else:
                    _draw_yellow_circle(img, px, py)
            reps = slow_repeat + (detection_hold if fnum in by_frame else 0)
            for _ in range(max(1, reps)):
                vw.write(img)

        # 6. Rewind 3 (keep green circles, clear red Xs)
        for idx in range(len(frames) - 1, -1, -max(1, rewind_step)):
            img = frames[idx].copy()
            for p in inliers:
                _draw_green_circle(img, float(p["x"]), float(p["y"]))
            _draw_rewind_badge(img)
            vw.write(img)

        # 7. Pre-play: animate trajectory on start_frame, then pop in golden ring
        n_curve = len(curve)
        if n_curve >= 2:
            for step in range(1, max(2, traj_anim_frames) + 1):
                k_pts = max(2, int(round(n_curve * step / max(1, traj_anim_frames))))
                img = frames[0].copy()
                for p in inliers:
                    _draw_green_circle(img, float(p["x"]), float(p["y"]))
                _draw_trajectory(img, curve[:k_pts])
                vw.write(img)
        for _ in range(max(1, entry_hold_frames)):
            img = frames[0].copy()
            for p in inliers:
                _draw_green_circle(img, float(p["x"]), float(p["y"]))
            _draw_trajectory(img, curve)
            if entry_px is not None:
                _draw_golden_ring(img, float(entry_px[0]), float(entry_px[1]))
            vw.write(img)

        # 8. Final real-time playback with green circles, trajectory, and golden ring
        for frame in frames:
            img = frame.copy()
            for p in inliers:
                _draw_green_circle(img, float(p["x"]), float(p["y"]))
            _draw_trajectory(img, curve)
            if entry_px is not None:
                _draw_golden_ring(img, float(entry_px[0]), float(entry_px[1]))
            vw.write(img)
    finally:
        vw.release()
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render multi-pass YOLO detection & poly_t_inliers deselection MP4.")
    ap.add_argument("--video", required=True, help="Path to source video clip.")
    ap.add_argument("--points-json", required=True, help="JSON file with raw YOLO points (list[dict] or {'points': ...}).")
    ap.add_argument("--out", required=True, help="Output MP4 path.")
    ap.add_argument("--start-frame", type=int, default=None, help="Optional start frame.")
    ap.add_argument("--end-frame", type=int, default=None, help="Optional end frame.")
    ap.add_argument("--slow-repeat", type=int, default=6, help="Frame repeat count for slow-motion passes.")
    args = ap.parse_args(argv)

    data = json.loads(Path(args.points_json).read_text(encoding="utf-8"))
    points = data["points"] if isinstance(data, dict) and "points" in data else data
    curve = data.get("fit", {}).get("curve") if isinstance(data, dict) else None
    entry_px = data.get("entry_px") if isinstance(data, dict) else None

    out = render_deselection_video(
        args.video,
        points,
        args.out,
        curve=curve,
        entry_px=entry_px,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        slow_repeat=args.slow_repeat,
    )
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
