"""Run TensorRT (.engine) inference on all clips in test-bench-11-7-right/analyzed-clips/.

Saves resulting detections to test-bench-11-7-right/data/clips_tensorrt/<clip_id>/detections_v4.json
using the exact same detection parameters as end-to-end-app/configs/pipeline_v4.json:
  imgsz=1280, conf=0.01, kp_conf=0.15, max_det=3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
E2E_SRC = ROOT.parent / "end-to-end-app" / "src"
if str(E2E_SRC) not in sys.path:
    sys.path.insert(0, str(E2E_SRC))

from dog_diving import detect as detect_mod  # noqa: E402

DEFAULT_ENGINE = Path("/home/dogdiving/Documents/Captstone-Repo/end-to-end-app/models/yolo26s-pose_dogs_inflated_clahe_720p.engine")
DEFAULT_CLIPS_DIR = ROOT / "analyzed-clips"
DEFAULT_OUT_DIR = ROOT / "data" / "clips_tensorrt"
FALLBACK_VIDEO_DIR = Path("/home/dogdiving/Documents/Captstone-Repo/end-to-end-app/data/clips")


def resolve_video_path(man: dict) -> Path | None:
    src = man.get("source", {})
    orig = src.get("original_path")
    if orig:
        p = Path(orig)
        if p.is_file():
            return p
    fname = src.get("filename")
    if fname:
        p = FALLBACK_VIDEO_DIR / fname
        if p.is_file():
            return p
        # Handle _camera0/_camera1 -> _right/_left naming on Jetson
        alt = fname.replace("_camera0.mp4", "_right.mp4").replace("_camera1.mp4", "_left.mp4")
        p_alt = FALLBACK_VIDEO_DIR / alt
        if p_alt.is_file():
            return p_alt
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TensorRT inference on test-bench-11-7-right clips.")
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.engine.is_file():
        print(f"ERROR: Engine file not found: {args.engine}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clip_dirs = sorted(p for p in args.clips_dir.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
    print(f"Found {len(clip_dirs)} clips in {args.clips_dir}")
    print(f"Using TensorRT engine: {args.engine}")

    cfg = detect_mod.DetectConfig(
        model_path=args.engine,
        imgsz=1280,
        conf=0.01,
        kp_conf=0.15,
        max_det=3,
    )

    t0 = time.time()
    ok_count = 0
    skip_count = 0
    err_count = 0

    for idx, cdir in enumerate(clip_dirs, 1):
        cid = cdir.name
        out_cdir = args.out_dir / cid
        out_det = out_cdir / "detections_v4.json"
        if out_det.is_file() and not args.overwrite:
            skip_count += 1
            continue

        man = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        vpath = resolve_video_path(man)
        if vpath is None:
            print(f"[{idx}/{len(clip_dirs)}] {cid}: MISSING video", file=sys.stderr)
            err_count += 1
            continue

        t_clip = time.time()
        try:
            det = detect_mod.detect_clip(vpath, cfg)
            out_cdir.mkdir(parents=True, exist_ok=True)
            out_det.write_text(json.dumps(det.records, indent=2), encoding="utf-8")
            ok_count += 1
            dt = time.time() - t_clip
            print(f"[{idx}/{len(clip_dirs)}] {cid}: {det.n_detections} dets, {det.n_accepted} acc ({dt:.2f}s)")
        except Exception as exc:
            print(f"[{idx}/{len(clip_dirs)}] {cid}: ERROR {exc}", file=sys.stderr)
            err_count += 1

    total_dt = time.time() - t0
    print(json.dumps({
        "ok": ok_count,
        "skipped": skip_count,
        "errors": err_count,
        "elapsed_s": round(total_dt, 2),
        "out_dir": str(args.out_dir),
    }))
    return 0 if err_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
