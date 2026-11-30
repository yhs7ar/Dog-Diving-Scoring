#!/usr/bin/env python3
"""Standalone script to export a YOLO .pt model to a TensorRT .engine file."""

import argparse
import sys
import threading
import time
from pathlib import Path


def progress_bar_worker(stop_event: threading.Event, start_time: float) -> None:
    """Display an animated progress bar with elapsed time while export runs."""
    bar_width = 30
    pos = 0
    direction = 1
    while not stop_event.is_set():
        elapsed = time.time() - start_time
        bar = ["-"] * bar_width
        bar[pos] = "#"
        if pos + 1 < bar_width:
            bar[pos + 1] = "#"
        bar_str = "".join(bar)
        sys.stdout.write(
            f"\r[EXPORTING] [{bar_str}] Elapsed: {elapsed:6.1f}s"
        )
        sys.stdout.flush()
        pos += direction
        if pos >= bar_width - 2 or pos <= 0:
            direction *= -1
        stop_event.wait(0.2)
    elapsed = time.time() - start_time
    sys.stdout.write(
        f"\r[EXPORTING] [{'#' * bar_width}] Done in {elapsed:6.1f}s\n"
    )
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="Export .pt to TensorRT .engine")
    parser.add_argument(
        "--model",
        type=str,
        default="/home/dogdiving/Documents/Captstone-Repo/end-to-end-app/models/yolo26s-pose_dogs_inflated_clahe_720p.pt",
        help="Path to the .pt weights file",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Use FP32 instead of FP16 (half=False)",
    )
    args = parser.parse_args()

    pt_path = Path(args.model)
    print(f"[1/4] Checking model path: {pt_path}", flush=True)
    if not pt_path.is_file():
        print(f"[ERROR] Model file not found: {pt_path}", flush=True)
        return 1
    print(
        f"[1/4] Found {pt_path.name} ({pt_path.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )

    print("[2/4] Importing ultralytics and loading YOLO model...", flush=True)
    from ultralytics import YOLO

    model = YOLO(str(pt_path))
    print("[2/4] Model loaded successfully.", flush=True)

    use_half = not args.fp32
    print(
        f"[3/4] Starting TensorRT .engine export (imgsz={args.imgsz}, half={use_half}, device=0)...",
        flush=True,
    )
    print(
        "[3/4] Note: TensorRT engine compilation on Jetson can take several minutes.",
        flush=True,
    )

    stop_event = threading.Event()
    start_time = time.time()
    t = threading.Thread(
        target=progress_bar_worker, args=(stop_event, start_time), daemon=True
    )
    t.start()

    try:
        exported_path = model.export(
            format="engine",
            imgsz=args.imgsz,
            half=use_half,
            device=0,
        )
    finally:
        stop_event.set()
        t.join(timeout=2.0)

    print(f"[3/4] Export returned: {exported_path}", flush=True)

    engine_path = Path(str(exported_path))
    print(f"[4/4] Verifying exported .engine file: {engine_path}", flush=True)
    if not engine_path.is_file():
        print(f"[ERROR] Expected .engine file not found at {engine_path}", flush=True)
        return 1

    print(
        f"[4/4] Verified {engine_path.name} ({engine_path.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )
    print("[SUCCESS] TensorRT .engine generation complete!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
