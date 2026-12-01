import csv
import glob
import os
import re
import time
import cv2
import numpy as np
from ultralytics import YOLO

CSV_PATH = "/home/dogdiving/Documents/Captstone-Repo/test-bench-11-7-right/paw_scores_w_videos.csv"
CLIPS_DIRS = [
    "/home/dogdiving/Documents/Captstone-Repo/end-to-end-app/data/clips",
    "/home/dogdiving/left_clips_11-7",
]
ENGINE_PATH = "/home/dogdiving/Documents/Captstone-Repo/end-to-end-app/models/yolo26s-pose_dogs_inflated_clahe_720p.engine"
PT_PATH = "/home/dogdiving/Documents/Captstone-Repo/end-to-end-app/models/yolo26s-pose_dogs_inflated_clahe_720p.pt"


def get_clip_paths(csv_path, clips_dirs):
    prefixes = []
    seen = set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for col in ("Video_Camera1", "Video_Camera0"):
                val = (row.get(col) or "").strip()
                if not val:
                    continue
                m = re.match(r"^(live_jump_\d+_\d+)", val)
                if m:
                    p = m.group(1)
                    if p not in seen:
                        seen.add(p)
                        prefixes.append(p)

    clips = []
    for p in prefixes:
        for d in clips_dirs:
            matches = sorted(glob.glob(os.path.join(d, f"{p}_*.mp4")))
            if matches:
                clips.extend(matches)
                break
    return clips


def benchmark_model(model, cap):
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frames = 0
    total_dets = 0
    frames_with_dets = 0
    total_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames += 1
        t0 = time.perf_counter()
        results = model(frame, verbose=False)
        total_time += time.perf_counter() - t0

        dets = sum(len(r.boxes) for r in results if r.boxes is not None)
        total_dets += dets
        if dets > 0:
            frames_with_dets += 1

    avg_ms = (total_time / frames * 1000.0) if frames > 0 else 0.0
    return frames, total_dets, frames_with_dets, avg_ms


def main():
    clips = get_clip_paths(CSV_PATH, CLIPS_DIRS)
    print(f"Found {len(clips)} .mp4 clips from CSV.")
    if not clips:
        return

    print("Loading models...")
    engine_model = YOLO(ENGINE_PATH, task="pose")
    pt_model = YOLO(PT_PATH, task="pose")

    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(3):
        engine_model(dummy, verbose=False)
        pt_model(dummy, verbose=False)

    header = (
        f"{'Clip':<38} | {'Frames':>6} | "
        f"{'Eng Det (Frm)':>14} | {'PT Det (Frm)':>14} | "
        f"{'Diff':>6} | {'Match %':>8} | "
        f"{'Eng ms':>7} | {'PT ms':>7}"
    )
    print("\n" + header)
    print("-" * len(header))

    tot_frames = 0
    tot_eng_det = 0
    tot_pt_det = 0
    tot_eng_frm = 0
    tot_pt_frm = 0
    tot_eng_ms_weighted = 0.0
    tot_pt_ms_weighted = 0.0

    for clip_path in clips:
        name = os.path.basename(clip_path)
        cap = cv2.VideoCapture(clip_path)
        if not cap.isOpened():
            print(f"{name:<38} | ERROR opening video")
            continue

        ef, ed, efd, ems = benchmark_model(engine_model, cap)
        pf, pd, pfd, pms = benchmark_model(pt_model, cap)
        cap.release()

        frames = max(ef, pf)
        diff = ed - pd
        if pd > 0:
            match_pct = (1.0 - abs(diff) / pd) * 100.0
        elif ed == 0:
            match_pct = 100.0
        else:
            match_pct = 0.0

        print(
            f"{name:<38} | {frames:>6} | "
            f"{ed:>6} ({efd:>5}) | {pd:>6} ({pfd:>5}) | "
            f"{diff:>+6} | {match_pct:>7.2f}% | "
            f"{ems:>7.2f} | {pms:>7.2f}"
        )

        tot_frames += frames
        tot_eng_det += ed
        tot_pt_det += pd
        tot_eng_frm += efd
        tot_pt_frm += pfd
        tot_eng_ms_weighted += ems * frames
        tot_pt_ms_weighted += pms * frames

    print("-" * len(header))
    tot_diff = tot_eng_det - tot_pt_det
    tot_match = (1.0 - abs(tot_diff) / tot_pt_det) * 100.0 if tot_pt_det > 0 else 100.0
    avg_eng_ms = tot_eng_ms_weighted / tot_frames if tot_frames > 0 else 0.0
    avg_pt_ms = tot_pt_ms_weighted / tot_frames if tot_frames > 0 else 0.0
    speedup = avg_pt_ms / avg_eng_ms if avg_eng_ms > 0 else 0.0

    print("\n=== OVERALL SUMMARY ===")
    print(f"Clips processed       : {len(clips)}")
    print(f"Total frames          : {tot_frames}")
    print(f"Engine detections     : {tot_eng_det} (frames with dets: {tot_eng_frm})")
    print(f"PyTorch detections    : {tot_pt_det} (frames with dets: {tot_pt_frm})")
    print(f"Detection difference  : {tot_diff:+d} ({tot_match:.2f}% match)")
    print(f"Avg inference (Engine): {avg_eng_ms:.2f} ms/frame")
    print(f"Avg inference (PyTorch): {avg_pt_ms:.2f} ms/frame")
    print(f"Speedup               : {speedup:.2f}x")
    on_par = abs(tot_diff) <= max(5, int(0.02 * tot_pt_det))
    print(f"On par (>=98% match)  : {on_par}")


if __name__ == "__main__":
    main()
