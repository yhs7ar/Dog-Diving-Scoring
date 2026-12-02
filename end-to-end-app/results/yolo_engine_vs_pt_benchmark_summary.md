# YOLO26s-Pose TensorRT `.engine` vs PyTorch `.pt` Benchmark Summary

**Date:** 2026-11-30  
**Models:**
- TensorRT Engine: `yolo26s-pose_dogs_inflated_clahe_720p.engine`
- PyTorch Weights: `yolo26s-pose_dogs_inflated_clahe_720p.pt`

---

## 1. Jetson: TensorRT `.engine` vs PyTorch `.pt` (100 of 146 clips completed)

- **Script:** `/home/dogdiving/Documents/Captstone-Repo/test-bench-11-7-right/archive/benchmark_yolo_engine_vs_pt.py`
- **Clips processed:** 100 clips (15,000 frames total; 150 frames/clip)
- **Overall Totals:**
  - **TensorRT `.engine`:** `864` detections (`805` frames with detections) — **18.05 ms/frame** average
  - **PyTorch `.pt`:** `776` detections (`669` frames with detections) — **63.38 ms/frame** average
  - **Difference:** `+88` detections (`+11.34%` overall for `.engine` vs `.pt`)
  - **Speedup:** **3.51x** faster with `.engine`

### Detection Parity
**No.** Although the aggregate detection count is within ~11% (`864` vs `776`), per-clip agreement is poor and diverges strongly in both directions:
- On many `left` clips, `.engine` reports `0` detections while `.pt` detects 4–14+ (e.g., `190401_left`: 0 vs 8; `190416_right`: 0 vs 15; `190540_left`: 0 vs 14; `193703_left`: 0 vs 12).
- On several `right` clips, `.engine` detects significantly more than `.pt` (e.g., `191230_right`: 41 vs 5; `193205_right`: 34 vs 3; `194148_right`: 41 vs 4; `194259_right`: 46 vs 1; `194523_right`: 57 vs 18).

---

## 2. Local Machine (CPU) vs Jetson (First 4 clips completed)

| Clip | Frames | Local `.pt` (CPU) Det (Frm) | Local `.pt` ms/frame | Jetson `.pt` ms/frame | Jetson `.engine` ms/frame |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `live_jump_19691231_190234_left.mp4` | 150 | 11 (10) | 936.24 | 63.68 | 19.93 |
| `live_jump_19691231_190234_right.mp4` | 150 | 27 (26) | 1276.06 | 64.71 | 17.55 |
| `live_jump_19691231_190239_left.mp4` | 150 | 0 (0) | 974.02 | — | — |
| `live_jump_19691231_190239_right.mp4` | 150 | 0 (0) | 957.62 | — | — |

- **Local `.pt` (CPU) average:** **1,035.99 ms/frame** (~0.97 FPS), with identical detection counts (`11` and `27`) to Jetson `.pt` on the overlapping `190234` clips.
- **Comparison:** Jetson `.pt` is **~16.3x faster** than local CPU `.pt`, and Jetson `.engine` is **~57.4x faster** than local CPU `.pt`.
