# Final Prototype Functionality & Test Results

## 1. Final Prototype Functionality

The final prototype is an automated dock-diving scoring system running on an **NVIDIA Jetson Orin Nano** connected to two **Stereolabs ZED X** stereo cameras. One camera (`camera0`) is positioned near the dock, and the second (`camera1`) is positioned further down the pool. Together, they run the `end-to-end-app` pipeline from video capture through score logging.

When a jump begins, the system records synchronized stereo video from both cameras in lossless ZED **SVO2** format while simultaneously generating compressed **MP4** copies for slow-motion replay. Before scoring an event, an automated waterline detector estimates the near and far waterlines from surface noise to initialize a flat 3D water-surface plane ($X = 0$ at the dock edge). The operator refines anchor points along the pool edges in the GUI, and that calibrated plane is reused for every jump in the event (supporting both 40 ft and 50 ft pools).

For each recorded clip, a TensorRT-optimized YOLO keypoint model (`yolo_trt`) detects the dog in mid-air and localizes the tailset keypoint frame by frame. A BiGRU deselection model (`bigru_v5.pt`) then filters out pre-takeoff frames, post-splash frames, and stationary false positives. The remaining 3D inlier points are fit to a polynomial trajectory (`poly_t_inliers`) and intersected with the calibrated water-surface plane to compute the jump distance in inches and an associated uncertainty estimate. A two-view policy (`prefer_cam0`) uses `camera0` whenever it produces a valid trajectory and falls back to `camera1` if `camera0` fails. Finally, the operator interface displays the calculated distance, uncertainty estimate, and slow-motion MP4 replay for review, provides CRUD management for competing dogs, and logs accepted scores (dog ID, distance, timestamp, uncertainty, video file, and camera) to a local CSV spreadsheet.

---

## 2. Test Results

All quantitative accuracy metrics below are evaluated on the **41-jump / 82-clip reference cohort** (`Include_In_Final_Analysis == 1` in `paw_scores_w_videos.csv`). Throughput and end-to-end latency benchmarks come from the 105-clip `e2e_fresh_report.json` run. Test 4 (Local Video Archival, Compression, and Spreadsheet Logging) is excluded from this quantitative summary, though the SVO2/MP4 archival and CSV logging pipeline operated during live demonstrations.

### Water-Surface Calibration
Standalone calibration accuracy against known physical reference distances was not measured directly. Instead, calibration consistency was assessed indirectly via the cross-camera plane discrepancy (`|Camera1_GT_in - Camera0_GT_in|`) across the 41 jumps and leave-one-out cross-validation (`Calibration_LOO_CV`) across the 82-clip cohort (`78/82` valid).

Across the 41 jumps, the cross-camera plane discrepancy had an MAE of **8.318"**, RMSE of **10.889"**, bias of **-2.863"**, and median error of **6.725"** (`11/41` within 3", `18/41` within 6"). In `Calibration_LOO_CV` (`n = 78`), raw predictions had an MAE of **15.417"** (bias `+8.145"`). Applying `offset` LOO-CV eliminated the bias (`-0.0"`, MAE `11.123"`), and `affine` LOO-CV lowered the MAE to **10.833"** (bias `-0.019"`). Because standalone reference-distance testing was not performed and a large systematic offset remains between `camera0` and `camera1` planes, this test is a **partial fail**.

### Dog Tailset Localization and Model Inference
On the Jetson Orin Nano across 105 clips, `yolo_trt` ran at **13.38 FPS** (`11,208.91 ms/clip`), compared to **1,454.14 FPS** (`103.15 ms/clip`) for `yolo_pt`. In keypoint localization on ground-truth annotated jump frames, `yolo_trt` achieved **99.23%** top-1 recall within 15 px (`1,028 / 1,036` ground-truth frames, vs. `1,035 / 1,036` for `yolo_pt`). In an earlier 3,594-frame detection audit, the model achieved a mean pixel distance of `13.906 px` and median of `1.476 px` (`61.24%` within 2 px, `84.00%` within 5 px).

### Turnaround Latency and Real-Time Slow-Motion Playback
Across the 105-clip benchmark, end-to-end inference-to-score latency averaged **11.233 s** for `TRT+TRT` (`p50 = 11.127 s`, `p95 = 11.315 s`), **0.129 s** for `PT+TRT` (`p50 = 0.115 s`, `p95 = 0.215 s`), and **0.177 s** for `PT+PT` (`p50 = 0.162 s`, `p95 = 0.265 s`). The inference pipeline **passed** both the **60 s** Test Plan threshold and the **20 s** operational objective.

### Live Canine Evaluation Against Human-Judged Ground Truth
Evaluated on the **41-jump / 82-clip** cohort against `Judge_Score_in`:
- `Camera0_Auto_PT_vs_Judge` (`39/41` valid): MAE **16.314"**, RMSE **19.710"**, Bias **-15.193"**, Median **11.790"** (`2/39` within 3", `5/39` within 6").
- `Camera1_Auto_PT_vs_Judge` (`36/41` valid): MAE **19.372"**, RMSE **22.648"**, Bias **+3.290"**, Median **18.916"** (`3/36` within 3", `5/36` within 6").
- `Prefer_Cam0_Auto_PT_vs_Judge` (`41/41` valid): MAE **16.763"**, RMSE **20.054"**, Bias **-13.207"**, Median **12.012"** (`2/41` within 3", `5/41` within 6").

The system **failed** both the **$\pm 3.0"$** primary objective and the **$\le 6.0"$** proof-of-concept threshold. Additionally, **90% confidence-interval calibration** was not computed or verified.

---

## 3. Proposal Success Criteria Assessment (`tab:mvp-objectives`)

| Requirement Category | Objective | Status | Assessment |
| :--- | :--- | :---: | :--- |
| **Functional** | Measure jump distance within **$\pm 3"$** of manual measurement | **Not Met** | `Prefer_Cam0` MAE is **16.763"** on the 41-jump cohort (exceeds both 3" target and 6" PoC threshold). |
| **Functional** | Report accuracy/uncertainty estimate alongside each jump | **Partial** | System outputs trajectory/depth uncertainty, but **90% CI calibration** was not validated. |
| **Functional** | Generate slow-motion replay clip for judge review | **Met** | MP4 slow-motion replay is generated and playable in the GUI. |
| **Functional** | Automatically upload/log each score to a spreadsheet | **Met** | Accepted scores are logged to CSV with dog ID, distance, timestamp, and video metadata. |
| **Functional** | Store each jump's video alongside associated data | **Met** | Lossless SVO2 and MP4 clips are stored locally with jump metadata. |
| **Operational** | Calibrate and operate on both 40 ft and 50 ft pools | **Met** | Plane calibration supports both pool lengths, though cross-camera plane offset (`8.318"` MAE) remains. |
| **Operational** | Score and display replay within **20 s** (60 s in Test Plan) | **Met** | `TRT+TRT` inference completes in **11.233 s** mean. |
| **Operational** | Operable GUI with CRUD for dogs and score/replay review | **Met** | GUI supports dog management, scoring review, and replay. |
| **Technical** | Run YOLO + distance calculation on Jetson Orin Nano (2–4 ZED X) | **Met** | Runs on Jetson Orin Nano with 2 ZED X cameras (`yolo_trt` at **13.38 FPS**). |
| **Technical** | Store compressed video (MP4) locally on Jetson storage | **Met** | MP4 copies are saved locally alongside SVO2 recordings. |
