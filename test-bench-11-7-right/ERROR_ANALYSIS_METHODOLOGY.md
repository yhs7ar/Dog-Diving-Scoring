# Error Analysis Methodology (41-Jump / 82-Clip Reference Cohort)

This document details the exact workflow used to compute, aggregate, and report the error analysis metrics for the **41-jump / 82-clip** reference cohort so that new scores can be pulled and reproduced as needed.

---

## 1. File Locations (Local vs. Jetson-Only)

### Local Machine (`Windows`)
- **Cohort & Per-Clip Master CSV:** `C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7-right\paw_scores_w_videos.csv`
  - Filter: `Include_In_Final_Analysis == 1` (41 jumps, 82 clips via `Video_Camera0` and `Video_Camera1` stripping `live_jump_19691231_` and `.mp4`).
- **Aggregated Summary CSV:** `C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7-right\error_summary.csv`
- **Error Attribution Script:** `C:\Users\harri\agent-workspace\error_attribution.py`
- **Extracted Outputs:**
  - `C:\Users\harri\agent-workspace\cohort_82_ids.json`
  - `C:\Users\harri\agent-workspace\error_attribution_report.json`
  - `C:\Users\harri\agent-workspace\per_clip_82.json`
- **Final Report Plots & HTMLs:**
  - `G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Final Report\error\generate_plots.py`
  - `G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Final Report\error\error_attribution_breakdown.html`
  - `G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Final Report\error\final_report_tables.html`
- **Local Python Environment:** `C:\Users\harri\dd-venv\Scripts\python.exe`

### Jetson Orin Nano (`dogdiving@172.25.131.177`, Read-Only Repo/Config)
- **Jetson Repo Root:** `/home/dogdiving/Documents/Captstone-Repo/test-bench-11-7-right/`
  - `analyzed-clips/<clip_id>/` (`manifest.json`, `ground_truth.json`, `detections.json`)
  - `data/clips_pytorch/<clip_id>/detections_v4.json` (**Jetson-only** PyTorch detections)
  - `planes/camera0_2026-11-20_01-44-19.pool.json` & `planes/camera1_2026-11-20_01-48-37.pool.json` (**Jetson-only** active pool calibration planes)
  - `scripts/v5_full_audit.py`
- **Jetson End-to-End Models:** `/home/dogdiving/Dog-Diving-Scoring/end-to-end-app/models/bigru_v5.pt` (**Jetson-only**)
- **Jetson Python Environment:** `/home/dogdiving/Documents/Captstone-Repo/.venv_jetson/bin/python3`

> **SSH Rule:** Always run `export HISTFILE=/dev/null` as the first command in any SSH session and write temporary outputs to `/tmp` only.

---

## 2. Step-by-Step Reproduction Workflow

### Step 1: Extract the 82 Clip IDs Locally
Read `paw_scores_w_videos.csv`, filter `Include_In_Final_Analysis == 1`, and strip `live_jump_19691231_` and `.mp4` from `Video_Camera0` and `Video_Camera1` into `cohort_82_ids.json`, then `scp` to `/tmp/cohort_82_ids.json` on the Jetson.

### Step 2: Run Live `PT+PT` & `SemiOracle_PT` Inference on Jetson
On the Jetson (`/tmp/run_82_pt_inference.py` using `.venv_jetson/bin/python3`):
1. Load `clf_pt, pt_thresh = v5_full_audit.load_deselector(BIGRU_V5_PT, has_zed_sdk=False)`.
2. For each of the 82 clip IDs:
   - Copy `manifest.json` and `ground_truth.json` from `analyzed-clips/<cid>/` into `/tmp/clips_82_pt/<cid>/`.
   - Run `v5_full_audit.auto_records(cid, man, PT_DIR, clf_pt, 0.75, True)` and write to `/tmp/clips_82_pt/<cid>/detections.json`.
   - Symlink `/tmp/clips_82_pt/planes` -> `~/Documents/Captstone-Repo/test-bench-11-7-right/planes`.

### Step 3: Run `error_attribution.py` & Export Per-Clip Scores
1. Copy `error_attribution.py` to `/tmp/error_attribution.py` on the Jetson.
2. Override `ea.find_clips_dir = lambda: Path('/tmp/clips_82_pt')` and run `ea.main()` to produce `/tmp/error_attribution_report.json`.
3. Run `ea.score_clips(clips, suite.default_config('traj_1_2'), use_gt_accepted=True)` (`SemiOracle_PT`) and `use_gt_accepted=False` (`Auto_PT_PT`) to export `/tmp/per_clip_82.json`.
4. `scp` both JSONs back to `C:\Users\harri\agent-workspace\`.

### Step 4: Update Master CSVs, Plots, and Report HTMLs
1. Merge `per_clip_82.json` into `paw_scores_w_videos.csv` (`Camera0_SemiOracle_PT_in`, `Camera0_SemiOracle_PT_Err_in`, `Camera0_Auto_PT_in`, `Camera0_Auto_PT_Err_in`, `Camera0_Fail_Reason`, and `Camera1_*` equivalents).
2. Generate `error_summary.csv` from `error_attribution_report.json` (plus `camera0_all41` and `camera1_all41` rows).
3. Update data arrays in `generate_plots.py` and run `C:\Users\harri\dd-venv\Scripts\python.exe generate_plots.py`.
4. Surgically update tables/metrics in `error_attribution_breakdown.html` and `final_report_tables.html`.

---

## 3. Reference Metrics Summary (41 Jumps / 82 Clips)
- **`camera0` (`39/41` valid):** MAE **8.539"**, RMSE **11.785"**, Bias **-4.906"**, Median **5.352"**, Bias² Share **17.3%**
- **`camera1` (`39/41` valid):** MAE **22.296"**, RMSE **27.504"**, Bias **+21.195"**, Median **18.369"**, Bias² Share **59.4%**
- **`prefer_cam0` (`41/41` jumps):** MAE **8.828"**
- **20 ft Whole-Foot Crossover (`SemiOracle_PT`):**
  - `< 20 ft`: `camera0` **5.192"** vs. `camera1` **24.905"**
  - `>= 20 ft`: `camera1` **13.600"** vs. `camera0` **19.695"**
