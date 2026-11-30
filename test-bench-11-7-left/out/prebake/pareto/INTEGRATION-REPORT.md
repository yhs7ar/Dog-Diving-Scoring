# Pareto Pipeline Integration Report (`S1`–`S7`)

**Status:** All autonomous vertical slices (`S1_defaults`–`S6_e2e_gate`), jump-grouped 5-fold CV fine-tuning (`TUNE_LOOP`), and polish/documentation (`S7_polish_docs`) are **DONE**.

This report summarizes the integration of the automated, fail-closed, two-view-capable DockDogs scoring pipeline (`configs/pipeline_v2.json`) built on the empirical findings in `out/prebake/pareto/` across the **83-clip / 45-jump** benchmark corpus (`38` paired double-camera jumps, `7` single-camera jumps).

---

## 1. Executive Summary & Before/After Benchmark

| Stage / Policy | `ok / total` | `\|d - gt\|` mean / med (in) | `<= 6 in` GT | `\|d - judge\|` mean / med (in) | Key Automation / Reliability Impact |
|---|---:|---:|---:|---:|---|
| Baseline `M1` (`traj_1_2`, `last_n`, 6-window) | 378 / 498 | 15.421 / 9.879 | 125 / 378 | 19.991 / 17.690 | 6-way sweep; mixes saturated windows + cameras |
| Baseline single-window (`last_n`, `n="all"`) | 72 / 83 | 16.030 / 10.136 | 23 / 72 | 18.797 / 15.703 | Admits pre-launch outlier (`195818_camera0`: `81.48 in`) |
| **S1** (`I5+I4`: `flight_run_drop`, `n=20`) | **74 / 83** | **14.143 / 9.692** | **25 / 74** | **17.680 / 12.609** | Deterministic default; `0` deaths, `0` lost `<= 5 in` |
| **S2** (`I9`: post-fit fail-closed routing) | 74 / 83 | 14.143 / 9.692 | 25 / 74 | 17.680 / 12.609 | `4/4` zero-score & `9/9` fails routed (`0` `no_crossing`) |
| **S3** (`I7`: `prefer_cam0` two-view handoff) | **42 / 45** | **8.898 / 5.337** (`gt0_ref`) | **23 / 42** | **16.302 / 10.594** | `+2` jumps vs `cam0`-only; `9.095` `gt_own`; `3` fail-closed |
| **S3 opt-in** (`I1`: `X_0(Y) = X_1(Y)` on `both_ok`) | 32 / 32 | **6.774 / 6.14** (`gt0_ref`) | 15 / 32 | 17.47 (`12.54` w/ `I10` LOO) | `0.517 ft` med `Y` err; cuts `cam1` `19.656 -> 6.774 in` |
| **S4 opt-in** (`I10`: per-camera output trim) | 42 / 45 | — | — | **11.020** (`scale`) / **12.192** (`affine`) | `min_jumps=15` guard prevents small-session overfitting |
| **S5** (`I15b` flag + `I13` `model_sha`) | 83 / 83 | — | — | — | `80.0%` (`140/175`) deselections in `9.49%` slots; `83/83` SHA |

### Hard Invariants Verified
- **Backward compatibility (`0.0 in` diff):** Running `traj_1_2` with explicit `selection="last_n"` across `(4, 6, 8, 12, 20, "all")` reproduces `out/prebake/ab/e5_ctl.csv` with **`max_abs_diff = 0.0 in`** across all **378/498 `ok`** cells and `0` status mismatches (`test_legacy_last_n_control_invariance`).
- **Read-only corpus integrity:** `analyzed-clips/`, `planes/`, `out/prebake/copies/`, and `out/live_jump_*/` are never modified by any integration code or test.

---

## 2. Implemented Vertical Slices (`S1`–`S6`)

1. **`S1_defaults` (`I5` + `I4`)**
   - `src/test_bench/scoring/arc_2d.py`: Exposed `DEFAULT_SELECTION = "flight_run_drop"` and `DEFAULT_N_POINTS = 20`. Explicit `"last_n"` and `"all"` configs remain untouched (`0.0 in` parity).
   - `src/test_bench/suite.py`: Added `default_config(method="traj_1_2")` returning `{"method": method, "selection": "flight_run_drop", "n_points": 20}`.
   - `src/app_gui.py`: Updated `RunSuitePane` defaults to check `DEFAULT_N_POINTS` (`20`) and include `"flight_run_drop"` in `sel_group`.
2. **`S2_fail_closed` (`I9`)**
   - `src/test_bench/scoring/contract.py`: Added `FAILURE_KEYS = ("code", "reason", "action")`, `failure_info(...)`, optional `"failure"` field in `new_result(...)`, and `_validate_failure(...)` checks in `validate(...)`.
   - `src/test_bench/scoring/traj_1_2.py`: Added `classify_postfit_failure(...)` invoked strictly post-fit (`status != "ok"`):
     - `n_selected < 6` -> `few_points` (`thin_chain`), `4/9` `frd20` fails
     - `max_gap >= 5` or `empty > n_selected` -> `few_points` (`fragmented_chain`), `2/9` `frd20` fails
     - `raw_a < 0` (`n >= 6`) -> `no_fit` (`concave_up_short_arc`), `3/9` `frd20` fails
     - Zero regressions on valid sparse `ok` clips (e.g., `n=5` valid dives remain `ok`).
3. **`S3_two_view` (`I7` + `I1`)**
   - `src/test_bench/scoring/two_view.py`: Implemented `select_jump_view(...)` (`DEFAULT_POLICY = "prefer_cam0"`; rejects `naive_avg`, `min_rms`, `min_dof_rms`, `max_x_span`, `prefer_cam1`) and `triangulate_landing_y(...)` (sync-free bisection of `X_0(Y) = X_1(Y)` across `y_bounds=(-5.0, 26.0)`).
   - `src/test_bench/suite.py`: Added `summarize_jumps(...)` grouping clip rows by `jump_id = clip_id.rsplit("_", 1)[0]`.
4. **`S4_output_cal` (`I10`)**
   - `src/test_bench/scoring/calibrate_output.py`: Implemented opt-in `fit_camera_calibration(...)` (`scale`, `offset`, `affine` against `judge_in` or `gt_in`, downgrading `affine` when `n_jumps < min_jumps=15`) and non-mutating `apply_camera_calibration(...)` recording `fit["output_calibration"]`.
5. **`S5_provenance_flag` (`I15b` + `I13`)**
   - `src/test_bench/deselection/features.py`: Added `compute_single_view_flags(cam0_records, cam1_records)` (flag-only via `xor(tailset_0, tailset_1)`; never modifies `accepted` or `deselected`).
   - `src/test_bench/ingest.py` & `src/cli_run.py`: Added `resolve_model_sha(...)` / `populate_detections_provenance(...)` resolving `model_sha` across `83/83` suite clips and `116/116` `analyzed-clips/*` dirs (`bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4`).
   - `src/test_bench/metrics.py` & `src/test_bench/suite.py`: Added `score_vs_judge_error_in`, `summarize_errors`, and `summarize_suite` emitting dual `vs_gt` and `vs_judge` reports labeled `M1`, `M2`, and `jump`.
6. **`S6_e2e_gate`**
   - `configs/pipeline_v2.json` and `src/tests/test_pareto_pipeline_integration.py`: Read-only 83-clip / 45-jump regression & Pareto gate suite plus CLI `run-suite` dry-run verification.

---

## 3. Phase 2 Fine-Tuning Loop (`TUNE_LOOP`, `tuning_exhausted: true`)

Two hypothesis-driven rounds ran under jump-grouped 5-fold CV on the 83-clip / 45-jump suite:

| Round | Axis & Hypothesis | CV Result | Gate Verdict |
|---|---|---|---|
| `R1_axis1_flight_run_drop_cv` | Sweep `n_points` (`14..30`), `min_run_points` (`2..8`), `max_frame_gap` (`3..15`) | Baseline `14.1426 in` (`25` `<=6 in`, `22` `<=5 in`); best neighbors (`n=19`: `14.2333 in`, `gap=12`: `14.3368 in`) both lose `1` `<=5 in` clip | **KILLED** (`n_points=20`, `max_frame_gap=10`, `min_points=3` is a strict local CV Pareto optimum) |
| `R2_axis2_i1_triangulation_conditioning_cv` | Gate `I1` triangulation via `y_bounds`, `\|dX_1/dY - dX_0/dY\|`, `max_rms1` vs `prefer_cam0` | `prefer_cam0`: `6.9323 in` (`32` `both_ok`) / `8.8983 in` (`42` `ok`); unconditioned `I1` loses `11` `<=5 in`; best CV gate (`[0,12], 9.0, 3.0`) yields `6.9538 in` and loses `2` `<=5 in` jumps | **KILLED** (`prefer_cam0` remains strict default; 2 consecutive `KILLED` -> `tuning_exhausted=true`) |

All `last_n` control cells remained invariant (`legacy_last_n_max_diff_in = 0.0`).

---

## 4. CLI, Config & Programmatic Usage

### Headless CLI (`src/cli_run.py`)
```powershell
..\test-bench\.venv\Scripts\python.exe src\cli_run.py run-suite --config configs\pipeline_v2.json
```
Writes a timestamped results JSON under `analyzed-clips/results/` with `provenance[clip_id]["model_sha"]` populated and dual `M1`, `M2`, and `jump` (`vs_gt`, `vs_judge`) summary tables.

### Python API
```python
from test_bench import suite
from test_bench.deselection import features
from test_bench.scoring import calibrate_output, two_view

cfg = suite.default_config("traj_1_2")  # {"method": "traj_1_2", "selection": "flight_run_drop", "n_points": 20}
results = suite.run_suite(clips, [cfg])

# Opt-in I1 landing-Y triangulation:
jump_score = two_view.select_jump_view(
    cam0_res, cam1_res, policy="prefer_cam0_or_i1_cam1", plane0=plane0, plane1=plane1, triangulate_y=True
)

# Opt-in I10 per-camera output calibration (downgrades affine -> scale when < 15 jumps):
cal_doc = calibrate_output.fit_camera_calibration(records, mode="scale", target="judge_in", min_jumps=15)
cal_score = calibrate_output.apply_camera_calibration(score_res, "camera0", cal_doc)

# I15b single-view review flags (flag-only, never mutates accepted/deselected):
sv = features.compute_single_view_flags(cam0_records, cam1_records)
```

### GUI Defaults (`src/app_gui.py`)
- `RunSuitePane` initializes with `n_points = 20` (`DEFAULT_N_POINTS`) checked and `flight_run_drop` (`DEFAULT_SELECTION`) included in `sel_group`.

---

## 5. Deferred Items (Colab GPU & Human Input)

All non-GPU, non-human Pareto items are integrated and verified. The following remain explicitly deferred per `out/prebake/pareto/COLAB-REDETECT.md` and `out/prebake/pareto/STATE.json`:

1. **`X5 / I15(c)` — ByteTrack tracker identity (Colab GPU):** Cached `out/live_jump_*/tracks.json` (`116/116`) ran `predict_v1` (`0/116` `tracking_available`, `0/17,400` non-null `track_id`). Run `detect_clip_tracked` on the 5 worst manual-deselection clips (`192101_c0`, `192503_c0`, `190832_c0`, `192056_c1`, `194647_c1`) into `out/track_v1/`.
2. **`I15(d)` — Multi-candidate per frame (`max_det=2`, Colab GPU):** Requires candidate schema B1, `CACHE_VERSION` bump `4 -> 5`, and GPU re-detect on the 28 affected clips (`out/cand2/`).
3. **`I12` — Pool/camera calibration & splash-frame refinement (Frames / Human):** `X1` showed `+17.27..+17.36 in` `camera1` bias comes from `Y=10.5` centerline parallax, while visual splash timing and ZED depth (`~0.8-1.0 m`) require video/SVO frames.
4. **`I3` (multi-click GT) & `I8` (human review UX):** Single-click `|gt0 - gt1|` median is `6.76 in` (`mean 8.02 in`) and `gt_in - judge_in = -13.23 in`; multi-click GT re-baselining requires operator input.

---

## 6. Verification

- Full suite: `..\test-bench\.venv\Scripts\python.exe -m pytest src/tests/ -q`
- Read-only gate: `analyzed-clips/`, `planes/`, `out/prebake/copies/`, and `out/live_jump_*/` remain untouched (`0` modifications).
