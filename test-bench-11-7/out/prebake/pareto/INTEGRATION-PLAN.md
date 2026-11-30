# Integration & Automated Testing Plan — Automated, Lower-Error Scoring Pipeline

## Goal & Measured Target

Replace manual-click-heavy defaults (`last_n`, `n_points="all"` / 6-window sweep, manual `Y=10.5` single-view selection, silent `no_crossing` failures, missing `model_sha`) with an automated, fail-closed, two-view-capable scoring pipeline grounded in `out/prebake/pareto/` evaluations.

| Stage | Policy / Mechanism | `ok` / total | `\|d - gt\|` mean (in) | `\|d - judge\|` mean (in) | Automation / Operator Impact |
|---|---|---|---|---|---|
| Baseline (`M1`) | `traj_1_2`, `last_n`, 6-window | 378 / 498 | 15.421 | 19.991 | 6-way sweep, manual deselection |
| Baseline clip | `traj_1_2`, `last_n`, `n="all"` | 72 / 83 | 16.030 | 18.797 | `81.48 in` pre-launch outlier |
| **S1** (`I5+I4`) | `traj_1_2`, `flight_run_drop`, `n=20` | 74 / 83 | **14.143** | 17.680 | Ignores pre-launch clutter automatically |
| **S2** (`I9`) | Post-fit fail-closed routing (`status != "ok"`) | 74 / 83 | 14.143 | 17.680 | `4/4` zero-score & `9/9` fails get reason/action |
| **S3** (`I7+I1`) | Two-view `prefer_cam0` + `X_0(Y)=X_1(Y)` option | **42 / 45** | **8.898** (`gt0_ref`) / **6.774** (`I1`) | 16.302 | Automated camera handoff, `0` deaths |
| **S4** (`I10` opt-in) | Per-camera `scale` / `affine` output trim | 42 / 45 | — | **11.020** (`scale`) / **12.192** | Optional judge-sheet calibration (`>=15` jumps/cam) |
| **S5** (`I15b+I13`) | Single-view review flag + `model_sha` + `gt/judge` | 83 / 83 | — | — | `80%` of manual deselections flagged in `9.5%` frames |

**Hard invariants:**
1. Never modify `analyzed-clips/`, `planes/`, `out/prebake/copies/`, or `out/live_jump_*/`.
2. Keep `last_n` / `arc_2d` / `traj_1_2` backward-compatible when called with explicit legacy configs (`max_diff = 0.0 in` vs `out/prebake/ab/e5_ctl.csv`).
3. Run all Python commands and tests with `..\test-bench\.venv\Scripts\python.exe -m pytest src/tests/ -q`.

---

## Vertical Slices

### S1_defaults — Pipeline Default Config & Policy (`I5` + `I4`)
- `@src/test_bench/scoring/arc_2d.py`: Expose `DEFAULT_SELECTION = "flight_run_drop"`, `DEFAULT_N_POINTS = 20` (keep `all`/`last_n` backward-compatible when explicitly passed).
- `@src/test_bench/suite.py`: Add `default_config(method="traj_1_2")` returning `{"method": method, "selection": "flight_run_drop", "n_points": 20}`.
- `@src/app_gui.py`: Update `sel_group` default checked (`L795`) to include `"flight_run_drop"` and default `n_points` to `20`.
- Tests (`@src/tests/test_bench_scoring.py`, `@src/tests/test_app_gui.py`): Verify `_select` with `flight_run_drop` + `n_points=20` drops pre-launch clutter and falls back safely (`0` deaths).

### S2_fail_closed — Post-Fit Fail-Closed Routing (`I9`)
- `@src/test_bench/scoring/contract.py`: Add optional structured `"failure"` metadata (`{"code", "reason", "action"}`) in `new_result(...)` (backward-compatible with `REQUIRED_KEYS` and `validate`).
- `@src/test_bench/scoring/traj_1_2.py`: Post-fit only (when `status != "ok"`): classify `n_selected < 6` -> `few_points` (`thin_chain`), `max_gap >= 5` or `empty > n_selected` -> `few_points` (`fragmented_chain`), `raw_a < 0` -> `no_fit` (`concave_up_short_arc`) with `reason` and `action` in `fit["failure"]` and `warnings`. Never block `status == "ok"` clips pre-fit.
- Tests (`@src/tests/test_bench_scoring.py`): Parametrized tests for `thin_chain`, `fragmented_chain`, `concave_up_short_arc`, and valid sparse `n=5` `ok` clips (`0` regressions, `0` contract errors).

### S3_two_view — Two-View Jump Resolver (`I7` `prefer_cam0` + `I1` `X_0(Y)=X_1(Y)`)
- `@src/test_bench/scoring/two_view.py` (new):
  - `select_jump_view(cam0_res, cam1_res, *, policy="prefer_cam0")` (`camera0` if `ok`, else `camera1` if `ok`, else fail-closed; never `naive_avg` or `min_rms`).
  - `triangulate_landing_y(cam0_res, plane0, cam1_res, plane1, *, y_bounds=(-5.0, 26.0))`: sync-free `X_0(Y)=X_1(Y)` bisection returning `{"y_ft", "distance_in", "n_roots"}` or `None`.
  - Opt-in `policy="prefer_cam0_or_i1_cam1"` / `triangulate_y=True` for `camera1`-repair / cross-view consistency.
- `@src/test_bench/suite.py`: Add `summarize_jumps(rows)` grouping by `jump_id = clip_id.rsplit("_", 1)[0]`.
- Tests (`@src/tests/test_bench_two_view.py`): Synthetic off-center `Y=7.5 ft` triangulation test + `prefer_cam0` fallback tests.

### S4_output_cal — Optional Per-Camera Output Calibration (`I10`)
- `@src/test_bench/scoring/calibrate_output.py` (new):
  - `fit_camera_calibration(records, *, mode="scale", target="judge_in", min_jumps=15)` (enforces `scale`/`offset` when `n < min_jumps` to prevent `affine` overfitting).
  - `apply_camera_calibration(score_result, camera, cal_doc)` returning calibrated copy + `fit["output_calibration"]`.
- Tests (`@src/tests/test_bench_output_cal.py`): Synthetic per-camera bias test + `min_jumps=15` guard test.

### S5_provenance_flag — Automation & Provenance (`I15b` + `I13`)
- `@src/test_bench/deselection/features.py`: Add `compute_single_view_flags(cam0_records, cam1_records)` (flag only, never auto-remove).
- `@src/test_bench/ingest.py` & `@src/cli_run.py`: Populate `manifest["detections"]["model_sha"]` from `tracks.json` / `detections.json` provenance on ingest/suite load.
- `@src/test_bench/suite.py` & `@src/test_bench/metrics.py`: Emit both `vs_gt` and `vs_judge` (`mean`, `median`, `<= 3 in`, `<= 6 in`) explicitly labeled (`M1` / `M2` / `jump`).
- Tests (`@src/tests/test_bench_deselection.py`, `@src/tests/test_bench_suite.py`): Verify `single_view_flag` never mutates `accepted`, `clip_provenance` `model_sha` non-null + `is_stale == False`, and dual `vs_gt`/`vs_judge` summary fields.

### S6_e2e_gate — End-to-End 83-Clip Regression & Pareto Gate Suite
- `@src/tests/test_pareto_pipeline_integration.py` (new read-only integration tests, skip only if `analyzed-clips/` absent):
  1. Legacy `last_n` control invariance (`max_abs_diff == 0.0 in` vs `out/prebake/ab/e5_ctl.csv`).
  2. Adopted `flight_run_drop, n=20` + `I9` (`ok >= 74/83`, `mean_abs_gt <= 14.20 in`, `le_6_gt >= 25`, `0` silent `no_crossing`).
  3. Two-view `prefer_cam0` (`ok >= 42/45`, `mean_abs_gt0 <= 8.95 in`, `le_6_gt0 >= 23`) + `I1` (`32/32` `both_ok`, `cam1` `mean_abs_gt0 <= 7.0 in`).
  4. `I15b` (`>= 75%` recall in `<= 12%` frame-slots) & `I13` (`0` null `model_sha` in-memory).
- `@configs/pipeline_v2.json`: Default suite config (`traj_1_2`, `flight_run_drop`, `n_points: 20`, `two_view: "prefer_cam0"`, `fail_closed_routing: true`).

---

## Phase 2 — Continuous Fine-Tuning Loop (`TUNE_LOOP`)

After `S6_e2e_gate` is `DONE`, run one hypothesis-driven refinement per fire until `tuning_exhausted` is `true` (tracked in `INTEGRATION-STATE.json` under `tuning_rounds`):
- **Candidate axes (skip anything requiring Colab GPU or human clicks):**
  1. `flight_run_drop` / `_flight_run` edge-case tuning (e.g., min-run length, downward-displacement tie-breaking, tail-point windowing) validated via jump-grouped 5-fold CV.
  2. `I1` (`triangulate_landing_y`) conditioning & fallback (e.g., `Y` bounds, root-selection tie-break, `|dX_1/dY - dX_0/dY|` conditioning threshold so ill-conditioned pairs fall back to `prefer_cam0`).
  3. `I9` fail-closed diagnostics (`thin_chain` / `fragmented_chain` / `concave_up_short_arc` thresholds & actionability).
  4. `I10` output calibration (`scale` vs `offset` vs `affine` switching threshold and shrinkage).
  5. `I15b` single-view flag & `I13` provenance edge cases.
- **Accept / Reject Gate:** Keep a refinement **only** if it improves 5-fold CV error, coverage (`ok` / `<= 6 in`), or reliability with **0** legacy `last_n` regressions (`0.0 in` vs `ab/e5_ctl.csv`), **0** lost `<= 5 in` clips, and all `pytest` tests passing. Otherwise revert it and log it as `KILLED` in `tuning_rounds` so it is never re-tried.
- **Convergence:** Mark `TUNE_LOOP` `DONE` and `tuning_exhausted: true` once all candidate axes are tested and no further strict CV improvement is found (or after 6 rounds with 2 consecutive `KILLED` rounds).

---

## Phase 3 — Polish & Documentation (`S7_polish_docs`)

- **Code polish:** Audit all files touched in `S1..S6` and `TUNE_LOOP` for zero duplicated logic, shallow nesting, clear docstrings, type annotations, and clean `pytest src/tests/ -q` output.
- **Documentation:** Write `out/prebake/pareto/INTEGRATION-REPORT.md` (full before/after benchmark table, tuned parameters, CLI/GUI usage, and deferred Colab/human items) and update `configs/pipeline_v2.json` comments/docs or `README` section.
- **Final verification:** Run full `pytest src/tests/ -q` + headless CLI `run-suite` dry-run on a temporary copy, then mark `S7_polish_docs` `DONE`.


---

## Phase 4 — Post-Report Cached-Data Hypotheses (`S8_closest_body_point`, `S9_kinematic_entry_roi`)

Both slices use **cached detections only** (no new data collection, no re-training, no human work, no new inference) and follow the strict jump-grouped 5-fold CV Pareto gate (`0.0 in` legacy `last_n` regression vs `out/prebake/ab/e5_ctl.csv`, `0` lost `<= 5 in` clips, `pytest src/tests/ -q` passing):

### `S8_closest_body_point` — DockDogs Closest Body Point (`nose` vs `tailset` at Water Entry)
- **Hypothesis:** Per DockDogs Big Air rules, score whichever of `tailset` or `nose` breaks the water closer to the dock (smaller `X_ft` / `distance_in`) instead of using `nose` only when `tailset` is `null`.
- **Gate:** Evaluate on the 83-clip / 45-jump corpus under `traj_1_2` (`flight_run_drop`, `n_points=20`) using jump-grouped 5-fold CV. KEEP only if it strictly improves CV error, coverage, or reliability with `0` legacy `last_n` regressions and `0` lost `<= 5 in` clips; otherwise revert/leave defaults unchanged, record `outcome: "KILLED"` + metrics in `INTEGRATION-STATE.json`, and mark `DONE`.

### `S9_kinematic_entry_roi` — Kinematic Post-Detection ROI & Post-Splash Deceleration Cutoff
- **Hypothesis:** Using cached `(frame, x, y)` trajectories only, test whether (a) post-detection spatial ROI / static-clutter filtering or (b) kinematic post-splash deceleration cutoff improves jump-grouped 5-fold CV error or coverage over `flight_run_drop, n=20` without duplicating rejected `E2`–`E5` rules.
- **Gate:** Same strict 5-fold CV Pareto gate (`0` legacy `last_n` regressions, `0` lost `<= 5 in` clips). If kept, update `INTEGRATION-REPORT.md` and tests; otherwise record `outcome: "KILLED"` + metrics in `INTEGRATION-STATE.json` and mark `DONE`.
