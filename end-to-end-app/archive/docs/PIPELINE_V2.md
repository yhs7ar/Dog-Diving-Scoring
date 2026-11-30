# Pipeline v2 Scoring Integration (`v1 -> v2`)

`end-to-end-app` now supports explicit, versioned pipeline configurations (`configs/pipeline_v1.json` and `configs/pipeline_v2.json`) loaded via `dog_diving.pipeline_config.load_pipeline_config()`.

## What Changed (`v1` -> `v2`)

| Setting | `pipeline_v1` | `pipeline_v2` (default in plane mode) |
|---|---|---|
| `schema` | `dog_diving.pipeline_config/1` | `dog_diving.pipeline_config/2` |
| `method` | `plane_distance` | `traj_1_2` |
| `selection` | `last_n` | `flight_run_drop` |
| `n_points` | `20` | `20` |
| `takeoff_prior` | `false` | `true` |
| `fail_closed_routing` | `false` | `true` |
| `two_view` | `camera0_only` | `prefer_cam0` |
| `triangulate_y` | `false` | `false` |
| `output_calibration` | `off` | `scale` (`min_jumps=15` fallback) |
| `single_view_flags` | `false` | `true` |

## Toggling Levers Without Code Edits

All levers can be overridden via CLI flags in `src/cli_run.py` or a custom JSON passed to `--pipeline-config`:

- `--pipeline-version {v1,v2}` / `--pipeline-config PATH` (or env `DD_PIPELINE_VERSION` / `DD_PIPELINE_CONFIG`)
- `--takeoff-prior` / `--no-takeoff-prior`
- `--triangulate-y` / `--no-triangulate-y`
- `--output-calibration {off,raw,offset,scale,affine}` (with `--output-calib-doc PATH`)
- `--single-view-flags` / `--no-single-view-flags`
- `--fail-closed-routing` / `--no-fail-closed-routing`
- `--two-view`, `--scoring-method`, `--selection`, `--n-points`

## Graceful Fallbacks & Output Schema

- **Output calibration**: When no `--output-calib-doc` is supplied or a camera has `n_samples == 0`, `calibrate_output.apply_camera_calibration` leaves `distance_in` uncalibrated and records `fit.output_calibration.applied = false`. Fitting `affine` with `< 15` jumps automatically downgrades to `scale`.
- **Single-view flags**: `single_view.compute_single_view_flags` never mutates `accepted` detections. For single-camera clips it emits `paired_jump: false` cleanly under `result.json["single_view_flags"]`.
- **v1 compatibility**: `v1` runs omit `pipeline_config`, `scoring`, `output_calibration`, and `single_view_flags` from `result.json` so existing `v1` consumers and determinism gates remain unchanged.

## Rollback (`v2 -> v1`)

To roll back to `v1` without code changes, pass `--pipeline-version v1` (or `--pipeline-config configs/pipeline_v1.json`) or set `DD_PIPELINE_VERSION=v1`.
