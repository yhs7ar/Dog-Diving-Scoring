# I13 / I11 / I3-reporting — node error budget + M1/M2/M3 + `model_sha` provenance

Reproducer: `..\test-bench\.venv\Scripts\python.exe out/prebake/pareto/i13/run_i13.py` -> `out/prebake/pareto/i13/metrics.json`.
Suite: `83` clips (`45` jumps, `38` double-camera) + `116` `analyzed-clips/*` dirs. Baseline `last_n` reproduces `results/2026-11-25T03-47-50.json` and `ab/e5_ctl.csv` (`max_diff = 0.0 in`, `0` status mismatches). Read-only trees verified (`analyzed-clips` `598` files `fd429864df07e215`, `planes` `8` `e5eb2198d6227b37`, `copies` `417` `0e78dd955b2890d9`).

## Verdict

**DONE (deliverable + reporting re-baseline) — `15.421 in` (`M1`) vs `9.303 in` (`M3` oracle) spans `6.12 in` depending on metric construction; after adopting `flight_run_drop, n=20` + `prefer_cam0` + `I9` (`42/45` jumps `ok`, `8.898 in` vs `gt0_ref`, `16.302 in` vs `judge_in`), the two dominant remaining terms are `Y_c = 10.5 ft` centerline parallax (`I1`: `+17.36 in` on `camera1`; fixing `Y` cuts `frd20` clip mean `14.14 -> 8.21 in`, `63.5 % <= 6 in`) and `gt_in` vs `judge_in` reference discrepancy (`-13.23 in` signed, `|·|` `14.47 in` mean). All `83/83` suite clips trace to `model_sha = bdb76887...` (`yolo26s-pose_dogs_inflated_clahe_720p.pt`), currently missing (`null`) in `results/*.json` provenance.**

## 1. Unified M1 / M2 / M3 (+ E5) reporting with `gt_in` and `judge_in` (`I11` + `I3-reporting`)

| metric / policy | `ok / total` | vs `gt_in` mean / med (in) | `<= 3` / `<= 6 in` GT | vs `judge_in` mean / med (in) | `<= 3` / `<= 6 in` judge | notes |
|---|---|---|---|---|---|---|
| `M1` (`last_n`, cell-weighted) | 378 / 498 | 15.421 / 9.879 | 73 / 125 (33.1 %) | 19.991 / 17.690 | 23 / 70 (18.5 %) | mixes 6 saturated windows + 2 cameras |
| `E5_gate` (`last_n` stable vs R5) | 375 / 498 | 15.167 / — | — | — | — | E5 §4.2 fourth construction |
| `M2` (`last_n`, best-of-6 **oracle**) | 79 / 83 | 15.135 / 9.063 | 28 / 33 (41.8 %) | 19.525 / 15.172 (on GT) / **18.595** (on judge) | 10 / 20 (25.3 %) | answer-key upper bound |
| `M3` (`last_n`, best-of-12 **oracle**) | 43 / 45 | 9.303 / 2.037 | 26 / 28 (65.1 %) | 17.924 / 11.788 (on GT) / **14.805** (on judge) | 10 / 17 (39.5 %) | answer-key upper bound |
| `last_n, n=all` (clip policy) | 72 / 83 | 16.030 / 10.136 | 11 / 23 (31.9 %) | 18.797 / 15.703 | 4 / 16 (22.2 %) | includes `195818_c0` `81.48 in` |
| `last_n, n=20` (clip policy) | 73 / 83 | 14.989 / 9.879 | 12 / 24 (32.9 %) | 17.906 / 13.737 | 5 / 16 (21.9 %) | `53/83` identical `12/20/all` |
| **`flight_run_drop, n=20`** (adopted clip) | **74 / 83** | **14.143 / 9.692** | 13 / 25 (33.8 %) | **17.680 / 12.609** | 5 / 15 (20.3 %) | `I4+I5` default (`9` fail-closed `I9`) |
| `M1` (`flight_run_drop`) | 388 / 498 | 14.878 / 9.744 | 79 / 132 (34.0 %) | 19.712 / 16.268 | 23 / 68 (17.5 %) | `+10` ok cells vs `last_n` |
| **`frd20 + prefer_cam0`** (adopted jump) | **42 / 45** | **8.898 / 5.337** (`gt0_ref`) | **12 / 23 (54.8 %)** | **16.302 / 10.594** | 4 / 10 (23.8 %) | `9.095` `gt_own`; `3/45` explicit `few_points` (`I9`) |
| `frd20 + prefer_cam0 + I10 LOO` | 42 / 45 | — | — | **11.020** (`scale`) / **12.192** (`affine`) | 14 / 20 (`scale`) | belt-and-braces `judge_in` trim (`I10`) |

- **Reference noise (`gt_in` vs `judge_in` + `gt0` vs `gt1`):** `judge_present = 83/83`; `gt_in - judge_in` has signed mean **`-13.23 in`**, `|·|` mean **`14.47 in` / median `11.85 in`**, with **`74/83` > 3 in** and **`65/83` > 6 in**. Across `38` double-camera jumps, single-click `|gt_cam0 - gt_cam1|` has **mean `8.02 in` / median `6.76 in` / max `31.61 in`** (`28/38 > 3 in`, `21/38 > 6 in`), proving single-click `gt_in` itself exceeds the `3 in` bar.

## 2. Node-level error budget (client rubric p26, `flight_run_drop, n=20` & `last_n, n=all`)

| pipeline node | `flight_run_drop, n=20` (`74` ok) | `last_n, n=all` (`72` ok) | verdict & source |
|---|---|---|---|
| **Calibration (`cam0` vs `cam1`, `X1`)** | `cam0` `8.36 in` (`-3.44` sgn); `cam1` `20.94 in` (`+16.92` sgn) | `cam0` `10.59` (`-1.42`); `cam1` `22.11` (`+18.09`) | `I2` killed (`X1`: `Δ = -0.013 in`); `0/116` match `setup_id` (`camera-auto` mtime fallback) |
| **Crossing geometry (`Y=10.5`, `I1`)** | `\|∂d/∂Y\|` med `4.52 in/ft` (`cam0` `2.80`, `cam1` **`9.02`**); `cam1` parallax **`+17.36 in` (`102.6 %`)**; `d(Y_gt)` **`8.21 in` (`63.5 % <= 6 in`)** | `\|∂d/∂Y\|` med `4.52` (`27/72 > 6`); `cam1` parallax **`+17.27 in` (`95.5 %`)**; `d(Y_gt)` **`9.55 in` (`61.1 % <= 6 in`)** | **#1 structural error source** (`cam1` drops `20.94 -> 7.89 in` at `Y_gt`) |
| **Reference (`gt_in` vs `judge_in`, `I3`)** | `gt - judge = -13.23 in` (`\|·\|` med `11.85`); `\|gt0 - gt1\|` med `6.76 in` | same (`83/83` clips, `38` double-cam jumps) | prevents `3 in` certification until multi-click `GT` + `judge` reporting |
| **Localization & Resolution** | `px_err` `18.56 px` (`r=+0.536`, `cam0` `r=+0.752`, `0.418 in/px`); `local` `0.536 in/px` (`0.580`/`0.483`); `cone_sigma` `5.08 in` (`cam0` `r=+0.516`) | `px_err` `20.60 px` (`r=+0.749`, `cam0` `r=+0.942`); `local` `0.533 in/px`; `cone_sigma` `5.74 in` (`r=+0.604`) | `rms_px` killed (`X3`, `r=+0.048`); media `960x600` vs `1920x1080` planes (`4x` px lost) |
| **Window / Selector / Deselection** | `frd20` `-0.29 in` (`I5`) + `-0.83 in` (`I4`), `9` routed (`I9`) | 6-win spread `p50 3.01`, `p90 14.51`, `max 107.54 in`; `53/83` identical `12/20/all` | `X4`: `175` manual rows load-bearing (`+4.46 in` if undone); `I15b` flag `80 %` in `9.5 %` frames |
| **Contact timing & ZED X depth** | `last_sel_frame - gt_frame` med `-1.0 f` (`mean -1.20 f`) | med `-1.0 f` (`mean +0.39 f`) | **visual splash timing & ZED depth (`~0.8–1.0 m` p16–17) unmeasured** (no frames/SVO) |

## 3. `model_sha` & provenance audit (`83` suite / `116` `analyzed-clips`)

- **`results/2026-11-25T03-47-50.json`:** `83/83` entries have `model_sha: null` (and `116/116` `analyzed-clips/*/manifest.json` carry `"detections": {}` plus nonexistent `"setup_id": "camera0_11-7"` / `"camera1_11-7"`).
- **Exact recovery:** `116/116` `analyzed-clips/*` match `116/116` `out/live_jump_*/tracks.json` by `clip_sha` (and `83/83` suite clips by both `clip_sha` and `source.filename` stem), pinning every clip to **`model_sha = bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4`**, verified identical to `models/yolo26s-pose_dogs_inflated_clahe_720p.pt` (among all 5 `.pt` files in `models/`).
- **Dry-run `suite.clip_provenance` check:** Patching `manifest["detections"]["model_sha"]` in memory yields **`83/83` non-null** `model_sha` entries and **`0` `is_stale` mismatches**.

## Next step

All autonomous items in `out/prebake/pareto/STATE.json` (`X4`, `I15b`, `I5`, `X1`, `X3`, `I4`, `I7`, `I10`, `I9`, `I13`) are **`DONE`**. Only Colab GPU items (**`X5`**, **`I15d`**) and human-frame items (`X2/I1`, `I12`, `I3` multi-click, `I8`) remain in `out/prebake/pareto/COLAB-REDETECT.md`.
