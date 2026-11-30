# I10 — per-camera affine/offset output calibration

Reproducer: `..\test-bench\.venv\Scripts\python.exe out/prebake/pareto/i10/run_i10.py` -> `out/prebake/pareto/i10/metrics.json`.
Suite: `83` clips (`45` jumps) evaluated via LOO-by-jump, 5-fold jump-grouped CV, `K`-jump learning curves (`200` splits), and two-view LOO under `flight_run_drop, n=20` (`74` ok clips: `40` `camera0`, `34` `camera1`; `42` ok jumps) and `last_n, n={20, all}` (`73` / `72` ok clips). Control `last_n` reproduces `results/2026-11-25T03-47-50.json` and `ab/e5_ctl.csv` (`max_diff = 0.0 in`, `0` status mismatches). Because `X1` killed `I2` (`camera1` `f=446.3 px` shift `-0.013 in`), there is no post-I2 branch.

## Verdict

**PARTIAL PASS — modest belt-and-braces bias trim only (`~2–3.4 in` clip mean reduction, `~3.8–5.3 in` jump `prefer_cam0` reduction vs `judge_in`), NOT a standalone accuracy fix (`14.29 in` clip mean / `11.0–12.5 in` two-view mean stays `> 3.5x` the `3 in` bar).**

- **BRAINSTORM baseline (`last_n, n=all`, `72` clips, `train=judge_in`) exact match:** LOO-by-jump moves `|d - judge|` from **`18.80 -> 16.79 in`** (`offset`, `<=6: 16 -> 17`, `Δ = -2.01 in`, CI `[-3.54, -0.36]`), **`16.60 in`** (`scale`, `<=6: 21`, `Δ = -2.20 in`), and **`17.20 in`** (`affine`, `<=6: 20`, `Δ = -1.59 in`, CI `[-3.65, +0.80]`).
- **Adopted policy (`flight_run_drop, n=20`, `74` clips, `train=judge_in`):** Fixing `195818_camera0` at `n=20` removes an `81.48 in` outlier that distorted `camera0`'s slope at `n=all`. LOO-by-jump `|d - judge|` improves from **`17.68 in`** (`<=6: 15/74`, `<=3: 5/74`) to **`15.57 in`** (`offset`, `Δ = -2.11`, CI `[-3.80, -0.37]`, `<=6: 19`), **`14.93 in`** (`scale`, `Δ = -2.75`, CI `[-4.52, -0.91]`, `<=6: 25`, `<=3: 15`), and **`14.29 in`** (`affine`, `Δ = -3.39`, CI `[-5.59, -0.97]`, `<=6: 25`, `<=3: 12`; 5-fold CV `14.26 in`, `Δ = -3.42`).
- **Two distinct biases — `judge_in` vs `gt_in` trade-off:** Under `flight_run_drop, n=20`, `camera0` already matches `gt_in` closely (`offset_b = +3.44 in`, `8.36 in` raw mean) but sits `-15.40 in` below `judge_in`, whereas `camera1` sits `+16.92 in` above `gt_in` (`Y=10.5` parallax) and `+2.72 in` above `judge_in`. Consequently, calibrating to `judge_in` pulls `camera0` up (`+15.40 in` offset) and **degrades `vs_gt_in`** (`14.14 -> 18.01..18.30 in`, `<=6: 25 -> 8..9`), whereas calibrating to `gt_in` removes `camera1`'s `Y`-parallax mean (`20.94 -> 13.72 in`, `Δ = -7.22`, CI `[-11.41, -2.53]`), cutting overall `vs_gt_in` (`14.14 -> 11.20 in`, `<=6: 25 -> 29`) while nudging `vs_judge_in` down (`17.68 -> 16.73 in`).
- **Per-camera is required; pooled calibration harms `camera1`:** Pooled LOO (`train=judge_in`) improves `camera0` (`-4.45 in` `offset`) at the cost of hurting `camera1` (`19.28 -> 21.53 in`, `Δ = +2.25 in`, CI `[+0.02, +4.34]`), leaving overall `Δ = -1.37 in` (`offset`) / `-1.24 in` (`affine`, CI `[-2.78, +0.30]`).
- **Two-view downstream (`prefer_cam0`, `42` ok jumps, `32` `both_ok`):** Per-camera `judge_in` calibration reduces median cross-view disagreement `|d1 - d0|` from **`19.68 -> 13.78 in`** (`offset`) / **`14.07 in`** (`affine`), still `> 2x` `6 in` (so `naive_avg` stays worse than `prefer_cam0`: `15.29` vs `12.53 in` for `offset`, `14.45` vs `12.19 in` for `affine`). `prefer_cam0` `|d - judge|` drops from **`16.30 in` (`10/42 <= 6`, `4 <= 3`)** to **`12.53 in` (`14 <= 6`, `Δ = -3.77`, CI `[-6.87, -0.68]`)** (`offset`), **`11.02 in` (`20 <= 6`, `14 <= 3`, `Δ = -5.28`, CI `[-8.58, -1.93]`)** (`scale`), and **`12.19 in` (`17 <= 6`, `6 <= 3`, `Δ = -4.11`, CI `[-7.55, -0.63]`)** (`affine`).
- **Sample-size requirement confirmed (`~15` judged jumps/camera):** On `flight_run_drop, n=20` (`train=judge_in`), `affine` overfits at `K = 5` (`19.13` vs `raw` `17.59 in`, `slope_sd = 0.214 / 0.216`), ties `offset` at `K = 10` (`16.02` vs `15.98 in`), and beats `offset`/`scale` from **`K = 15`** (`14.87` vs `15.59`/`15.16 in`, `slope_sd = 0.044 / 0.089`) through `K = 25` (`14.12 in`). Below `K = 15`, `offset` or `scale` is safer than `affine`.

## Summary table (LOO-by-jump, `flight_run_drop, n=20`, `74` clips / `42` jumps)

| train target | model | `all` `\|d-tgt\|` (`<=3 / <=6`) | `cam0` `\|d-tgt\|` | `cam1` `\|d-tgt\|` | `Δ` vs raw [boot CI] | `lost / gained <=5` | `prefer_cam0` `\|d-jg\|` (`<=6`) | `dis_med` (in) |
|---|---|---|---|---|---|---|---|---|
| `judge_in` | `raw` | 17.68 (5 / 15) | 16.32 | 19.28 | `0.00` (ref) | 0 / 0 | 16.30 (10) | 19.68 |
| `judge_in` | `offset` (`+15.40 / -2.72`) | 15.57 (2 / 19) | 12.34 | 19.37 | `-2.11 [-3.80, -0.37]` | 7 / 13 | 12.53 (14) | 13.78 |
| `judge_in` | `scale` (`1.084 / 0.998`) | 14.93 (15 / 25) | 10.75 | 19.85 | `-2.75 [-4.52, -0.91]` | 5 / 20 | 11.02 (20) | 18.55 |
| `judge_in` | `affine` | **14.29** (12 / 25) | 11.51 | 17.57 | `-3.39 [-5.59, -0.97]` | 7 / 19 | 12.19 (17) | 14.07 |
| `judge_in` | `pooled_affine` | 16.44 (7 / 20) | 12.37 | 21.22 | `-1.24 [-2.78, +0.30]` | 4 / 14 | — | — |
| `gt_in` | `raw` | 14.14 (13 / 25) | 8.36 | 20.94 | `0.00` (ref) | 0 / 0 | 16.30 (10) | 19.68 |
| `gt_in` | `offset` (`+3.44 / -16.92`) | **11.20** (19 / 29) | 9.05 | 13.72 | `-2.95 [-4.99, -0.79]` | 6 / 13 | 13.99 (15) | 13.76 |
| `gt_in` | `scale` (`1.022 / 0.922`) | 11.32 (21 / 31) | 8.71 | 14.39 | `-2.82 [-4.90, -0.67]` | 9 / 13 | 13.50 (16) | 16.73 |
| `gt_in` | `affine` | 11.24 (23 / 28) | 8.73 | 14.18 | `-2.91 [-4.96, -0.70]` | 8 / 13 | 14.05 (12) | 14.62 |

## Next step

Next PENDING autonomous item in `out/prebake/pareto/STATE.json`: **`I9`** (`I9 — fail-closed criteria for thin/fragmented zero-score clips`).
