# I7 — two-view selection (choose, don't average)

Reproducer: `..\test-bench\.venv\Scripts\python.exe out/prebake/pareto/i7/run_i7.py` -> `out/prebake/pareto/i7/metrics.json`.
Suite: `45` jumps (`83` clips: `38` double-camera, `6` `camera0`-only, `1` `camera1`-only) under `flight_run_drop` (I4 default) and `last_n` across `n_points in {8, 20, all}`. Baseline `last_n` matches `results/2026-11-25T03-47-50.json` and `ab/e5_ctl.csv` (`max_diff = 0.0 in`, `0/498` status mismatches). Because `X1` killed `I2` (`camera1` `f=446.3 px` re-solve shifted distances by `-0.013 in` mean, `max 0.231 in`), no post-I2 branch exists.

## Verdict

**PARTIAL PASS — adopt `prefer_cam0` (use `camera0` when `ok`, fall back to `camera1` only when `camera0` is absent or fails) for coverage; kill `min_rms` / `min_dof_rms` / `max_x_span` / `prefer_cam1`; reject `naive_avg` (bias-cancellation artifact).**

- **Coverage is the guaranteed win (`0` deaths, `0` lost `<= 5 in`):** Under `flight_run_drop, n=20`, adding `camera1` fallback raises jump coverage from **`40/45` (`88.9 %`) to `42/45` (`93.3 %`, `+2` jumps: `190321`, `200306`)** vs `34/45` for `camera1_only`; under `last_n, n=20` **`39/45 -> 42/45` (`+3`)**; under `last_n, n=all` **`38/45 -> 42/45` (`+4`)**; under `last_n, n=8` **`36/45 -> 39/45` (`+3`)**. Only `3` jumps remain unscored at `n=20` (`190832`, `193524`, `194259`, i.e. 3 of the 4 N15 zero-score clips).
- **Cross-view disagreement remains `> 19 in` (averaging stays killed):** Across `both_ok` pairs, `|d1 - d0|` has **median `19.68 in` (`mean 21.64`, `p90 40.29`, `4/32 <= 6 in`)** at `flight_run_drop, n=20` and **median `22.62 in` (`p90 40.57`, `5/30 <= 6 in`)** at `last_n, n=all` — more than `3x` the `6 in` threshold.
- **`min_rms` is the worst non-trivial selector:** Confirming `X3` (`r(rms_px, |d-gt|) = +0.048`), `min_rms` selects `camera1` on `19/42` jumps (`flight_run_drop, n=20`), worsening `|d - gt_own|` (`9.095 -> 14.445 in`, `Δ = +5.351`, CI `[+2.58, +8.52]`), `|d - gt0_ref|` (`8.898 -> 12.737 in`, `Δ = +3.839`), and `|d - judge|` (`16.302 -> 17.987 in`, `Δ = +1.685`).
- **Why `naive_avg` improves `judge_in` (`-2.069 in`) while hurting `gt` (`+3.335 in`):** On `both_ok` (`n=32`, `flight_run_drop, n=20`), `gt0 - judge = -11.61 in` and `camera0 - gt0 = -2.42 in` (`camera0 - judge = -14.03 in`), whereas `camera1 - gt1 = +17.62 in` (`Y=10.5` parallax from `C_x = 26.09 ft`, `camera1 - judge = +2.70 in`). Averaging cancels two unrelated biases of opposite sign (`avg - judge = -5.66 in`), while degrading `|d - gt0|` from `6.932 -> 11.309 in` (`<= 6 in` drops `23/45 -> 10/45`).
- **Why `gt_own` vs `gt0_ref` vs `judge_in` must all be shown:** `judge_in` is identical across views (`0.0 in` max diff), whereas clip-level `gt_in` differs between `camera0` and `camera1` (`|gt0 - gt1|` median `6.76 in`, mean `8.02`, max `31.61 in` on `195725`). Evaluating `closest_cx` (`|d - 10.483 ft|` vs `|d - 26.090 ft|`, equivalent to `handoff_18ft`) against `gt0_ref` lowers `both_ok` error (`6.932 -> 6.147 in` at `n=20`, `9.126 -> 6.009 in` at `n=all`), with overall `Δ = -0.598 in` CI `[-2.95, +1.74]` (`n=20`) and `Δ = -2.301 in` CI `[-7.17, +1.19]` (`n=all`), while `judge_in` stays flat (`+0.016 in`). Because all CIs cross `0`, `closest_cx` is not yet an accuracy win over `prefer_cam0` and should be revisited after `I1` (`Y` measurement) and `I3` (multi-click GT).

## Rule comparison (`flight_run_drop`, `n_points = 20`, 45 jumps)

| rule | `ok` | `picked` (`c0/c1/avg`) | `\|d - gt_own\|` (`<=6`) | `\|d - gt0_ref\|` | `\|d - judge\|` (`<=6`) | `both(32)` `gt0 / jg` | `Δ gt0_ref` vs `prefer_cam0` [boot CI] | `Δ judge` vs `prefer_cam0` [boot CI] |
|---|---|---|---|---|---|---|---|---|
| `camera0_only` | 40/45 | 40 / 0 / 0 | 8.362 (23) | 8.362 | 16.321 (10) | 6.932 / 14.186 | — | — |
| `camera1_only` | 34/45 | 0 / 34 / 0 | 20.943 (2) | 19.654 | 19.280 (5) | 19.656 / 19.490 | `+11.975 [+6.33, +17.52]` | `+4.992 [+0.88, +9.16]` |
| **`prefer_cam0`** | **42/45** | **40 / 2 / 0** | **9.095 (23)** | **8.898** | **16.302 (10)** | **6.932 / 14.186** | `0.000` (ref) | `0.000` (ref) |
| `prefer_cam1` | 42/45 | 8 / 34 / 0 | 19.636 (6) | 18.592 | 20.343 (8) | 19.656 / 19.490 | `+9.694 [+4.69, +14.57]` | `+4.041 [+0.64, +7.60]` |
| `naive_avg` | 42/45 | 8 / 2 / 32 | 12.430 (10) | 12.233 | 14.233 (17) | 11.309 / 11.471 | `+3.335 [+0.57, +5.99]` | `-2.069 [-4.08, +0.02]` |
| `min_rms` | 42/45 | 23 / 19 / 0 | 14.445 (14) | 12.737 | 17.987 (9) | 11.971 / 16.397 | `+3.839 [+0.54, +7.39]` | `+1.685 [-0.90, +4.65]` |
| `min_dof_rms` | 42/45 | 24 / 18 / 0 | 14.045 (15) | 12.303 | 18.068 (9) | 11.401 / 16.503 | `+3.405 [+0.22, +7.04]` | `+1.765 [-0.76, +4.71]` |
| `min_cone_sigma` | 42/45 | 29 / 13 / 0 | 10.654 (19) | 9.738 | 16.083 (10) | 8.035 / 13.899 | `+0.840 [-0.38, +2.21]` | `-0.219 [-1.89, +1.35]` |
| `max_n_used` | 42/45 | 34 / 8 / 0 | 10.814 (20) | 9.819 | 15.563 (11) | 8.141 / 13.216 | `+0.921 [-0.74, +3.04]` | `-0.739 [-2.51, +0.83]` |
| `max_x_span` | 42/45 | 39 / 3 / 0 | 9.455 (23) | 9.211 | 16.588 (10) | 7.342 / 14.562 | `+0.312 [0.00, +0.94]` | `+0.286 [0.00, +0.86]` |
| `closest_cx` (`18ft`) | 42/45 | 28 / 14 / 0 | 10.604 (21) | 8.300 | 16.318 (10) | 6.147 / 14.206 | `-0.598 [-2.95, +1.74]` | `+0.016 [-2.27, +2.33]` |
| `handoff_20ft` | 42/45 | 31 / 11 / 0 | 10.165 (22) | 8.168 | 17.080 (9) | 5.974 / 15.207 | `-0.730 [-3.09, +1.59]` | `+0.778 [-1.00, +2.78]` |
| `oracle_best_judge` | 42/45 | 29 / 13 / 0 | 12.354 (17) | 11.161 | 14.169 (14) | 9.902 / 11.386 | `+2.262 [+0.16, +4.87]` | `-2.134 [-3.74, -0.83]` |
| `oracle_best_gt_own` | 42/45 | 37 / 5 / 0 | 8.821 (24) | 8.756 | 16.673 (9) | 6.745 / 14.673 | `-0.143 [-0.94, +0.38]` | `+0.371 [0.00, +0.88]` |

## Standing baseline & N13 configs (`last_n`, `n = 8, 20, all`)

- **`last_n, n=20` (`both=31`, `only0=8`, `only1=3`, `dis med 22.46 in`):** `camera0_only` `39/45` (`gt_own 8.779`, `jg 16.241`) -> `prefer_cam0` **`42/45`** (`gt_own 9.515`, `jg 16.357`). `min_rms` `14.884` (`+3.885` vs `gt0_ref`), `naive_avg` `13.252` (`+3.737`), `closest_cx` `11.908` (`+0.450` vs `gt0_ref`, `+0.212` vs `jg`).
- **`last_n, n=all` (`both=30`, `only0=8`, `only1=4`, `dis med 22.62 in`):** `camera0_only` `38/45` (`gt_own 10.588`, `jg 17.886`) -> `prefer_cam0` **`42/45`** (`gt_own 11.590`, `jg 17.491`). `min_rms` `16.958` (`+3.851` vs `gt0_ref`), `naive_avg` `14.540` (`+2.950`), `closest_cx` `11.865` (`-1.253` vs `gt0_ref`, `-1.050` vs `jg`).
- **`last_n, n=8` (`both=23`, `only0=13`, `only1=3`, `dis med 23.44 in`):** `camera0_only` `36/45` (`gt_own 9.936`, `jg 19.641`) -> `prefer_cam0` **`39/45`** (`gt_own 10.632`, `jg 18.906`). `naive_avg` `12.085` (`+1.453` vs `gt0_ref`, `-1.922` vs `jg`), `min_rms` `12.234`.
- **Cross-view disagreement as uncertainty:** `corr(|d1 - d0|, |d0 - gt0|)` is `+0.211` (`flight_run_drop, n=20`) and `+0.275` (`last_n, n=all`); `corr(|d1 - d0|, |d0 - judge|)` is `-0.259` and `-0.001`. Disagreement measures `camera1`'s `Y`-parallax rather than `camera0` error.

## Next step

Next PENDING autonomous item in `out/prebake/pareto/STATE.json`: **`I10`** (`I10 — per-camera affine/offset output calibration`).
