# I1 — two-view landing-Y triangulation (replace assumed `Y_c = 10.5 ft`)

Reproducer: `..\test-bench\.venv\Scripts\python.exe out/prebake/pareto/i1/run_i1.py` -> `out/prebake/pareto/i1/metrics.json`.
Suite: `38` double-camera jumps (`45` total jumps / `83` clips) across `orig` (`f=960`, `W3` `ortho = 1.26 / 1.05`) and `X1` implied-focal `K/R/t/H` (`f = 362.22 / 446.14 px`, `W3` `ortho = 0.0088 / 0.0080`) under `flight_run_drop, n=20` (adopted `I4+I5` policy) and `last_n, n in {20, all}`. Baseline `last_n` reproduces `results/2026-11-25T03-47-50.json` and `ab/e5_ctl.csv` (`max_diff = 0.0 in`, `0` status mismatches).

## Verdict

**PARTIAL PASS (structural `Y` recovery & `camera1` fix confirmed; neutral vs `prefer_cam0` on `gt0`, `I3` needed for `judge_in`) — sync-free water-plane parabola intersection `X_0(Y) = X_1(Y)` solves uniquely on `32/32` `both_ok` jumps (`flight_run_drop, n=20`), recovers landing `Y` to `0.517 ft` median vs 3D stereo GT `Y_gt_x1` (bias `+0.097 ft` med), and collapses `camera1` error from `19.66 -> 6.77 in` vs `gt0` (`Δ = -12.88 in`, 95% CI `[-17.54, -8.57]`). However, vs `prefer_cam0` (`I7`, `42/45 ok`), full-suite `|d - gt0|` is neutral (`8.898 -> 8.778 in`, `Δ = -0.121 in`, CI `[-2.69, +2.26]`) because `camera0` (`C_x = 10.48 ft`) already has low `Y` sensitivity, while `|d - judge|` shifts `16.302 -> 18.801 in` (`+2.50 in`) as removing `Y=10.5` parallax uncovers the `-15.19 in` `x_gt_x1 - judge` offset.**

## 1. Stereo GT validation: independent proof of `X1` (`K/R/t`) & off-center `Y` (`38` double-cam jumps)

Triangulating the operator's independent water-entry clicks `(gt0_px, gt1_px)` with `orig` vs `X1` `K/R/t`:
- **`orig` (`f = 960 px`, `W3` fail):** `Z_gt` lands at **`-0.227 ft` median** (`-0.226 ft` mean, ray gap `0.083 ft`) — a systematic `-2.7 in` vertical bias from assumed focal length.
- **`X1` (`f0 = 362.22`, `f1 = 446.14 px`, `W3` pass):** `Z_gt` lands on the water plane at **`-0.024 ft` median (`-0.29 in`)** (`-0.021 ft` mean, ray gap `0.106 ft`).
- **True landing `Y` (`Y_gt_x1`):** **`7.81 ft` median / `8.20 ft` mean** (vs assumed `Y_c = 10.5 ft`; single-view `H^-1` gives `Y_gt0 = 8.72 ft`, `Y_gt1 = 7.87 ft`).
- **True 3D `X_gt_x1` vs references:** `X_gt_x1 - gt0 = -3.85 in` mean (`-2.28 in` med); `X_gt_x1 - judge_in = -15.19 in` mean (`gt0 - judge = -11.34 in`).

## 2. Two-view `Y` triangulation methods (`flight_run_drop, n=20`, `32` `both_ok` of `38` double-cam jumps)

| method | `ok` | `\|d - gt0\|` mean / med (`<=6`) | `\|d - gt1\|` mean | `\|d - gt_x1\|` mean | `\|d - judge\|` mean (`<=6`) | `\|Y - Y_gt_x1\|` med (ft) | notes |
|---|---|---|---|---|---|---|---|
| `cam0_105` (`Y=10.5`, `prefer_cam0` base) | 32 | 6.93 / 4.74 (19) | 6.09 | 5.85 | 14.19 (7) | — | sgn `-2.42` vs `gt0`, `-14.03` vs `jg` |
| `cam1_105` (`Y=10.5`) | 32 | 19.66 / 16.88 (4) | 20.77 | 22.12 | 19.49 (5) | — | sgn `+14.32` vs `gt0` (`Y=10.5` parallax) |
| `cam0_y82` / `cam1_y82` (const `Y=8.2`) | 32 | 7.76 / 12.31 | 11.70 / 13.46 | 8.92 / 12.73 | 13.49 / 20.03 | — | constant empirical `Y` hurts `cam0` |
| `cam0_ygtx1` / `cam1_ygtx1` (oracle `Y_gt_x1`) | 32 | 7.38 / 7.61 | 11.86 / 9.10 | 8.76 / 7.41 | 15.08 / 18.76 | 0.000 | oracle `Y` on 2D parabolas |
| **`parab_orig` (`X_0(Y) = X_1(Y)`)** | **32** | **6.77 / 6.14 (15)** | **10.20** | **7.30** | **17.47 (3)** | **0.517** | `32/32` unique root; sgn `Y` bias `+0.097 ft` |
| `parab_x1` (`X1` `H_pose`) | 32 | 6.87 / 5.90 (16) | 10.24 | 7.30 | 17.76 (3) | 0.522 | within `0.10 in` of `parab_orig` |
| `traj_time_2d` (`X_0(Y) = X_1(Y)`) | 30 | 9.96 / 7.29 (11) | 11.82 | 9.94 | 18.51 (3) | 0.651 | loses 2 jumps, higher variance |
| `cam0_y3d_orig` (`orig` `K/R/t` ray mid) | 31 | 11.91 / 9.64 (7) | 18.25 | 14.75 | 15.85 (7) | 1.835 | `orig` `K/R/t` fails (`W3` broken) |
| `cam0_y3d_x1` (`X1` `K/R/t` ray mid) | 31 | 8.97 / 8.49 (11) | 14.20 | 10.77 | 14.98 (5) | 0.767 | `cam1_y3d_x1` `13.43 in`; dis `8.58 in` |
| `fit3_x1` (3D pts `Z(t)=0`) | 26 | 9.96 / 6.37 (12) | 15.05 | 11.18 | 16.58 (5) | 0.557 | drops 6 jumps (`n_common < 4` / sync) |
| `bundle_cy_orig` (`orig` `K/R/t` BA) | 30 | 89.22 / 81.17 (0) | 86.23 | 85.27 | 100.46 (0) | 1.923 | **FAIL** (`orig` `K/R/t` inconsistent) |
| `bundle_cy_x1` (`X1` `K/R/t` const-Y BA) | 30 | 11.31 / 10.37 (9) | 16.12 | 12.71 | 22.72 (2) | 1.224 | hurt by `0–2` frame clock offset |
| `bundle_ly_x1` (`X1` `K/R/t` lin-Y BA) | 30 | 10.71 / 4.24 (17) | 15.87 | 12.72 | 20.21 (3) | 0.614 | strong median (`4.24 in`), noisy tail |

- **`last_n` sensitivity (`n=20` / `n=all`):** `parab_orig` solves `31/31` (`8.09 in` vs `gt0`, `|Y - Y_gt_x1| = 0.505 ft` med) at `n=20` and `30/30` (`8.70` vs `9.70 in` `cam0_105`, `|Y - Y_gt_x1| = 0.489 ft` med) at `n=all`. Cross-view disagreement `|d1 - d0|` drops from `19.68 in` (`frd20` at `Y=10.5`) to `8.58 in` at `Y3d_x1` (and `0.0 in` at `Y_parab`).

## 3. Full `45`-jump comparison (`I1_prefer_cam0` vs `prefer_cam0` + `I10` LOO)

- **Coverage:** Both score **`42/45` jumps `ok`** (`32` two-view `parab_orig` + `8` `camera0` + `2` `camera1`; `3/45` fail-closed `I9`).
- **Vs `gt0`:** `8.898 -> 8.778 in` (`Δ = -0.121 in`, 95% CI `[-2.69, +2.26]`, `13` improved / `19` worsened; `<=6: 23 -> 19`).
- **Vs `judge_in` (pre-`I10` vs post-`I10` LOO):** raw `16.302 -> 18.801 in` (`Δ = +2.499 in`, CI `[+0.69, +4.41]`); after `I10` LOO output trim, `i1_prefer_cam0` reaches **`12.54 in` (`offset`, `17/42 <= 6`) / `12.95 in` (`affine`)** vs `prefer_cam0` **`12.34 in` (`offset`) / `11.05 in` (`scale`, `21/42 <= 6`) / `11.96 in` (`affine`)**.

## 4. Operational takeaway & next step

1. **When `camera1` is used (or cross-view consistency is required), `X_0(Y) = X_1(Y)` (`parab_orig`) is the right `I1` mechanism:** sync-free, `32/32` unique root, `0.517 ft` median `Y` accuracy, cuts `camera1` error by `-12.88 in` (`gt0`) / `-10.56 in` (`gt1`).
2. **When `camera0` is present, `I1` does not beat `prefer_cam0` (`I7`) on `gt0` or `judge_in` today:** `camera0` (`C_x = 10.48 ft`) is insensitive to `Y`, whereas `camera1` (`C_x = 26.09 ft`) carries parabola/contact noise into `Y*` (`d0(Y*)` vs `d0(10.5)`: `13` better / `19` worse). Keep `prefer_cam0` as primary until `I3` (multi-click `GT` / judge re-baseline) and `I12` (calibration) are resolved; use `X1` `K/R/t` (`f = 362.22 / 446.14 px`) whenever 3D ray triangulation is needed.
3. All autonomous items in `out/prebake/pareto/STATE.json` are now **`DONE`**. Remaining items require Colab GPU (`X5`, `I15d` in `out/prebake/pareto/COLAB-REDETECT.md`) or frames / human input (`I12`, `I3` multi-click, `I8`).
