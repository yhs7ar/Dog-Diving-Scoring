# X3 / I6 — fit RMS residual vs `|d - gt|` correlation

Reproducer: `..\test-bench\.venv\Scripts\python.exe out/prebake/pareto/x3/run_x3.py` -> `out/prebake/pareto/x3/metrics.json`.
Suite: all 83 clips × 6 windows (`498` cells, `378` `ok`) on `traj_1_2` (`selection="last_n"`), plus `flight_run_drop` (`388` `ok`). Recomputing `rms_px` from stored `fit.coeffs` + `fit.selected_px` matches `results/2026-11-25T03-47-50.json` to `7.13e-13 px`, and a full bake-level rerun via `registry.run("traj_1_2", ...)` reproduces `distance_in` (`max_diff = 0.0`), `rms_px` (`max_diff = 0.0`), and `status` (`0/498` mismatches).

## Gate

**Verdict: FAIL — I6 killed (`r = +0.0477 < 0.4`).**

| slice | `n` | Pearson `r` (`rms_px`, `\|d-gt\|`) | 95 % CI | Spearman `rho` | status vs gate (`>=0.5` keep, `<0.4` kill) |
|---|---|---|---|---|---|
| **All `ok` cells (`last_n`)** | **378** | **+0.0477** | `[-0.053, +0.148]` | **−0.0397** | **KILLED** |
| All `ok` (`dof`-adj `sqrt(SSE/(n-3))`) | 378 | +0.0640 | `[-0.037, +0.164]` | −0.0300 | KILLED |
| All `ok` vs `\|d - judge\|` | 378 | +0.0032 | `[-0.098, +0.104]` | −0.0507 | KILLED |
| All `ok` (`flight_run_drop`) | 388 | −0.0220 | `[-0.121, +0.078]` | −0.0584 | KILLED |
| Clip-level `M2` best-of-6 | 79 | +0.0491 | `[-0.174, +0.267]` | +0.0078 | KILLED |
| `camera0` (all windows) | 209 | +0.0299 | `[-0.106, +0.165]` | −0.1145 | KILLED |
| `camera1` (all windows) | 169 | +0.0507 | `[-0.101, +0.200]` | −0.0903 | KILLED |
| `win = 4` / `6` / `8` | 48 / 53 / 62 | +0.2632 / −0.0215 / −0.1574 | — | +0.044 / −0.067 / −0.034 | KILLED |
| `win = 12` / `20` / `all` | 70 / 73 / 72 | −0.1075 / +0.0109 / +0.3074 | — | −0.000 / −0.068 / −0.084 | KILLED |
| Baseline `pixel_error_px` vs `\|d-gt\|` (N14) | 378 | +0.6988 | `[+0.643, +0.747]` | +0.4706 | (post-hoc GT click error, not deployable) |

## Why `rms_px` does not carry `|d - gt|`

1. **Low-RMS sparse/extrapolated failures:** A 3-parameter parabola over `n = 4..6` points fits tightly (`win=4` median `rms_px = 0.74 px`) even when the arc is short or misaligned, producing huge landing errors (`192953_camera0`, `n=4`, `rms_px = 0.81 px`, `|d - gt| = 81.66 in`).
2. **Threshold cuts hurt rather than help:** Filtering `rms_px <= 1.0 px` (`74/378` kept) *worsens* `mean |d - gt|` from `15.42 in` (`33.1 % <= 6 in`) to `19.71 in` (`27.0 % <= 6 in`); `<= 2.0 px` (`164/378`) gives `16.66 in` (`32.3 % <= 6 in`), and `<= 5.0 px` (`338/378`) leaves `15.21 in` (`34.0 % <= 6 in`). This confirms `src/test_bench/scoring/traj_1_2.py:34` (`resid_reject_px` rejected).
3. **`win=all` Pearson `+0.3074` is a two-clip outlier effect:** Spearman `rho` at `win=all` is `−0.0841`; Pearson is pulled up solely by `195818_camera0` (`rms=19.27 px`, `|d-gt|=81.48 in`) and `195818_camera1` (`rms=15.65 px`, `|d-gt|=47.67 in`).
4. **Dominated by `Y = 10.5` parallax & entry extrapolation:** Even after subtracting each clip's `Y = 10.5 ft` parallax term (`|d(Y_gt) - gt_in|`), overall `r(rms_px, |d(Y_gt) - gt_in|) = +0.1901` (`rho = +0.0586`). Meanwhile `r(rms_px, pixel_error_px) = +0.2215` (`rho = +0.0339`), showing that in-fit pixel scatter barely translates to entry-point pixel error.

## Trajectory "cone" diagnostic (`cone_sigma_in`)

Propagating `(hat_sigma^2 (U^T U)^{-1})` via the parabola-centerline Jacobian into crossing-distance standard deviation `cone_sigma_in` (for `n > 3`) captures extrapolation leverage that `rms_px` misses: overall `r(cone_sigma_in, |d - gt|) = +0.3584` (`rho = +0.3162`, `n=378`), `win=all` `r = +0.6044` (`rho = +0.3445`, `n=72`), and `camera0` `win=all` `r = +0.8299` (`rho = +0.3789`, `n=38`). However, overall `cone_sigma_in` (`0.358`) still falls short of `0.5` because `camera1` (`r = +0.1989`) is dominated by `Y`-centerline parallax (`I1`), not parabola fit variance. If a UI error-cone band is ever displayed, it must propagate the Jacobian (`cone_sigma_in`), not threshold raw `rms_px`.

## Next step

Next PENDING autonomous item in `out/prebake/pareto/STATE.json`: **`I4`** (`I4 — deterministic window policy vs answer-key best-of-6`).
