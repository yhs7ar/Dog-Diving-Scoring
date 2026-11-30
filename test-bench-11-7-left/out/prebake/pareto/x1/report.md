# X1 / I2 — camera1 implied-focal H/K re-solve (f=446.3 px)

Reproducer: `..\test-bench\.venv\Scripts\python.exe out/prebake/pareto/x1/run_x1.py` -> `out/prebake/pareto/x1/metrics.json`.
Suite: all 83 clips (`traj_1_2`, `selection="last_n"`, `n_points="all"`). Control matches standing baseline (`out/prebake/copies/2026-11-25T03-47-16Z/results/2026-11-25T03-47-50.json`) with `max_abs_diff = 0.0` in across all 83 clips.

## Gate

**Verdict: FAIL (I2 killed as the +18 in bias fix).**

| criterion | target | measured (`camera1`, `n=34` ok) | status |
|---|---|---|---|
| far-rung 5 ft spacing re-projection | within 1 % | `e1_f` (`f=446.3`): `4.9995 ft` (0.010 %); `opt_f` (`446.14`): `5.0004 ft` (0.008 %); `route_ap`: `4.9996 ft` (0.008 %); `joint_frt`: `5.0065 ft` (0.130 %) | PASS |
| `\|d - gt\|` drops ≥ 5 in on ≥ 20/34 clips | ≥ 20 / 34 | **0 / 34** across all 4 re-solves (0 / 34 even drop ≥ 2 in) | **FAIL** |
| kill threshold: `\|d - gt\|` falls by < 2 in | < 2 in kills I2 | mean `\|d - gt\|` moves `+0.001` (`e1_f`), `-0.036` (`opt_f`), `-0.027` (`route_ap`), `-0.354` in (`joint_frt`) | **KILLED** |

## Why re-solving H/K at implied focal barely moves any distance

`planes/camera1_2026-11-20_01-48-37.pool.json` (and `camera0_2026-11-20_01-44-19.pool.json`) was built via `A_correspondences` (4-point DLT from the quad corners) with `dist = [0, 0, 0, 0, 0]`. `lens.K` (`f = 960 px`, `source: "assumed"`) was never used to build `H`, and `arc_2d_centerline` never uses `K` or `pose` during scoring (`dist = 0` makes undistort/distort identity). Instead, `H_orig` already encodes `f_implied = 446.14 px` (`camera1`) and `362.22 px` (`camera0`), where `W3` orthonormality drops from `1.0495 -> 0.0080` (`camera1`) and `1.2615 -> 0.0088` (`camera0`). Projecting out that ~0.008 residual changes `H` by fractions of an inch:

| camera | variant | `f` (px) | ortho (`W3` pass) | camera centre `(X, Y, Z)` ft | `mean Δd` vs orig (in) | `max \|Δd\|` (in) | `mean \|d-gt\|` (in) | `≤ 6 in` vs gt |
|---|---|---|---|---|---|---|---|---|
| `camera1` (`n=34`) | `orig` | 960.0 | 1.0495 (False) | `(17.09, 38.76, 1.12)` | — | — | 22.112 | 2 / 34 |
| `camera1` (`n=34`) | `e1_f` | 446.3 | 0.0080 (True) | `(26.09, 28.11, 1.77)` | −0.013 | 0.231 | 22.111 | 2 / 34 |
| `camera1` (`n=34`) | `opt_f` | 446.14 | 0.0080 (True) | `(26.09, 28.10, 1.77)` | +0.038 | 0.291 | 22.148 | 2 / 34 |
| `camera1` (`n=34`) | `route_ap` | 446.3 | 3.7e-16 (True) | `(26.09, 28.10, 1.77)` | +0.026 | 0.263 | 22.139 | 2 / 34 |
| `camera1` (`n=34`) | `joint_frt` | 446.18 | 2.3e-16 (True) | `(25.97, 27.97, 1.76)` | +0.493 | 1.353 | 22.466 | 1 / 34 |
| `camera0` (`n=38`) | `orig` | 960.0 | 1.2615 (False) | `(2.67, 37.26, 1.16)` | — | — | 10.588 | 21 / 38 |
| `camera0` (`n=38`) | `e1_f` | 361.7 | 0.0090 (True) | `(10.49, 26.98, 2.14)` | −0.407 | 1.105 | 10.658 | 21 / 38 |
| `camera0` (`n=38`) | `opt_f` | 362.22 | 0.0088 (True) | `(10.48, 26.998, 2.13)` | −0.552 | 1.360 | 10.673 | 21 / 38 |
| `camera0` (`n=38`) | `route_ap` | 361.7 | 4.2e-16 (True) | `(10.47, 26.997, 2.13)` | −0.644 | 1.269 | 10.673 | 21 / 38 |
| `camera0` (`n=38`) | `joint_frt` | 362.44 | 8.0e-16 (True) | `(9.88, 26.87, 2.05)` | −4.300 | 4.812 | 11.685 | 21 / 38 |

## Where camera1's +18.09 in bias actually comes from

Decomposing `d(Y_c=10.5) - gt_in` into `[d(10.5) - d(Y_gt)]` (the centerline `Y = 10.5 ft` parallax term) plus `[d(Y_gt) - gt_in]` (parabola/contact residual at the true landing `Y_gt`):

- **`camera1` (`n=34`):** GT landings sit at `Y_gt` mean `8.06 ft` / median `8.10 ft` (2.44 ft toward the far bank from `Y_c = 10.5 ft`). Viewed from `camera1`'s down-pool position `C_x = 26.09 ft`, projecting a `Y = 8.06 ft` landing onto `Y = 10.5 ft` shifts `X` toward the camera (`+X`) by **`+17.27 in` mean / `+16.65 in` median** — accounting for **95.5 %** of `camera1`'s `+18.09 in` signed bias! The remaining parabola/contact term `d(Y_gt) - gt` has signed mean **`+0.82 in`** (`|·|` mean `8.86 in`).
- **`camera0` (`n=38`):** GT landings sit at `Y_gt` mean `8.88 ft` / median `9.23 ft`. Because `camera0` sits near mid-pool (`C_x = 10.48 ft`), the `Y`-assumption term averages **`-4.14 in`** (median `+0.16 in`) and parabola/contact is `+2.72 in` (`|·|` mean `10.16 in`).

I2 (`H/K` re-solve at implied focal) fixes `W3` pose consistency for 3D consumers, but **does not fix `camera1`'s +18 in bias**; that bias is `I1` (off-center landing `Y` + `camera1`'s down-pool oblique angle), confirming `I1`/`I7`/`I10` as the relevant downstream levers.

## Next step

Next PENDING autonomous item in `out/prebake/pareto/STATE.json`: **`X3`** (`X3 / I6 — fit RMS residual vs |d-gt| correlation`).
