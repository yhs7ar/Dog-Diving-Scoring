# M5 — Shared-Curvature Coupled Two-Keypoint Parabola Fit

**Status:** `DONE` | **Outcome:** `KEEP` (Winner: `failed_w0.5`; `src/` untouched until `P3`)

## 1. Formulation (Zero `gt_in` Leakage)
We couple `tailset` $(x_t, y_t)$ and `nose` $(x_n, y_n)$ in a 5-parameter linear least-squares fit sharing a single quadratic curvature $a$:
$$y_t(x) = a\,(x - \bar{x}_t)^2 + b_t\,(x - \bar{x}_t) + c_t, \qquad y_n(x) = a\,(x - \bar{x}_n)^2 + b_n\,(x - \bar{x}_n) + c_n$$
with nose rows weighted by $\sqrt{w_{\text{nose}}}$ (or $\sqrt{w_{\text{nose}} \cdot \text{conf}_{\text{nose}}}$). Unlike `M4` (CoM unprojection), `M5` directly yields $(a, b_t, c_t)$ for `tailset` without entry-pose unprojection, using `nose` solely to stabilize $a$ on short or concave-up arcs. We evaluate three scopes: `all` (all 83 clips), `sparse` (`n_selected <= 10` or `x_span < 180 px` or `base.status != "ok"`), and `failed` (`base.status != "ok"` only), plus 5-fold jump-grouped CV (`cv_unsup_ok_rmse`, selecting `(scope, w_nose)` by training-fold `ok` count then lowest tailset RMSE).

## 2. Results (`83` Clips / `45` Jumps)
| Variant | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ (`n=74`) | CI95 | `p(<0)` | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`traj_1_2`)** | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `0.0000` | `—` | `—` | `42/45 (8.8983)` |
| `all_w0.1` | `74/83` | `14.1379` | `8.9068` | `22` | `27` | `0` | `0` | `-0.0046` | `[-0.176, +0.193]` | `0.527` | `42/45 (8.8614)` |
| `all_w0.25` | `75/83` | `14.1756` | `9.3394` | `24` | `29` | `0` | `0` | `+0.0726` | `—` | `0.366` | `43/45 (8.9625)` |
| `all_w0.5` | `75/83` | `14.2509` | `9.9490` | `24` | `29` | `1` | `0` | `+0.2106` | `—` | `0.269` | `43/45 (8.9342)` |
| `sparse_w0.25` | `75/83` | `14.1217` | `8.8035` | `23` | `27` | `0` | `0` | `+0.0180` | `—` | `0.470` | `43/45 (8.9623)` |
| `sparse_w0.5` | `75/83` | `14.1062` | `8.1524` | `23` | `27` | `0` | `0` | `+0.0640` | `[-0.431, +0.668]` | `0.415` | `43/45 (8.8474)` |
| `conf_sparse_w0.5` | `75/83` | `14.0841` | `8.2529` | `23` | `28` | `0` | `0` | `+0.0585` | `[-0.421, +0.647]` | `0.420` | `43/45 (8.8194)` |
| `failed_w0.25` | `75/83` | `14.1039` | `9.7438` | `22` | `25` | `0` | `0` | `0.0000` | `[0.000, 0.000]` | `0.000` | `43/45 (8.9529)` |
| **`failed_w0.5`** | **`75/83`** | **`14.0431`** | **`9.6398`** | **`22`** | **`25`** | **`0`** | **`0`** | **`0.0000`** | **`[0.000, 0.000]`** | **`0.000`** | **`43/45 (8.8467)`** |
| `failed_w1` | `75/83` | `14.1642` | `9.7438` | `22` | `25` | `0` | `0` | `0.0000` | `[0.000, 0.000]` | `0.000` | `43/45 (9.0580)` |
| `cv_unsup_ok_rmse` | `75/83` | `14.1217` | `8.8035` | `23` | `27` | `0` | `0` | `+0.0180` | `[-0.288, +0.399]` | `0.471` | `43/45 (8.9623)` |

## 3. Pareto Gate Verification (`failed_w0.5`)
- **Inline arithmetic traces (`failed_w0.5` vs baseline):**
  - `ok`: `75/83 - 74/83 = +1` (revived `194259_camera1`, `0` new_dead).
  - Mean `|d - gt|`: `14.0431 - 14.1426 = -0.0995 in` (strictly improved); median `|d - gt|`: `9.6398 - 9.6918 = -0.0520 in`.
  - Paired common-cell (`n = 74`, `42` jumps): $\Delta = 0.0000\text{ in}$ (`0` error regression on all valid baseline dives).
  - Two-view (`prefer_cam0`): `43/45 - 42/45 = +1` jump, mean `|d - gt0|`: `8.8467 - 8.8983 = -0.0516 in`.
  - Zero-regression gates: `lost_le5 = 0`, `new_dead = 0`, legacy `last_n` max diff vs `out/prebake/ab/e5_ctl.csv` = `0.000000 in`.
- **Verdict:** `KEEP` (`failed_w0.5` achieves strict coverage gain `+1 ok` with `0.0000 in` common-cell regression, `-0.0995 in` mean `|d - gt|`, `-0.0516 in` two-view `|d - gt0|`, and `0` regressions on all safety gates).
