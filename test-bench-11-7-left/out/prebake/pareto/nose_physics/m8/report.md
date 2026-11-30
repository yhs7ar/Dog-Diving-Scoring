# M8 — Physics-Consistency Weighted Quadratic Fit (`_fit_weights`)

**Status:** `DONE` | **Outcome:** `KILLED` (all physics-consistency weightings either degrade `|d - gt|` or lose `>= 2` `<= 5 in` clips; `src/` untouched)

## 1. Per-Point Physics Observability (`diag_m8.py`, `949` Selected Points)
- `tailset_conf` (`p1 / p5 / p50 / p95`): `0.7025 / 0.9120 / 0.9656 / 0.9755`.
- `nose_conf` (`p1 / p5 / p50 / p95`): `0.8609 / 0.9407 / 0.9809 / 0.9884`.
- Angular rate $|\Delta\theta/\Delta t|$ (`p50 / p90 / p95 / p99`): `2.6432 / 8.4191 / 12.6764 / 23.7443 deg/f`; reversed heading ($\vec{b}\cdot\hat{u}_{\text{pool}} < 0$): `5 / 949` points.
- Length deviation $|L - \text{med}(L)| / \text{med}(L)$ (`p50 / p90 / p95 / p99`): `0.0646 / 0.1991 / 0.2652 / 0.4240`.

## 2. Weighted Fit Sweep & 5-Fold Jump-Grouped CV (`run_m8.py`)
All schemes evaluated through `traj_centerline_1.0` weighted least squares + `traj_1_2` centerline crossing on `83` clips / `45` jumps (`legacy_last_n_max_diff = 0.0`).

| Variant | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ (`n=74`) | CI95 | `p(<0)` | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`uniform`)** | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `0.0000` | `—` | `—` | `42/45 (8.8983)` |
| `conf` (`tailset_conf`) | `74/83` | `14.1698` | `9.6545` | `22` | `24` | `0` | `0` | `+0.0273` | `—` | `0.023` | `42/45 (8.9174)` |
| `tnc_p4` (`(tc*nc)^4`) | `74/83` | `14.2636` | `9.3743` | `22` | `26` | `0` | `0` | `+0.1210` | `—` | `0.035` | `42/45 (8.9561)` |
| `L_env_0.25` *(best mean)* | `74/83` | `14.1292` | `9.1882` | `21` | `26` | `2` | `0` | `-0.0134` | `[-0.178, +0.177]` | `0.574` | `42/45 (9.0461)` |
| `theta_20` | `75/83` | `14.1893` | `9.5381` | `20` | `23` | `2` | `0` | `+0.0957` | `[-0.030, +0.254]` | `0.076` | `42/45 (9.0761)` |
| `phys_15_0.20_p4` | `75/83` | `14.3691` | `10.3931` | `21` | `26` | `3` | `0` | `+0.2892` | `[-0.127, +0.813]` | `0.107` | `42/45 (9.5388)` |
| `phys_rec_15_0.20_p4` | `73/83` | `13.4486` | `8.2180` | `27` | `29` | `3` | `2` | `-0.1702` | `—` | `0.733` | `42/45 (8.5974)` |
| **`cv_unsup_ok_rmse`** | `74/83` | `14.2127` | `9.6409` | `20` | `23` | `2` | `0` | `+0.0701` | `[-0.050, +0.222]` | `0.144` | `42/45 (9.0604)` |

## 3. Pareto Gate & Inline Arithmetic Traces
- **`L_env_0.25` vs Baseline:** `14.1292 - 14.1426 = -0.0134 in` (`p(<0) = 0.574`), `le5 = 21 - 22 = -1`, `lost_le5 = 2` (`193908_camera0`, `195309_camera0`), `new_dead = 0`, two-view `9.0461 - 8.8983 = +0.1478 in` (**worse**). Fails `0 lost <= 5 in` gate.
- **`cv_unsup_ok_rmse` (`['theta_20', 'conf', 'theta_20', 'theta_20', 'theta_20']`) vs Baseline:** `14.2127 - 14.1426 = +0.0701 in` (**worse**), `le5 = 20 - 22 = -2`, `lost_le5 = 2` (`193908_camera0`, `195919_camera0`), `new_dead = 0`, `legacy_last_n_max_diff = 0.0`.
- **Verdict:** **`KILLED`** — Down-weighting selected points by keypoint confidence or $(\theta, L)$ smoothness destabilizes the 20-point quadratic lever arm on clean dives (losing `<= 5 in` clips) without improving CV `|d - gt|`. `src/` left untouched.
