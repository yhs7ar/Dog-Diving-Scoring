# M9 — Pitch-Stratified Entry-Parallax Calibration (5-Fold CV)

**Status:** `DONE` | **Outcome:** `KILLED` (every pitch-stratified and pitch-linear variant loses `>= 4` `<= 5 in` clips and none beat the unstratified per-camera constant-bias ablation `const_cam_med`; `src/` untouched)

## 1. Signed-Error & Pitch Observability (`diag_m9.py`, `74` `ok` Clips / `42` Jumps)
- **Overall:** `mean(d - gt) = +5.9151 in`, `med(d - gt) = +5.0404 in`, `mean |d - gt| = 14.1426 in`.
- **`camera0` (`n=40`):** `mean(d - gt) = -3.4415 in`, `med(d - gt) = -0.6305 in`, `mean |d - gt| = 8.3623 in`.
- **`camera1` (`n=34`):** `mean(d - gt) = +16.9229 in`, `med(d - gt) = +17.3311 in`, `mean |d - gt| = 20.9429 in`.
- **Correlations with `d - gt`:** `theta_takeoff` (`r = -0.3894`, `rho = -0.4164`), `theta_entry` (`r = -0.2047`, `rho = -0.3062`), `theta_traj_entry` (`r = +0.0321`, `rho = +0.1656`).
- **Entry-pitch median split (`theta_entry = 11.85°`):** `< 11.85°` (`n=37, 24 jumps`): `mean = +11.4653 in`, `med = +8.2133 in`; `>= 11.85°` (`n=37, 24 jumps`): `mean = +0.3649 in`, `med = +0.9730 in`.

## 2. Jump-Grouped 5-Fold CV Sweep (`run_m9.py`, `min_jumps >= 15`)
All trims are fit strictly on training-fold `ok` clips (`4` folds) and applied to the held-out fold (`legacy_last_n_max_diff = 0.0`).

| Variant | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ (`n=74`) | CI95 | `p(<0)` | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `0.0000` | `—` | `—` | `42/45 (8.8983)` |
| `const_global_med` *(ablation)* | `74/83` | `13.6550` | `10.0893` | `23` | `25` | `11` | `0` | `-0.4875` | `[-1.416, +0.477]` | `0.845` | `42/45 (10.5490)` |
| `const_cam_med` *(no-pitch ablation)* | `74/83` | **`10.9018`** | `7.4949` | `30` | `31` | `2` | `0` | **`-3.2407`** | `[-5.107, -1.185]` | `0.997` | `42/45 (9.1033)` |
| `const_cam_huber` *(no-pitch ablation)* | `74/83` | `11.1139` | `7.2137` | `28` | `32` | `2` | `0` | `-3.0287` | `[-4.963, -0.891]` | `0.995` | `42/45 (9.0819)` |
| `strat2_pool_ent_huber` | `74/83` | `13.2098` | `8.9096` | `18` | `23` | `13` | `0` | `-0.9328` | `[-1.948, +0.056]` | `0.970` | `42/45 (10.6800)` |
| `strat2_cam_take_med` *(best pitch)* | `74/83` | `10.9207` | `7.6801` | `27` | `33` | `9` | `0` | `-3.2219` | `[-5.080, -1.185]` | `0.998` | `42/45 (9.3153)` |
| `strat2_cam_ent_med` | `74/83` | `10.9747` | `7.1633` | `29` | `33` | `7` | `0` | `-3.1679` | `[-4.963, -1.161]` | `0.999` | `42/45 (9.2253)` |
| `lin_shared_ent_ols` | `74/83` | `11.3703` | `7.9705` | `26` | `28` | `7` | `0` | `-2.7723` | `[-4.750, -0.594]` | `0.993` | `42/45 (9.4166)` |
| `lin_shared_ent_huber` | `74/83` | `11.3984` | `7.5871` | `28` | `32` | `4` | `0` | `-2.7441` | `[-4.701, -0.596]` | `0.992` | `42/45 (9.3029)` |
| `lin_cam_ent_huber` | `74/83` | `11.5677` | `7.6857` | `22` | `29` | `4` | `0` | `-2.5749` | `[-4.522, -0.493]` | `0.991` | `42/45 (9.2012)` |
| `lin_cam_take_huber` | `74/83` | `11.6595` | `6.6074` | `27` | `33` | `4` | `0` | `-2.4831` | `[-4.967, +0.159]` | `0.968` | `42/45 (9.7134)` |

## 3. Pareto Gate & Inline Arithmetic Traces
- **`strat2_cam_take_med` (best pitch variant) vs Baseline:** `10.9207 - 14.1426 = -3.2219 in` (`CI95 = [-5.080, -1.185]`, `p(<0) = 0.998`), `le5 = 27 - 22 = +5`, `lost_le5 = 9` (fails `0 lost <= 5 in` gate), `new_dead = 0`, two-view `9.3153 - 8.8983 = +0.4170 in` (**worse**).
- **`strat2_cam_take_med` vs No-Pitch Ablation (`const_cam_med`):** `10.9207 - 10.9018 = +0.0189 in` (**worse** than constant per-camera median trim; `strat2_cam_ent_med` is `10.9747 - 10.9018 = +0.0729 in` worse, and `lin_shared_ent_huber` is `11.3984 - 10.9018 = +0.4966 in` worse).
- **Root cause of `lost_le5`:** Even `const_cam_med` loses `2` `<= 5 in` clips (`191808_camera0`, `193304_camera1`), and `lin_cam_ent_huber` loses `4` (`191551_camera0`, `193304_camera1`, `195309_camera0`, `195919_camera0`). Because `camera1` has `+16.92 in` mean bias while `193304_camera1` is already `<= 5 in`, any additive trim pushes well-calibrated clips out of `<= 5 in`, and `camera0` two-view error worsens (`8.8983 -> 9.1033..9.7134 in`).
- **Verdict:** **`KILLED`** — Pitch stratification adds no accuracy over a constant per-camera offset and every variant violates the `0 lost <= 5 in` gate and degrades `prefer_cam0` two-view error. `src/` left untouched.
