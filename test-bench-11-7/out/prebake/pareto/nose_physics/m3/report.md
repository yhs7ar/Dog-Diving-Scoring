# M3 — Deformation-Aware Nose–Tailset Length Continuity Envelope

**Status:** `DONE` | **Outcome:** `KILLED` (No jump-cluster bootstrap support; aggressive filtering harms genuine body-deformation frames; `src/` untouched)

## 1. Hypothesis & Tested Variants
In `P0`, relative nose–tailset length spikes $|L - \text{med}_3(L)| / \text{med}_3(L) > 40\%$ separated manual deselections from accepted rows (`60.0%` precision, `1.7%` recall). `M3` tests whether filtering or down-weighting length-discontinuity frames—via frame-to-frame $|\Delta L / (\Delta f \cdot L)|$ (`dL_rel`), 3- and 5-frame local medians (`med3_rel`, `med5_rel`), or a Huber-robust linear envelope (`env_rel`)—improves `traj_1_2` (`flight_run_drop`, `n_points=20`):
- **Pre-selection drop (`pre_*`):** drop flagged frames before `flight_run_drop` (fallback if `< 6` remain).
- **Post-selection drop (`sel_*`):** drop flagged frames inside `sel` (fallback if `< 6` remain).
- **Discrete / continuous down-weight (`wt_*`, `cont_*`):** down-weight flagged frames (`w=0.1`) or apply Gaussian envelope weights $\exp(-0.5 (r/\tau)^2)$ in weighted quadratic least squares.

## 2. Results (`83` Clips / `45` Jumps)
| Variant | Chg | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ (`n=74`) | CI95 | `p(<0)` | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`traj_1_2`)** | `0` | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `0.0000` | `—` | `—` | `42/45 (8.8983)` |
| `pre_med3_0.40` | `2` | `74/83` | `14.1340` | `9.6918` | `22` | `25` | `0` | `0` | `-0.0085` | `[-0.048, +0.022]` | `0.608` | `42/45 (8.9112)` |
| `pre_med3_0.25` | `6` | `75/83` | `14.5771` | `9.1703` | `22` | `25` | `0` | `0` | `-0.0230` | `[-0.099, +0.061]` | `0.723` | `42/45 (8.9469)` |
| `pre_env_0.30` | `9` | `74/83` | `14.1040` | `9.6918` | `22` | `26` | `0` | `0` | `-0.0386` | `[-0.130, +0.056]` | `0.794` | `42/45 (8.8825)` |
| `pre_env_0.20` | `21` | `72/83` | `14.3748` | `9.9127` | `22` | `25` | `2` | `2` | `-0.0552` | `—` | `0.654` | `42/45 (9.1072)` |
| `sel_med3_0.25` | `6` | `75/83` | `14.5866` | `9.1703` | `22` | `25` | `0` | `0` | `-0.0133` | `[-0.098, +0.095]` | `0.597` | `42/45 (8.9639)` |
| `sel_env_0.30` | `4` | `74/83` | `14.1272` | `9.6918` | `22` | `25` | `0` | `0` | `-0.0153` | `[-0.083, +0.058]` | `0.670` | `42/45 (8.9235)` |
| `sel_dL_0.25` | `17` | `73/83` | `14.1265` | `9.1703` | `22` | `26` | `0` | `1` | `-0.0764` | `—` | `0.988` | `42/45 (8.8424)` |
| `wt_env_0.20_0.1` | `17` | `74/83` | `14.7302` | `10.1007` | `23` | `26` | `1` | `0` | `+0.5876` | `—` | `0.213` | `42/45 (10.1622)` |
| `cont_env_0.25` | `83` | `74/83` | `14.1336` | `9.1882` | `21` | `26` | `2` | `0` | `-0.0089` | `—` | `0.557` | `42/45 (9.0572)` |

## 3. Pareto Gate Verdict (`KILLED`)
- **Inline arithmetic traces (`pre_env_0.30` & `pre_med3_0.25` vs baseline):**
  - `pre_env_0.30`: Mean `|d - gt| = 14.1040 - 14.1426 = -0.0386 in` (`9` clips changed, `74/83` ok, `<=5 in: 22 -> 22`, `<=6 in: 25 -> 26`, `p(<0) = 0.79375`, CI95 `[-0.1296, +0.0561]` straddles `0`); two-view `8.8825 - 8.8983 = -0.0158 in`.
  - `pre_med3_0.25`: Revives `191638_camera1` (`74/83 -> 75/83`, `+1` ok), but its `~48.4 in` error increases unconditional mean `|d - gt|` (`14.5771 - 14.1426 = +0.4345 in`) and two-view error (`8.9469 - 8.8983 = +0.0486 in`), while paired common-cell $\Delta = -0.0230 in$ (`p(<0) = 0.72325`, CI95 `[-0.0987, +0.0610]`).
  - Legacy `last_n` max diff vs `out/prebake/ab/e5_ctl.csv`: `0.000000 in`.
- **Root cause:** `trajectory.assemble()` + `flight_run_drop` already exclude gross $L(t)$ outliers, and residual $15\%\text{--}30\%$ length variations reflect genuine dog body tuck/extension and foreshortening rather than bad `tailset` coordinates—so tighter $L(t)$ filtering drops valid arc frames (`lost5 >= 1`, `new_dead >= 1`), while loose filtering (`>= 0.30`) has no bootstrap-supported gain.
