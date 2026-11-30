# M6 — Dual-Regime (Tailset-First vs Nose-First) Splash Cutoff

**Status:** `DONE` | **Outcome:** `KILLED` (`src/` untouched)

## 1. Formulation (Zero `gt_in` Leakage)
We test dual-regime splash-cutoff rules closing `flight_run_drop` without touching `ground_truth.json`:
1. **Entry regime:** From the last 2 posture-valid frames of `sel`, classify `nose_first` (`y_nose >= y_tailset`, `3/83` clips) vs `tailset_first` (`y_tailset > y_nose`, `80/83` clips).
2. **Cutoff triggers (scanning `i >= 5`):**
   - Pool-parallel deceleration / stall / reversal: $v_u[i] < \alpha \cdot \text{med}(v_u)$, with $\alpha = \alpha_{\text{tail}}$ (`0.0, 0.20, 0.35, 0.50`) for `tailset_first` and $\alpha = \alpha_{\text{nose}}$ (`0.0` in dual-regime) for `nose_first`.
   - Pitch kink (tailset-first only): $\theta[i] - \theta[i-1] < -\tau_\theta$ (`15°` or `20°`) paired with $v_u[i] < 0.75 \cdot \text{med}(v_u)$.
3. **Modes:** `sel_cut` truncates `sel[:cut]` and refits `traj_1_2` (`selection="all"`); `pre_cut` drops frames `>= sel[cut].frame` before `flight_run_drop`; `cv_unsup_ok_rms` selects `(alpha_tail, alpha_nose, kink_deg, dual_regime, mode)` per 5-fold jump-grouped training fold by `(n_ok, -mean_rms_px)`.

## 2. Results (`83` Clips / `45` Jumps)
| Variant | Chg | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ | CI95 | `p(<0)` | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`traj_1_2`)** | `0` | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `0.0000` | `—` | `—` | `42/45 (8.8983)` |
| `pre_rev_only` | `8` | `74/83` | `15.2091` | `10.1363` | `20` | `23` | `3` | `1` | `+0.9398` | `[+0.023, +2.381]` | `0.000` | `42/45 (9.4436)` |
| `sel_rev_only` | `8` | `73/83` | `15.3595` | `10.3931` | `19` | `22` | `3` | `2` | `+1.0933` | `[+0.023, +2.923]` | `0.000` | `42/45 (11.0166)` |
| `sel_a0.20_nodual` | `9` | `72/83` | `15.0787` | `10.1363` | `19` | `22` | `3` | `3` | `+1.1087` | `[+0.023, +2.979]` | `0.000` | `42/45 (11.0166)` |
| `sel_dual_a0.35_n0.0` | `11` | `72/83` | `15.7158` | `11.3494` | `18` | `21` | `4` | `3` | `+1.7548` | `[+0.150, +4.109]` | `0.000` | `42/45 (12.1088)` |
| `sel_dual_a0.35_k20` | `12` | `72/83` | `15.5969` | `10.1363` | `18` | `21` | `4` | `3` | `+1.6343` | `[+0.010, +4.018]` | `0.022` | `42/45 (12.1088)` |
| `sel_dual_a0.50_k20` | `21` | `69/83` | `17.0211` | `10.3931` | `15` | `18` | `7` | `6` | `+3.6024` | `[+0.669, +7.488]` | `0.004` | `41/45 (15.2374)` |
| `pre_dual_a0.35_k20` | `12` | `73/83` | `16.5108` | `9.8795` | `19` | `22` | `4` | `2` | `+2.5555` | `[+0.010, +6.911]` | `0.022` | `42/45 (12.3948)` |
| `cv_unsup_ok_rms` | `—` | `72/83` | `15.5959` | `10.1363` | `18` | `21` | `4` | `3` | `+1.6332` | `[+0.009, +4.017]` | `0.024` | `42/45 (12.1071)` |

## 3. Pareto Gate & Physics Diagnosis
- **Inline arithmetic traces (`pre_rev_only`, least-bad variant, vs baseline):**
  - `ok`: `74/83 - 74/83 = 0` (`revived = ["193524_camera0"]`, `new_dead = ["191230_camera0"]`).
  - Mean `|d - gt|`: `15.2091 - 14.1426 = +1.0665 in` (regression); median `|d - gt|`: `10.1363 - 9.6918 = +0.4445 in`.
  - Paired common-cell (`n = 73`, `41` jumps): $\Delta = +0.9398\text{ in}$, `CI95 = [+0.0233, +2.3812]`, `p(<0) = 0.000`.
  - `<= 5 in`: `20 - 22 = -2` (`lost_le5 = ["191230_camera0", "194756_camera0", "195919_camera0"]`).
  - `cv_unsup_ok_rms`: `ok = 72/83 (-2)`, mean `|d - gt| = 15.5959 (+1.4533 in)`, paired $\Delta = +1.6332\text{ in}$, `lost_le5 = 4`, `new_dead = 3`.
  - Legacy `last_n` max diff vs `out/prebake/ab/e5_ctl.csv`: `0.000000 in`.
- **Why it failed:** Truncating trailing deceleration/kink frames removes the terminal water-contact anchor points (`191230_camera0`, `194756_camera0`, `195919_camera0`), forcing the parabola to extrapolate into the water with higher variance.
- **Verdict:** `KILLED` (`src/` untouched; failed every Pareto gate).
