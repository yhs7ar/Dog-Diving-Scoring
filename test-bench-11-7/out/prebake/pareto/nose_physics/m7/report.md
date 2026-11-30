# M7 — Apparent Body-Length Perspective Scale for Lateral Offset `Y`

**Status:** `DONE` | **Outcome:** `KILLED` (`L`-based perspective cues degrade relative to constant `Y` ablation `const_cam1_s0.5`; `src/` untouched)

## 1. Geometry & Observability Diagnostic (`diag_m7.py`)
- **Camera positions (`-R^T t`):** `camera0 = [2.67, 37.26, 1.16] ft`, `camera1 = [17.09, 38.76, 1.12] ft` — both cameras sit on the **same side** of the pool (`Y ≈ 37.3–38.8 ft`).
- **Two-view ratio $L_{\text{cam0}} / L_{\text{cam1}}$:** Because both cameras are at nearly the same `Y`, $\log(L_{\text{med},0} / L_{\text{med},1})$ has near-zero correlation with `I1`-triangulated `Y_star` (`n = 32`: Pearson `r = -0.0600`, Spearman `rho = -0.0257`; entry ratio `r = +0.0293`, `rho = -0.0271`).
- **Lateral sensitivity $\partial X / \partial Y$:** `camera0` median `+0.557 in/ft` (`[-6.874, +4.531]`); `camera1` median **`+9.015 in/ft`** (`[+2.241, +13.107]`).
- **`I1` triangulated `Y_star` (`n = 32`):** p10 / p50 / p90 = `5.68 / 8.40 / 11.41 ft` (vs `10.5 ft` centerline).

## 2. 5-Fold Jump-Grouped CV Results (`83` Clips / `45` Jumps, Zero `gt_in` Leakage)
Training folds fit `Y_hat` from `I1` `Y_star` (`2.0 <= Y_star <= 19.0 ft`) using: `const` (median `Y_star`, **no `L` feature**), `lrat` ($\log(L_{\text{entry}}/L_{\text{takeoff}})$), `lmed` ($\log L_{\text{med}}$), or `both`, shrunk toward `10.5 ft` by `s in {0.5, 1.0}` and applied to `all`, `cam1`, or `highsens` (`|dX/dY| >= 3.0 in/ft`).

| Variant | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ (`n=74`) | CI95 | `p(<0)` | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`traj_1_2`)** | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `0.0000` | `—` | `—` | `42/45 (8.8983)` |
| `const_all_s0.5` *(no-L ablation)* | `74/83` | `11.7981` | `6.4444` | `29` | `35` | `8` | `0` | `-2.3445` | `[-3.379, -1.205]` | `1.000` | `42/45 (9.0332)` |
| `const_cam1_s0.5` *(no-L ablation)* | `74/83` | `11.8240` | `6.6290` | `30` | `34` | `0` | `0` | `-2.3186` | `[-3.306, -1.234]` | `1.000` | `42/45 (9.0788)` |
| `lrat_all_s0.5` | `74/83` | `11.9049` | `7.1283` | `27` | `32` | `8` | `0` | `-2.2377` | `[-3.444, -0.913]` | `1.000` | `42/45 (9.1119)` |
| `lrat_cam1_s0.5` | `74/83` | `11.9148` | `7.1111` | `28` | `32` | `0` | `0` | `-2.2278` | `[-3.305, -1.058]` | `1.000` | `42/45 (9.1293)` |
| **`lmed_cam1_s0.5`** *(best L)* | `74/83` | `11.8827` | `6.6701` | `29` | `32` | `0` | `0` | `-2.2599` | `[-3.248, -1.186]` | `1.000` | `42/45 (9.0943)` |
| `lmed_cam1_s1.0` | `74/83` | `11.4557` | `6.8373` | `30` | `33` | `1` | `0` | `-2.6868` | `[-4.620, -0.590]` | `0.993` | `42/45 (9.2908)` |
| `both_cam1_s0.5` | `74/83` | `11.8833` | `6.8259` | `29` | `33` | `0` | `0` | `-2.2592` | `[-3.314, -1.106]` | `1.000` | `42/45 (9.1220)` |

## 3. Pareto Gate & Attribution Analysis
- **Inline arithmetic traces (`lmed_cam1_s0.5` vs `const_cam1_s0.5` ablation and baseline):**
  - vs Baseline: `11.8827 - 14.1426 = -2.2599 in` (`lost_le5 = 0`, `new_dead = 0`, `legacy_last_n_max_diff = 0.0`).
  - vs `const_cam1_s0.5` (same `Y_star` mean without `L`): `11.8827 - 11.8240 = +0.0587 in` (**worse**), `le5 = 29 - 30 = -1`, `le6 = 32 - 34 = -2`; `lrat_cam1_s0.5` is `+0.0908 in` worse (`11.9148 - 11.8240`).
  - Two-view (`prefer_cam0`): `42/45 (9.0943)` vs baseline `42/45 (8.8983)` (`+0.1960 in` worse).
- **Verdict:** **`KILLED`** — Apparent body-length perspective cues (`L_cam0/L_cam1`, `L_entry/L_takeoff`, `L_med`) add noise and degrade `|d - gt|` relative to the no-`L` constant-`Y` ablation (`const_cam1_s0.5`, which is an `I1` centerline-`Y` bias rather than a body-length perspective cue). `src/` left untouched.
