# M1 — Pool-Parallel Takeoff Angle & Launch-Speed Ballistic Prior

**Status:** `DONE` | **Outcome:** `KEEP` (Winner: `both_spd_sp_l200_l1.0`)

## 1. Formulation (Zero `gt_in` Leakage)
On sparse, short-span, or baseline-failed arcs (`n_selected <= 10` or `x_span < 180 px` or baseline `status != "ok"`), we regularize the shifted pixel-space quadratic $y(x) = a_p (x - x_0)^2 + b_p (x - x_0) + c_p$ with two unsupervised training-fold physics priors:
1. **Takeoff-angle slope prior ($\lambda_\theta = 200$):** Body pitch $\theta_{\text{body}}$ from the first 3 selected `(nose, tailset)` pairs projected onto $(\hat{u}_{\text{pool}}, \hat{v}_{\text{up}})$, shifted by the training-fold median pitch-to-velocity offset $\Delta\theta_{\text{cam}}$ (from well-conditioned $n \ge 12, a > 0$ fits; zero `gt_in` used), converted to image slope $s_0 = d_y / d_x$.
2. **Launch-speed gravity curvature prior ($\lambda_a = 1.0$, scaled by $10^4$):** Apparent pixel gravity $g_{\text{eff,cam}} = \text{median}(a \cdot v_{0,x}^2)$ from training-fold $n \ge 12, a > 0$ fits, giving $a_{\text{prior}} = g_{\text{eff,cam}} / v_{0,x}^2$ where $v_{0,x} = |x_k - x_0| / \Delta t$ over the first $\le 3$ frames.

## 2. Jump-Grouped 5-Fold CV Results (`83` Clips / `45` Jumps)
| Variant | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ (`n=74`) | CI95 | `p(<0)` | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`traj_1_2`)** | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `0.0000` | `—` | `—` | `42/45 (8.8983)` |
| `slope_sparse_l100` | `77/83` | `14.4969` | `—` | `23` | `—` | `1` | `0` | `+0.3936` | `[-0.322, +1.607]` | `—` | `43/45 (10.0183)` |
| `curv_spd_sp_l0.25` | `80/83` | `13.6511` | `9.2719` | `24` | `26` | `0` | `0` | `-1.2114` | `[-3.316, +0.246]` | `0.942` | `44/45 (7.5521)` |
| `curv_spd_sp_l1.0` | `82/83` | `13.9701` | `8.4787` | `28` | `32` | `0` | `0` | `-1.4703` | `[-3.821, +0.316]` | `0.941` | `44/45 (8.2474)` |
| `both_spd_sp_l100_l1.0` | `82/83` | `13.8355` | `8.4611` | `28` | `31` | `0` | `0` | `-1.4652` | `[-3.801, +0.288]` | `0.945` | `44/45 (7.9662)` |
| **`both_spd_sp_l200_l1.0`** | **`82/83`** | **`13.7282`** | **`8.4441`** | **`28`** | **`31`** | **`0`** | **`0`** | **`-1.4642`** | **`[-3.757, +0.254]`** | **`0.948`** | **`44/45 (7.7377)`** |

## 3. Pareto Gate Verification (`both_spd_sp_l200_l1.0`)
- **Primary metric `|d - gt|`:** `13.7282 in` vs `14.1426 in` (`-0.4144 in` overall even with `+8` hard clips revived); median `8.4441 in` vs `9.6918 in` (`-1.2477 in`); paired common-cell (`n = 74`) $\Delta = -1.4642\text{ in}$ (`p(<0) = 0.948`, CI95 `[-3.757, +0.254]`).
- **Coverage & precision:** `74/83 -> 82/83` (`+8` revived), `<=5 in: 22 -> 28` (`+6`), `<=6 in: 25 -> 31` (`+6`), two-view `42/45 (8.8983 in) -> 44/45 (7.7377 in)`.
- **Zero-regression gates:** `lost_le5 = 0`, `new_dead = 0`, legacy `last_n` max diff vs `out/prebake/ab/e5_ctl.csv` = `0.000000 in` (`src/` untouched until `P3`).
