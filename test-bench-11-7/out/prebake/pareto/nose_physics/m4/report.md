# M4 — Center-of-Mass Parabolic Fit & Entry-Pose Unprojection

**Status:** `DONE` | **Outcome:** `KILLED` (CoM parabola reduces 2D fit RMSE from `~3.10 px` to `2.64 px` at $\alpha=0.5$, but entry-pose unprojection increases `|d - gt|` across all $\alpha \in [0.1, 0.6]$ and causes `lost_le5 >= 1`, `new_dead >= 1`; `src/` untouched)

## 1. Hypothesis & Formulation
Because a dog rotates in flight, its Center of Mass $\vec{p}_{\text{CoM}}(t) = (1 - \alpha)\,\text{tailset}(t) + \alpha\,\text{nose}(t)$ follows a cleaner ballistic parabola than `tailset` alone. Across all `949` selected points in `83` clips, `nose` is present in `949/949` (`100.0%`). After fitting $y_{\text{CoM}}(x) = a x^2 + b x + c$, we unproject back to `tailset` using the entry body vector $\vec{b}_{\text{entry}} = (\Delta x, \Delta y)$ (`last3_med`, `last1`, or `all_med`):
$$y_{\text{tail}}(x) = y_{\text{CoM}}(x + \alpha\Delta x) - \alpha\Delta y = a x^2 + (2 a \alpha\Delta x + b) x + (a(\alpha\Delta x)^2 + b\alpha\Delta x + c - \alpha\Delta y)$$
We also tested `pre_shift` (`flight_run_drop` on CoM points), `sel_noshift_a0.3` (ablation without unprojection), and `cv_unsup_rmse` (5-fold CV choosing $\alpha$ minimizing training-fold CoM parabola RMSE, zero `gt_in` leakage).

## 2. Results (`83` Clips / `45` Jumps)
| Variant | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ | CI95 | `p(<0)` | RMSE (`px`) | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`traj_1_2`)** | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `0.0000` | `—` | `—` | `—` | `42/45 (8.8983)` |
| `sel_shift_a0.1` | `73/83` | `14.3261` | `10.0402` | `21` | `26` | `1` | `1` | `+0.1233` | `[-0.144, +0.450]` | `0.207` | `3.1014` | `42/45 (9.0577)` |
| `sel_shift_a0.2` | `74/83` | `14.9275` | `10.7294` | `23` | `25` | `1` | `1` | `+0.2874` | `[-0.207, +0.897]` | `0.156` | `2.8962` | `43/45 (10.1450)` |
| `sel_shift_a0.3` | `73/83` | `14.5977` | `10.0866` | `23` | `25` | `2` | `2` | `+0.5027` | `[-0.177, +1.360]` | `0.095` | `2.7502` | `43/45 (9.5985)` |
| `sel_shift_a0.5` | `73/83` | `15.0990` | `10.7263` | `21` | `23` | `5` | `2` | `+0.9595` | `[-0.102, +2.295]` | `0.045` | `2.6427` | `43/45 (10.2237)` |
| `sel_last1_a0.3` | `73/83` | `14.5339` | `10.4156` | `26` | `29` | `2` | `2` | `+0.4042` | `[-0.264, +1.279]` | `0.144` | `2.7502` | `43/45 (9.5560)` |
| `sel_noshift_a0.3` | `73/83` | `21.8854` | `17.2917` | `6` | `8` | `22` | `2` | `+7.7084` | `[+5.533, +9.791]` | `0.000` | `2.7502` | `43/45 (16.1327)` |
| `cv_unsup_rmse` | `73/83` | `14.8691` | `10.7263` | `22` | `25` | `3` | `2` | `+0.7264` | `[-0.191, +1.838]` | `0.073` | `—` | `43/45 (9.9563)` |

## 3. Pareto Gate Verdict (`KILLED`)
- **Inline arithmetic traces (`sel_shift_a0.1`, `sel_shift_a0.2`, `cv_unsup_rmse` vs baseline):**
  - `sel_shift_a0.1`: Mean `|d - gt| = 14.3261 - 14.1426 = +0.1835 in` (`73/83` ok, `-1` vs `74/83`), `<=5 in: 21 - 22 = -1`, `lost_le5 = 1`, `new_dead = 1`, paired $\Delta = +0.1233\text{ in}$ (`n = 73`, `p(<0) = 0.207`).
  - `sel_shift_a0.2`: Mean `|d - gt| = 14.9275 - 14.1426 = +0.7849 in`, `74/83` ok (`1` revived, `1` new_dead), `lost_le5 = 1`, paired $\Delta = +0.2874\text{ in}$ (`n = 73`, `p(<0) = 0.156`), two-view `10.1450 - 8.8983 = +1.2467 in`.
  - `cv_unsup_rmse` (folds chose $\alpha \in \{0.5, 0.5, 0.5, 0.4, 0.4\}$): Mean `|d - gt| = 14.8691 - 14.1426 = +0.7265 in`, `73/83` ok, `lost_le5 = 3`, `new_dead = 2`, paired $\Delta = +0.7264\text{ in}$ (`n = 72`, `p(<0) = 0.073`).
  - Legacy `last_n` max diff vs `out/prebake/ab/e5_ctl.csv`: `0.000000 in`.
- **Root cause:** Although $\vec{p}_{\text{CoM}}$ at $\alpha \approx 0.5$ yields the lowest 2D parabola RMSE (`2.6427 px`), unprojecting back to `tailset` injects $\alpha \cdot \vec{b}_{\text{entry}}$ noise and static-pose bias at water entry, degrading `|d - gt|` and killing `1–2` valid baseline cells.
