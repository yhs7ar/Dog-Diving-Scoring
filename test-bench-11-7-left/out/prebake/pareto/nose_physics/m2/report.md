# M2 — Angular-Momentum Pitch Continuity & Reversed-Heading Gate

**Status:** `DONE` | **Outcome:** `KILLED` (No jump-cluster bootstrap support; `0` coverage gain; `src/` untouched)

## 1. Hypothesis & Tested Variants
In `P0`, reversed heading ($\vec{b}\cdot\hat{u}_{\text{pool}} < 0$) and large frame-to-frame pitch jumps ($|\Delta\theta/\Delta t| > 35^\circ/\text{f}$) separated manual deselections from accepted rows (`59.4%` and `39.1%` precision). `M2` tests whether filtering or down-weighting those frames among accepted detections improves `traj_1_2` (`flight_run_drop`, `n_points=20`):
- **Pre-selection drop (`rev_pre_drop`, `comb_pre_drop`):** drop flagged frames before `flight_run_drop` (fallback to unfiltered if `< 6` remain).
- **Post-selection drop (`*_sel_drop`):** drop flagged frames inside `sel` (`rev`, `|\Delta\theta/\Delta f| > \tau`, or 3-frame circular-median residual `med3 > \tau`, $\tau \in \{20^\circ, 35^\circ, 50^\circ\}$; fallback if `< 6` remain).
- **Post-selection down-weight (`*_wt`):** down-weight flagged frames to $w \in \{0.1, 0.25\}$ in weighted quadratic least squares.

## 2. Results (`83` Clips / `45` Jumps)
| Variant | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ (`n=74`) | CI95 | `p(<0)` | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`traj_1_2`)** | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `0.0000` | `—` | `—` | `42/45 (8.8983)` |
| `rev_pre_drop` | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `+0.0000` | `—` | `0.346` | `42/45 (8.8984)` |
| `rev_sel_drop` | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `+0.0000` | `—` | `0.346` | `42/45 (8.8984)` |
| `rev_wt_0.1` | `74/83` | `14.1428` | `9.6918` | `22` | `25` | `0` | `0` | `+0.0002` | `—` | `0.346` | `42/45 (8.8987)` |
| `dth_sel_drop_20` | `74/83` | `14.2165` | `9.6918` | `21` | `24` | `1` | `0` | `+0.0740` | `—` | `0.154` | `42/45 (9.0326)` |
| `dth_sel_drop_35` | `74/83` | `14.1456` | `9.6918` | `22` | `25` | `0` | `0` | `+0.0030` | `—` | `0.000` | `42/45 (8.9036)` |
| `med3_sel_drop_35` | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `+0.0000` | `—` | `0.346` | `42/45 (8.8984)` |
| `comb_sel_drop_35` | `74/83` | `14.1394` | `9.5871` | `22` | `25` | `0` | `0` | `-0.0032` | `[-0.014, +0.004]` | `0.629` | `42/45 (8.8927)` |
| `comb_wt_35_0.1` | `74/83` | `14.1418` | `9.6743` | `22` | `25` | `0` | `0` | `-0.0008` | `—` | `0.538` | `42/45 (8.8969)` |

## 3. Pareto Gate Verdict (`KILLED`)
- **Inline arithmetic traces (`comb_sel_drop_35` vs baseline):**
  - Mean `|d - gt|`: `14.1394 - 14.1426 = -0.0032 in` (noise-level; `p(<0) = 0.62925`, CI95 `[-0.0140, +0.0043]` straddles `0`).
  - Coverage: `74/83 -> 74/83` (`+0` revived, `0` new dead); `<=5 in: 22 -> 22` (`0` gained, `0` lost); `<=6 in: 25 -> 25`.
  - Two-view `prefer_cam0`: `42/45` (`8.8927 in - 8.8983 in = -0.0056 in`).
  - Legacy `last_n` max diff vs `out/prebake/ab/e5_ctl.csv`: `0.000000 in`.
- **Root cause:** `trajectory.assemble()` + `flight_run_drop` already exclude almost all reversed-heading and pitch-jump frames from the scored arc, leaving virtually no residual signal on the `74` `ok` clips and no recovery on the `9` failed clips.
