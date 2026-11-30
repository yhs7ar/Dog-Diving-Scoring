# I15(d) Candidate-Selection Audit (`out/cand2/`, 28 Affected Clips)

Evaluated `out/cand2/*/tracks.json` (`CACHE_VERSION=5`, `max_det=2`) across the 28 affected clips (`175` human-deselected rows) using `traj_1_2` (`flight_run_drop`, `n_points=20`, adopted `I4+I5` default) with zero human labels.

## Verdict

**PARTIAL PASS — `candidates[1]` is the true dog on 13/16 (81.2%) human-deselected multi-candidate frames (12/16 closer to `gt_px`), and an automatic trajectory-aware selector (`traj_t_quad`) captures ~98% of the multi-candidate oracle gain (`-1.33 in` `|d - gt_in|`, `-2.99 in` `|d - judge_in|`, `+1 ok` clip). However, 159/175 (90.9%) deselected rows have only 1 candidate, leaving a `+9.73 in` gap vs. human curation (`24.42` vs `14.68 in`).**

## 1. Frame-Level Audit (`84` Multi-Candidate Frames across `21/28` Clips)

| Frame group (via `analyzed-clips`) | Frames | `cand1` closer to `gt_px` | `cand1` closer to human-accepted trajectory |
|---|---:|---:|---:|
| **Human-deselected** | **16** | **12 / 16 (75.0%)** | **13 / 16 (81.2%)** |
| Human-accepted | 68 | 30 / 68 (44.1%) | 0 / 68 (0.0%) |
| **All multi-candidate frames** | **84** | **42 / 84 (50.0%)** | **13 / 84 (15.5%)** |

- On the 16 deselected multi-candidate frames, `candidates[0]` is frequently a stationary dock/edge false positive (e.g. `x=960.0, y=164-174` on `190321_camera0`, `192148_camera0`, `195501_camera0`, `195725_camera0`, or `x=836-855, y=126-135` on `192101_camera0`), while `candidates[1]` sits within `4.9-22.6 px` of the human-accepted flight trajectory.
- On the 68 accepted multi-candidate frames, `candidates[0]` already matches the human-accepted point (`0/68` switches needed).

## 2. Trajectory-Aware Candidate Selector vs. `chosen = 0` (`28` Clips, `traj_1_2` `flight_run_drop, n=20`)

- **`traj_t_quad`:** Seeds `flight_run_drop` on unambiguous single-candidate frames (`tailset[2] > 0.30`), fits quadratic `(x(t), y(t))` to the unambiguous flight run, and picks the candidate minimizing Euclidean distance to `(x_hat(t), y_hat(t))`.
- **`traj_nn_run`:** Linearly interpolates (or nearest-neighbor extrapolates) between bracketing frames in the unambiguous `flight_run_drop` run.
- **`oracle_ac`:** Upper bound picking the candidate closest to `analyzed-clips` human-accepted points.

| Policy | `ok / 28` | `\|d - gt_in\|` mean / med (in) | `<= 3 / <= 6 in` GT | `\|d - judge_in\|` mean / med (in) | Paired Δ `\|d - gt_in\|` (n=20) | Paired Δ `\|d - judge_in\|` (n=20) |
|---|---:|---:|---:|---:|---:|---:|
| `human_ac` (curated ref) | 23 / 28 | 14.684 / 9.170 | 6 / 9 | 19.154 / 10.608 | — | — |
| `chosen0` (raw `chosen=0`) | 20 / 28 | 25.340 / 12.045 | 4 / 7 | 24.006 / 13.261 | ref | ref |
| **`traj_t_quad`** | **21 / 28** | **24.418 / 13.953** | **4 / 7** | **20.388 / 10.282** | **`-1.327 in`** | **`-2.985 in`** |
| `traj_nn_run` | 21 / 28 | 24.959 / 13.993 | 4 / 6 | 20.546 / 10.584 | `-0.755 in` | `-2.816 in` |
| `oracle_ac` (upper bound) | 21 / 28 | 24.387 / 13.858 | 4 / 7 | 20.307 / 10.196 | `-1.355 in` | `-3.066 in` |

- **Notable per-clip shifts (`traj_t_quad` vs `chosen0`):** `194148_camera1` recovers from `no_fit` -> `ok` (`32.51 in`), `195501_camera0` drops `52.66 -> 23.76 in` (`-28.90 in`), and `195014_camera0` drops `3.62 -> 0.51 in` (`-3.11 in`). `traj_t_quad` switches `9/16` deselected multi-candidate frames (`35/84` total) and captures `97.9%` of the oracle `gt_in` gain and `97.4%` of the oracle `judge_in` gain.
- **Ceiling:** Because `159/175` (90.9%) deselected rows are single-detection false positives, `max_det=2` + candidate selection is a useful secondary cleanup (`-1.33 in` GT / `-2.99 in` judge) but cannot replace `flight_run_drop` or single-view review flagging (`I15b`).
