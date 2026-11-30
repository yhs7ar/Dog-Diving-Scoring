# X5 / I15(c) Motion-Gated `track_id` Check (`out/track_v1/`, 5 Clips)

Evaluated whether rejecting stationary/low-displacement `track_id`s in `out/track_v1/*/tracks.json` (instead of keeping `dominant_track`) improves retention of human-accepted frames vs. `flight_run_drop` alone (`traj_1_2`, `n_points=20`).

## Verdict

**MIXED / NO GAIN OVER `flight_run_drop` ALONE — Motion-gating `track_id` (rejecting tracks with `n >= 3` and `bbox_diag < 40 px`, or `span >= 2` and `net_disp / span < 4 px/frame`) removes 100% of stationary tracked false positives (`36/36` rows across all 3 `camera0` clips) and eliminates `dominant_track`'s catastrophic drop of `0/5` (`190832_camera0`) and `0/13` (`192503_camera0`) accepted frames. However, against `flight_run_drop` alone (`frd_only`), motion-gating yields identical accepted-frame retention (`26/63` in pool, `14` selected) and `0.00 in` change on all 4 `ok` clips.**

## 1. Track Displacement Profile (`out/track_v1/`)

| Clip | `track_id` | Rows | Frames (`span`) | `bbox_diag` (px) | `net_disp` (px) | Speed (px/f) | Human status | Motion gate |
|---|---|---:|---:|---:|---:|---:|---|---|
| `190832_camera0` | `4` (dominant) | 15 | 133..147 (14) | 21.18 | 21.08 | 1.51 | 15/15 deselected | **REJECT** |
| `192503_camera0` | `1` (dominant) | 14 | 19..39 (20) | 11.14 | 7.22 | 0.36 | 14/14 deselected | **REJECT** |
| `192101_camera0` | `1` (dominant) | 7 | 68..87 (19) | 19.77 | 19.11 | 1.01 | 7/7 deselected | **REJECT** |
| `192101_camera0` | `3` | 2 | 94..95 (1) | 18.20 | 18.20 | 18.20 | 2/2 accepted | **KEEP** |
| `192056_camera1` | `None` only | 6 | — | — | — | — | 5 acc, 1 desel | KEEP |
| `194647_camera1` | `None` only | 5 | — | — | — | — | 3 acc, 2 desel | KEEP |

## 2. Retention & Scoring Comparison (`traj_1_2`, `flight_run_drop, n=20`)

| Arm | `ok / 5` | Pool accepted kept | Pool deselected kept | Selected accepted | Selected deselected | `\|d - gt_in\|` mean (in) | `\|d - judge_in\|` mean (in) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `human_ac` (`analyzed-clips` ref) | 4 / 5 | 63 / 63 (100.0%) | 0 / 69 | 52 | 0 | 17.225 | 12.710 |
| `dom_track` (shipped `track_v1`) | 3 / 5 | 18 / 63 (28.6%) | 57 / 69 | 8 | 3 | 57.883 | 52.257 |
| `frd_only` (`kp_conf > 0.30` + `frd20`) | 3 / 5 | 26 / 63 (41.3%) | 59 / 69 | 14 | 3 | 57.883 | 52.257 |
| **`motion_gated`** (`+ frd20`) | **3 / 5** | **26 / 63 (41.3%)** | **23 / 69** | **14** | **3** | **57.883** | **52.257** |

- **Per-clip highlights:**
  - `192503_camera0`: `dom_track` drops `13/13` accepted -> `no_fit`; `motion_gated` rejects `tid=1` (`14` deselected) and restores `6/13` accepted -> `ok` (`5.38 in` vs `gt_in`), matching `frd_only` (`5.38 in`).
  - `190832_camera0`: `motion_gated` rejects `tid=4` (`15` deselected) -> `few_points` (2 accepted pts) instead of `no_fit` (15 deselected pts in `dom_track`, 17 pts in `frd_only`).
  - `192101_camera0`: `motion_gated` removes `tid=1` (`7/27` deselected), but `18` untracked (`track_id=None`) deselected rows remain, and `flight_run_drop` still selects a 3-frame false-positive run (`120.32 in` vs `gt_in`, identical to `frd_only` and `dom_track`).
- **Underlying `model.track` limitation:** Even before any `track_id` filtering, ByteTrack (`model.track`) retains only `26/63` (41.3%) human-accepted detections vs. `predict_v1` (`analyzed-clips`), losing `37/63` (58.7%) accepted flight frames. Thus `flight_run_drop` on `predict_v1` detections remains strictly preferable to `model.track` with either `dominant_track` or motion-gated `track_id`.
