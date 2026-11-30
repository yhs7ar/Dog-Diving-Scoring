# ROADMAP-v2 — Accuracy Improvement Plan (Detection + Trajectory)

Status: **plan only — not executed.** Companion to `ROADMAP.md` (which covered
building the bench). This document covers the *next* work: iteratively testing
detection and trajectory adjustments to drive the mean score error down, against
the manually-placed ground truth, without overfitting the current 83-clip set.

Everything here is grounded in measurements taken 2026-11-24 over the valid run
suite (83 clips × 6 `n_points` configs, selection `last_n`, method `traj_1_2`).

---

## 0. Baseline (measured)

| Method | mean score_error_in | median | max | accuracy |
|---|---|---|---|---|
| `traj_1_2` (1.0 fit + centerline entry + concave-up reject) | **15.42** | 9.1 | 97.5 | 90.8% |
| `arc_2d_centerline` / `traj_centerline_1_1` (1.1 mirror fit) | 25.78 | — | — | 85.3% |
| `traj_centerline_1_1` old (terminal-point entry) | 229.3 | — | 2936 | 55.9% |

The concave-up rejection was worth 21.4 → 15.4 by itself. The remaining error is
concentrated in a small number of clips (see §1).

---

## 1. What the data already tells us (failure modes)

Measured over the 83 run-suite clips:

**A. Sparse-flight clips dominate the error tail.** The worst clips have ≤5
accepted detections:

| clip | accepted | deselected | best err_in |
|---|---|---|---|
| 190832_camera0 | 5 | 16 | 97.5 |
| 192953_camera0 | 4 | 14 | 81.7 |
| 191638_camera1 | 8 | 0 | 66.4 |
| 195725_camera1 | 5 | 0 | 42.5 |
| 191507_camera1 | 5 | 0 | 41.4 |

**B. `camera1` is systematically harder.** It produces far fewer accepted
detections (median ~5–9 vs camera0's ~13–21) and accounts for ~12 of the 15
worst clips. This is a viewpoint problem, not a clip-specific fluke.

**C. Deselection is a double-edged sword.** 28 clips have ≥1 manually-deselected
point (175 total). In `192101_camera0` (err 1.3) the technician cleanly trimmed
pre/post-jump noise. In `190832_camera0` the *real* flight (frames 132–147) was
deselected while the pre-jump dock position (frames 0–8) was accepted — the fit
runs on the dog standing still, hence 97.5 in. So deselections are both a signal
of detector failure and, in some clips, a mis-trim of the actual flight.

**D. Confidence is high but not the constraint.** Accepted tailset `kp_conf`
averages 0.85–0.97; the acceptance gate is `kp_conf > 0.3` (see §2). Clips with
low mean confidence (`195309_camera0` = 0.85, `195919_camera0` = 0.87) are
*low*-error (0.5, 3.5 in), which is direct evidence that lower-confidence
detections are still geometrically correct and could be admitted safely.

---

## 2. Detection workstream

### D1 — Audit the 175 deselected points (categorise, don't assume)

Before changing any gate, tag every deselected point with:

- **position vs flight**: pre-takeoff (dock) / takeoff / mid-flight / landing /
  post-entry (splash/swim).
- **cause**: handler track, wrong keypoint (tailset on head/paw), occlusion,
  water splash, box on wrong object, low `kp_conf`.

Deliverable: a CSV `out/deselected_audit.csv` (clip, frame, kp_conf, box_conf,
category) plus a count table. This tells us *which* deselections are
detector-noise (fixable by gates) vs *which* are legitimate detections the
technician over-trimmed (fixable by flight-run selection, §2.3).

**Gated rule:** only propose a gate change that would have removed a measured
share of the "detector-noise" deselections *without* removing any of the
"legitimate" ones. No gate change on vibes.

### D2 — Lower the tailset `kp_conf` gate for sparse clips

The acceptance gate in `dog_diving/detect.py` is `tailset[2] > 0.3` (keypoint
confidence), independent of `box_conf` (which is miscalibrated — deliberately
ignored). Test floors `0.3 → 0.25 / 0.2 / 0.15`, then re-run the suite for
`traj_1_2` and compare mean/median/max error.

- **Why it should help:** §1D shows low-conf detections are already correct where
  they exist; §1A shows the worst clips starve for points. Admitting more points
  on sparse clips should stabilise the fit.
- **Risk:** junk points drag the fit. Mitigate by *pairing* the lower gate with
  the concave-up + residual rejection (§3.5) and a weighted fit that down-weights
  low-conf points (§3.2).
- **Guarded acceptance:** require the sparse-clip error to fall *and* the
  currently-good clips to stay within ±2 in before keeping a lower floor.

### D3 — Flight-run selection: replace "longest temporal run" with a motion heuristic

`trajectory.py` picks the flight run as the longest temporal run of accepted
points. `190832_camera0` shows this fails when the dog is detected mostly on the
dock and sparsely (or not at all) mid-air. Test alternative selectors for the
flight run:

- **largest sustained downward `y` displacement** (the jump), measured as
  `Δy = y_last − y_first` over a candidate run;
- **run with the most-negative `y` slope** (fastest descent);
- **run nearest the end of the clip** with ≥3 points (jumps are near clip end on
  this corpus).

Expose as new `selection` values alongside `flight_run_only` (do not change the
default until measured). This is the single most promising detection-side fix for
the 97.5-in and 81.7-in clips.

### D4 — Camera-specific acceptance floor

`camera1` is the sparse, high-error view. After D2, test a camera1-only lower
`kp_conf` floor (or a camera1-only flight-run selector). Keep it as an explicit
`config` knob (`camera_floor`), never a hidden branch, and record it in the run
provenance so a camera-specific number is reproducible.

---

## 3. Trajectory workstream

All of these are *new fit options* behind the existing `fit_centerline(...)`
front door and a `traj_version`/`fit` config key — the current `arc_2d`,
`arc_2d_centerline`, `traj_centerline_1_1`, and `traj_1_2` stay byte-identical.

### T1 — Recency-weighted least squares (the stated bet)

Current fit is unweighted `np.polyfit(y ~ x, deg=2)`. Weight each selected point
by its proximity to the last detection (near entry):

- **linear in frame rank** `w = i + 1`;
- **exponential** `w = 2^(i − n)` (or `w = exp(λ(i − n))` for a swept `λ`);
- **hard window** — weight 1 for the last `k` points, 0 for the rest (already
  approximated by `selection=last_n`, but test it *as a weight* so the early
  points still constrain the apex while the terminal points pin the entry).

Fit via weighted least squares (`np.linalg.lstsq` with `w` in the normal
equations, not `polyfit`). Measure against `traj_1_2`'s 15.42.

### T2 — Confidence weighting

Weight by `kp_conf` (and/or `kp_conf * recency`). Directly complements D2: when
the gate is lowered, this keeps the new low-conf points from dominating. Test
`w = kp_conf`, `w = kp_conf · recency`, and a floor so zero-weight points don't
break the fit.

### T3 — Time-domain fit for the 2-D path

`trajectory.py` already fits `x(t)`, `y(t)` quadratics for the 3-D route (the
docstring documents that `y(x)` is multi-valued on 18-07). Offer a 2-D
time-domain fit `(x(t), y(t))` and derive the centerline crossing in `t`. This
removes the `y(x)` multi-valued failure mode and gives a waterline-crossing
*frame* for free. Test whether it beats the `y(x)` parabola on the worst clips.

### T4 — Sweep the untested selections (cheap first win)

The suite has only ever swept `selection=last_n`. `all`, `top_kp_conf_n`,
`flight_run_only`, and `ransac_inliers` are registered but unswept. Run the full
grid for `traj_1_2` over all five selections and report the table. Expect
`ransac_inliers` (robust fit) to help the noisy sparse clips; `top_kp_conf_n`
may or may not help given §1D.

### T5 — Residual-based rejection (generalise the concave-up gate)

`traj_1_2` rejects concave-up fits and gained 21.4 → 15.4. Generalise the gate:
reject (→ `no_crossing`, no score) any fit whose inlier RMS exceeds a swept
threshold (e.g. `rms_px > 15/20/25`), regardless of sign of `a`. This should
catch the "few noisy points fit a nonsense parabola" clips (the ≤5-point
sparse set) the same way the concave-up gate caught the collinear set.

### T6 — Entry-rule confirmation (do not over-engineer)

Centerline-intersection entry is already the best rule found (terminal-point was
the original bug). If T1–T5 change the fit, re-confirm that centerline entry
remains correct on the *new* curve; do not reintroduce terminal-point entry.

---

## 4. Methodology — overfit guard

The user's explicit constraint: **simple, general rules; do not overfit the 83
clips.** Every experiment must obey:

1. **Holdout split.** Before any tuning, split the 83 clips into train (~60) and
   holdout (~23), stratified by `camera` (0/1) and by baseline error tertile.
   Tune on train; report holdout *once* per experiment. A rule that only helps
   train is rejected, not shipped.

2. **A/B one change at a time.** Each experiment changes exactly one knob; report
   the delta vs the `traj_1_2` baseline (15.42 / 90.8%).

3. **Acceptance criteria** (all must hold on holdout):
   - mean score_error_in strictly down vs baseline;
   - median down and max not worse by >10%;
   - no clip that is currently ≤2 in regresses past 15 in.

4. **General-rule discipline.** Ship only rules expressible in one sentence about
   geometry or physics ("weight points by frame rank near the entry", "reject
   fits with RMS > 20 px"), never "special-case clip 190832". Clip IDs must not
   appear in code.

5. **Track provenance.** Any change to the detection gate, flight-run selector,
   or fit must bump the relevant provenance fields (`model_sha`/`excluded_frames`/
   `plane_setup_id`/`gt_updated`, plus a new `fit`/`gate` version string) so
   stale `results/*.json` are flagged, not silently compared.

---

## 5. Ordered milestones (each gated by the previous)

1. **M0 — Audit (D1).** `out/deselected_audit.csv` + count table. Gate: the
   "detector-noise vs legitimate" split is quantified before any gate change.
2. **M1 — Selection sweep (T4).** Full grid over 5 selections. Gate: a table
   with the best selection per error tertile; adopt `ransac_inliers`/`all` only
   if the holdout rule holds.
3. **M2 — Recency weighting (T1) + confidence weighting (T2).** New
   `fit_centerline` weight options. Gate: holdout mean down, worst-clip cap held.
4. **M3 — Residual rejection (T5).** Gate: sparse-clip errors (97.5, 81.7, 66.4)
   cut without regressing good clips.
5. **M4 — Flight-run selector (D3).** Gate: `190832_camera0`-class failures
   (flight deselected / pre-jump accepted) re-scored correctly.
6. **M5 — Lower kp_conf floor (D2) + camera floor (D4).** Gate: sparse `camera1`
   error down, good clips stable.
7. **M6 — Time-domain 2-D fit (T3).** Only if M2–M5 leave the `y(x)`
   multi-valued failure measurable.

Each milestone ends with a short "what changed / what was measured / what's
left" note, and no milestone starts until the prior gate passes.

---

## 6. Risks & open questions

- **Re-detection cost.** D2/D3/D4 changes re-run inference (CPU, cached by
  `(sha, model, imgsz, conf, kp_conf, clahe, frames)`). Budget the re-detect
  time before starting; the cache makes repeat runs free but *new* gate values
  are full re-detections.
- **Deselection provenance.** Lowering the gate means more points the technician
  must review; the deselection audit (D1) is the safeguard against re-admitting
  points that were correctly removed.
- **Judge error is invariant.** `judge_error_in` (14.47) is a property of the
  judge vs GT, untouched by any of this — do not expect it to move; report it
  only for completeness.
- **`top_kp_conf_n` vs low-conf acceptance** are in tension: D2 wants *more*
  low-conf points, T4's `top_kp_conf_n` wants *fewer*. Resolve by measurement in
  M1/M5, not by assumption.
