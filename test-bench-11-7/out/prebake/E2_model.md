# E2 — robust image-space model + R1/R2 statistics (PLAN-physics-v2.md §5)

Reproducer: `out/prebake/e2_model.py` → `out/prebake/E2_metrics.json`.
Read-only inputs: `out/prebake/features/*.csv` (83 clips, **1999 rows: 1824 accepted, 175 deselected**),
`out/deselected_audit.csv` (241 M0 cause labels; **175/175** of the current deselected rows are labelled,
the other 66 labelled rows no longer exist in the feature set), `analyzed-clips/` sha-verified only.
No rule code, no threshold, no removal was written. **1916 consecutive pairs** (1999 − 83), **335 with Δframe > 1**
(17.5 % — every step below is normalised to px **per frame**, never px per pair).

## 1. Units and frame (gate 1)

| quantity | unit | frame | transform |
|---|---|---|---|
| `px`, `py` | px | image (960×600, both cameras), origin top-left, y down | none — detector keypoints |
| `t` | frames @ 30 fps | image sequence | frame index minus clip's first frame |
| `vx`, `vy` | **px/frame** | image | `Δpx/Δframe`, `Δpy/Δframe` between consecutive rows |
| `x_ft`, `y_ft` | ft | **water-plane (z = 0) only** | E1's homography — **not used here** |

E1 (`E1_projection.md`) settled the world frame: `x_ft` is a z = 0 plane projection with 95.4 % of accepted rows
outside the pool rectangle and 57.3 % above the plane horizon. It is **not** a body position, so nothing in E2
touches it — every number below is pixels or px/frame. A pixel threshold is therefore *image-calibrated at best*,
never a physics constant; that is stated, not glossed.

## 2. The model (what it can and cannot support)

Per clip, on all of that clip's rows (accepted and deselected alike):

```
px(t) = x0 + vx·t                 (constant horizontal image velocity)
py(t) = y0 + vy·t + ½·a·t²        (y only — image projection of ballistic motion,
                                   valid for a short flight at small depression angle)
```

RANSAC: minimal sample = 3 rows on distinct frames, inlier = `|rx| ≤ 12 px AND |ry| ≤ 12 px`, 600 iterations,
seed = `crc32(clip)` (deterministic), then 2 least-squares refits on the inlier set. Apex `t* = −vy/a` when `a > 0`.

Fit result: **83/83 clips fitted by RANSAC** (0 fell back to all-points LS); inlier fraction p50 **0.700**,
min 0.314 (`195919_camera0`); apex from the quadratic in **71/83**, `argmin(py)` fallback in 12/83
(`190453_camera0, 190832_camera0, 190832_camera1, 191551_camera1, 191638_camera1, 191843_camera0,
192503_camera0, 192557_camera0, 193304_camera0, 194059_camera0, 194840_camera0, 195309_camera0`).
Global per-clip RMS is **p50 96.3 px** — expected and stated plainly: one clip contains three regimes (dock run-up,
flight, post-entry swim) and a single quadratic spans them all, so this model is a *coarse flight* model, not a
trajectory fit. It is used for the apex only; the residual is reported separately and **not** used as a rule.

Direction is derived per clip (skill trap: sign is per-clip, never hard-coded): median `vx` over accepted steps gives
**80 clips left-moving, 3 clips "right"** — and all 3 (`190321_camera0`, `192557_camera0`, `193524_camera0`) have
|trend| ≤ 0.06 px/frame, i.e. a stationary dog on the dock where the sign is a coin flip. So: 80 left / 3 undefined,
0 genuinely rightward. The plan's "82/83 right→left" is consistent once those near-zero clips are read as undefined.

## 3. Corridor / support (gate 2)

| corridor | accepted | deselected |
|---|---|---|
| inside the 960×600 image | **1824/1824** (0 outside) | **175/175** (0 outside) |
| above the E1 camera horizon `py < 300` | **1063/1824 = 58.28 %** | 98/175 = 56.00 % |
| pairs crossing that horizon | — | 158/1916 = 8.25 % of all pairs |

The pixel corridor is trivially satisfied (by construction — detector output), so the *informative* support test is
the horizon: **58.3 % of accepted rows sit above the camera's own horizon**, i.e. higher than the camera, which is
exactly the E1 finding (E1: 1045/1824 = 57.29 % via the per-camera pose; the flat `py < 300` line gives 1063 —
a 18-row difference, inside the same conclusion). Consequence for R2: an "apex" read off such rows is a projection
of the dog being *above the camera*, so pre/post-apex y cannot be a reliable physical up/down discriminator on those
clips. That is measured below, not assumed.

## 4. Kinematic envelope (gate 3)

Steps into accepted rows (n = 1705) vs into deselected rows (n = 167), |v| in px/frame:

| class | p50 | p95 | p99 | > 117 px/frame (= 3 × accepted p95) |
|---|---|---|---|---|
| `|vx|`, accepted→accepted | **11.31** | **40.96** | **282.55** | 34/1705 = 2.0 % |
| `|vx|`, →deselected | **1.37** | **66.46** | **475.42** | 5/167 = 3.0 % |
| `|vy|`, accepted→accepted | 3.13 | 18.25 | 123.56 | — |
| `|vy|`, →deselected | 1.15 | 45.45 | 139.48 | — |

The decisive number: **99/167 = 59.3 % of steps into a deselected row move < 2 px/frame**. The manual deselections
are *slower* than the accepted path at the median (1.37 vs 11.31 px/frame), not faster. A "body moving backwards
fast" story is not what the labels contain; and the 3× envelope test fires on 3.0 % of deselected steps against
2.0 % of accepted steps — 1.5× lift, unusable.

## 5. Per-class table — the milestone gate

`R1` = primary form (clip-median trend, `sign(v) ≠ sign(trend)` **and** `|v| > 15 px/frame`).
`R1w` = the plan's literal form (deviation from a 5-step window median, own step excluded, same 15 px test).
`R2` = apex from §2; pre-apex fires on `vy > +10`, post-apex on `vy < −10` px/frame.
Rows are attributed to the step that *arrives* at them. **8/175 deselected rows are the first row of their clip**
(75 of 1824 accepted are), so they carry no step and no step rule can ever score them: recall is capped at
167/175 = 95.4 %, and all rates below use the 1749 accepted / 167 deselected rows that have a step.

| class | n | R1 | R1w | R2 | R1∨R2 |
|---|---|---|---|---|---|
| **accepted, phase=pre (run-up — must not remove)** | **338** | **9 (2.66 %)** | 15 (4.44 %) | 12 (3.55 %) | 19 (5.62 %) |
| accepted, phase=in (flight) | 1081 | 30 (2.78 %) | 53 (4.90 %) | 34 (3.15 %) | 56 (5.18 %) |
| accepted, phase=post | 225 | 15 (6.67 %) | 25 (11.11 %) | 13 (5.78 %) | 19 (8.44 %) |
| accepted, phase=no_ref | 180 | 12 (6.67 %) | 13 (7.22 %) | 4 (2.22 %) | 15 (8.33 %) |
| accepted, run_motion=stationary | 759 | 47 (6.19 %) | 58 (7.64 %) | 34 (4.48 %) | 64 (8.43 %) |
| accepted, run_motion=descending | 806 | 8 (0.99 %) | 22 (2.73 %) | 20 (2.48 %) | 25 (3.10 %) |
| **accepted, ALL** | **1824** | **66 (3.62 %)** | 106 (5.81 %) | 63 (3.45 %) | 109 (5.98 %) |
| des::legit_stationary | 89 | 5 (5.62 %) | 6 | 3 | 5 |
| des::legit_motion | 45 | 2 (4.44 %) | 3 | 1 | 3 |
| des::detector_noise | 22 | 1 (4.55 %) | 3 | 2 | 2 |
| des::legit_near_path | 19 | 2 (10.53 %) | 3 | 3 | 4 |
| des::phase=pre | 82 | 1 (1.22 %) | 3 | 0 | 1 |
| des::phase=in | 10 | **5 (50.0 %)** | 5 | 3 | 5 |
| des::phase=post | 36 | 2 (5.56 %) | 5 | 3 | 4 |
| des::phase=no_ref | 47 | 2 (4.26 %) | 2 | 3 | 4 |
| **des::ALL (all manual breaks)** | **175** | **10 (5.71 %)** | **15 (8.57 %)** | **9 (5.14 %)** | **14 (8.00 %)** |

Reading it: R1 catches **10/175 = 5.71 %** of the operator's breaks while firing on **66/1824 = 3.62 %** of accepted
rows — lift **1.58×**. R1w: 15/175 = 8.57 % vs 106/1824 = 5.81 % → **1.48×**. R2: 9/175 = 5.14 % vs 63/1824 = 3.45 %
→ **1.49×**. Union: 14/175 = 8.00 % vs 109/1824 = 5.98 % → **1.34×**. Every form costs ~3–6 removed accepted rows per
break caught. The one class where R1 works is `des::phase=in`: **5/10 = 50 %**, but that is 10 rows in 83 clips.

Threshold sweep (row-attributed, R1 primary form) — this is the separability curve E4b's refusal clause asks for:

| T (px/frame) | fires on accepted | fires on deselected | rate acc | rate des |
|---|---|---|---|---|
| 5 | 94/1749 | 19/167 | 5.37 % | 11.38 % |
| 10 | 77/1749 | 12/167 | 4.40 % | 7.19 % |
| **15** | 66/1749 | 10/167 | 3.77 % | 5.99 % |
| 20 | 59/1749 | 10/167 | 3.37 % | 5.99 % |
| 30 | 46/1749 | 7/167 | 2.63 % | 4.19 % |
| 60 | 29/1749 | 6/167 | 1.66 % | 3.59 % |
| 120 | 21/1749 | 4/167 | 1.20 % | 2.40 % |
| 250 | 12/1749 | 3/167 | 0.69 % | 1.80 % |

Best lift anywhere on the curve is **2.1× at T = 5 px/frame** with 94 accepted rows burned. No threshold on this
feature reaches anything like 60/60 — the two populations overlap at every rung.

## 6. R1 at the unit the operator actually described (runs, not pairs)

The operator's sentence is about the **path** reversing and then going forward again. Skill trap #2 applies
directly: a pair test is not a trend test, so runs were chained with the M0 convention (same flag, frame gap ≤ 10,
inter-row jump ≤ 40 px):

| run class | runs | backward runs (net Δx opposed and > 15 px/frame) |
|---|---|---|
| deselected, n ≥ 1 | 66 | **0/66 = 0.0 %** |
| deselected, n ≥ 2 | 35 | **0/35 = 0.0 %** |
| deselected, n ≥ 3 | 23 | **0/23 = 0.0 %** |
| accepted, n ≥ 1 | 361 | 4/361 = 1.11 % |
| accepted, n ≥ 2 | 226 | 4/226 = 1.77 % |

**Median net span of a deselected run: 0.5 px** (n ≥ 2: 4.0 px). The deselected detections are *static* — they do not
run backwards, they sit still. 37/66 = 56.1 % of deselected runs are bracketed by accepted rows on both sides
(plan's row-level anchor: 66/175 = 37.7 % — different unit, same phenomenon), and **30/175 = 17.1 %** of deselected
rows are within **3 px** of an accepted row (duplicate detections of the same dog). So the geometry is:
accepted path moves forward, a *stationary or duplicate* detection appears, the accepted path resumes forward —
the reversal lives in the **shape of the trajectory relative to where the path is at that time**, not in the
deselected row's own velocity. R1, defined on the row's own step, cannot see it. That is a structural reason,
not a tuning problem.

Only a *position* test carries lift, and it is the model residual (§2): median **75.8 px** for deselected vs
**4.1 px** for accepted; `> 20 px` on **109/175 = 62.3 %** of deselected vs **472/1824 = 25.9 %** of accepted
→ 2.4× lift, still ~470 accepted rows lost, and inflated by the run-up/swim regimes that a single quadratic
cannot represent. R1m is reported as a diagnostic only — it is not proposed, and per contract 6 this is not a
re-opening of the v1 keep-gate.

## 7. Falsification-first (gate 4) — measured before the target class

Sentence R1 asserts: *"a detection whose image-x motion opposes the clip's direction by more than 15 px/frame is a
body moving backwards."* What that sentence could also cover, legitimately:

- **the run-up (operator: always valid, never remove)** — R1 fires on **9/338 = 2.66 %**, R1w 15/338 = 4.44 %,
  R2 12/338 = 3.55 %, union 19/338 = 5.62 % of accepted pre-phase rows. So R1/R2 are *safe* on the must-not-remove
  class, and useless on the target class. Both statements are measured; neither is inferred.
- **legitimate backward motion inside the accepted path** — 4/361 accepted runs are net-backward (1.11 %), e.g. a dog
  turning on the dock. Any run-level R1 must not fire there, and at 1.11 % it would not be fired on much, but it also
  detects nothing (§6).

The rule is not calibrated against the incumbent answer anywhere in this document; every firing rate is computed from
the rows and the scene's own geometry.

## 8. Aggregation reconciliation (gate 5) — anchors do **not** all reproduce

Recomputed from the feature rows, on the pair set that reproduces the plan's own denominator **1741**
(= consecutive *accepted* rows, deselected rows skipped):

| plan §2 anchor | plan value | recomputed | status |
|---|---|---|---|
| clips | 83 | 83 | ✔ |
| rows / accepted / deselected | 1999 / 1824 / 175 | 1999 / 1824 / 175 | ✔ |
| M0 labels | 131 / 48 / 30 / 21 / 11 | 131 / 48 / 30 / 21 / 11 (241 rows, 175 join) | ✔ |
| dominant direction right→left | 82/83 | 80 left, 3 near-zero (\|trend\|≤0.06 px/frame), 0 right | ~ (the 3 are undefined, not rightward) |
| accepted pairs > 60 px/frame | 13, in 10 clips | 51/1741 (2.9 %) over all accepted pairs; **12** if restricted to `in_span` rows | ~ (matches only on `in_span`) |
| pairs ≥ 119 px in one frame | 8 | **8** on `in_span` pairs | ✔ |
| intra-flight speed p50/p95/p99 | 17.0 / 41.8 / 70.0 | 14.0 / 34.0 / 64.2 (`in_span` pairs); 11.31 / 40.96 / 282.55 (all accepted) | ~ (p95 matches, p50/p99 do not) |
| accepted pairs reversing > 15 px | 644/1741 = 37.0 % | **60/1741 = 3.4 %** (opposed, >15 px/frame) · 93/1741 = 5.3 % (clip-net direction) · **710/1741 = 40.8 %** if the sign test is dropped (\|Δpx\| > 15 px, any direction) | ✘ |

The 37.0 % row only lands near its value when the direction test is dropped — 710/1741 = 40.8 % counts **forward**
motion as "reversing", so that anchor almost certainly omits the sign condition. It does not change this fire's
verdict (the operational firing rate of R1 is measured directly on rows, §5), but it must not be used as a
justification for R1's density.

## 9. Verdict

```
claim 1:    R1 ("x opposes the clip trend by >15 px/frame = reversed path") identifies the operator's manual breaks.
quantity:   v = Δpx/Δframe, px/frame, image frame, no transform; trend = per-clip median of accepted steps.
corridor:   1999/1999 rows inside 960x600 (0 outside); 1063/1824 = 58.3 % accepted rows above the py=300 horizon.
envelope:   accepted |vx| p50/p95/p99 = 11.31/40.96/282.55 px/frame; deselected 1.37/66.46/475.42;
            5/167 deselected vs 34/1705 accepted beyond 3x p95 (3.0 % vs 2.0 %) -> no envelope separation;
            99/167 = 59.3 % of steps into a deselected row move < 2 px/frame.
must-not-remove: accepted run-up (phase=pre), R1 fires 9/338 = 2.66 % (R1w 15/338 = 4.44 %).
aggregate:   recall 10/175 = 5.71 %; false positives 66/1824 = 3.62 %; lift 1.58x; best lift on the whole
             threshold sweep 2.1x at T=5 (19/167 vs 94/1749); run-level recall 0/66 = 0.0 %;
             30/175 = 17.1 % of deselected rows duplicate an accepted row within 3 px.
verdict:     FAILS as a discriminator (safe, but recall 5.7-8.6 % at 3.6-5.8 % cost). Cannot certify it as
             "explaining the deselections" - it explains 10 of 175, and the reason is structural (static
             duplicates, run-level span 0.5 px), not a threshold that needs tuning.
```

```
claim 2:    R2 ("y must rise before apex and fall after") identifies post-entry swim breaks.
quantity:   vy = Δpy/Δframe, px/frame, image frame; apex t* = -vy0/a from the §2 quadratic (71/83) or argmin(py) (12/83).
corridor:   same 960x600 frame; horizon py=300 crossed by 158/1916 = 8.25 % of pairs.
envelope:   accepted |vy| p50/p95/p99 = 3.13/18.25/123.56; deselected 1.15/45.45/139.48 px/frame.
must-not-remove: accepted run-up, R2 fires 12/338 = 3.55 %.
aggregate:   recall 9/175 = 5.14 %; false positives 63/1824 = 3.45 %; lift 1.49x; on des::phase=post (the swim
             class it targets) 3/36 = 8.33 % at the same 3.45 % cost - the swim is horizontal, so a y-only test
             cannot see it.
verdict:     FAILS. Post-entry swim is a horizontal continuation, not a y-reversal; R2's sentence does not cover
             the mechanism it was written for.
```

**Milestone gate (§5 E2 = "per-class table: deselections explained vs accepted rows fired on"): DELIVERED, and it
returns a negative.** R1 explains 10/175 (5.71 %), R2 9/175 (5.14 %), union 14/175 (8.00 %), all at 3.5–6.0 % cost on
accepted rows; no threshold on either feature separates the populations. E3 must therefore implement R1/R2 as
**knobs that are OFF by default** with their sentences verbatim, and its A/B is expected to return a null effect —
if it returns an effect, that effect is not coming from R1/R2 removing breaks. Nothing here is a licence to retune
thresholds per rung (§5 refusal clause), and no rule was adopted, disabled or written.

## 10. Reproduce

```
cd test-bench-11-7
..\test-bench\.venv\Scripts\python.exe out/prebake/e2_model.py     # ~9 s, writes E2_metrics.json
..\test-bench\.venv\Scripts\python.exe out/prebake/e0_sha_check.py # read-only trees
```
Read-only trees at this fire: detections.json **116/116** sha match; `analyzed-clips` 598 files
`fd429864df07e215`; `planes` 8 files `e5eb2198d6227b37`; `out/prebake/copies` 417 files `0e78dd955b2890d9` — all
identical to E1, zero writes outside `out/prebake/`.
