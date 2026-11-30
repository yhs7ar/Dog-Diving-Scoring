# E1 — x_ft projection audit (PLAN-physics-v2.md §5 E1)

Fire: 2026-11-25T17:49Z. **Read-only** with respect to `analyzed-clips/`, `planes/`,
`out/prebake/copies/` (shas re-verified below). No rule code, no thresholds adopted.

Reproduce every number here:

```
..\test-bench\.venv\Scripts\python.exe out/prebake/e1_projection.py
# -> out/prebake/E1_metrics.json  (per-clip table, class counts, worked examples)
```

---

## 0. What was audited

| fact | number |
|---|---|
| clip/camera CSVs (the "83 plane docs" of the task) | **83** (44 camera0, 39 camera1) |
| accepted detection rows in those files | **1824** of 1999 rows |
| `planes/*.pool.json` on disk | **8** |
| plane docs actually used by the 83 clips | **2** (`camera0_2026-11-20_01-44-19`, `camera1_2026-11-20_01-48-37`) |
| clips resolved by their manifest `setup_id` | **0 / 83** — every manifest asks for `camera0_11-7` / `camera1_11-7`, which do not exist |
| clips resolved by the mtime camera-tag fallback | **83 / 83** (`manifest.plane_resolution`, source `camera-auto`) |
| docs carrying that fallback's `image_size` matching the clips (960×600) | 2 / 2 ✔ |

The six unused docs are other sessions' planes and are out of scope here
(5 are 1920×1080, 1 is the 960×600 `pts-10-2_2026-11-11_10-10-12`).

**Fragility (recorded, not changed):** the plane a clip uses is decided by file *mtime*
among `cameraN_*.pool.json`. Saving one new camera0 plane silently re-points 44 clips.

---

## 1. Gate 1 — units and coordinate frame

`x_ft` comes from `deselection.geometry.px_to_world` = `undistort(px,py)` → `H⁻¹`
applied to the pixel. **It is by construction a position on the water plane z = 0.**
It is not the body's position whenever the body is on the dock or in the air, because
the keypoint is a *tailset* 1.5–3 ft above whatever surface the dog is standing on.
A monocular plane homography converts that height into a displacement along the camera
ray — it cannot report it as a height.

Per-camera plane numbers (both docs, from the docs themselves):

| | camera0 `…01-44-19` | camera1 `…01-48-37` |
|---|---|---|
| image size | 960×600 | 960×600 |
| metric marks | 0 ft → (678.1, 322.0); 35 ft → (229.8, 330.3) | 25 ft → (486.6, 328.1); 30 ft → (406.7, 328.0) |
| mark baseline | **35.0 ft / 448.2 px** | **5.0 ft / 79.9 px** |
| extent declared | x 0…35, y 0…21 ft | x 0…35, y 0…21 ft |
| K | f = 960 px (`focal_ratio` 1.0, `source: assumed`, zero distortion) | f = 960 px (same) |
| f implied by its own H (r1·r2 = 0) | **361.7 px** (f/w = 0.38) | **446.3 px** (f/w = 0.47) |
| residual at assumed f = 960 | \|r1·r2\| = 0.2916, \|len ratio−1\| = 0.60 | 0.0489, 0.53 |
| residual at implied f | 0.0083, 0.0025 | 0.0080, 0.0001 |
| doc's own W3 pose gate | **FAIL** (orthonormality residual 1.2615, block > 0.05) | **FAIL** (1.0495) |
| camera height: doc's pose / my f=960 re-decomposition / re-decomposition at implied f | 1.159 / 0.90 / **2.14 ft** | 1.124 / 0.97 / **1.77 ft** |
| horizon line (f-independent, `l = H⁻ᵀ·e₃`) | py 311.3 @px0 → 283.5 @px959 | py 298.5 @px0 → 301.1 @px959 |
| mapped far pool edge (y = 0) | py 322.0 @px678 → 330.3 @px230 | same rows, py ≈ 328 |

Two independent reads agree that the camera is **1–2 ft above the water**, not 5–6 ft:
(a) the H/K decomposition (2.14 / 1.77 ft at the implied focal); (b) the pixel gap
between the horizon and the far pool edge — 28 px at camera0, which at the far edge's
26.9 ft stand-off is atan(28/361.7) = 4.4°, i.e. h = 26.9·tan 4.4° = 2.1 ft. With the
doc's assumed f = 960 that gap would have to be 76 px; it is 28 px. **The doc's K is
inconsistent with its own homography by ×2.65, and its pose block is the product of that
inconsistency — which is exactly what W3 reports as a failure.** Nothing here changes the
feet scale the operator typed (marks + 21 ft width prior); it kills the *pose*, and
therefore any attempt to lift a point off z = 0 inside the pipeline.

---

## 2. Gate 2 — corridor / support test

Corridor: x ∈ [−1, 18] ft. Pool width: y ∈ [0, 21] ft.

| scope | accepted | x inside [−1,18] | x outside | out fraction |
|---|---|---|---|---|
| camera0 | 1315 | 397 | **918** | 918/1315 = **69.81 %** |
| camera1 | 509 | 76 | **433** | 433/509 = **85.07 %** |
| **all** | **1824** | **473** | **1351** | 1351/1824 = **74.07 %** ✔ plan's 74.1 % |

Per clip: **median out-fraction 0.857** (plan's "median 86 %" ✔), min 0.028, max 1.0;
**10 clips have zero rows inside** (all 10 are camera1); 65/83 clips have >50 % of their
accepted rows above the horizon.

Width test (the one the corridor never checked): **1740/1824 = 95.4 %** of accepted rows
project *outside the pool rectangle across the width* (y < 0 or y > 21). By the skill's own
rule, 0.5 % is outliers, 30 % is the transform — 95 % means `x_ft, y_ft` are not body
positions for this data, in either camera, in either direction.

---

## 3. Gate 3 — the 74 % explained (exhaustive classification of all 1824 accepted rows)

Classes are mutually exclusive and sum to 1824:

| class | rule | n | share |
|---|---|---|---|
| **above the horizon** | py < py_horizon(px) ⇒ the keypoint is *higher than the camera itself* | **1045** | 57.29 % |
| **below horizon, past the far bank** | py ≥ horizon, y_ft < 0 | **656** | 35.96 % |
| below horizon, past the near bank | py ≥ horizon, y_ft > 21 | 39 | 2.14 % |
| inside the pool width, genuinely out of x | 0 ≤ y ≤ 21, x ∉ [−1,18] | 24 | 1.32 % |
| inside the corridor *and* physically usable | py ≥ horizon, 0 ≤ y ≤ 21, x ∈ [−1,18] | **60** | 3.29 % |

Split of the **1351 out-of-corridor rows**: 771 above the horizon (771/1351 = 57.1 %),
556 past the far bank (41.1 %), 0 past the near bank, **24 genuinely out of x (1.8 %)**.
Split of the 473 *in*-corridor rows: 274 above the horizon, 100 past the far bank,
39 past the near bank, 60 usable — i.e. **only 60/473 = 12.7 % of the "passing" rows are
positions at all.** The corridor test is noise on both sides of its own threshold.

The horizon is the mechanism, and the count above it needs no focal length: an image point
above the plane's vanishing line is, by definition, higher than the camera. With the camera
at 1.8–2.1 ft, a tailset at 2–3 ft is above it, so `H⁻¹` returns the *back*-intersection:
finite-looking numbers that change sign as the point crosses the line.

Signed-inversion test (consecutive accepted rows, |Δpx| < 25 px but x_ft changes sign by
> 5 ft): **102 pairs** across the 83 clips. Worked example, `190746_camera1`, frames 75–82
(px moves smoothly right→left, py smoothly down; horizon 300.4–300.7 px):

| frame | px | py | x_ft | y_ft |
|---|---|---|---|---|
| 76 | 795.6 | 281.3 | 55.64 | 68.0 |
| 77 | 779.5 | 289.8 | 76.27 | 99.45 |
| 78 | 760.5 | 295.2 | **120.43** | 171.18 |
| 79 | 739.9 | **305.9** (below horizon) | **−62.88** | −117.15 |
| 80 | 720.8 | 315.2 | −4.04 | −24.84 |
| 82 | 675.8 | 327.5 | 12.61 | −0.79 |

The dog moves ~120 px in 6 frames (≈20 px/frame, no discontinuity); x_ft swings
+120 ft → −63 ft and x range across the whole file is −1644…+16404 ft. `190401_camera0`
frames 6–66 sit at py ≈ 127 against a horizon of 286 (159 px above it) and report a
rock-steady x_ft = 15.07 ± 0.05, y_ft = 32.6 — a "static position" that is pure artefact.

Height-bias arithmetic behind the 656 far-bank rows (camera0: camera ground point
C = (10.4, 26.9), h = 2.14 ft; a plane point p projects from a body at height z to
p′ = C + (p − C)·h/(h − z)):

| body height z | inflation h/(h−z) | true (x=10, y=10) → projected |
|---|---|---|
| 0 ft | 1.00× | (10.0, 10.0) |
| 0.5 ft | 1.30× | (10.1, 4.9) |
| 1.0 ft | 1.88× | (10.2, **−4.8**) — past the far bank |
| 1.5 ft | 3.40× | (10.3, **−30.4**) |
| ≥ 2.14 ft | ≤ 0 / undefined | above the horizon, sign flips |

So a dog *at the correct place in the pool*, with its keypoint 1 ft above the water, already
lands 4.8 ft past the far bank; at 2 ft it is at infinity. That reproduces both dominant
classes without invoking a single bad detection.

---

## 4. Falsification-first consequence (measured now, decided later)

The operator's one inviolable class is the run-up: it is always valid and must never be
removed. A1's feet form is "keypoint behind the dock edge, x_ft < −0.25". Firing rate on
accepted rows, by phase:

| phase | accepted rows | A1 (`x_ft < −0.25`) fires | rate |
|---|---|---|---|
| pre | 338 | 221 | **65.4 %** |
| in | 1081 | 123 | 11.4 % |
| post | 225 | 137 | 60.9 % |

65 % of the run-up/pre rows are "behind the dock edge" *in this frame* only because a
1–2 ft body height at a 2 ft camera throws them ~15 ft backwards (observed pre-clip medians
x ≈ −13 … −19 ft, y ≈ −7 … −15 ft). The rule's sentence ("the keypoint is behind the dock
edge") is therefore not what the measurement says — the number, not the threshold, is wrong.
A1 and B2 cannot be used in feet; if they are kept at all they must be pixel-calibrated
(equivalently: offset-corrected per camera), and E4 must re-measure their firing rate on
pre rows before they are allowed to remove anything.

---

## 5. Verdict

```
claim:      x_ft is a water-plane (z = 0) projection and cannot serve as a body
            position; the 74.1 % out-of-corridor rate is a projection artefact, not
            bad detections.
quantity:   x_ft, y_ft in feet, world frame = water plane z=0, transform = H⁻¹ after a
            zero-distortion lens; camera height 1.8-2.1 ft (implied f), 1.16 ft (doc pose,
            W3 FAIL), horizon f-independent.
corridor:   [-1, 18] ft -> 473/1824 inside (25.9 %), 1351 outside (74.07 %); width test
            84/1824 inside the pool rectangle (4.6 %); per-clip out-fraction median 0.857.
envelope:   N/A this milestone (E2); for context 102 consecutive pairs invert sign by >5 ft
            across <25 px of image motion, and |x_ft| exceeds 100 ft on 80 rows
            (24 camera0 + 56 camera1) and 1000 ft on 12.
must-not-remove: pre-phase accepted rows (run-up proxy) — 221/338 = 65.4 % would be removed
            by A1's feet threshold; no removals were made.
aggregate:  918 + 433 = 1351 / 1824 = 74.07 % (plan's 74.1 %); class split of those 1351:
            771 above horizon + 556 past far bank + 0 past near bank + 24 genuine = 1351.
verdict:    CANNOT CERTIFY x_ft as a body position. Gates 1-3 all fail: the frame is
            z=0-only, 95.4 % of accepted rows fall outside the pool rectangle, and 57.3 %
            are above the horizon where the projection is undefined and sign-flipping.
```

**Consequences recorded for the next milestones (nothing adopted):** R1/R2 survive because
they are image-space; every feet-based threshold (A1, A3, B2, and the world-Δ part of R3)
is at best pixel-calibrated, and the §2 anchor "74.1 % out of corridor" is retired as
evidence about detections. E2 should build its kinematic envelope in **pixels/second**
using the per-camera px/ft only as a descriptive conversion (25.5/22.3/19.6 px/ft along x
at y = 10.5 for camera0; 23.8/24.3/24.9 for camera1).

---

## 6. Read-only trees (contract 5)

`out/prebake/e0_sha_check.py` this fire: `detections.json` **116/116 sha match**, 0 bad,
0 missing; `analyzed-clips` 598 files, tree sha `fd429864df07e215`; `planes` 8 files, tree
sha `e5eb2198d6227b37`; `out/prebake/copies` 417 files, tree sha `0e78dd955b2890d9`.
No file in any of the three trees was written.
