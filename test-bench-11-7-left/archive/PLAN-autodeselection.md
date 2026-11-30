# PLAN — Automatic deselection (pre-bake stage)

**Status:** plan only. Nothing in this document has been implemented, and no file outside
this one has been created or modified.
**Continues:** ROADMAP-v2.md / ROADMAP-v2.progress.md (M0–M6 are done or measured-closed).
**Target:** turn the measured 2.2× recall of the `conf=0.03` re-detect into a *net* accuracy
gain, by baking a filtered union of old + new detections into `detections.json` before scoring.
**Milestone names:** `D0`–`D6` (the ROADMAP's `D` numbers are used for "deselection", the
completed ones are `M0`–`M6`).

---

## 0. Non-negotiables this plan is built around

1. Deselection stays **baked** into `analyzed-clips/<clip>/detections.json`
   (`accepted:false`, optionally `deselected:true`). `dog_diving.trajectory._point_from_record()`
   drops `accepted:false`, so every consumer already honours it. **No scoring-time filter is
   added, and `suite.py::_load_prepared` is not touched.**
2. **The technician's work is inviolable.** The pre-bake stage never writes `deselected`, never
   clears it, and never flips a row carrying `deselected:true` to `accepted:true`. Auto
   decisions are a default, always restorable, never a lock.
3. No `clip_id` appears in any module. Enforced by a test that greps the new package for
   `\d{6}_camera`.
4. Every rejection is one physics/geometry sentence (stored verbatim in the record, see §5).
5. Experiments and CSVs live in `out/`; every change is A/B'd against the *current best*
   config, and rejected changes are reverted or left flagged-off with a measured-rejected
   comment (the `resid_reject_px` precedent).
6. No git commit / push.
7. **A rejection is never suppressed to protect a score.** If the surviving points cannot support a
   fit, the clip reports `few_points`/`no_fit` and produces **no score** — that is the correct
   answer for a clip whose basis was garbage, and it is the operator's stated policy. The
   protection against "winning by deletion" lives in the *measurement* (§7.1), not in the rules:
   an unscored clip carries its baseline error forward into the aggregate, so refusing a score can
   never improve the number.

---

## 1. What the data actually says (measured today, read-only; this changes the design)

These numbers were read out of the existing artifacts while writing this plan. They are the
basis for every threshold below, and three of them contradict the obvious design.

| fact | value |
|---|---|
| suite clips / analysed dirs | 83 / 117 |
| frames / rows carrying a tailset / accepted / manually deselected | 12,450 / 1,227 / **1,052** / **175** (28 clips) |
| suite clips with a resolvable plane doc | 83 / 83 |
| clips with a `conf=0.03` re-detect (`raw.json`) | 66 (all 33 camera1 + 34 camera0) |
| old detected rows on those 66 clips → raw rows | 721 → **1,493** (772 raw-only, 11.7/clip) |
| old rows that reappear in raw **at an identical position** | **721 / 721** |
| manual-deselected frames that reappear in raw | **69 / 69** |
| M0 audit split (241 rows, all 116 clips) | legit_stationary 131, legit_motion 48, detector_noise 30, legit_near_path 21, null 11 |
| M0 camera split | camera0 **211**, camera1 **30** |
| median tailset `kp_conf`: detector_noise vs legit | **0.95** vs 0.95–0.97 (non-discriminating) |
| median `box_conf`: noise / stationary / motion / near_path | 0.18 / 0.21 / 0.25 / 0.14 (weak) |
| `track_id` non-null | **0 / 12,450** |
| nose–tailset separation, accepted vs deselected (px, p5–p95) | 52–98 vs 45–114 (heavy overlap) |
| fitted-arc RMS across the 83 clips | median **2.6** px, p90 6.6, max 15.6 |
| residual of **accepted** points to their own fit (p10/25/50/75/90) | 0.4 / 1.0 / 2.2 / **4.1** / 7.9 px |
| residual of **manually deselected** points to that fit | 7.7 / 14.9 / 36.7 / 94.7 / 168.0 px |
| inter-frame displacement of accepted points (p25/50/75) | **12.6 / 17.1 / 23.1** px |
| water-plane scale (`nominal_in_per_px`) | 0.75–0.94 in/px ⇒ **20 px ≈ 15–19 in** |
| keep-gate yield on the 772 raw-only rows — C1 (time bracket ≤8 frames, 20 px) | **78 kept**, and only **1 / 175** manual deselections would pass |
| keep-gate yield — C2 (in-span arc residual 20 px) | **120 kept**, but **33 / 175** manual deselections pass (19%) |
| bracketed raw-only rows that are *outside* the fit's x-span | **5 of 93** — the two gates cannot be stacked |

### 1.1 The three findings that dictate the design

**(i) The manual labels are not a false-positive corpus.** 179/230 non-null deselected rows
(78%) are *coherent detections of the dog* that the technician removed because they are **not
the flight** (dog standing on the dock, the run-up, the post-entry swim). Only 30/241 (12%) are
true detector noise and 11 are nulls. A "dog vs junk" classifier trained on these labels would
learn the wrong question. The question the labels actually encode is **"is this row on the
flight?"** — which is exactly what mechanisms (B) and (C) ask, and it is why (A) must be a
*signature study*, not a classifier.

**(ii) Arc proximity alone barely separates the new points.** Of the 772 raw-only rows, 71% sit
**outside** the x-span of the accepted fit (the parabola is not defined there — sky, dock, far
pool). Inside the span (221 rows) the residual quartiles are 1.3/3.6/12.8/46.8/63.3 px — i.e.
a large in-span fringe of junk. Even the promised "far from the trajectory ⇒ junk" prior is only
~54%/51% separable at a 40 px threshold against the deselected rows. **Arc distance cannot be the
primary gate.**

**(iii) Time-domain continuity is the sharp signal — and it is the *only* clean one.** A raw-only
row that is *temporally bracketed* by accepted detections (≤8 frames either side) sits a median
7.0 px from the interpolated body position; **84% are within 20 px**, while only 9% of the 11
bracketed deselections are. Measured on the whole corpus as a keep-gate:

| gate | kept (of 772) | manual deselections wrongly kept (of 175) |
|---|---|---|
| **C1** time bracket, 20 px | **78** | **1** (0.6%) |
| C2 in-span arc residual, 20 px | 120 | 33 (19%) |
| C2 at 5 px | 71 | 7 (4%) |

C2's contamination is not noise: the deselected rows it keeps are *the dog, on the arc, at the
wrong time* (in-span deselected residuals have a median of 8.8 px — measured). So the two gates
are not independent votes that can be ANDed for safety: **88 of the 93 bracketed rows are already
in-span and only 5 bracketed rows are out-of-span.** Bracketing is the gate; the arc residual is a
weak fallback. **Decision: C1 is the primary keep-gate, at 20 px, and C2 ships OFF (knob present,
default disabled) — it will be A/B'd at 5 px in D3, not adopted on this evidence.**

But bracketing is available for few rows: only 93/772 raw-only rows are bracketed at all, and only
105 lie inside the accepted frame hull. **The honest expectation is therefore ~78 kept points over
66 clips (55 on the 58-clip train split, touching 27 clips) — a modest, high-precision gain, not
blanket recall recovery.** The worst sparse clips have too little accepted flight to bracket
anything; that is the residual risk (§10).

Corollary used below: **the primary keep-gate is temporal, the arc residual is secondary, and
staticness/phase/region carry the rejection side.**

### 1.2 Evidence for the x-span claim, on five jumps

"Outside the fit's x-span" is not an abstraction, so it was rendered: `out/prebake_probe_xspan.py`
draws, per clip, the real video frame with the accepted points, the parabola **solid only over the
domain it was fitted on** and dashed where it would be extrapolation, every raw-only detection
coloured in-span (green) or out-of-span (red), and stacked positions collapsed to one marker with a
`×N` count (the junk is repetitive: in one clip 45 of 59 out-of-span rows are the identical pixel).

Output: `out/prebake_probe/xspan/` — five annotated PNGs plus `xspan_summary.csv` and
`xspan_contact_sheet.png`. Measured on those five:

| clip | accepted | new | in-span | out-of-span | C1 keeps | C2 keeps |
|---|---|---|---|---|---|---|
| `192240_camera1` | 9 | 23 | 2 | 21 (91%) | 2 | 2 |
| `190453_camera0` | 4 | 12 | 4 | 8 (67%) | 2 | 4 |
| `191312_camera0` | 12 | 12 | 2 | 10 (83%) | 2 | 2 |
| `191507_camera0` | 15 | 62 | 49 | 13 (21%) | 3 | 3 |
| `191808_camera0` | 18 | 60 | 1 | 59 (98%) | 1 | 1 |

The camera1 example is the clearest: a 122 px-wide fit domain hugging the right edge, a dashed
extrapolation running the width of the frame, and 21 of 23 new detections stacked at one spot
~200 px away from it. That is the +8.2 in loss in one picture — and it is why C1 (2 keeps, not 21)
is the mechanism that has to carry the recall.

---

## 2. Design in one page

```
detections.json (old)  ──┐
raw.json (conf 0.03)   ──┼─► UNION per frame ──► reference flight ──► (A)+(B) reject old
plane doc + manifest   ──┘        (1 row/frame)      (3 fits, fixed)        │
                                                                             ▼
                                     baked detections.json ◄── (C) keep/reject new
                                                │
                                     build_trajectory() → trajectory.json → scoring
```

* **Union** – one record per frame, old record wins if it has a tailset, else the raw record is
  inserted. Old retained rows keep byte-identical `nose`/`tailset`/`box_conf` (measured: the raw
  pass reproduces them exactly, 721/721), so the risk surface of the union is only the 772 new
  rows. Every added row carries provenance (`source`, `auto`).
* **Reference flight** – the clip's own accepted points, minus (A)/(B) rejections, fitted with
  the *actual* scoring fit (`dog_diving.traj_centerline_1_1.fit_centerline`, `traj_version 1.0`,
  the same call `arc_2d_centerline` makes). **Exactly three fits**, no convergence loop:
  1. `ref0` = fit on old accepted (pre-rejection) — used only to give (B) its arc;
  2. `ref1` = fit on old accepted minus (A)/(B) rejects — used by (C);
  3. `ref2` = final fit on the baked set — this is what is written to `trajectory.json`.
  Determinism: identical input ⇒ identical output, sha-checked in a test.
* **(A)** may reject old rows; **(B)** may reject old rows; **(C)** only ever decides about
  **new** rows. Old accepted rows are never removed by (C), and new rows are never *added*
  without (C) keeping them. That split is what keeps the change auditable per mechanism.
* If `ref0` is unavailable (fewer than 4 accepted points, or degenerate x-span), only rules that
  need no trajectory apply (A1/A2); (C) then rejects every new row, because there is no flight
  to justify keeping one. Those clips therefore score exactly as they do today — a deliberate
  no-regression default, not an oversight (§10, D3b).

---

## 3. Features — every one computable locally, no model re-run

Inputs: `detections.json`, `manifest.json` (`meta.width/height`), the clip's plane document
(`manifest.clip_plane`, 83/83 available), and the raw file when it exists. All arithmetic is
numpy on ≤ 300 points per clip; per-clip cost is milliseconds.

| id | feature | definition | why it is here |
|---|---|---|---|
| F1 | `x_ft, y_ft` | keypoint projected to the water plane through the plane doc's homography (the same `H` scoring uses) | every geometric rule is stated in world feet, so it is camera-independent |
| F2 | `d_center_ft` | `\|y_ft − yc\|`, `yc=(extent.y_min+extent.y_max)/2` | railing / centreline / lane-line signature |
| F3 | `behind_dock_ft` | `max(0, −x_ft)` | dock, run-up, handler, dock-shadow region |
| F4 | `in_pool` | `y_min−0.5 ≤ y_ft ≤ y_max+0.5` and `0 ≤ x_ft ≤ x_max` | separates water from everything else |
| F5 | `edge_px, edge_frac` | `min(x, W−1−x, y, H−1−y)`; `/ min(W,H)` | 17% of camera0 deselections sit at **exactly x=960.0** (the frame edge) — clipped boxes |
| F6 | `body_px` | `‖nose − tailset‖` | body-length proxy (there is no box size stored); measured **weak** (52–98 vs 45–114), kept only as a guard, never as a main term |
| F7 | run stats | `run_n, x_span, y_span, rms_px, net_dy` from the M0 run-chaining (frames ≤10 apart **and** ≤40 px apart) | staticness |
| F8 | `d_arc_px, in_span, arc_side` | vertical residual to `ref`'s parabola at the point's x; `in_span = xmin≤x≤xmax` | ballistic consistency, **only meaningful in-span** |
| F9 | `d_time_px, dt_bracket` | distance to the linear interpolation between the accepted points bracketing the frame (bracket gap ≤ 8 frames) | the sharpest signal measured (§1.1 iii) |
| F10 | `phase` | frame vs the reference flight's frame range (`pre/in/post`, `no_ref`) | the class the labels actually encode |
| F11 | `box_conf, kp_conf` | as stored | reported, **not** used as a primary term (`kp_conf` median 0.95 for junk as well) |

**Not computable locally, stated plainly:** box width/height/aspect (the record schema stores
only `box_conf`), object class, and object identity via `track_id` (`null` in all 12,450
records). "Which object" is therefore only ever inferable *geometrically* (region + staticness +
phase), which is what (A) does. If box geometry is ever wanted, it needs a re-detect that stores
it — out of scope.

**Measured-weak features stay weak.** F6 and `box_conf` are reported in the D1 table but may not
carry a rule on their own; that is the lesson of M1/M5 (confidence is non-discriminating).

---

## 4. The rules, one sentence each

Thresholds are given as defaults; each is a single knob in the pre-bake config so it can be
A/B'd alone. All values below are anchored to the measured spreads in §1 and are deliberately
round numbers, not fitted constants.

### (A) Pattern review of manual deselections — what the technician actually removes

| id | sentence (stored verbatim) | threshold | measured anchor |
|---|---|---|---|
| A1 | *A detection whose keypoint projects behind the dock edge lies on the dock, not over the water where the jump is measured, so it cannot be part of the flight.* | `x_ft < −0.25 ft` (0 needed to be tolerant of keypoint noise on the edge) | 147/230 deselections are in the dock half; 119 are pre-flight |
| A2 | *A detection pinned to the image border is a clipped, partially visible object, so its keypoint is not the dog's body centre.* | `edge_px ≤ 4` | 35 camera0 deselections sit at exactly `x=960.0` |
| A3 | *A run that holds within 1 ft of the pool centreline in world Y while moving under 1 ft in world X is a fixture (railing, lane line, edge shadow), because a dog crosses the centreline only while translating along the pool.* | `d_center_ft ≤ 1.0` **and** world-X span `< 1.0 ft` for `run_n ≥ 3` | 131 stationary deselections; the camera0 `x=960` holds recur frame-for-frame |
| A4 | *A detection whose nose–tailset separation is less than 40% or more than 250% of the clip's own accepted median cannot be the same rigid body, so it is a box on another object.* | 0.4×/2.5× clip median | F6 spread 45–114 px vs accepted 52–98 px — **guard only** |

A is a *study first*: D1 emits `out/prebake_manual_signature.csv` (one row per manual
deselection, all features, camera tag) and a signature table. A rule ships only if its precision
on the **accepted** class is ≥ 99% and it fires on ≥ 10 manual rows; otherwise it is recorded as
measured-rejected. This keeps (A) honest given that only 30 labels are true detector noise.

### (B) Trajectory-consistency rejection (old rows, needs `ref0`)

| id | sentence | threshold | measured anchor |
|---|---|---|---|
| B1 | *A run of five or more consecutive detections whose positions all lie within a 12 px radius cannot be the dog in flight, because a diving dog displaces 12–23 px per frame at 30 fps in this corpus.* | `run_n ≥ 5`, radius 12 px | accepted inter-frame displacement p25/50/75 = 12.6/17.1/23.1 px; M0 stationary runs have 20 px spans |
| B2 | *A detection behind the dock edge that occurs after the reference flight's last fitted frame is a re-acquisition of the dog or handler on the dock, because the dog cannot return to the dock during a jump.* | `x_ft < −0.25`, `frame > last_ref_frame` | 58/230 deselections are post-flight; the 190832 class |
| B3 | *A detection inside the fit's x-span whose vertical distance to the fitted parabola exceeds max(20 px, 4× the fit's own RMS) is not on the ballistic curve the other points define.* | `max(20, 4·rms)` | accepted residuals p90 = 7.9 px; fit RMS median 2.6 px ⇒ the floor dominates |
| B4 | *A detection whose x lies outside the span the fit was computed on is unconstrained extrapolation, so its residual can neither keep nor reject it.* | in-span test | 71% of raw-only rows are out of span |
| **B5** | *Detections that lie within 12 px of one another and span at least 4 frames are one stationary object, and a stationary object cannot be a dog in flight, so only the member closest to the time-interpolated flight path is kept.* | radius 12 px, ≥3 members, ≥4 frames apart, **collapse to one — never to zero**; tie-break `d_time_px` → `box_conf` → earlier frame | measured: on the 772 raw-only rows it rejects **518** and collapses 41 clusters, touching **0** accepted points; 28 clusters have ≥10 members (`191843_camera0` = 103, `191808_camera0` = 59) |

**B5 is not a restatement of B1 — it is the only rule that sees *multiplicity*.** B1 needs a
*consecutive* run (frame gap ≤ `max_frame_gap`), so a blob with holes — `191808_camera0`'s 59 rows
at one pixel split into runs of 6, 16 and singletons across frames 11–54 — survives half of it. And
even where a run is caught, C1 gates each new row *independently*, so 45 copies of one pixel are 45
independent "plausible" points and weigh 45× in a least-squares fit. B5 is the rule that removes
the weight.

Its two applications have very different blast radii, so they are **two config flags, not one**:

| flag | scope | measured effect | default |
|---|---|---|---|
| `B5.new` | union candidates only | 518 rejected of 772, 41 clusters collapsed, **0 accepted points touched** | **on** (D2) |
| `B5.accepted` | also collapses old accepted rows | 109 of 1,052 accepted points removed; `190453_camera0` drops 4 → 3 accepted, `190401_camera0` loses 60 of its 71 (61 are one blob, and it scores 0.1–7.1 in *on that blob*) | **off**; A/B in D4. No floor guard: if the survivors cannot support a fit the clip **loses its score** (§0.7). It stays off not because deletion is forbidden but because `190401_camera0` is a *good* clip (0.1 in best) whose basis is the blob — losing that score is an automatic gate failure (§7.1) |

B3 is the weakest of the four on purpose (it removes junk, it does **not** remove phase errors —
in-span deselected rows sit only 8.8 px median from the fit, because they are the dog, just at the
wrong time). B1/B2 carry the phase class; the plan says so rather than pretending one residual
gate does everything.

### (C) Proximity keep-gate for new detections (primary recall mechanism)

| id | sentence | threshold | measured anchor |
|---|---|---|---|
| **C1 (primary)** | *A new detection at frame f that lies within 20 px of the straight-line interpolation between the accepted detections bracketing f is where the body must be at that frame, so it is kept.* | ≤20 px, bracket gap ≤8 frames | **84% of bracketed raw-only rows within 20 px vs 9% of bracketed deselections**; corpus-wide keeps 78/772 and admits 1/175 manual deselections |
| C2 (fallback, **ships off**) | *A new detection whose x lies inside the fit's span and whose vertical residual to the flight parabola is within the tolerance is consistent with the flight's ballistics, so it is kept.* | in-span, **5 px** default (20 px measured too loose) | at 20 px it keeps 120 new but also 33/175 manual deselections; at 5 px, 71 new / 7 deselections. Only 5 of the 78 C1 keeps are outside the span, so C2 adds almost nothing to C1 |
| C3 | *When old and new both carry a detection at the same frame, keep the one closer to the reference path (time interpolation first, arc residual second), because at most one of them is the body that produced the fit.* | argmin `(d_time_px, d_arc_px)` | measured 721/721 identical today — the rule exists for a future model, not this corpus |
| C4 | *A new detection that satisfies neither C1 nor C2 is rejected, because it is not where the existing flight says the body must be.* | default | 679/772 raw-only rows fail C1 — rejection is the safe default, and 59% of them are static holds anyway (B1) |

**Order of application, and why it is that order:** `A (no-fit rules) → ref0 → B1–B4 → B5
(collapse) → ref1 → A (fit rules) → C → ref2`. B before C so C's reference is not dragged by a
dock hold; A1/A2 before ref0 because they need no fit. **B5 runs before C, and it also hardens C1:**
the bracket pair C1 interpolates must be two *surviving* points at least 12 px apart in x, because
interpolating between a static object and a real point is not a flight — that is the one-sentence
guard that stops a residual blob from legitimising a new detection next to it.

**Every (C) keep is capped:** if a clip's kept-new count exceeds the
number of old accepted points, the clip is flagged `prebake.anomaly` and its new rows are dropped
(a flight cannot have twice as many plausible points as the flight itself) — a cheap, one-sentence
guard against a runaway gate.

---

## 5. Module API, record schema, and exactly where it hooks in

### 5.1 Package

```
src/test_bench/deselection/__init__.py      # public surface + RULE_SENTENCES registry
src/test_bench/deselection/geometry.py      # px↔water-plane via plane doc, edge/region helpers
src/test_bench/deselection/runs.py          # M0 run-chaining/classification (moved here)
src/test_bench/deselection/features.py      # F1–F11, one row per detection record
src/test_bench/deselection/reference.py     # ref0/ref1/ref2 via dog_diving fit; guards
src/test_bench/deselection/rules.py         # A1–A4, B1–B4, C1–C4 → Decision(rule, sentence, feature)
src/test_bench/deselection/apply.py         # prebake_clip / write_prebake / restore_clip / prebake_suite
```

```python
@dataclass(frozen=True)
class PrebakeConfig:
    rules: dict[str, dict]                 # {"A1": {"on": True, "x_ft": -0.25}, ...} ; all off by default
    new_evidence: list[dict] | None        # [{"path": "<raw dir>", "source": "redetect@0.03"}]
    max_fits: int = 3
    config_id: str = "prebake-v0"

@dataclass
class PrebakeResult:
    clip_id: str
    decisions: list[Decision]              # rule id, sentence, frame, feature values
    n_added: int; n_rejected_old: int; n_rejected_new: int; n_kept_new: int
    reference: dict | None                 # coeffs, rms_px, x_span, frame_span
    warnings: list[str]

def prebake_clip(clip_dir, *, config, raw=None) -> PrebakeResult     # pure, writes nothing
def write_prebake(clip_dir, result, *, base) -> None                 # the only writer
def restore_clip(clip_dir, *, base) -> None                          # byte-exact rollback
def prebake_suite(root, clip_ids, config) -> list[dict]              # prepared-clip dicts for suite.run_suite
```

`prebake_suite` returns the same `{clip_id, points, plane_doc, gt, frame_size}` dicts
`suite.run_suite` consumes, so **the experiment path and the pipeline path call the same decision
function** — an A/B result is the pipeline result by construction.

### 5.2 Record schema (written into `detections.json`)

Old rows: unchanged keys, plus at most `"auto":{"verdict","rule","sentence","config_id"}`.
Added rows: `{frame, nose, tailset, box_conf, track_id, accepted:true, "source":"redetect@0.03",
"auto":{"verdict":"keep","rule":"C1",...}}`.
Rejected old rows: `accepted:false` + `"auto":{...}`.
**Never written by the stage:** `deselected`. **Never modified:** any row with `deselected:true`
(asserted before every write; the assertion is a test, not a comment).
Records stay one-per-frame and frame-sorted; `n_frames` unchanged.
`manifest["prebake"] = {config_id, run_id, base_sha256, decisions_sha256, n_added,
n_rejected_old, n_rejected_new, applied_at}` and `manifest["auto_deselected_frames"]`.

### 5.3 Hook points

| where | change |
|---|---|
| `src/cli_run.py::cmd_process` | after `detections.json` is written, **before** `build_trajectory`: `apply_if_enabled(cdir, man)` — no-op unless `--prebake <config>` / `DD_PREBAKE=<config>`. |
| `src/cli_run.py` | new subcommand `prebake --root --clip|--all --config --dry-run|--write|--restore`. |
| `src/test_bench/suite.py::clip_provenance` | add `"prebake_sha256"` (or `None`) so stale `results/*.json` are flagged — required by ROADMAP-v2 §4.5. This makes every previously recorded run "stale" once; that is intended and is why D0 re-derives the baseline on copies first. |
| `src/test_bench/manifest.py` | `prebake` block read/write + `auto_deselected_frames`; `deselect_detections` refactor unchanged in behaviour (it must not resurrect `auto` rows — see below). |
| `src/app_gui.py` Review tab (**D5 only**) | draw `auto`-rejected rows as ghost markers from `detections.json` and add a "restore auto-rejections" action. |

### 5.4 Why the GUI needs a change at all — and what "overridable" has to mean

The Review tab draws only `self._traj.points` (accepted points). A row set `accepted:false` by
the stage **disappears from the UI entirely**, so "a technician can still hand-flip points" is
*not* true today for auto-rejected rows. The override therefore has two layers:

1. **Bake layer (required, D5):** `cli_run.py prebake --restore --clip X` restores one clip
   byte-exactly from its base copy; `--restore-frame 132` flips a single auto decision (sets
   `accepted:true`, drops `auto`) and rebuilds the trajectory. This works with no GUI change.
2. **GUI layer (D5, gated):** ghost markers + restore button, so the technician can see and flip
   them in the same place they review everything else.

Human-vs-auto precedence is decided at write time and encoded in one place:

```
row.deselected == true              → never touch
row.auto.verdict == "reject"        → accepted=false   (restorable)
row.accepted == false, no auto      → detector's own rejection; stage may keep it if C keeps it
```

`analyze.apply_deselection()` currently pops `deselected` and sets `accepted=True` for rows that
had it. Auto rows carry no `deselected`, so a technician save leaves them rejected — correct — but
this must be locked by a test (`test_prebake_survives_manual_save`), because it is one refactor away
from silently resurrecting 400 junk points.

---

## 6. Milestones — each with a numeric gate and an explicit revert

Runtime estimates are projections to be confirmed in D0 (the user's ≤30 min rule); nothing here
touches a GPU.

### D0 — Freeze, back up, clone (no logic)
- Run `out/backup_manual_work.py` (116 clips / 348 files → `G:\...\manual-work-backups\<ts>`).
- Copy the 83 suite clips' `detections.json`, `trajectory.json`, `manifest.json`,
  `ground_truth.json`, `meta.json` into `out/prebake/copies/<run_id>/` and record sha256 of each.
- Re-score the **copies** with the existing `traj_1_2 / last_n` config (6 n_points).
- **Gate:** the copy reproduces the baseline **exactly** — mean 15.421, median 9.879,
  max 97.523, acc 90.83%, pixel error 18.95 px, 498 cells. Any deviation stops the plan (the
  harness, not the data, would be wrong).
- **Revert:** delete `out/prebake/copies`; `analyzed-clips/` was never read-write.

### D1 — Feature extractor + A (descriptive, writes no flags)
- `out/prebake_features.py` → `out/prebake/features/<clip>.csv` for all 1,227 old rows and 772
  raw-only rows; `out/prebake_signature.py` → `out/prebake_manual_signature.csv` (one row per
  manual deselection, camera tag, all features, firing rules) + a signature table.
- Move M0's `_group_runs`/`classify_run` into `deselection/runs.py`; `out/audit_deselection.py`
  imports it and must still write a **byte-identical** `out/deselected_audit.csv`.
- **Gate:** 100% coverage (1,999 feature rows); audit CSV sha unchanged; per-camera tables
  reported separately; every A rule's precision on accepted rows ≥ 99% or the rule is dropped as
  measured-rejected; `detections.json` sha unchanged for all 117 dirs.
- **Revert:** the whole milestone is read-only; delete `out/prebake/`.

### D2 — (B) trajectory-consistency rejection, old rows only, train split
- Implement B1–B4 + `ref0/ref1`; A/B on the **58 train clips** only, harness `out/prebake_ab.py`.
- Also implement **B5.new** here (candidate-side only): its measured effect is 518 raw-only rows
  rejected / 41 clusters collapsed / 0 accepted points touched, so it is part of the D2 build even
  though it only bites when new evidence is attached in D3. **B5.accepted is a separate flag and is
  not touched in D2.**
- **Gate (train only, holdout untouched):** B rejects ≥ 60% of manual deselections that Phase
  A called `legit_stationary | legit_motion` (the phase-error class, 179 rows) while removing
  ≤ 2% of accepted points (1,052); train `mean_cf` must be **strictly down** vs baseline; no clip
  ≤2 in regresses past 15 in; any clip that loses its score is reported with the rule that emptied
  it (§7.1).
- **Revert:** `rules.B*: {on:false}` ⇒ output sha-identical to baseline (locked by a test).

### D3 — (C) keep-gate on new detections, train split
- Union + `ref1` + **C1 only**; then C2 (5 px) as a separate A/B, then C3/C4.
- **Gate (train only):** train mean strictly down vs the D2-accepted state; the five clips with
  the largest *M5* camera1 improvements (e.g. the `193413_camera1` / `200306_camera1` class,
  18.0 → 2.2 / 3.3 in) must not regress past their baseline; **kept-new ≥ 45 on the 47 train
  clips with raw** (measured ceiling is 55, touching 27 clips, so 45 is a real but reachable bar);
  no clip's kept-new exceeds its old accepted count (`anomaly` guard fires 0 times); C2 is adopted
  only if it adds ≥ 10 kept points *and* its delta is positive at 5 px — the 19%-contamination
  measurement says it probably will not.
- **Revert:** `new_evidence = None` ⇒ union collapses to old rows ⇒ sha-identical to D2 output.

### D3b (conditional) — seeded reference for sparse clips
- Only if D3 leaves the ≤6-accepted clips flat **and** the gate in D4 fails on their account.
  Fit a reference from the *union* with RANSAC (5 pts, 25 px, monotone-x seed), A/B'd alone.
- **Gate:** the 3 worst clips that actually have a raw file improve, and no clip without a raw
  file changes at all.
- **Revert:** flag off; without it the sparse clips score exactly as today.

### D4 — Full A+B+C on copies, 83-clip suite + holdout (the real gate)
- Score `traj_1_2 / last_n` × 6 n_points on the copies with the baked union; then the holdout
  **once**.
- **Gate (all must hold):**
  - suite: **`mean_cf` ≤ 15.41** (carry-forward, §7.1 — from 15.421), median ≤ 9.879, max ≤ 107.3
    (97.523 × 1.10), accuracy ≥ 90.83%, pixel error ≤ 18.95;
  - `n_scored` reported and every unscored cell justified by a named rule; **no clip with a
    baseline best ≤5 in loses its score** (that is an automatic fail, not a discussion);
  - holdout (21 clips, 15 with raw): mean strictly down from 13.72, median ≤ 10.40, max ≤ 107.3;
  - §4.3 no-regress: no clip currently ≤2 in exceeds 15 in; every regression > 1 in listed with
    its cause;
  - control group: the **17 clips with no raw file must be byte-identical** (any change = bug).
- Per n_points (4/6/8/12/20/all) report mean / median / max for suite and holdout, baseline vs
  baked.
- **Revert:** restore all 83 from `out/prebake/copies/<run_id>/` (`prebake_restore.py`, sha-verified);
  the measured negative result is written up like M5/M6 and the module ships off.

### D5 — Pipeline integration, defaults OFF
- `cli_run.py prebake` subcommand, `cmd_process` hook, manifest block, provenance key, restore
  path + tests, GUI ghost markers.
- **Gate:** with the flag absent, all 83 `trajectory.json` sha-identical to D0 copies; with the
  flag on, two consecutive runs produce identical shas (determinism) and reproduce D4's numbers
  exactly; full test suite green; `test_prebake_survives_manual_save` and
  `test_prebake_never_touches_human_deselections` pass.
- **Revert:** flag off (the default) ⇒ module inert; no caller changes behaviour.

### D6 — Default-on decision + documentation
- Second, clean-copy reproduction of the D4 gate (proves it is not an artifact of a mutated copy
  root); then, and only then, edit the roadmap progress log and set the default.
- **Gate:** the §4 criteria hold on a second independent run; provenance bumped; progress note
  written in the existing "what changed / what was measured / what's left" form.
- **Revert:** one-line default flip back to off, plus `prebake_restore.py --run <id>`.

---

## 7. Measurement protocol

### 7.1 No score is a legitimate outcome — and it must not be a way to win

**Policy.** Rules reject on their own evidence; nothing is kept merely to reach four points. When
the surviving set cannot support a fit, the clip reports `few_points`/`no_fit`/`no_crossing` and
produces **no score** — a clip built on a garbage basis should not produce a number, and refusing
one is a correct result, not a loss of coverage to be papered over.

**Why that is safe to ship.** Rejections are applied *before* the (C) keep-gate, and the final
`few_points` test happens once, after `ref2`. So a clip whose old basis is destroyed by B can be
*repaired* in the same pass by C1-validated new points; only a clip with no validated evidence on
either side ends up unscored. `190453_camera0` is exactly that case: 4 accepted → 3 by B5, and C1
keeps 2 validated new points → 5 → it scores again, from points that survived the rules.

**How it is counted (the anti-gaming rule).** Aggregates are computed over a **fixed 498 cells**
(83 clips × 6 configs) with *carry-forward*: a cell that produces no score takes that clip's
**baseline** value for the same config. Consequences, all enforced in the harness:

- Refusing a score can never improve the mean — a deleted cell contributes exactly what it did before.
- Every aggregate is reported three ways: `mean_cf` (carry-forward, **the gate number**),
  `mean_scored` (scored cells only, with `n_scored`), and the list of unscored cells with the rule
  that emptied them.
- **Automatic gate failure**: any clip whose *baseline* best error was ≤5 in and which loses its
  score. You may refuse a bad number; you may not refuse a good one.
- Every newly unscored cell must name its cause; a cell that goes unscored for any reason other than
  "all surviving points were rejected by rule X" is a bug, not a policy.
- The suite mean, median, max and `n_scored` are always reported together — never a bare mean.

### 7.2 Experiment protocol

- **Configs:** `traj_1_2` × `selection=last_n` × `n_points ∈ {4,6,8,12,20,all}` = the 498-cell
  baseline. `flight_run_drop` (M4's current best selection, 14.88 full / 13.08 holdout) is a
  **secondary** check in D4 — the point set changes, so the selection must be re-validated — but
  the primary gate stays `last_n`, as stated.
- **Split:** reuse `out/holdout_split.json` unchanged (seed 20261124, train 58 / holdout 21).
  Never re-split — comparability with M2/M3/M4/M6 depends on it. Holdout is scored **once per
  milestone**, at the end, with the run id recorded.
- **Subsets, reported separately:**
  1. all 83 (the headline gate, 498 cells),
  2. the 66 recall-eligible clips (baseline there is **16.33**, not 15.42 — M5's measured subset),
  3. the 17 old-only clips — **a control group that must not move**.
  Because improvement can only come from the 66, a −1.00 in full-suite gain needs ≈ −1.26 in on
  the 66; that arithmetic is stated up front so a −0.4 result is not misread as failure.
- **A/B:** one config diff per run, compared against the current accepted best **and** against
  baseline for the §4 criteria. Every run writes `out/prebake/ab/<config_id>.json` (per-cell
  errors) and `<config_id>.csv` (per-clip × n_points deltas, sorted by delta; improvers/regressors
  counted). Rejected configs are recorded with their numbers.
- **Integrity checks in every run:** cell count 498 (83×6); `mean_cf` computed with carry-forward
  (§7.1); `n_scored` reported; every unscored cell listed with its cause; no clip with baseline
  best ≤5 in may lose its score; `n_points` per clip reported before/after (a clip that loses points
  to a rule and does not gain any must show a *better* error, be listed as an accepted loss, or be
  unscored with a rule named).
- **Baseline caveat:** ROADMAP §0 lists median 9.1; the reproducible measurement is **9.879**
  (progress log, M5 table). The plan uses 9.879 and does not silently upgrade the older number.

---

## 8. Validation and rollback

**Tests** (`src/tests/test_bench_deselection.py`):
1. geometry round-trip: pixel → world → pixel through `H` within 0.5 px;
2. `prebake_clip` determinism (same input twice ⇒ identical `decisions`);
3. all-rules-off ⇒ output `detections.json` sha-identical to the base (the no-op lock);
4. human `deselected:true` rows: `accepted` stays false, no `auto` key added;
5. `restore_clip` round-trips byte-exactly (base sha);
6. no `\d{6}_camera` literal in `src/test_bench/deselection/`;
7. record schema: one record per frame, frame-sorted, required keys present, `n_frames` intact;
8. `apply_deselection` after a prebake save leaves auto rows rejected;
9. C keeps only rows that pass C1/C2, and the `anomaly` guard trips when kept-new > old accepted;
10. `clip_provenance` changes when `prebake` changes;
11. **no-score policy**: a clip emptied by rules reports `few_points` (not an error), the aggregate
    carries its baseline value forward, `n_scored` drops by exactly that clip's cell count, and the
    harness raises when a clip with baseline best ≤5 in loses its score.

**Rollback story, in order of blast radius:**
- per-clip: `prebake --restore --clip X` (base copy, sha-verified);
- per-run: `out/prebake_restore.py --run <id>` restores every clip the run touched, verifies the
  sha of each restored file, and prints a mismatch list (a mismatch is a hard stop);
- whole-corpus: D6 never runs unless D0's backup and `out/prebake/copies/<run_id>/` are intact;
  `backup_manual_work.py` is re-run immediately before the first real write.
- The only irreversible thing in this design would be overwriting `deselected:true`; the stage
  asserts it cannot, before every write, and the assertion is tested.

---

## 9. Files to create / edit

**Create**
```
src/test_bench/deselection/__init__.py
src/test_bench/deselection/geometry.py
src/test_bench/deselection/runs.py
src/test_bench/deselection/features.py
src/test_bench/deselection/reference.py
src/test_bench/deselection/rules.py
src/test_bench/deselection/apply.py
src/tests/test_bench_deselection.py
out/prebake_features.py          # D1 feature dump
out/prebake_signature.py         # D1 A-study + leave-one-clip-out stability
out/prebake_probe_xspan.py       # D0.5 evidence figure (already run — see §1.2)
out/prebake_ab.py                # suite A/B harness over copies
out/prebake_restore.py           # run-level rollback
out/make_prebake_config.py       # writes out/prebake/configs/<config_id>.json
out/prebake/                     # artifacts: copies/ bases/ features/ runs/ ab/ configs/
PLAN-autodeselection.md          # this document
```

**Edit**
```
src/cli_run.py                        # prebake subcommand + cmd_process hook (default off)
src/test_bench/manifest.py            # prebake block, auto_deselected_frames, read helpers
src/test_bench/suite.py               # clip_provenance += prebake sha  (§4.5)
src/app_gui.py                        # D5 only: ghost markers + restore action (indentation-fragile
                                      #          — patch locally, test before/after)
out/audit_deselection.py              # import run logic from the module; CSV must stay byte-identical
ROADMAP-v2.progress.md                # D-milestone entries, only after each gate passes
```

Pre-bake knobs live in `out/prebake/configs/*.json`, **never** in a suite config file: `suite.py`
passes every non-`method` key through to the scoring method, so a `prebake` key there would leak
into the method config.

---

## 10. Thin labels, camera skew, and the risks this plan refuses to hide

**The labels are thin and skewed.** 175 positives on the suite (241 across 116), 88% of them
camera0, and only ~12% of them true detector noise. Four consequences, each with a mitigation:

1. **No classifier on "false positive."** The labels encode "not the flight", not "not the dog".
   (A) is therefore a signature study and a threshold source, not a training set.
2. **Thresholds come from the large class, not the small one.** Every rejection threshold is set
   from the 1,052 accepted points (residual p90, displacement p25) or from physics, and is then
   *checked* against the 241 labels for precision/recall. Fitted constants are capped at two per
   rule and tuned on train only, with leave-one-clip-out spread reported. A rule whose CV spread
   is wider than its margin does not ship.
3. **Camera skew.** All geometric rules are stated in world feet (plane coordinates) and in
   px-relative-to-fit, both camera-independent. The D1 signature table is always reported per
   camera. Any rule that only fires on camera0 is **camera-conditional and ships off** — the
   camera0-skewed labels cannot validate a camera1 threshold, and the M5 lesson is that
   camera0/camera1 behave in opposite directions under the same knob.
4. **Small-n brackets.** C1's separation rests on 93 bracketed new rows against 11 bracketed
   deselections, but the corpus-wide gate measurement (78 keeps, 1 wrong keep) makes the ordering
   unambiguous even if the 20 px value itself is soft: it is kept as a round default, and D3 reports
   C1's precision on train with its own interval rather than claiming a tuned optimum.

**Expectation management (the honest part).**
- Only 105/772 raw-only rows lie inside the accepted frame hull and 93 are bracketed at all, so
  the *measurable* point gain is ~1–2 pts/clip on mid-density clips, not the full 2.2× recall.
  The gate in D4 is set to the §4 criteria, not to "recover the recall".
- 190832_camera0's 97.5 in error **cannot be fixed here**: its flight (frames 132–147) is
  human-deselected and its clip has no raw file. The plan does not touch deselected rows, so the
  suite `max` stays 97.5. `max ≤ 107.3` is therefore the achievable form of the max criterion,
  and the progress note will say exactly that.
- If D4 fails, the outcome is a measured negative result with the module shipped off — the same
  disposition M5 (kp_conf no-op, box_conf +8.2 in) and M6 (time-domain, +12.4 in) received.

**Out of scope, deliberately:** restoring suspected mis-trims like 190832's deselected flight.
The stage may *report* them (`prebake --propose-restores`, read-only, no writes) for the
technician to approve in the GUI; it may never act on them.

**The one thing this plan will not do:** add a scoring-time filter. If a rule cannot be expressed
as a flag on a saved detection row, it does not belong in this process.
